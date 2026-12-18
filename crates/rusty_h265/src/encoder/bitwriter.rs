//! MSB-first bit writer for HEVC headers and RBSPs.
//!
//! Bits are appended most-significant-bit first into a byte buffer, which is
//! the order [`crate::bits::BitReader`] and every HEVC syntax table use. A
//! partial trailing byte is kept in `cur` right-aligned (its first-written bit
//! at the top) until the eighth bit arrives. [`BitWriter::into_bytes`]
//! zero-pads a partial byte; conforming RBSPs and aligned slice headers end
//! through [`BitWriter::rbsp_trailing_bits`] / [`BitWriter::byte_alignment`],
//! which are the last one-bits the decoder relies on (`BitReader::stop_pos` and
//! the slice header's `byte_alignment_bit_equal_to_one`).

/// Accumulates bits MSB-first into a byte buffer.
pub(crate) struct BitWriter {
    /// Completed bytes.
    pub buf: Vec<u8>,
    /// The in-progress byte, right-aligned: the next bit is appended at its
    /// low end.
    pub cur: u32,
    /// Number of valid bits in `cur`, 0..=7 after each completed write.
    pub nbits: u32,
}

impl BitWriter {
    /// A new empty writer.
    pub fn new() -> Self {
        Self { buf: Vec::new(), cur: 0, nbits: 0 }
    }

    /// Appends one bit: the low bit of `b`.
    pub fn write_bit(&mut self, b: u32) {
        self.cur = (self.cur << 1) | (b & 1);
        self.nbits += 1;
        if self.nbits == 8 {
            self.buf.push(self.cur as u8);
            self.cur = 0;
            self.nbits = 0;
        }
    }

    /// Appends the low `n` bits of `v` (1 ≤ n ≤ 32), most significant first.
    pub fn write_bits(&mut self, n: u32, v: u32) {
        debug_assert!(n <= 32, "write_bits: n must be <= 32");
        for i in (0..n).rev() {
            self.write_bit((v >> i) & 1);
        }
    }

    /// `ue(v)` (§9.2.2): unsigned Exp-Golomb, value `v` = code number `v`.
    pub fn write_ue(&mut self, v: u32) {
        self.write_ue_num(u64::from(v));
    }

    /// Writes one Exp-Golomb code number: `codeNum + 1` in binary with
    /// `floor(log2(codeNum + 1))` leading zero bits.
    fn write_ue_num(&mut self, code_num: u64) {
        let x = code_num + 1;
        let len = 64 - x.leading_zeros();
        for _ in 0..len - 1 {
            self.write_bit(0);
        }
        for i in (0..len).rev() {
            self.write_bit(((x >> i) & 1) as u32);
        }
    }

    /// `se(v)` (§9.2.3): signed Exp-Golomb. Maps 0, 1, −1, 2, −2, ... to code
    /// numbers 0, 1, 2, 3, 4, ... .
    pub fn write_se(&mut self, v: i32) {
        let code_num = if v > 0 { 2 * i64::from(v) - 1 } else { -2 * i64::from(v) };
        self.write_ue_num(code_num as u64);
    }

    /// `byte_alignment()` (§7.3.2.11): one bit equal to 1 followed by zero
    /// bits until the next byte boundary. Always writes at least the one bit,
    /// so an already-aligned writer emits a whole `0x80` byte.
    pub fn byte_alignment(&mut self) {
        self.write_bit(1);
        while !self.is_byte_aligned() {
            self.write_bit(0);
        }
    }

    /// `rbsp_trailing_bits()` (§7.3.2.11): `rbsp_stop_one_bit` (= 1) followed
    /// by `rbsp_alignment_zero_bit`s until byte-aligned. The bit pattern is
    /// the same as [`Self::byte_alignment`]; the separate name follows the
    /// syntax table so call sites say which construct they end.
    pub fn rbsp_trailing_bits(&mut self) {
        self.byte_alignment();
    }

    /// `true` when the written bits end on a byte boundary.
    pub fn is_byte_aligned(&self) -> bool {
        self.nbits == 0
    }

    /// Consumes the writer and returns the bytes. A partial trailing byte is
    /// padded with zero bits in its low positions (as if followed by zeros);
    /// call [`Self::rbsp_trailing_bits`] or [`Self::byte_alignment`] first when
    /// the result must be a complete RBSP or an aligned slice header.
    pub fn into_bytes(mut self) -> Vec<u8> {
        if self.nbits != 0 {
            self.buf.push((self.cur << (8 - self.nbits)) as u8);
            self.cur = 0;
            self.nbits = 0;
        }
        self.buf
    }
}

impl Default for BitWriter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;

    #[test]
    fn public_fields_start_empty() {
        let w = BitWriter::new();
        assert_eq!(w.buf.len(), 0);
        assert_eq!(w.cur, 0);
        assert_eq!(w.nbits, 0);
    }

    #[test]
    fn write_bits_is_msb_first() {
        let mut w = BitWriter::new();
        w.write_bits(4, 0b1010);
        w.write_bits(4, 0b0101);
        assert!(w.is_byte_aligned());
        assert_eq!(w.into_bytes(), vec![0xA5]);

        let mut w = BitWriter::new();
        w.write_bits(32, 0xDEAD_BEEF);
        assert_eq!(w.into_bytes(), vec![0xDE, 0xAD, 0xBE, 0xEF]);

        // A zero-width write changes nothing.
        let mut w = BitWriter::new();
        w.write_bits(0, 0xFFFF_FFFF);
        w.write_bits(3, 0b110);
        assert_eq!(w.into_bytes(), vec![0b1100_0000]);
    }

    #[test]
    fn write_bit_takes_the_low_bit() {
        let mut w = BitWriter::new();
        for b in [1u32, 0, 3, 2, 0xFFFF_FFFF, 0, 1, 0] {
            w.write_bit(b);
        }
        assert_eq!(w.into_bytes(), vec![0b1010_1010]);
    }

    #[test]
    fn into_bytes_zero_pads_a_partial_byte() {
        let mut w = BitWriter::new();
        w.write_bits(3, 0b101);
        assert!(!w.is_byte_aligned());
        assert_eq!(w.into_bytes(), vec![0b1010_0000]);

        let mut w = BitWriter::new();
        w.write_bits(1, 1);
        assert_eq!(w.into_bytes(), vec![0x80]);

        // The lenient padding is only the final byte; complete bytes stay.
        let mut w = BitWriter::new();
        w.write_bits(9, 0b1_0000_0001);
        assert_eq!(w.into_bytes(), vec![0x80, 0x80]);
    }

    #[test]
    fn byte_alignment_writes_one_then_zeros() {
        let mut w = BitWriter::new();
        w.write_bits(3, 0b101);
        w.byte_alignment();
        assert!(w.is_byte_aligned());
        assert_eq!(w.into_bytes(), vec![0b1011_0000]);

        // Always at least the one bit, even when already aligned.
        let mut w = BitWriter::new();
        w.write_bits(8, 0x12);
        w.byte_alignment();
        assert_eq!(w.into_bytes(), vec![0x12, 0x80]);

        // Seven data bits need only the one bit.
        let mut w = BitWriter::new();
        w.write_bits(7, 0b101_0101);
        w.byte_alignment();
        assert_eq!(w.into_bytes(), vec![0b1010_1011]);
    }

    #[test]
    fn rbsp_trailing_bits_sets_the_stop_bit() {
        let mut w = BitWriter::new();
        w.write_bits(2, 0b10);
        w.rbsp_trailing_bits();
        let bytes = w.into_bytes();
        assert_eq!(bytes, vec![0b1010_0000]);
        let r = BitReader::new(&bytes);
        // The last set bit is at position 2: two bits of data precede it.
        assert_eq!(r.bit_len(), 8);

        let mut w = BitWriter::new();
        w.write_bits(8, 0xFF);
        w.rbsp_trailing_bits();
        assert_eq!(w.into_bytes(), vec![0xFF, 0x80]);
    }

    #[test]
    fn ue_known_codewords_round_trip() {
        // §9.2.2 Table 9-1: 0 -> 1, 1 -> 010, 2 -> 011, 3 -> 00100, 6 -> 00111.
        let mut w = BitWriter::new();
        for v in [0u32, 1, 2, 3, 6] {
            w.write_ue(v);
        }
        w.rbsp_trailing_bits();
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        for v in [0u32, 1, 2, 3, 6] {
            assert_eq!(r.read_ue().unwrap(), v);
        }
        assert!(!r.more_rbsp_data());
    }

    #[test]
    fn se_known_codewords_round_trip() {
        // §9.2.3 Table 9-3: 0 -> 1, 1 -> 010, -1 -> 011, 2 -> 00100, -2 -> 00101.
        let mut w = BitWriter::new();
        for v in [0i32, 1, -1, 2, -2, 25, -26] {
            w.write_se(v);
        }
        w.rbsp_trailing_bits();
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        for v in [0i32, 1, -1, 2, -2, 25, -26] {
            assert_eq!(r.read_se().unwrap(), v);
        }
        assert!(!r.more_rbsp_data());
    }

    #[test]
    fn ue_se_full_exercised_ranges() {
        let mut w = BitWriter::new();
        for v in 0u32..=300 {
            w.write_ue(v);
        }
        w.write_ue(65_535);
        w.write_ue(1_000_000);
        w.rbsp_trailing_bits();
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        for v in 0u32..=300 {
            assert_eq!(r.read_ue().unwrap(), v);
        }
        assert_eq!(r.read_ue().unwrap(), 65_535);
        assert_eq!(r.read_ue().unwrap(), 1_000_000);
        assert!(!r.more_rbsp_data());

        let mut w = BitWriter::new();
        let range = -300i32..=300;
        for v in range.clone() {
            w.write_se(v);
        }
        w.rbsp_trailing_bits();
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        for v in range {
            assert_eq!(r.read_se().unwrap(), v);
        }
        assert!(!r.more_rbsp_data());
    }

    #[test]
    fn mixed_syntax_round_trips_through_the_reader() {
        let mut w = BitWriter::new();
        w.write_bit(1);
        w.write_bits(2, 0b10);
        w.write_ue(7);
        w.write_se(-3);
        w.write_bits(5, 0b10110);
        w.write_se(0);
        w.write_ue(0);
        w.byte_alignment();

        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        assert!(r.read_flag().unwrap());
        assert_eq!(r.read_bits(2).unwrap(), 0b10);
        assert_eq!(r.read_ue().unwrap(), 7);
        assert_eq!(r.read_se().unwrap(), -3);
        assert_eq!(r.read_bits(5).unwrap(), 0b10110);
        assert_eq!(r.read_se().unwrap(), 0);
        assert_eq!(r.read_ue().unwrap(), 0);
        assert!(!r.more_rbsp_data());
    }
}
