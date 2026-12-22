//! HEVC CABAC arithmetic encoder (§9.3.4.3).
//!
//! The arithmetic core is the standard 9-bit-range binary coder: a 32-bit
//! `low`, a 9-bit `range`, byte stuffing for the 0xff carry chain, and the
//! terminate bin that ends a slice segment. Context state uses the same
//! `(pStateIdx << 1) | valMps` byte the decoder's [`crate::cabac::Contexts`]
//! stores, and the same `RANGE_LPS` / `STATE_TRANS` tables, so encoder and
//! decoder cannot drift.

use crate::cabac::{Contexts, RANGE_LPS, STATE_TRANS};

/// Arithmetic encoder for one slice segment's CABAC payload.
#[derive(Clone)]
pub(crate) struct CabacEncoder {
    /// Context models, indexed like the decoder's.
    pub ctx: Contexts,
    low: u32,
    range: u32,
    bits_left: i32,
    buffered_byte: u8,
    num_buffered_bytes: u32,
    out: Vec<u8>,
    /// When false, every coding call is a cheap no-op. Used by the SAO
    /// analysis pass, whose bitstream is discarded.
    pub(crate) active: bool,
    /// When true nothing is written: every call adds its cost to `bits` and
    /// still adapts the contexts, so mode decisions see what the final pass
    /// will really spend.
    counting: bool,
    /// Bits counted so far, in units of 1/32768 bit.
    pub(crate) bits: u64,
}

/// Cost of one context-coded bin in 1/32768 bit, indexed by the context state
/// byte `(pStateIdx << 1 | valMps) ^ bin`: even entries code the MPS, odd ones
/// the LPS.
pub(crate) const ENTROPY_BITS: [u32; 128] = [
    32768, 32768, 30426, 35232, 28306, 37696, 26377, 40159, 24617, 42623, 23005, 45087, 21523, 47551, 20159, 50015, 18899, 52479, 17734, 54942, 16653, 57406, 15650, 59870, 14717, 62334, 13849, 64798,
    13038, 67262, 12282, 69725, 11575, 72189, 10914, 74653, 10294, 77117, 9714, 79581, 9169, 82044, 8658, 84508, 8178, 86972, 7727, 89436, 7303, 91900, 6903, 94364, 6527, 96827, 6173, 99291, 5840,
    101755, 5525, 104219, 5228, 106683, 4948, 109147, 4684, 111610, 4435, 114074, 4199, 116538, 3977, 119002, 3767, 121466, 3568, 123929, 3380, 126393, 3202, 128857, 3034, 131321, 2876, 133785, 2725,
    136249, 2583, 138712, 2448, 141176, 2321, 143640, 2200, 146104, 2086, 148568, 1978, 151032, 1875, 153495, 1778, 155959, 1686, 158423, 1599, 160887, 1517, 163351, 1439, 165814, 1364, 168278, 1294,
    170742, 1228, 173206, 1164, 175670, 1105, 178134, 1048, 180597, 994, 183061, 943, 185525, 895, 187989,
];

impl CabacEncoder {
    /// Start a slice segment. `ctx` must be initialised exactly as the
    /// decoder initialises it for the slice (`Contexts::init(init_type, qp)`).
    pub(crate) fn new(ctx: Contexts) -> Self {
        Self {
            ctx,
            low: 0,
            range: 510,
            // The first `writeOut` must not happen until 12 bits of headroom
            // have accumulated; negative `bits_left` counts that headroom.
            bits_left: -12,
            buffered_byte: 0xff,
            num_buffered_bytes: 0,
            out: Vec::new(),
            active: true,
            counting: false,
            bits: 0,
        }
    }

    /// An encoder that only counts bits, starting from `ctx`.
    pub(crate) fn counter(ctx: Contexts) -> Self {
        Self { counting: true, ..Self::new(ctx) }
    }

    pub(crate) fn is_counting(&self) -> bool {
        self.counting
    }

    /// Switch between writing (`true`) and counting (`false`).
    pub(crate) fn set_emit(&mut self, emit: bool) {
        self.counting = !emit;
    }

    /// Put a leading 0xff-free byte into the output with the deferred-carry
    /// chain: `lead_byte` is at most 9 bits (the low 8 bits plus a carry bit).
    fn write_out(&mut self) {
        let lead_byte = self.low >> (13 + self.bits_left);
        let low_mask = u32::MAX >> (11 + 8 - self.bits_left);
        self.bits_left -= 8;
        self.low &= low_mask;
        if lead_byte == 0xff {
            self.num_buffered_bytes += 1;
        } else {
            if self.num_buffered_bytes > 0 {
                let carry = lead_byte >> 8;
                let mut byte = self.buffered_byte.wrapping_add(carry as u8);
                self.out.push(byte);
                byte = 0xffu8.wrapping_add(carry as u8);
                let mut n = self.num_buffered_bytes;
                while n > 1 {
                    self.out.push(byte);
                    n -= 1;
                }
            }
            self.num_buffered_bytes = 1;
            self.buffered_byte = lead_byte as u8;
        }
    }

    /// One context-coded decision. `ctx_idx` indexes the decoder's context
    /// layout; `bin` is 0 or 1.
    #[inline]
    pub(crate) fn bin(&mut self, ctx_idx: usize, bin: u8) {
        debug_assert!(bin <= 1);
        if !self.active {
            return;
        }
        let ctx_idx = ctx_idx & (crate::cabac::CTX_PAD - 1);
        let mstate = self.ctx.0[ctx_idx];
        let p = (mstate >> 1) as usize;
        let mps = mstate & 1;
        if self.counting {
            self.bits += u64::from(ENTROPY_BITS[usize::from((mstate ^ bin) & 127)]);
        }
        // Context transition: MPS keeps its symbol, LPS flips MPS only in
        // state 0 (matching the decoder's FUSED table).
        self.ctx.0[ctx_idx] = if bin == mps {
            (STATE_TRANS[p][1] << 1) | mps
        } else {
            let new_mps = if p == 0 { 1 - mps } else { mps };
            (STATE_TRANS[p][0] << 1) | new_mps
        };
        if self.counting {
            return;
        }
        let lps = u32::from(RANGE_LPS[p][((self.range >> 6) & 3) as usize]);
        self.range -= lps;
        if bin != mps {
            self.low = self.low.wrapping_add(self.range);
            self.range = lps;
        }
        // Renormalise: shift by the number of leading zeros the new range
        // needs. Do the shifts as one group and emit at most one byte, like
        // the reference encoder; emitting after each individual shift changes
        // where the 0xff carry chain lands (and with it the final low bits
        // the terminate bin tests).
        let mut n = 0i32;
        while self.range < 256 {
            self.range <<= 1;
            n += 1;
        }
        self.low <<= n;
        self.bits_left += n;
        if self.bits_left >= 0 {
            self.write_out();
        }
    }

    /// One equiprobable (bypass) bin.
    #[inline]
    pub(crate) fn bypass(&mut self, bin: u8) {
        debug_assert!(bin <= 1);
        if !self.active {
            return;
        }
        if self.counting {
            self.bits += 1 << 15;
            return;
        }
        self.low <<= 1;
        if bin != 0 {
            self.low = self.low.wrapping_add(self.range);
        }
        self.bits_left += 1;
        if self.bits_left >= 0 {
            self.write_out();
        }
    }

    /// `n` equiprobable bins, MSB first (`n <= 32`).
    #[inline]
    pub(crate) fn bypass_bits(&mut self, n: u32, value: u32) {
        if !self.active {
            return;
        }
        if self.counting {
            self.bits += u64::from(n) << 15;
            return;
        }
        let mut left = n;
        while left > 8 {
            left -= 8;
            let pattern = (value >> left) & 0xff;
            self.low <<= 8;
            self.low = self.low.wrapping_add(self.range.wrapping_mul(pattern));
            self.bits_left += 8;
            if self.bits_left >= 0 {
                self.write_out();
            }
        }
        let mask = if left == 0 { 0 } else { (1u32 << left) - 1 };
        self.low <<= left;
        self.low = self.low.wrapping_add(self.range.wrapping_mul(value & mask));
        self.bits_left += left as i32;
        if self.bits_left >= 0 {
            self.write_out();
        }
    }

    /// Encode the terminate bin. `end == true` ends the slice segment; the
    /// picture encoder calls this once after the last CTU.
    pub(crate) fn terminate(&mut self) {
        if !self.active || self.counting {
            return;
        }
        self.range -= 2;
        self.low = self.low.wrapping_add(self.range);
        self.low <<= 7;
        self.range = 2 << 7;
        self.bits_left += 7;
        if self.bits_left >= 0 {
            self.write_out();
        }
    }

    /// Encode a terminate bin of 0: the slice/CTU continues. The picture
    /// encoder emits one after every CTU except the last.
    pub(crate) fn terminate_zero(&mut self) {
        if !self.active || self.counting {
            return;
        }
        self.range -= 2;
        if self.range < 256 {
            self.low <<= 1;
            self.range <<= 1;
            self.bits_left += 1;
            if self.bits_left >= 0 {
                self.write_out();
            }
        }
    }

    /// Flush the arithmetic coder and return the CABAC bytes, including any
    /// final partial byte and trailing zero bits. The byte stream starts at
    /// the first byte after the byte-aligned slice header.
    pub(crate) fn finish(self) -> Vec<u8> {
        self.finish_inner(false)
    }

    /// Flush a WPP row substream to the decoder's natural byte alignment.
    /// The decoder's consumed-bit position is one past the encoder's `base`
    /// bit count, so a row can need one more byte than the plain arithmetic
    /// flush produces; entry points must land exactly there.
    pub(crate) fn finish_substream(self) -> Vec<u8> {
        self.finish_inner(true)
    }

    fn finish_inner(mut self, pad_natural: bool) -> Vec<u8> {
        if !self.active || self.counting {
            return Vec::new();
        }
        let natural_len = ((self.out.len() + self.num_buffered_bytes as usize) * 8 + (13 + self.bits_left) as usize + 1).div_ceil(8);
        // Round the discarded low byte up before flushing: `low >> 8` is the
        // code value we emit, and truncating instead of rounding can land the
        // decode just below a terminate-bin threshold (the last interval is
        // only 2/256 wide). Adding 0xff lets the normal carry check below
        // propagate an overflow into the buffered byte.
        if self.low & 0xff != 0 {
            self.low = self.low.wrapping_add(0xff);
        }
        if self.low >> (21 + self.bits_left) != 0 {
            self.out.push(self.buffered_byte + 1);
            while self.num_buffered_bytes > 1 {
                self.out.push(0);
                self.num_buffered_bytes -= 1;
            }
            self.low -= 1 << (21 + self.bits_left);
        } else {
            if self.num_buffered_bytes > 0 {
                self.out.push(self.buffered_byte);
            }
            while self.num_buffered_bytes > 1 {
                self.out.push(0xff);
                self.num_buffered_bytes -= 1;
            }
        }
        let nbits = 13 + self.bits_left;
        debug_assert!(nbits >= 0);
        let mut v = (self.low >> 8) as u64;
        let mut left = nbits;
        while left >= 8 {
            left -= 8;
            self.out.push(((v >> left) & 0xff) as u8);
        }
        if left > 0 {
            // Pad the final byte with zeros, as the bitstream writer does.
            let rem = (v & ((1u64 << left) - 1)) as u8;
            self.out.push(rem << (8 - left));
        }
        let _ = &mut v;
        if pad_natural && self.out.len() < natural_len {
            self.out.resize(natural_len, 0);
        }
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cabac::Cabac;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    #[test]
    fn roundtrip_context_and_bypass() {
        for qp in [0, 10, 26, 40, 51] {
            for seed in 1..=8u64 {
                // Keep all bypass calls in the single-bit form for the mixed
                // test so the expected stream is exact.
                let mut rng = Rng(seed * 0x9e37_79b9 + qp as u64);
                let mut enc = CabacEncoder::new(Contexts::init(0, qp));
                let mut expect: Vec<(bool, usize, u8)> = Vec::new();
                for i in 0..2000 {
                    if i % 5 == 0 {
                        let b = (rng.next() & 1) as u8;
                        enc.bypass(b);
                        expect.push((false, 0, b));
                    } else if i % 37 == 0 {
                        let k = 1 + (rng.next() % 12) as u32;
                        let v = (rng.next() as u32) & ((1u32 << k) - 1);
                        enc.bypass_bits(k, v);
                        for j in (0..k).rev() {
                            expect.push((false, 0, ((v >> j) & 1) as u8));
                        }
                    } else {
                        let ctx = (rng.next() % 157) as usize;
                        let b = (rng.next() & 1) as u8;
                        enc.bin(ctx, b);
                        expect.push((true, ctx, b));
                    }
                }
                enc.terminate();
                let bytes = enc.finish();
                let mut dec = Cabac::new(&bytes, 0, Contexts::init(0, qp));
                for (i, &(is_ctx, ctx, want)) in expect.iter().enumerate() {
                    let got = if is_ctx { dec.decode(ctx) as u8 } else { dec.bypass() as u8 };
                    assert_eq!(got, want, "qp={qp} seed={seed} bin {i} ctx={ctx}");
                }
                assert!(dec.terminate(), "qp={qp} seed={seed}: decoder terminate false");
            }
        }
    }

    #[test]
    fn zero_terminate_continues_cleanly() {
        // A slice with several CTUs: terminate(0) between them must decode as
        // false and leave the engine usable; the final terminate(1) as true.
        for seed in 1..=6u64 {
            let mut rng = Rng(seed * 0x1234_5678);
            let mut enc = CabacEncoder::new(Contexts::init(0, 26));
            let mut expect: Vec<(bool, usize, u8)> = Vec::new();
            for ctu in 0..8 {
                for i in 0..300 {
                    if i % 11 == 0 {
                        let b = (rng.next() & 1) as u8;
                        enc.bypass(b);
                        expect.push((false, 0, b));
                    } else {
                        let ctx = (rng.next() % 157) as usize;
                        let b = (rng.next() & 1) as u8;
                        enc.bin(ctx, b);
                        expect.push((true, ctx, b));
                    }
                }
                if ctu != 7 {
                    enc.terminate_zero();
                } else {
                    enc.terminate();
                }
            }
            let bytes = enc.finish();
            let mut dec = Cabac::new(&bytes, 0, Contexts::init(0, 26));
            let mut at = 0usize;
            for ctu in 0..8 {
                for _ in 0..300 {
                    let (is_ctx, ctx, want) = expect[at];
                    at += 1;
                    let got = if is_ctx { dec.decode(ctx) as u8 } else { dec.bypass() as u8 };
                    assert_eq!(got, want, "seed={seed} ctu={ctu} bin={at}");
                }
                let term = dec.terminate();
                assert_eq!(term, ctu == 7, "seed={seed} ctu={ctu}");
            }
        }
    }

    #[test]
    fn roundtrip_bypass_bits_only() {
        for seed in 1..=5u64 {
            let mut rng = Rng(seed);
            let mut enc = CabacEncoder::new(Contexts::init(0, 26));
            let mut expect = Vec::new();
            for _ in 0..500 {
                let k = 1 + (rng.next() % 32) as u32;
                let v = (rng.next() as u32) & if k == 32 { u32::MAX } else { (1u32 << k) - 1 };
                enc.bypass_bits(k, v);
                for j in (0..k).rev() {
                    expect.push(((v >> j) & 1) as u8);
                }
            }
            enc.terminate();
            let bytes = enc.finish();
            let mut dec = Cabac::new(&bytes, 0, Contexts::init(0, 26));
            for (i, &want) in expect.iter().enumerate() {
                assert_eq!(dec.bypass() as u8, want, "seed={seed} bin {i}");
            }
            assert!(dec.terminate());
        }
    }

    #[test]
    fn terminate_bin_and_finish_roundtrip() {
        for seed in 1..=200u64 {
            let mut rng = Rng(seed * 0x55aa);
            let ctx_init = Contexts::init(0, 26);
            let mut enc = CabacEncoder::new(ctx_init.clone());
            let mut expect = Vec::new();
            let nb = 100 + (seed as usize % 11) * 250;
            for i in 0..nb {
                if i % 9 == 0 {
                    let b = (rng.next() & 1) as u8;
                    enc.bypass(b);
                    expect.push((false, 0usize, b));
                } else {
                    let ctx = (rng.next() % 157) as usize;
                    let b = (rng.next() & 1) as u8;
                    enc.bin(ctx, b);
                    expect.push((true, ctx, b));
                }
            }
            enc.terminate();
            let bytes = enc.finish();
            let mut dec = Cabac::new(&bytes, 0, ctx_init);
            for (i, &(is_ctx, ctx, want)) in expect.iter().enumerate() {
                let got = if is_ctx { dec.decode(ctx) as u8 } else { dec.bypass() as u8 };
                assert_eq!(got, want, "seed={seed} bin {i}");
            }
            assert!(dec.terminate(), "seed={seed}: terminate bin");
        }
    }

    #[test]
    fn substream_end_roundtrips_and_aligns() {
        for seed in 1..=32u64 {
            let mut rng = Rng(seed * 0x9e37_79b9);
            let mut enc = CabacEncoder::new(Contexts::init(0, 26));
            let mut expect: Vec<(bool, usize, u8)> = Vec::new();
            for i in 0..1000 {
                if i % 7 == 0 {
                    let b = (rng.next() & 1) as u8;
                    enc.bypass(b);
                    expect.push((false, 0, b));
                } else {
                    let ctx = (rng.next() % 157) as usize;
                    let b = (rng.next() & 1) as u8;
                    enc.bin(ctx, b);
                    expect.push((true, ctx, b));
                }
            }
            enc.terminate_zero();
            enc.terminate();
            let bytes = enc.finish_substream();
            let mut dec = Cabac::new(&bytes, 0, Contexts::init(0, 26));
            for &(is_ctx, ctx, want) in &expect {
                let got = if is_ctx { dec.decode(ctx) as u8 } else { dec.bypass() as u8 };
                assert_eq!(got, want);
            }
            assert!(!dec.terminate(), "seed={seed}: end_of_slice_segment_flag should be 0");
            if !dec.finish_subset_end() {
                assert!(dec.terminate(), "seed={seed}: end_of_subset_one_bit should be 1");
            }
            assert!(dec.aligned_byte_pos() <= bytes.len(), "seed={seed}");
        }
    }
}
