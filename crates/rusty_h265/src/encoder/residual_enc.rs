//! Residual-block CABAC syntax encoder (§7.3.8.11).
//!
//! This is the exact inverse of the decoder's main-profile path in
//! `ctu/residual.rs::residual_block`: no transform skip, no transquant bypass,
//! no range-extension residual tools (hence no persistent Rice adaptation and
//! no transform-skip contexts), `sign_data_hiding_enabled = false`, and no
//! `cu_qp_delta`. What remains is the version-1 residual syntax:
//!
//! * `last_sig_coeff_x_prefix` / `last_sig_coeff_y_prefix` (context-coded) and
//!   their bypass suffix, with the scan-dependent swap for vertical scan;
//! * `coded_sub_block_flag` (context-coded for `0 < i < last_sb`, inferred
//!   `1` at the last sub-block and at sub-block 0);
//! * `significant_coeff_flag` with the decoder's `sig_row` / `sig_off` tables,
//!   the DC context rule and DC inference in intermediate sub-blocks;
//! * `coeff_abs_level_greater1_flag` (first eight significant coefficients of
//!   each sub-block) and the single `coeff_abs_level_greater2_flag` of its
//!   first `greater1` coefficient;
//! * bypass sign bits, then `coeff_abs_level_remaining` for the coefficients
//!   at the threshold, with `cRiceParam` starting at 0 per sub-block and
//!   rising (capped at 4) exactly like the decoder's update.
//!
//! The decoder clamps every reconstructed level to `i16`; the encoder clamps
//! its input the same way before binarising, so `-32768` is representable and
//! anything outside the range decodes to the same clamped value.

use crate::cabac::{CTX_CSBF, CTX_GT1, CTX_GT2, CTX_LAST_X_PREFIX, CTX_LAST_Y_PREFIX, CTX_SIG};
use crate::tables::scan_set;

/// The decoder's coefficient clamp (`level.clamp(-32768, 32767)`).
const COEFF_MIN: i32 = -32768;
const COEFF_MAX: i32 = 32767;

/// `cRiceParam` ceiling in the main-profile path (`RextResidual::NONE`).
const RICE_CAP: u32 = 4;

pub(crate) trait BinSink {
    fn bin(&mut self, ctx_idx: usize, bin: u8);
    fn bypass(&mut self, bin: u8);
    fn bypass_bits(&mut self, n: u32, value: u32);
}

/// `scanIdx` (§7.4.9.11) for an all-intra slice.
///
/// Mirrors the decoder: mode-based scan selection applies to 4x4 blocks and to
/// 8x8 luma blocks, and to 8x8 chroma blocks only in 4:4:4 (`chroma_array_type
/// == 3`), where the decoder's range-extension instantiation is active.
pub(super) fn scan_index(log2: usize, c_idx: usize, pred_mode_intra: u8, chroma_format_idc: u8) -> usize {
    let enabled = log2 == 2 || (log2 == 3 && (c_idx == 0 || chroma_format_idc == 3));
    if !enabled {
        return 0;
    }
    if (6..=14).contains(&pred_mode_intra) {
        2
    } else {
        usize::from((22..=30).contains(&pred_mode_intra))
    }
}

/// Splits a last-significant coordinate `value` into the prefix trigger count,
/// suffix width and suffix value used by the decoder.
///
/// The decoder maps prefix `p` to `p` for `p <= 3`, and otherwise to
/// `((2 + (p & 1)) << nb) + suffix` with `nb = (p >> 1) - 1`.
fn last_sig_prefix_suffix(value: usize) -> (usize, u32, u32) {
    if value <= 3 {
        return (value, 0, 0);
    }
    let v = value as u32;
    // For v >= 4: nb = floor(log2(v)) - 1, prefix = 2 * (nb + 1) + bit.
    let nb = v.ilog2() - 1;
    let bit = (v >> nb) & 1;
    let prefix = (((nb + 1) << 1) + bit) as usize;
    let base = (2 + bit) << nb;
    let suffix = v - base;
    (prefix, nb, suffix)
}

/// Writes the context-coded prefix of a last-significant coordinate.
///
/// Prefix bins are context-coded with `base_ctx + (px >> ctx_shift)`; the
/// decoder stops at the first zero or when `px` reaches `cmax`, so a prefix
/// equal to `cmax` has no terminating zero bin.
fn emit_last_sig_prefix<S: BinSink>(sink: &mut S, prefix: usize, base_ctx: usize, ctx_shift: usize, cmax: usize) {
    debug_assert!(prefix <= cmax);
    for px in 0..prefix {
        sink.bin(base_ctx + (px >> ctx_shift), 1);
    }
    if prefix < cmax {
        sink.bin(base_ctx + (prefix >> ctx_shift), 0);
    }
}

/// Writes the bypass-coded suffix of a last-significant coordinate.
fn emit_last_sig_suffix<S: BinSink>(sink: &mut S, nb: u32, suffix: u32) {
    if nb > 0 {
        sink.bypass_bits(nb, suffix);
    }
}

/// Writes `coeff_abs_level_remaining` (§9.3.3.11) for `rem` at Rice parameter
/// `rice`, the exact inverse of the decoder's `coeff_remaining`.
///
/// Prefix `0..=2` is `prefix = rem >> rice` followed by a `rice`-bit suffix.
/// Larger values use `prefix = 3 + l` where `l = floor(log2((rem >> rice) - 2))`
/// and a suffix of `l + rice` bits.
fn emit_coeff_remaining<S: BinSink>(sink: &mut S, rem: u32, rice: u32) {
    debug_assert!(rice <= RICE_CAP);
    let threshold = 3u32 << rice;
    let (prefix, suffix_bits, suffix) = if rem < threshold {
        (rem >> rice, rice, rem & ((1u32 << rice) - 1))
    } else {
        let q = rem >> rice;
        debug_assert!(q >= 3);
        // floor(log2(q - 2)); q >= 3, so q - 2 >= 1.
        let l = (q - 2).ilog2();
        let base = ((1u32 << l) + 2) << rice;
        (3 + l, l + rice, rem - base)
    };
    debug_assert!(prefix < 32);
    debug_assert!(suffix_bits < 32);
    if suffix_bits > 0 {
        debug_assert!(suffix < (1u32 << suffix_bits));
    } else {
        debug_assert_eq!(suffix, 0);
    }
    // Unary prefix: `prefix` one bins followed by a zero bin.
    if prefix > 0 {
        sink.bypass_bits(prefix, (1u32 << prefix) - 1);
    }
    sink.bypass(0);
    if suffix_bits > 0 {
        sink.bypass_bits(suffix_bits, suffix);
    }
}

/// Encodes one transform block's residual syntax for the main-profile path.
///
/// `levels` is the quantised coefficient array in raster order (`n * n`,
/// `n = 1 << log2`, at least one non-zero). `c_idx` is 0 for luma and 1/2 for
/// chroma. `pred_mode_intra` is the component's intra mode (used for
/// `scanIdx`), and `chroma_format_idc` is the picture's chroma format (needed
/// only to decide whether 8x8 chroma uses a mode-based scan).
pub(crate) fn encode_residual_block<S: BinSink>(sink: &mut S, levels: &[i32], log2: usize, c_idx: usize, pred_mode_intra: u8, chroma_format_idc: u8) {
    debug_assert!((2..=5).contains(&log2));
    debug_assert!(c_idx <= 2);
    let n = 1usize << log2;
    let nn = n * n;
    debug_assert!(levels.len() >= nn);

    let scan_idx = scan_index(log2, c_idx, pred_mode_intra, chroma_format_idc);
    let log2sb = log2 - 2;
    let nsb = 1usize << log2sb;
    let sc = scan_set(log2sb, scan_idx);
    let sb_scan = sc.sb;
    let pos_scan = sc.pos;

    // Locate the last significant coefficient in scan order. The scan tables
    // are permutations, so the last (sub-block, position) pair visited is the
    // highest scan index with a non-zero level.
    let mut found: Option<(usize, usize, usize, usize)> = None;
    'search: for i in (0..nsb * nsb).rev() {
        let (xs, ys) = (sb_scan[i].0 as usize, sb_scan[i].1 as usize);
        for np in (0..16).rev() {
            let (xp, yp) = (pos_scan[np].0 as usize, pos_scan[np].1 as usize);
            let x = (xs << 2) + xp;
            let y = (ys << 2) + yp;
            if levels[y * n + x] != 0 {
                found = Some((i, np, x, y));
                break 'search;
            }
        }
    }
    let Some((found_sb, found_pos, act_x, act_y)) = found else {
        debug_assert!(false, "encode_residual_block called with an all-zero block");
        return;
    };
    // The decoder maps the (post-swap) last coordinate through the inverse
    // scan tables; take the same route here and cross-check the search.
    let last_sb = sc.sb_inv[(act_y >> 2) * nsb + (act_x >> 2)] as usize;
    let last_pos = sc.pos_inv[(act_y & 3) * 4 + (act_x & 3)] as usize;
    debug_assert_eq!((last_sb, last_pos), (found_sb, found_pos));

    // `last_sig_coeff_x/y_prefix`: the decoder swaps the transmitted x and y
    // coordinates back when `scanIdx == 2` (vertical scan).
    let (tx, ty) = if scan_idx == 2 { (act_y, act_x) } else { (act_x, act_y) };
    let (ctx_off, ctx_shift) = if c_idx == 0 { (3 * (log2 - 2) + ((log2 - 1) >> 2), (log2 + 1) >> 2) } else { (15, log2 - 2) };
    let cmax = (log2 << 1) - 1;
    let (px, nbx, suffix_x) = last_sig_prefix_suffix(tx);
    let (py, nby, suffix_y) = last_sig_prefix_suffix(ty);
    // The decoder reads both prefix runs first, then both suffixes.
    emit_last_sig_prefix(sink, px, CTX_LAST_X_PREFIX + ctx_off, ctx_shift, cmax);
    emit_last_sig_prefix(sink, py, CTX_LAST_Y_PREFIX + ctx_off, ctx_shift, cmax);
    emit_last_sig_suffix(sink, nbx, suffix_x);
    emit_last_sig_suffix(sink, nby, suffix_y);

    let sig_base = CTX_SIG + if c_idx == 0 { 0 } else { 27 };
    let gt1_base = CTX_GT1 + if c_idx == 0 { 0 } else { 16 };
    let gt2_base = CTX_GT2 + if c_idx == 0 { 0 } else { 4 };

    // `csbf` is the decoder's sub-block bitmap, bit `xs * 8 + ys` for
    // `(xs, ys)` in sub-block coordinates. Bits are set as sub-blocks are
    // coded, from `last_sb` down to 0; `right`/`below` therefore only see
    // already-processed sub-blocks.
    let mut csbf = 0u64;
    // `c1` is the decoder's `greater1` run state, carried across sub-blocks.
    let mut c1: usize = 1;

    for i in (0..=last_sb).rev() {
        let (xs, ys) = (sb_scan[i].0 as usize, sb_scan[i].1 as usize);
        let right = xs + 1 < nsb && ((csbf >> ((xs + 1) * 8 + ys)) & 1) != 0;
        let below = ys + 1 < nsb && ((csbf >> (xs * 8 + ys + 1)) & 1) != 0;

        // Clamp each scanned position once: the decoder clamps when writing
        // the coefficient, and every later decision (significance, greater1,
        // greater2, sign, absolute value) is based on the clamped level.
        let mut lv = [0i32; 16];
        for np in 0..16 {
            let (xp, yp) = (pos_scan[np].0 as usize, pos_scan[np].1 as usize);
            let x = (xs << 2) + xp;
            let y = (ys << 2) + yp;
            lv[np] = levels[y * n + x].clamp(COEFF_MIN, COEFF_MAX);
        }

        let mut infer_sb_dc = false;
        let coded = if i < last_sb && i > 0 {
            // Only intermediate sub-blocks code `coded_sub_block_flag`; the
            // last sub-block is non-zero by construction, and sub-block 0 is
            // inferred coded.
            infer_sb_dc = true;
            let ctx = CTX_CSBF + usize::from(right || below) + if c_idx == 0 { 0 } else { 2 };
            let nonzero = lv.iter().any(|&v| v != 0);
            sink.bin(ctx, u8::from(nonzero));
            nonzero
        } else {
            true
        };
        if !coded {
            continue;
        }
        csbf |= 1u64 << (xs * 8 + ys);

        let prev_csbf = usize::from(right) | (usize::from(below) << 1);
        let (sig_row, sig_off): (&[u8; 16], usize) = if log2 == 2 {
            (sc.sig_4x4, 0)
        } else {
            let mut o = if xs > 0 || ys > 0 { 3 } else { 0 };
            if c_idx == 0 {
                o += if log2 == 3 {
                    if scan_idx == 0 {
                        9
                    } else {
                        15
                    }
                } else {
                    21
                };
            } else {
                // The `+3` above is luma-only.
                o = if log2 == 3 { 9 } else { 12 };
            }
            (&sc.sig_nb[prev_csbf & 3], o)
        };
        let dc_sb = xs == 0 && ys == 0;

        // Build the significant-position list in decoder order (descending
        // scan position inside the sub-block), emitting each coded sig flag.
        let mut sig_pos = [0u8; 16];
        let mut nsig = 0usize;
        if i == last_sb {
            // The last significant position is not coded.
            sig_pos[0] = last_pos as u8;
            nsig = 1;
            for np in (0..last_pos).rev() {
                let sig_ctx = if dc_sb && np == 0 { 0 } else { sig_row[np] as usize + sig_off };
                let s = lv[np] != 0;
                sink.bin(sig_base + sig_ctx, u8::from(s));
                if s {
                    sig_pos[nsig] = np as u8;
                    nsig += 1;
                }
            }
        } else if i == 0 {
            // Sub-block 0 is not DC-inferred even when it is not the last
            // sub-block; all sixteen flags are coded.
            for np in (0..16).rev() {
                let sig_ctx = if dc_sb && np == 0 { 0 } else { sig_row[np] as usize + sig_off };
                let s = lv[np] != 0;
                sink.bin(sig_base + sig_ctx, u8::from(s));
                if s {
                    sig_pos[nsig] = np as u8;
                    nsig += 1;
                }
            }
        } else {
            // Intermediate coded sub-block: the DC flag is inferred to be 1
            // unless one of the higher scan positions was significant.
            debug_assert!(infer_sb_dc);
            let mut infer = true;
            for np in (0..16).rev() {
                let s = if np > 0 || !infer {
                    let sig_ctx = if dc_sb && np == 0 { 0 } else { sig_row[np] as usize + sig_off };
                    let s = lv[np] != 0;
                    sink.bin(sig_base + sig_ctx, u8::from(s));
                    s
                } else {
                    true
                };
                infer &= !s;
                if s {
                    sig_pos[nsig] = np as u8;
                    nsig += 1;
                }
            }
        }
        if nsig == 0 {
            continue;
        }

        // coeff_abs_level_greater1_flag: first min(nsig, 8) significant
        // coefficients of the sub-block, in scan order.
        let ctx_set = (if i == 0 || c_idx > 0 { 0 } else { 2 }) + usize::from(c1 == 0);
        c1 = 1;
        let g1_ctx = gt1_base + ctx_set * 4;
        let num_c1 = nsig.min(8);
        let mut first_g2 = 16usize;
        for k in 0..num_c1 {
            let np = sig_pos[k] as usize;
            let b = lv[np].unsigned_abs() > 1;
            sink.bin(g1_ctx + c1, u8::from(b));
            if b {
                c1 = 0;
                if first_g2 == 16 {
                    first_g2 = np;
                }
            } else if (1..3).contains(&c1) {
                c1 += 1;
            }
        }

        // One coeff_abs_level_greater2_flag, for the first greater1 position.
        let mut g2 = false;
        if first_g2 != 16 {
            g2 = lv[first_g2].unsigned_abs() > 2;
            sink.bin(gt2_base + ctx_set, u8::from(g2));
        }

        // Sign bits for all significant coefficients, in scan order, MSB
        // first (the decoder reads them as one `bypass_bits(nsig)` run).
        let mut signs = 0u32;
        for k in 0..nsig {
            let np = sig_pos[k] as usize;
            signs = (signs << 1) | u32::from(lv[np] < 0);
        }
        sink.bypass_bits(nsig as u32, signs);

        // coeff_abs_level_remaining, in the same order, with the decoder's
        // per-sub-block Rice state and update.
        let mut rice = 0u32;
        for k in 0..nsig {
            let np = sig_pos[k] as usize;
            let abs = lv[np].unsigned_abs();
            let is_g2_pos = first_g2 == np;
            let (base, threshold) = if k < 8 {
                if is_g2_pos {
                    (2 + u32::from(g2), 3)
                } else {
                    (1 + u32::from(abs > 1), 2)
                }
            } else {
                (1, 1)
            };
            if base == threshold {
                debug_assert!(abs >= base);
                emit_coeff_remaining(sink, abs - base, rice);
                if i64::from(abs) > 3i64 << rice {
                    rice = (rice + 1).min(RICE_CAP);
                }
            } else {
                debug_assert_eq!(abs, base);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cabac::{Cabac, Contexts};
    use crate::encoder::cabac_enc::CabacEncoder;

    /// A sink that records bins so the helper encoders can be checked against
    /// an independent replay of the decoder's binarisation.
    #[derive(Default)]
    struct BitSink {
        ctx: Vec<(usize, u8)>,
        bits: Vec<u8>,
    }

    impl BinSink for BitSink {
        fn bin(&mut self, ctx_idx: usize, bin: u8) {
            assert!(bin <= 1, "context bin {bin} out of range");
            self.ctx.push((ctx_idx, bin));
        }

        fn bypass(&mut self, bin: u8) {
            assert!(bin <= 1, "bypass bin {bin} out of range");
            self.bits.push(bin);
        }

        fn bypass_bits(&mut self, n: u32, value: u32) {
            // A zero-width call would advance `CabacEncoder::write_out` once
            // too often, so the residual encoder must never issue one.
            assert!((1..=32).contains(&n), "bypass_bits width {n} is invalid");
            for shift in (0..n).rev() {
                self.bits.push(((value >> shift) & 1) as u8);
            }
        }
    }

    fn take_bits(bits: &[u8], pos: &mut usize, n: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | u32::from(bits[*pos]);
            *pos += 1;
        }
        v
    }

    /// Independent replay of `SliceDecoder::coeff_remaining` at the bit level.
    fn decode_remaining_bits(bits: &[u8], rice: u32) -> (u32, usize) {
        let mut pos = 0usize;
        let mut prefix = 0u32;
        while prefix < 32 && pos < bits.len() && bits[pos] == 1 {
            prefix += 1;
            pos += 1;
        }
        assert!(prefix < 32, "unterminated unary prefix");
        assert!(pos < bits.len() && bits[pos] == 0, "missing unary terminator");
        pos += 1;
        let value = if prefix < 3 {
            (prefix << rice) + take_bits(bits, &mut pos, rice)
        } else {
            let l = prefix - 3;
            let nb = l + rice;
            assert!(nb <= 31, "suffix width {nb} > 31");
            (((1u32 << l) + 2) << rice) + take_bits(bits, &mut pos, nb)
        };
        (value, pos)
    }

    #[test]
    fn last_sig_coordinate_binarisation_is_inverse() {
        for log2 in 2..=5usize {
            let n = 1usize << log2;
            let cmax = (log2 << 1) - 1;
            for c_idx in 0..=2usize {
                let (ctx_off, ctx_shift) = if c_idx == 0 { (3 * (log2 - 2) + ((log2 - 1) >> 2), (log2 + 1) >> 2) } else { (15, log2 - 2) };
                for &base_prefix in &[CTX_LAST_X_PREFIX, CTX_LAST_Y_PREFIX] {
                    let base = base_prefix + ctx_off;
                    for value in 0..n {
                        let mut sink = BitSink::default();
                        let (prefix, nb, suffix) = last_sig_prefix_suffix(value);
                        emit_last_sig_prefix(&mut sink, prefix, base, ctx_shift, cmax);
                        emit_last_sig_suffix(&mut sink, nb, suffix);
                        // Replay the decoder's prefix loop.
                        let mut px = 0usize;
                        let mut ci = 0usize;
                        while px < cmax {
                            let (ctx_idx, bin) = sink.ctx[ci];
                            ci += 1;
                            assert_eq!(ctx_idx, base + (px >> ctx_shift), "log2={log2} c_idx={c_idx} value={value}");
                            assert!(ctx_idx < base_prefix + 18, "context {ctx_idx} outside the 18-entry table");
                            if bin == 1 {
                                px += 1;
                            } else {
                                break;
                            }
                        }
                        assert_eq!(ci, sink.ctx.len(), "extra prefix bins for value={value}");
                        let mut bi = 0usize;
                        let decoded = if px > 3 {
                            let nb = ((px >> 1) - 1) as u32;
                            assert_eq!(sink.bits.len(), nb as usize, "suffix width for value={value}");
                            let suffix = take_bits(&sink.bits, &mut bi, nb) as usize;
                            ((2 + (px & 1)) << nb) + suffix
                        } else {
                            assert!(sink.bits.is_empty(), "unexpected suffix for value={value}");
                            px
                        };
                        assert_eq!(bi, sink.bits.len());
                        assert_eq!(decoded, value, "log2={log2} c_idx={c_idx} value={value}");
                    }
                }
            }
        }
    }

    #[test]
    fn coeff_abs_level_remaining_binarisation_is_inverse() {
        for rice in 0..=RICE_CAP {
            let mut sink = BitSink::default();
            for rem in 0..=32767u32 {
                sink.ctx.clear();
                sink.bits.clear();
                emit_coeff_remaining(&mut sink, rem, rice);
                assert!(sink.ctx.is_empty(), "remaining must be bypass-coded");
                let (decoded, consumed) = decode_remaining_bits(&sink.bits, rice);
                assert_eq!(decoded, rem, "rice={rice} rem={rem}");
                assert_eq!(consumed, sink.bits.len(), "rice={rice} rem={rem}: trailing bits");
            }
            // Values beyond the i16 range still fit the decoder's envelope
            // (up to 2^24), so keep the binarisation exact there too.
            for rem in [32768u32, 32769, 65535, 65536, 1 << 20, (1 << 24) - 1] {
                sink.ctx.clear();
                sink.bits.clear();
                emit_coeff_remaining(&mut sink, rem, rice);
                let (decoded, consumed) = decode_remaining_bits(&sink.bits, rice);
                assert_eq!(decoded, rem, "rice={rice} rem={rem}");
                assert_eq!(consumed, sink.bits.len(), "rice={rice} rem={rem}: trailing bits");
            }
        }
    }

    #[test]
    fn scan_index_matches_decoder_rules() {
        for mode in [0u8, 1, 5, 6, 10, 14, 15, 21, 22, 26, 30, 31, 34] {
            let expected = if (6..=14).contains(&mode) { 2 } else { usize::from((22..=30).contains(&mode)) };
            // Luma 4x4 and 8x8 always use the mode-based scan.
            assert_eq!(scan_index(2, 0, mode, 1), expected);
            assert_eq!(scan_index(3, 0, mode, 1), expected);
            // Chroma 4x4 always does; 4:2:0/4:0:0 chroma 8x8 never does.
            assert_eq!(scan_index(2, 1, mode, 1), expected);
            assert_eq!(scan_index(2, 2, mode, 1), expected);
            assert_eq!(scan_index(3, 1, mode, 1), 0);
            assert_eq!(scan_index(3, 2, mode, 1), 0);
            // 4:4:4 chroma 8x8 uses the mode-based scan like luma.
            assert_eq!(scan_index(3, 1, mode, 3), expected);
            assert_eq!(scan_index(3, 2, mode, 3), expected);
            // Larger blocks never use a mode-based scan.
            assert_eq!(scan_index(4, 0, mode, 1), 0);
            assert_eq!(scan_index(4, 1, mode, 3), 0);
            assert_eq!(scan_index(5, 0, mode, 1), 0);
        }
    }

    // ---- full syntax round-trip through the real CABAC encoder/decoder ----

    /// Independent decoder-side transcription of the main-profile residual
    /// syntax, used to check `encode_residual_block` end to end.
    fn decode_block_test(dec: &mut Cabac<'_>, out: &mut [i32], log2: usize, c_idx: usize, pred_mode_intra: u8, chroma_format_idc: u8) {
        let n = 1usize << log2;
        let scan_idx = if log2 == 2 || (log2 == 3 && (c_idx == 0 || chroma_format_idc == 3)) {
            if (6..=14).contains(&pred_mode_intra) {
                2
            } else {
                usize::from((22..=30).contains(&pred_mode_intra))
            }
        } else {
            0
        };
        let (ctx_off, ctx_shift) = if c_idx == 0 { (3 * (log2 - 2) + ((log2 - 1) >> 2), (log2 + 1) >> 2) } else { (15, log2 - 2) };
        let cmax = (log2 << 1) - 1;
        let bx = CTX_LAST_X_PREFIX + ctx_off;
        let by = CTX_LAST_Y_PREFIX + ctx_off;
        let mut px = 0usize;
        while px < cmax && dec.decode(bx + (px >> ctx_shift)) == 1 {
            px += 1;
        }
        let mut py = 0usize;
        while py < cmax && dec.decode(by + (py >> ctx_shift)) == 1 {
            py += 1;
        }
        // Both prefix runs come first; the suffixes follow in x, y order.
        let mut last_x = px;
        if px > 3 {
            let nb = (px >> 1) - 1;
            last_x = ((2 + (px & 1)) << nb) + dec.bypass_bits(nb as u32) as usize;
        }
        let mut last_y = py;
        if py > 3 {
            let nb = (py >> 1) - 1;
            last_y = ((2 + (py & 1)) << nb) + dec.bypass_bits(nb as u32) as usize;
        }
        assert!(last_x < n && last_y < n, "last coefficient ({last_x},{last_y}) outside {n}");
        if scan_idx == 2 {
            std::mem::swap(&mut last_x, &mut last_y);
        }
        let log2sb = log2 - 2;
        let nsb = 1usize << log2sb;
        let sc = scan_set(log2sb, scan_idx);
        let sb_scan = sc.sb;
        let pos_scan = sc.pos;
        let last_sb = sc.sb_inv[(last_y >> 2) * nsb + (last_x >> 2)] as usize;
        let last_pos = sc.pos_inv[(last_y & 3) * 4 + (last_x & 3)] as usize;

        let sig_base = CTX_SIG + if c_idx == 0 { 0 } else { 27 };
        let gt1_base = CTX_GT1 + if c_idx == 0 { 0 } else { 16 };
        let gt2_base = CTX_GT2 + if c_idx == 0 { 0 } else { 4 };
        let mut csbf = 0u64;
        let mut c1 = 1usize;
        for i in (0..=last_sb).rev() {
            let (xs, ys) = (sb_scan[i].0 as usize, sb_scan[i].1 as usize);
            let right = xs + 1 < nsb && ((csbf >> ((xs + 1) * 8 + ys)) & 1) != 0;
            let below = ys + 1 < nsb && ((csbf >> (xs * 8 + ys + 1)) & 1) != 0;
            let mut infer_sb_dc = false;
            let coded = if i < last_sb && i > 0 {
                let ctx = CTX_CSBF + usize::from(right || below) + if c_idx == 0 { 0 } else { 2 };
                infer_sb_dc = true;
                dec.decode(ctx) == 1
            } else {
                true
            };
            csbf |= u64::from(coded) << (xs * 8 + ys);
            let prev_csbf = usize::from(right) | (usize::from(below) << 1);
            let (sig_row, sig_off): (&[u8; 16], usize) = if log2 == 2 {
                (sc.sig_4x4, 0)
            } else {
                let mut o = if xs > 0 || ys > 0 { 3 } else { 0 };
                if c_idx == 0 {
                    o += if log2 == 3 {
                        if scan_idx == 0 {
                            9
                        } else {
                            15
                        }
                    } else {
                        21
                    };
                } else {
                    o = if log2 == 3 { 9 } else { 12 };
                }
                (&sc.sig_nb[prev_csbf & 3], o)
            };
            let dc_sb = xs == 0 && ys == 0;
            let mut sig_pos = [0u8; 16];
            let mut nsig = 0usize;
            let start_n: i32 = if i == last_sb {
                sig_pos[0] = last_pos as u8;
                nsig = 1;
                last_pos as i32 - 1
            } else {
                15
            };
            if coded {
                let mut nn_ = start_n;
                while nn_ >= 0 {
                    let np = nn_ as usize;
                    let s = if np > 0 || !infer_sb_dc {
                        let sig_ctx = if dc_sb && np == 0 { 0 } else { sig_row[np] as usize + sig_off };
                        dec.decode(sig_base + sig_ctx) as usize
                    } else {
                        1
                    };
                    infer_sb_dc &= s == 0;
                    sig_pos[nsig & 15] = np as u8;
                    nsig += s;
                    nn_ -= 1;
                }
            }
            if nsig == 0 {
                continue;
            }
            let ctx_set = (if i == 0 || c_idx > 0 { 0 } else { 2 }) + usize::from(c1 == 0);
            c1 = 1;
            let g1_ctx = gt1_base + ctx_set * 4;
            let mut g1 = 0u16;
            let mut first_g2 = 16usize;
            let num_c1 = nsig.min(8);
            for &np in sig_pos.iter().take(num_c1) {
                let np = np as usize;
                let b = dec.decode(g1_ctx + c1) == 1;
                g1 |= u16::from(b) << np;
                if b {
                    c1 = 0;
                    if first_g2 == 16 {
                        first_g2 = np;
                    }
                } else if (1..3).contains(&c1) {
                    c1 += 1;
                }
            }
            let mut g2 = false;
            if first_g2 != 16 {
                g2 = dec.decode(gt2_base + ctx_set) == 1;
            }
            let mut sbits = dec.bypass_bits(nsig as u32) << (32 - nsig as u32);
            let mut rice = 0u32;
            for k in 0..nsig {
                let np = sig_pos[k] as usize;
                let is_g2_pos = first_g2 == np;
                let base = 1 + i32::from((g1 >> np) & 1) + i32::from(is_g2_pos && g2);
                let threshold = if k < 8 {
                    if is_g2_pos {
                        3
                    } else {
                        2
                    }
                } else {
                    1
                };
                let mut abs = base;
                if base == threshold {
                    let prefix = dec.bypass_ones(32);
                    assert!(prefix < 32, "coeff_abs_level_remaining prefix");
                    let rem = if prefix < 3 {
                        (u64::from(prefix) << rice) + u64::from(dec.bypass_bits(rice))
                    } else {
                        let l = prefix - 3;
                        let nb = l + rice;
                        assert!(nb <= 31, "coeff_abs_level_remaining suffix width");
                        (((1u64 << l) + 2) << rice) + u64::from(dec.bypass_bits(nb))
                    };
                    abs += rem as i32;
                    if i64::from(abs) > 3i64 << rice {
                        rice = (rice + 1).min(4);
                    }
                }
                let neg = (sbits as i32) < 0;
                sbits <<= 1;
                let v = if neg { -abs } else { abs };
                let (xp, yp) = (pos_scan[np].0 as usize, pos_scan[np].1 as usize);
                let xc = (xs << 2) + xp;
                let yc = (ys << 2) + yp;
                out[yc * n + xc] = v.clamp(COEFF_MIN, COEFF_MAX);
            }
        }
    }

    fn roundtrip_block(levels: &[i32], log2: usize, c_idx: usize, mode: u8, chroma_format_idc: u8, qp: i32) -> Vec<i32> {
        let n = 1usize << log2;
        let mut enc = CabacEncoder::new(Contexts::init(0, qp));
        encode_residual_block(&mut enc, levels, log2, c_idx, mode, chroma_format_idc);
        enc.terminate();
        let bytes = enc.finish();
        let mut dec = Cabac::new(&bytes, 0, Contexts::init(0, qp));
        let mut out = vec![0i32; n * n];
        decode_block_test(&mut dec, &mut out, log2, c_idx, mode, chroma_format_idc);
        assert!(dec.terminate(), "terminate bin mismatch");
        out
    }

    fn clamped(levels: &[i32]) -> Vec<i32> {
        levels.iter().map(|&v| v.clamp(COEFF_MIN, COEFF_MAX)).collect()
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    #[test]
    fn roundtrip_single_coefficient_every_position() {
        // Every raster position, every size, every component and all three
        // scan orders (via modes 0/10/26). Values cycle through magnitudes and
        // signs; extreme i16 endpoints are covered separately below.
        const VALUES: [i32; 7] = [1, -2, 3, -7, 4, -32768, 32767];
        for log2 in 2..=5usize {
            let n = 1usize << log2;
            for c_idx in 0..=2usize {
                for mode in [0u8, 10, 26] {
                    let mut levels = vec![0i32; n * n];
                    for y in 0..n {
                        for x in 0..n {
                            levels.fill(0);
                            let v = VALUES[(x * 3 + y * 5) % VALUES.len()];
                            levels[y * n + x] = v;
                            let out = roundtrip_block(&levels, log2, c_idx, mode, 1, 26);
                            assert_eq!(out, clamped(&levels), "single log2={log2} c_idx={c_idx} mode={mode} x={x} y={y} v={v}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn roundtrip_random_blocks() {
        let modes = [0u8, 1, 5, 6, 10, 14, 15, 21, 22, 26, 30, 31, 34];
        for log2 in 2..=5usize {
            let n = 1usize << log2;
            for c_idx in 0..=2usize {
                let formats: &[u8] = if log2 == 3 && c_idx > 0 { &[1, 3] } else { &[1] };
                for &fmt in formats {
                    for &mode in &modes {
                        for seed in 1..=4u64 {
                            let mut rng = Rng(seed * 0x9e37_79b9 + (log2 as u64) * 131 + (c_idx as u64) * 17 + u64::from(mode));
                            let mut levels = vec![0i32; n * n];
                            for v in &mut levels {
                                *v = match rng.below(20) {
                                    4 => 1,
                                    5 => -1,
                                    6 => 2,
                                    7 => -2,
                                    8 => 3,
                                    9 => -3,
                                    10 => 4,
                                    11 => -4,
                                    12 => rng.below(21) as i32 - 10,
                                    13 => rng.below(201) as i32 - 100,
                                    14 => rng.below(5001) as i32 - 2500,
                                    15 => 32767,
                                    16 => -32768,
                                    17 => rng.below(9) as i32 - 4,
                                    18 => rng.below(33) as i32 - 16,
                                    _ => 0,
                                };
                            }
                            if levels.iter().all(|&v| v == 0) {
                                let idx = rng.below((n * n) as u64) as usize;
                                levels[idx] = if seed & 1 == 0 { 1 } else { -3 };
                            }
                            let qp = (rng.below(52)) as i32;
                            let out = roundtrip_block(&levels, log2, c_idx, mode, fmt, qp);
                            assert_eq!(out, clamped(&levels), "random log2={log2} c_idx={c_idx} fmt={fmt} mode={mode} seed={seed}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn roundtrip_dense_blocks_stress_rice_and_contexts() {
        // Every coefficient non-zero: all 16 sig flags per sub-block, more
        // than eight significant coefficients, greater1/greater2 chains, c1
        // carry-over and Rice parameter growth to its cap.
        for log2 in 2..=5usize {
            let n = 1usize << log2;
            for c_idx in 0..=2usize {
                for mode in [0u8, 6, 22] {
                    for &mag in &[2i32, 3, 100, 1000, 32767] {
                        let levels: Vec<i32> = (0..n * n).map(|i| if (i + mag as usize) % 5 == 0 { -mag } else { mag }).collect();
                        let out = roundtrip_block(&levels, log2, c_idx, mode, 1, 26);
                        assert_eq!(out, clamped(&levels), "dense log2={log2} c_idx={c_idx} mode={mode} mag={mag}");
                    }
                    // A run of ones after large values exercises c1 == 0 and
                    // the c1 reset at the next sub-block.
                    let levels: Vec<i32> = (0..n * n).map(|i| if i % 3 == 0 { 1 } else { 500 }).collect();
                    let out = roundtrip_block(&levels, log2, c_idx, mode, 1, 26);
                    assert_eq!(out, clamped(&levels), "dense-run log2={log2} c_idx={c_idx} mode={mode}");
                }
            }
        }
    }

    #[test]
    fn roundtrip_inferred_dc_subblock_patterns() {
        // Intermediate sub-blocks can carry an inferred DC coefficient, or be
        // coded with an explicit DC flag, or be entirely empty. Sub-block 0 is
        // inferred coded and may itself be all-zero when it is not the last.
        for log2 in 3..=5usize {
            let n = 1usize << log2;
            for c_idx in 0..=2usize {
                for mode in [0u8, 10, 26] {
                    let fmt = if log2 == 3 && c_idx > 0 { 3 } else { 1 };
                    let scan_idx = scan_index(log2, c_idx, mode, fmt);
                    let sc = scan_set(log2 - 2, scan_idx);
                    // Pattern A: intermediate sub-block 1 has only its DC
                    // non-zero; intermediate sub-block 2 is empty; sub-block 0
                    // is empty and inferred coded.
                    let (xs, ys) = (sc.sb[1].0 as usize, sc.sb[1].1 as usize);
                    let mut levels = vec![0i32; n * n];
                    levels[(ys << 2) * n + (xs << 2)] = 5;
                    levels[(n - 1) * n + (n - 1)] = -3;
                    let out = roundtrip_block(&levels, log2, c_idx, mode, fmt, 26);
                    assert_eq!(out, clamped(&levels), "infer-DC log2={log2} c_idx={c_idx} mode={mode}");

                    // Pattern B: sub-block 1 has a non-DC coefficient and a
                    // zero DC, so the DC flag is explicitly coded as 0.
                    let (xs, ys) = (sc.sb[1].0 as usize, sc.sb[1].1 as usize);
                    let mut levels = vec![0i32; n * n];
                    for np in (1..16).rev() {
                        let (xp, yp) = (sc.pos[np].0 as usize, sc.pos[np].1 as usize);
                        levels[((ys << 2) + yp) * n + (xs << 2) + xp] = if np == 5 { -2 } else { 0 };
                    }
                    levels[(n - 1) * n + (n - 1)] = 7;
                    let out = roundtrip_block(&levels, log2, c_idx, mode, fmt, 26);
                    assert_eq!(out, clamped(&levels), "explicit-DC log2={log2} c_idx={c_idx} mode={mode}");

                    // Pattern C: non-DC significant plus a significant DC in
                    // the same intermediate sub-block, and several significant
                    // positions in the last sub-block above last_pos.
                    let (xs, ys) = (sc.sb[1].0 as usize, sc.sb[1].1 as usize);
                    let mut levels = vec![0i32; n * n];
                    for np in 0..16 {
                        let (xp, yp) = (sc.pos[np].0 as usize, sc.pos[np].1 as usize);
                        if np == 0 || np == 5 || np == 12 {
                            levels[((ys << 2) + yp) * n + (xs << 2) + xp] = 1 + np as i32;
                        }
                    }
                    let last_sb = sc.sb.len() - 1;
                    let (lxs, lys) = (sc.sb[last_sb].0 as usize, sc.sb[last_sb].1 as usize);
                    for np in [0usize, 3, 15] {
                        let (xp, yp) = (sc.pos[np].0 as usize, sc.pos[np].1 as usize);
                        levels[((lys << 2) + yp) * n + (lxs << 2) + xp] = 9 + np as i32;
                    }
                    let out = roundtrip_block(&levels, log2, c_idx, mode, fmt, 26);
                    assert_eq!(out, clamped(&levels), "mixed-DC log2={log2} c_idx={c_idx} mode={mode}");
                }
            }
        }
    }

    #[test]
    fn roundtrip_clamps_out_of_range_levels() {
        for log2 in 2..=5usize {
            let n = 1usize << log2;
            for c_idx in 0..=2usize {
                for mode in [0u8, 6, 22] {
                    let mut levels = vec![0i32; n * n];
                    levels[0] = 40000;
                    levels[1] = -40000;
                    levels[n * n - 1] = i32::MAX;
                    levels[n - 1] = i32::MIN;
                    levels[n * n - 2] = 32768;
                    let out = roundtrip_block(&levels, log2, c_idx, mode, 1, 26);
                    assert_eq!(out, clamped(&levels), "clamp log2={log2} c_idx={c_idx} mode={mode}");
                }
            }
        }
    }
}
