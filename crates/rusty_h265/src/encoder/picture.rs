//! One IDR picture: coding-tree quadtree, intra prediction, forward
//! transform / quantisation, syntax coding and the reconstruction loop.
//!
//! The encoder is deliberately built out of the decoder's own building
//! blocks (`crate::intra`, `crate::itx`, `crate::tables`), so its
//! reconstruction is the decoder's reconstruction, not an approximation of
//! it: an intra reference sample here is exactly the sample the decoder will
//! have when it reaches the same block.
//!
//! Picture layout for this first version: 32x32 CTUs, quadtree down to 8x8
//! CUs, one 2Nx2N prediction block and one transform block per CU (so a CU's
//! luma transform is 8/16/32 and its chroma transform is half that for
//! 4:2:0 or the same for 4:4:4). The quadtree currently always splits to the
//! minimum CU size: an 8x8 intra CU with 35 luma modes and per-CU chroma
//! mode already gives a real compressed stream, and the syntax path is the
//! same one larger CUs will use.

use super::cabac_enc::CabacEncoder;
use super::headers;
use super::residual_enc::encode_residual_block;
use super::EncoderHeaders;
use crate::cabac::{Contexts, CTX_CBF_CHROMA, CTX_CBF_LUMA, CTX_INTRA_CHROMA_PRED_MODE, CTX_PART_MODE, CTX_PREV_INTRA_LUMA_PRED, CTX_SPLIT_CU};
use crate::frame::Plane;
use crate::intra::{self, RefSamples};
use crate::itx::{self, TransformKind};
use crate::tables::{chroma_qp, DCT32, LEVEL_SCALE};

const CTU_LOG2: usize = 5;
const CTU_SIZE: usize = 1 << CTU_LOG2;
const MIN_CB_LOG2: usize = 3;
const MIN_CB_SIZE: usize = 1 << MIN_CB_LOG2;

/// Everything the picture's syntax needs to know about the stream.
struct Pic<'a> {
    h: &'a EncoderHeaders,
    src: &'a [Plane; 3],
    recon: &'a mut [Plane; 3],
    cab: CabacEncoder,
    w: usize,
    hgt: usize,
    w4: usize,
    ctb_w: usize,
    /// Per-4x4 luma coding-tree depth of the decoded CU.
    depth4: Vec<u8>,
    /// Per-4x4 luma intra prediction mode (for MPM derivation).
    mode4: Vec<u8>,
    /// QP passed to `itx::dequant` for luma / chroma (slice QP plus the
    /// bit-depth offset, exactly what the decoder derives).
    qp_dequant_y: i32,
    qp_dequant_c: i32,
    bd_y: u8,
    bd_c: u8,
    /// SSIM-free SSE accumulator kept for tests/diagnostics.
    sse: u64,
    chroma: bool,
}

/// Best luma trial: `(rd_cost, mode, levels, reconstructed_block, sse)`.
type LumaBest = (f64, u8, Vec<i32>, Vec<u16>, u64);

#[inline]
fn round_div(num: i64, den: i64) -> i64 {
    debug_assert!(den > 0);
    if num >= 0 {
        (num + den / 2) / den
    } else {
        -((-num + den / 2) / den)
    }
}

impl Pic<'_> {
    /// §6.4.1 z-scan order of a luma sample position (single slice, no tiles).
    /// A reference at `(px, py)` is available to the block at `(x, y)` iff its
    /// z-scan order is not later; this is what makes above-right unavailable
    /// at the right edge of a CTU while below-left is unavailable inside one.
    fn zs(&self, px: usize, py: usize) -> u32 {
        // `zs` in the decoder is indexed at 4x4 granularity (`MinTbAddrZs`),
        // so convert the sample position to its 4x4 cell first.
        let (x, y) = (px >> 2, py >> 2);
        let ctb_rs = (y >> (CTU_LOG2 - 2)) * self.ctb_w + (x >> (CTU_LOG2 - 2));
        let mut v = (ctb_rs as u32) << ((CTU_LOG2 - 2) * 2);
        for i in 0..(CTU_LOG2 - 2) {
            let m = 1usize << i;
            if m & x != 0 {
                v += (m * m) as u32;
            }
            if m & y != 0 {
                v += (2 * m * m) as u32;
            }
        }
        v
    }

    /// Gather §8.4.4.2.1 reference samples for a block at plane coordinates
    /// `(xb, yb)` of size `n`, from the reconstructed plane. `avail` is the
    /// `[left, below-left, top, above-right, corner]` answer derived in luma
    /// coordinates by [`Self::ref_avail`].
    #[allow(clippy::too_many_arguments)]
    fn gather_refs(plane: &Plane, xb: usize, yb: usize, n: usize, bit_depth: u8, avail: [bool; 5], refs: &mut RefSamples) {
        let [a_left, a_bl, a_top, a_tr, a_corner] = avail;
        refs.reset(n);
        let (w, h) = (plane.width, plane.height);
        let bl_count = if a_bl { n.min(h.saturating_sub(yb + n)) } else { 0 };
        let tr_count = if a_tr { n.min(w.saturating_sub(xb + n)) } else { 0 };
        debug_assert!(xb + n <= w && yb + n <= h);
        if a_left {
            for k in 0..n {
                refs.left[k] = plane.data[(yb + k) * plane.stride + xb - 1];
            }
            refs.left_avail[..n].fill(true);
            for k in 0..bl_count {
                refs.left[n + k] = plane.data[(yb + n + k) * plane.stride + xb - 1];
            }
            refs.left_avail[n..n + bl_count].fill(true);
        }
        if a_top {
            for k in 0..n {
                refs.top[k] = plane.data[(yb - 1) * plane.stride + xb + k];
            }
            refs.top_avail[..n].fill(true);
        }
        if tr_count > 0 {
            for k in 0..tr_count {
                refs.top[n + k] = plane.data[(yb - 1) * plane.stride + xb + n + k];
            }
            refs.top_avail[n..n + tr_count].fill(true);
        }
        if a_corner {
            refs.corner = plane.data[(yb - 1) * plane.stride + xb - 1];
            refs.corner_avail = true;
        }
        let all_avail = a_left && a_corner && a_top && bl_count == n && tr_count == n;
        if !all_avail {
            refs.substitute(n, bit_depth, false);
        }
    }

    /// Availability of the five reference groups for the luma block at
    /// `(x, y)` size `n` (luma samples), from the z-scan order.
    fn ref_avail(&self, x: usize, y: usize, n: usize, cur_zs: u32) -> [bool; 5] {
        let (w, h) = (self.w, self.hgt);
        let avail = |px: usize, py: usize| px < w && py < h && self.zs(px, py) <= cur_zs;
        [
            x > 0 && avail(x - 1, y),
            x > 0 && y + n < h && avail(x - 1, y + n),
            y > 0 && avail(x, y - 1),
            y > 0 && x + n < w && avail(x + n, y - 1),
            x > 0 && y > 0 && avail(x - 1, y - 1),
        ]
    }

    /// MPM candidates for a prediction block at `(x, y)`, mirroring the
    /// decoder's `mpm_candidates`: left is available anywhere earlier in the
    /// slice; above is only consulted from the same CTU row (above a CTU
    /// boundary it is forced to mode 1). All neighbours here are intra.
    fn mpm_candidates(&self, x: usize, y: usize) -> [u8; 3] {
        let get = |px: usize, py: usize| self.mode4[(py >> 2) * self.w4 + (px >> 2)];
        let a = if x > 0 { get(x - 1, y) } else { 1 };
        let b = if y > 0 && (y & (CTU_SIZE - 1)) != 0 { get(x, y - 1) } else { 1 };
        if a == b {
            if a < 2 {
                [0, 1, 26]
            } else {
                [a, 2 + ((a + 29) % 32), 2 + ((a - 2 + 1) % 32)]
            }
        } else {
            let c = if a != 0 && b != 0 {
                0
            } else if a != 1 && b != 1 {
                1
            } else {
                26
            };
            [a, b, c]
        }
    }

    /// Forward DCT + quantisation: `levels = round(T r T^T / (4 n scale))`.
    /// `q_dequant` is the QP argument the decoder's `dequant` will be called
    /// with (slice QP + bit-depth offset, chroma-mapped for chroma), so the
    /// reconstruction below is bit-identical to the decoder's.
    fn forward_quant(res: &[i32], n: usize, q_dequant: i32, tmp: &mut [i64], levels: &mut [i32]) {
        let step = 32 / n;
        let scale = i64::from(LEVEL_SCALE[(q_dequant.rem_euclid(6)) as usize]) << (q_dequant / 6);
        let log2n = n.trailing_zeros();
        // `DCT32` row norms over this transform's `n` columns: row 0 is
        // 4096*n, the AC rows are close to 4096*n/2 but not exactly equal
        // (the table is a sampled 32-point matrix), and using the exact norm
        // is what makes the forward transform the inverse of `itx`'s two
        // passes to within rounding.
        let mut norms_u = [0i64; 32];
        for (k, nu) in norms_u.iter_mut().enumerate().take(n) {
            let tk = &DCT32[k * step];
            *nu = (0..n).map(|j| i64::from(tk[j]) * i64::from(tk[j])).sum();
        }
        // `itx::inverse_transform` applies T^T d T with shifts 7 and 20-bd;
        // dequant supplies 16*scale/2^(bd+log2n-5), so the round trip is
        // r' = c * scale / 2^(log2n+18) * (T^T c T); with T T^T diagonal
        // (norm_u * norm_v) the forward coefficient is
        // c[u][v] = F[u][v] * 2^(log2n+18) / (scale * norm_u * norm_v).
        let num_shift = log2n + 18;
        // tmp[k][x] = sum_y T[k][y] * r[y][x]
        for k in 0..n {
            let tk = &DCT32[k * step];
            for x in 0..n {
                let mut s = 0i64;
                for y in 0..n {
                    s += i64::from(tk[y]) * i64::from(res[y * n + x]);
                }
                tmp[k * n + x] = s;
            }
        }
        // F[k][l] = sum_x tmp[k][x] * T[l][x]
        for k in 0..n {
            for l in 0..n {
                let tl = &DCT32[l * step];
                let mut s = 0i64;
                for x in 0..n {
                    s += tmp[k * n + x] * i64::from(tl[x]);
                }
                let denom = scale * norms_u[k] * norms_u[l];
                let c = round_div(s << num_shift, denom);
                levels[k * n + l] = c.clamp(-32768, 32767) as i32;
            }
        }
    }

    /// Quantise a residual block and reconstruct it against `src`, returning
    /// `(levels, recon_block, sse)`.
    #[allow(clippy::too_many_arguments)]
    fn quant_recon(&self, residual: &[i32], pred: &[u16], n: usize, q_dequant: i32, bit_depth: u8, src_plane: usize, px: usize, py: usize) -> (Vec<i32>, Vec<u16>, u64) {
        let mut tmp = vec![0i64; n * n];
        let mut levels = vec![0i32; n * n];
        Self::forward_quant(residual, n, q_dequant, &mut tmp, &mut levels);
        let max = (1i32 << bit_depth) - 1;
        let mut d = levels.clone();
        itx::dequant(&mut d, n, n, n, q_dequant, bit_depth, None);
        let mut itmp = vec![0i32; 32 * 32];
        itx::inverse_transform(&mut d, &mut itmp, n, n, n, bit_depth, TransformKind::Dct);
        let mut recon = vec![0u16; n * n];
        let mut sse = 0u64;
        let plane = &self.src[src_plane];
        for y in 0..n {
            for x in 0..n {
                let v = (i32::from(pred[y * n + x]) + d[y * n + x]).clamp(0, max) as u16;
                recon[y * n + x] = v;
                let s = i32::from(plane.data[(py + y) * plane.stride + px + x]) - i32::from(v);
                sse += (s * s) as u64;
            }
        }
        (levels, recon, sse)
    }

    /// Choose the luma prediction mode for one CU and produce its quantised
    /// residual and reconstruction.
    fn choose_luma(&self, x: usize, y: usize, n: usize, refs: &mut RefSamples) -> (u8, Vec<i32>, Vec<u16>, u64) {
        let cur_zs = self.zs(x, y);
        let [a_left, a_bl, a_top, a_tr, a_corner] = self.ref_avail(x, y, n, cur_zs);
        let src = &self.src[0];
        let mut pred = vec![0u16; n * n];
        // `intra::predict` filters the reference samples in place, so every
        // trial must start from a fresh gather (exactly as the decoder does
        // for the one mode it actually uses).
        let gather = |refs: &mut RefSamples| {
            Self::gather_refs(&self.recon[0], x, y, n, self.bd_y, [a_left, a_bl, a_top, a_tr, a_corner], refs);
        };
        // SAD pre-selection. 8x8 CUs evaluate all 35 modes; larger CUs use the
        // representative subset (planar, DC, both diagonals and every other
        // angular mode) which keeps the 32x32 search affordable.
        let mut ranked: Vec<(u32, u8)> = Vec::with_capacity(35);
        let modes: &[u8] = if n == 8 {
            &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34,
            ]
        } else {
            &[0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34]
        };
        for &mode in modes {
            gather(refs);
            let _ = intra::predict(refs, n, mode, 0, self.bd_y, true, &mut pred, n, false);
            let mut sad = 0u32;
            for yy in 0..n {
                for xx in 0..n {
                    sad += (i32::from(src.data[(y + yy) * src.stride + x + xx]) - i32::from(pred[yy * n + xx])).unsigned_abs();
                }
            }
            ranked.push((sad, mode));
        }
        ranked.sort_unstable();
        let lambda = 0.3 * ((self.h.qp as f64 - 12.0) / 3.0).exp2();
        let mut best: Option<LumaBest> = None;
        for &(_, mode) in ranked.iter().take(4) {
            gather(refs);
            let _ = intra::predict(refs, n, mode, 0, self.bd_y, true, &mut pred, n, false);
            let mut residual = vec![0i32; n * n];
            for yy in 0..n {
                for xx in 0..n {
                    residual[yy * n + xx] = i32::from(src.data[(y + yy) * src.stride + x + xx]) - i32::from(pred[yy * n + xx]);
                }
            }
            let (levels, recon, sse) = self.quant_recon(&residual, &pred, n, self.qp_dequant_y, self.bd_y, 0, x, y);
            let sum_abs: i64 = levels.iter().map(|&l| i64::from(l.abs())).sum();
            let cost = lambda.mul_add(4.0 + sum_abs as f64, sse as f64);
            if best.as_ref().is_none_or(|b| cost < b.0) {
                best = Some((cost, mode, levels, recon, sse));
            }
        }
        let (_, mode, levels, recon, sse) = best.expect("at least one mode");
        (mode, levels, recon, sse)
    }

    /// Effective chroma mode for a coded `intra_chroma_pred_mode` value.
    fn chroma_effective(luma: u8, icpm: u8) -> u8 {
        if icpm == 4 {
            luma
        } else {
            let m = [0u8, 26, 10, 1][icpm as usize];
            if m == luma {
                34
            } else {
                m
            }
        }
    }

    /// Choose chroma prediction mode (one of the five signalled choices) and
    /// return `(icpm, effective_mode, cb_levels, cr_levels, cb_recon, cr_recon, sse)`.
    #[allow(clippy::type_complexity)]
    fn choose_chroma(&self, x: usize, y: usize, n_luma: usize, luma: u8, refs: &mut RefSamples) -> Option<(u8, u8, Vec<i32>, Vec<i32>, Vec<u16>, Vec<u16>, u64)> {
        if !self.chroma {
            return None;
        }
        let (sx, sy) = if self.h.chroma_format_idc == 1 { (1usize, 1usize) } else { (0, 0) };
        let nc = n_luma >> sx;
        let (xb, yb) = (x >> sx, y >> sy);
        let cur_zs = self.zs(x, y);
        let [a_left, a_bl, a_top, a_tr, a_corner] = self.ref_avail(x, y, n_luma, cur_zs);
        let lambda = 0.3 * ((self.h.qp as f64 - 12.0) / 3.0).exp2();
        let mut best: Option<(f64, u8, u8, Vec<i32>, Vec<i32>, Vec<u16>, Vec<u16>, u64)> = None;
        for icpm in 0..=4u8 {
            let mode = Self::chroma_effective(luma, icpm);
            let mut total_sse = 0u64;
            let mut total_abs = 0i64;
            let mut comp: Vec<(Vec<i32>, Vec<u16>)> = Vec::with_capacity(2);
            for c in 1..3usize {
                let plane = &self.recon[c];
                Self::gather_refs(plane, xb, yb, nc, self.bd_c, [a_left, a_bl, a_top, a_tr, a_corner], refs);
                let mut pred = vec![0u16; nc * nc];
                let _ = intra::predict(refs, nc, mode, c, self.bd_c, true, &mut pred, nc, false);
                let sp = &self.src[c];
                let mut residual = vec![0i32; nc * nc];
                for yy in 0..nc {
                    for xx in 0..nc {
                        residual[yy * nc + xx] = i32::from(sp.data[(yb + yy) * sp.stride + xb + xx]) - i32::from(pred[yy * nc + xx]);
                    }
                }
                let (levels, recon, sse) = self.quant_recon(&residual, &pred, nc, self.qp_dequant_c, self.bd_c, c, xb, yb);
                total_sse += sse;
                total_abs += levels.iter().map(|&l| i64::from(l.abs())).sum::<i64>();
                comp.push((levels, recon));
            }
            let cost = lambda.mul_add(4.0 + total_abs as f64, total_sse as f64);
            if best.as_ref().is_none_or(|b| cost < b.0) {
                let mut it = comp.into_iter();
                let (cb_l, cb_r) = it.next().expect("Cb");
                let (cr_l, cr_r) = it.next().expect("Cr");
                best = Some((cost, icpm, mode, cb_l, cr_l, cb_r, cr_r, total_sse));
            }
        }
        let (_, icpm, mode, cb_l, cr_l, cb_r, cr_r, sse) = best.expect("five chroma choices");
        Some((icpm, mode, cb_l, cr_l, cb_r, cr_r, sse))
    }

    /// Encode one leaf CU (8x8 in this version): syntax, residual, and write
    /// the reconstruction into `self.recon`.
    fn encode_leaf(&mut self, x: usize, y: usize, log2cb: usize, depth: u8) -> crate::Result<()> {
        let n = 1usize << log2cb;
        let mut refs = RefSamples::new();
        // Prediction/mode choice happens before any syntax bits: the choices
        // are written first but their RDO is independent of bit position.
        let (luma_mode, luma_levels, luma_recon, luma_sse) = self.choose_luma(x, y, n, &mut refs);
        let chroma = self.choose_chroma(x, y, n, luma_mode, &mut refs);
        self.sse += luma_sse;

        // 8x8 is MinCbSizeY, so part_mode is coded; larger CUs have no
        // part_mode syntax and their 2Nx2N layout is implied.
        if log2cb == MIN_CB_LOG2 {
            self.cab.bin(CTX_PART_MODE, 1);
        }
        // prev_intra_luma_pred_flag + mpm_idx / rem_intra_luma_pred_mode.
        let cand = self.mpm_candidates(x, y);
        if let Some(idx) = cand.iter().position(|&m| m == luma_mode) {
            self.cab.bin(CTX_PREV_INTRA_LUMA_PRED, 1);
            for _ in 0..idx.min(2) {
                self.cab.bypass(1);
            }
            if idx < 2 {
                self.cab.bypass(0);
            }
        } else {
            self.cab.bin(CTX_PREV_INTRA_LUMA_PRED, 0);
            // Invert the decoder's sorted-candidate mapping: try raw values
            // until the mapped mode equals ours. (At most 32 candidates.)
            let mut sorted = cand;
            sorted.sort_unstable();
            let mut raw = None;
            for r in 0..32u8 {
                let mut m = r;
                for &cm in &sorted {
                    if m >= cm {
                        m += 1;
                    }
                }
                if m == luma_mode {
                    raw = Some(r);
                    break;
                }
            }
            let raw = raw.ok_or_else(|| crate::Error::invalid("encoder: mode not representable as rem_intra_luma_pred_mode"))?;
            self.cab.bypass_bits(5, u32::from(raw));
        }

        let (icpm, chroma_mode, cb_levels, cr_levels, cb_recon, cr_recon, chroma_sse) = match chroma {
            Some((icpm, mode, cbl, crl, cbr, crr, sse)) => (Some(icpm), mode, cbl, crl, cbr, crr, sse),
            None => (None, 0, Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0),
        };
        self.sse += chroma_sse;
        if let Some(icpm) = icpm {
            if icpm == 4 {
                self.cab.bin(CTX_INTRA_CHROMA_PRED_MODE, 0);
            } else {
                self.cab.bin(CTX_INTRA_CHROMA_PRED_MODE, 1);
                self.cab.bypass_bits(2, u32::from(icpm));
            }
        }

        // Transform tree root (one TU per CU, no split flag with depth 0 and
        // log2cb <= MaxTbLog2). Chroma cbf flags come first, then luma.
        let luma_cbf = !luma_levels.iter().all(|&l| l == 0);
        let (cb_cbf, cr_cbf) = if self.chroma {
            let cb = !cb_levels.iter().all(|&l| l == 0);
            let cr = !cr_levels.iter().all(|&l| l == 0);
            self.cab.bin(CTX_CBF_CHROMA, u8::from(cb));
            self.cab.bin(CTX_CBF_CHROMA, u8::from(cr));
            (cb, cr)
        } else {
            (false, false)
        };
        self.cab.bin(CTX_CBF_LUMA + 1, u8::from(luma_cbf));
        if luma_cbf {
            encode_residual_block(&mut self.cab, &luma_levels, log2cb, 0, luma_mode, self.h.chroma_format_idc);
        }
        if self.chroma {
            let log2c = if self.h.chroma_format_idc == 1 { log2cb - 1 } else { log2cb };
            if cb_cbf {
                encode_residual_block(&mut self.cab, &cb_levels, log2c, 1, chroma_mode, self.h.chroma_format_idc);
            }
            if cr_cbf {
                encode_residual_block(&mut self.cab, &cr_levels, log2c, 2, chroma_mode, self.h.chroma_format_idc);
            }
        }

        // Commit the reconstruction and the per-4x4 maps for following CUs.
        for yy in 0..n {
            for xx in 0..n {
                self.recon[0].data[(y + yy) * self.recon[0].stride + x + xx] = luma_recon[yy * n + xx];
            }
        }
        let (sx, sy) = if self.h.chroma_format_idc == 1 { (1usize, 1usize) } else { (0, 0) };
        if self.chroma {
            let nc = n >> sx;
            for c in 1..3usize {
                let r = if c == 1 { &cb_recon } else { &cr_recon };
                for yy in 0..nc {
                    for xx in 0..nc {
                        self.recon[c].data[((y >> sy) + yy) * self.recon[c].stride + (x >> sx) + xx] = r[yy * nc + xx];
                    }
                }
            }
        }
        crate::pic::PicState::fill4(&mut self.depth4, self.w4, x, y, n, n, depth);
        crate::pic::PicState::fill4(&mut self.mode4, self.w4, x, y, n, n, luma_mode);
        Ok(())
    }

    /// Activity-based quadtree decision: a block whose luma samples change
    /// slowly is coded as one CU (one transform, one intra mode); a busy block
    /// is split. The threshold tightens as QP rises (coarse quantisation
    /// tolerates more detail) and is looser for 16x16 than 32x32.
    fn want_split(&self, x0: usize, y0: usize, size: usize) -> bool {
        let plane = &self.src[0];
        let stride = plane.stride;
        let mut sum = 0u64;
        let mut count = 0u64;
        let mut max_diff = 0u64;
        for y in y0..y0 + size {
            for x in x0..x0 + size {
                let c = i64::from(plane.data[y * stride + x]);
                if x + 1 < x0 + size {
                    let d = c.abs_diff(i64::from(plane.data[y * stride + x + 1]));
                    sum += d;
                    max_diff = max_diff.max(d);
                    count += 1;
                }
                if y + 1 < y0 + size {
                    let d = c.abs_diff(i64::from(plane.data[(y + 1) * stride + x]));
                    sum += d;
                    max_diff = max_diff.max(d);
                    count += 1;
                }
            }
        }
        if count == 0 {
            return false;
        }
        let activity = sum as f64 / count as f64;
        let qscale = 0.6 + self.h.qp as f64 / 32.0;
        // A strong local edge inside the block is the thing a large DCT
        // cannot represent cheaply (ringing around the discontinuity). Flat
        // or gently varying blocks (the mean activity test) stay whole.
        let edge_threshold = (12 + self.h.qp / 2) as u64;
        let mean_threshold = if size == 32 { 14.0 * qscale } else { 20.0 * qscale };
        max_diff > edge_threshold || activity > mean_threshold
    }

    fn encode_quadtree(&mut self, x0: usize, y0: usize, log2cb: usize, depth: u8) -> crate::Result<()> {
        let size = 1usize << log2cb;
        let fits = x0 + size <= self.w && y0 + size <= self.hgt;
        let split = if log2cb > MIN_CB_LOG2 {
            if fits {
                let cond_l = x0 > 0 && self.depth4[(y0 >> 2) * self.w4 + ((x0 - 1) >> 2)] > depth;
                let cond_a = y0 > 0 && self.depth4[((y0 - 1) >> 2) * self.w4 + (x0 >> 2)] > depth;
                let want = self.want_split(x0, y0, size);
                self.cab.bin(CTX_SPLIT_CU + usize::from(cond_l) + usize::from(cond_a), u8::from(want));
                want
            } else {
                // A CU that crosses the coded picture edge is split by
                // inference; the flag is not in the bitstream.
                true
            }
        } else {
            false
        };
        if split {
            let half = size / 2;
            for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
                if x0 + dx < self.w && y0 + dy < self.hgt {
                    self.encode_quadtree(x0 + dx, y0 + dy, log2cb - 1, depth + 1)?;
                }
            }
            Ok(())
        } else {
            self.encode_leaf(x0, y0, log2cb, depth)
        }
    }

    fn encode_slice(&mut self) -> crate::Result<()> {
        let ctb_w = self.w.div_ceil(CTU_SIZE);
        let ctb_h = self.hgt.div_ceil(CTU_SIZE);
        let total = ctb_w * ctb_h;
        for rs in 0..total {
            let x0 = (rs % ctb_w) * CTU_SIZE;
            let y0 = (rs / ctb_w) * CTU_SIZE;
            self.encode_quadtree(x0, y0, CTU_LOG2, 0)?;
            if rs + 1 < total {
                self.cab.terminate_zero();
            } else {
                self.cab.terminate();
            }
        }
        Ok(())
    }
}

/// Encode one IDR picture and return its complete NAL unit (2-byte NAL header
/// + emulation-prevention-escaped payload, no Annex-B start code).
pub(crate) fn encode_idr_picture(h: &EncoderHeaders, src: &[Plane; 3], recon: &mut [Plane; 3]) -> crate::Result<Vec<u8>> {
    let w = h.coded_width;
    let hgt = h.coded_height;
    if w == 0 || hgt == 0 || w % MIN_CB_SIZE != 0 || hgt % MIN_CB_SIZE != 0 {
        return Err(crate::Error::invalid("encoder: coded picture dimensions must be non-zero multiples of 8"));
    }
    let w4 = w / 4;
    let h4 = hgt / 4;
    let qp_y = h.qp + 6 * (i32::from(h.bit_depth_luma) - 8);
    let qp_c = if h.chroma_format_idc == 0 {
        0
    } else {
        let qpi = h.qp.clamp(0, 57);
        chroma_qp(qpi, h.chroma_format_idc) + 6 * (i32::from(h.bit_depth_chroma) - 8)
    };
    let mut pic = Pic {
        h,
        src,
        recon,
        cab: CabacEncoder::new(Contexts::init(0, h.qp)),
        w,
        hgt,
        w4,
        ctb_w: w.div_ceil(CTU_SIZE),
        depth4: vec![0u8; w4 * h4],
        mode4: vec![1u8; w4 * h4],
        qp_dequant_y: qp_y,
        qp_dequant_c: qp_c,
        bd_y: h.bit_depth_luma,
        bd_c: h.bit_depth_chroma,
        sse: 0,
        chroma: h.chroma_format_idc != 0,
    };
    pic.encode_slice()?;
    let cab_bytes = pic.cab.finish();
    let hdr = headers::idr_slice_header(h, 0);
    let mut payload = Vec::with_capacity(hdr.len() + cab_bytes.len());
    payload.extend_from_slice(&hdr);
    payload.extend_from_slice(&cab_bytes);
    // NAL header: nal_unit_type = 19 (IDR_W_RADL), nuh_layer_id = 0,
    // nuh_temporal_id_plus1 = 1.
    let mut nal = Vec::with_capacity(2 + payload.len() + payload.len() / 64);
    nal.extend_from_slice(&[(19u8 << 1) & 0x7e, 0x01]);
    crate::nal::escape_into(&payload, &mut nal);
    Ok(nal)
}
