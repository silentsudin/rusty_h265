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
use super::headers::{self, SliceKind};
use super::residual_enc::encode_residual_block;
use super::EncoderHeaders;
use crate::cabac::{
    Contexts, CTX_CBF_CHROMA, CTX_CBF_LUMA, CTX_CU_SKIP, CTX_INTER_PRED_IDC, CTX_INTRA_CHROMA_PRED_MODE, CTX_MERGE_FLAG, CTX_MERGE_IDX, CTX_MVD_GT0, CTX_MVD_GT1, CTX_MVP_FLAG, CTX_PART_MODE,
    CTX_PRED_MODE, CTX_PREV_INTRA_LUMA_PRED, CTX_RQT_ROOT_CBF, CTX_SPLIT_CU,
};
use crate::frame::Plane;
use crate::intra::{self, PredFilters, RefSamples};
use crate::itx::{self, TransformKind};
use crate::tables::{chroma_qp, DCT32, INTRA_MODE_422, LEVEL_SCALE};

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
    /// Per-4x4 skip flag (for the skip-flag context of inter CUs).
    skip4: Vec<bool>,
    /// Current slice's picture kind.
    slice_kind: SliceKind,
    /// Per-4x4 flag: this cell's CU is inter (inter or skip).
    pred4: Vec<u8>,
    /// Per-4x4 motion of inter CUs.
    mv4: Vec<MotionEnc>,
    /// Reference reconstructed pictures, when the slice is inter.
    ref_past: Option<&'a [Plane; 3]>,
    ref_future: Option<&'a [Plane; 3]>,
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

/// One chroma transform block (square) and its reconstruction.
struct ChromaBlock {
    x: usize,
    y: usize,
    n: usize,
    levels: Vec<i32>,
    recon: Vec<u16>,
}

/// Chosen chroma prediction for a CU. `comps[0]` is Cb, `comps[1]` is Cr;
/// each holds one block for 4:2:0/4:4:4 and two (upper, lower) for 4:2:2.
struct ChromaChoice {
    icpm: u8,
    mode: u8,
    comps: Vec<Vec<ChromaBlock>>,
    sse: u64,
}

/// One inter prediction block's motion: L0 and/or L1 vectors in quarter-luma
/// samples (always multiples of 8 here, so every component is integer-pel).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct MotionEnc {
    flags: u8,
    mv: [[i32; 2]; 2],
}

impl MotionEnc {
    fn same(&self, o: &Self) -> bool {
        self.flags == o.flags && (self.flags & 1 == 0 || self.mv[0] == o.mv[0]) && (self.flags & 2 == 0 || self.mv[1] == o.mv[1])
    }
}

/// A chroma prediction block produced by motion compensation.
struct ChromaPred {
    x: usize,
    y: usize,
    n: usize,
    data: Vec<u16>,
}

/// Motion-compensated prediction for all components of a CU.
struct PredSet {
    luma: Vec<u16>,
    cb: Vec<ChromaPred>,
    cr: Vec<ChromaPred>,
}

/// Reference and POC description for one picture to encode.
#[derive(Clone, Copy)]
pub(crate) struct SliceSpec<'a> {
    pub kind: SliceKind,
    pub poc: i32,
    pub past: Option<(&'a [Plane; 3], i32)>,
    pub future: Option<(&'a [Plane; 3], i32)>,
}

/// Result of evaluating one inter CU candidate (merge or AMVP motion).
struct InterEval {
    motion: MotionEnc,
    merge_idx: Option<usize>,
    skip: bool,
    luma_levels: Vec<i32>,
    luma_recon: Vec<u16>,
    chroma: Vec<Vec<ChromaBlock>>,
    cost: f64,
}

/// Combined bi-predictive merge candidate index tables (same as the
/// decoder's §8.5.3.2.3 tables; the in-order pair list is a fixed spec
/// constant, only the first 12 positions are ever used with max 5 candidates).
const MERGE_L0: [usize; 12] = [0, 1, 0, 2, 1, 2, 0, 3, 1, 3, 2, 3];
const MERGE_L1: [usize; 12] = [1, 0, 2, 0, 2, 1, 3, 0, 3, 1, 3, 2];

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
    fn ref_avail(&self, x: usize, y: usize, nx: usize, ny: usize, cur_zs: u32) -> [bool; 5] {
        let (w, h) = (self.w, self.hgt);
        let avail = |px: usize, py: usize| px < w && py < h && self.zs(px, py) <= cur_zs;
        [
            x > 0 && avail(x - 1, y),
            x > 0 && y + ny < h && avail(x - 1, y + ny),
            y > 0 && avail(x, y - 1),
            y > 0 && x + nx < w && avail(x + nx, y - 1),
            x > 0 && y > 0 && avail(x - 1, y - 1),
        ]
    }

    /// Chroma geometry for a luma CU of size `n`: `(sx, sy, vertical_subblocks)`,
    /// where log2 subsampling is `sx`/`sy` and a chroma block is square with
    /// side `n >> sx`. 4:2:2 has one chroma block per luma CU width but two
    /// stacked square transform blocks.
    fn chroma_geo(&self, _n: usize) -> (usize, usize, usize) {
        match self.h.chroma_format_idc {
            1 => (1, 1, 1),
            2 => (1, 0, 2),
            3 => (0, 0, 1),
            _ => (0, 0, 0),
        }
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
        let [a_left, a_bl, a_top, a_tr, a_corner] = self.ref_avail(x, y, n, n, cur_zs);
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

    /// Predict one square chroma block at component coordinates (xb, yb)
    /// from the reconstructed plane, using the decoder's per-format filters
    /// and availability derived in luma coordinates.
    fn chroma_predict(&self, plane: &Plane, xb: usize, yb: usize, nc: usize, mode: u8, refs: &mut RefSamples, pred: &mut [u16]) {
        let (sx, sy, _) = self.chroma_geo(nc << 1);
        // For 4:2:2 the luma block covering a square chroma block is n x n/2
        // (nx = 2*nc, ny = nc); for 4:2:0 it is 2nc x 2nc and for 4:4:4 nc x nc.
        let (xl, yl) = (xb << sx, yb << sy);
        let (nx, ny) = (nc << sx, nc << sy);
        let avail = self.ref_avail(xl, yl, nx, ny, self.zs(xl, yl));
        Self::gather_refs(plane, xb, yb, nc, self.bd_c, avail, refs);
        let pf = if self.h.chroma_format_idc == 3 {
            PredFilters {
                smooth: true,
                strong: false,
                edge: false,
            }
        } else {
            PredFilters::CHROMA
        };
        let _ = intra::predict_filtered(refs, nc, mode, pf, self.bd_c, pred, nc, false);
    }

    /// Choose chroma prediction mode (one of the five signalled choices) and
    /// produce the quantised residual/reconstruction of every chroma block.
    fn choose_chroma(&mut self, x: usize, y: usize, n_luma: usize, luma: u8, refs: &mut RefSamples) -> Option<ChromaChoice> {
        if !self.chroma {
            return None;
        }
        let (sx, sy, subs) = self.chroma_geo(n_luma);
        let nc = n_luma >> sx;
        let xb = x >> sx;
        let lambda = 0.3 * ((self.h.qp as f64 - 12.0) / 3.0).exp2();
        let fmt = self.h.chroma_format_idc;
        let mut best: Option<(f64, ChromaChoice)> = None;
        for icpm in 0..=4u8 {
            let raw_mode = Self::chroma_effective(luma, icpm);
            // 4:2:2 applies Table 8-3 to the derived chroma mode before both
            // prediction and residual scan.
            let mode = if fmt == 2 { INTRA_MODE_422[raw_mode as usize] } else { raw_mode };
            let mut total_sse = 0u64;
            let mut total_abs = 0i64;
            let mut comps: Vec<Vec<ChromaBlock>> = Vec::with_capacity(2);
            for c in 1..3usize {
                let mut blocks: Vec<ChromaBlock> = Vec::with_capacity(subs);
                let mut saved_upper: Option<(usize, usize, Vec<u16>)> = None;
                for sub in 0..subs {
                    let yc = (y >> sy) + sub * nc;
                    let mut pred = vec![0u16; nc * nc];
                    {
                        let plane = &self.recon[c];
                        self.chroma_predict(plane, xb, yc, nc, mode, refs, &mut pred);
                    }
                    let sp = &self.src[c];
                    let mut residual = vec![0i32; nc * nc];
                    for yy in 0..nc {
                        for xx in 0..nc {
                            residual[yy * nc + xx] = i32::from(sp.data[(yc + yy) * sp.stride + xb + xx]) - i32::from(pred[yy * nc + xx]);
                        }
                    }
                    let (levels, recon, sse) = self.quant_recon(&residual, &pred, nc, self.qp_dequant_c, self.bd_c, c, xb, yc);
                    total_sse += sse;
                    total_abs += levels.iter().map(|&l| i64::from(l.abs())).sum::<i64>();
                    if subs == 2 && sub == 0 {
                        // The lower 4:2:2 chroma block predicts from the
                        // reconstructed upper one: stage the upper block in
                        // the reconstruction plane for the trial, and restore
                        // it before the next icpm candidate.
                        let pl = &self.recon[c];
                        let mut old = Vec::with_capacity(nc * nc);
                        for yy in 0..nc {
                            old.extend_from_slice(&pl.data[(yc + yy) * pl.stride + xb..(yc + yy) * pl.stride + xb + nc]);
                        }
                        saved_upper = Some((yc, nc, old));
                        let pl = &mut self.recon[c];
                        for yy in 0..nc {
                            pl.data[(yc + yy) * pl.stride + xb..(yc + yy) * pl.stride + xb + nc].copy_from_slice(&recon[yy * nc..(yy + 1) * nc]);
                        }
                    }
                    blocks.push(ChromaBlock { x: xb, y: yc, n: nc, levels, recon });
                }
                if let Some((yc, n_old, old)) = saved_upper {
                    let pl = &mut self.recon[c];
                    for yy in 0..n_old {
                        pl.data[(yc + yy) * pl.stride + xb..(yc + yy) * pl.stride + xb + n_old].copy_from_slice(&old[yy * n_old..(yy + 1) * n_old]);
                    }
                }
                comps.push(blocks);
            }
            let cost = lambda.mul_add(4.0 + total_abs as f64, total_sse as f64);
            if best.as_ref().is_none_or(|b| cost < b.0) {
                best = Some((cost, ChromaChoice { icpm, mode, comps, sse: total_sse }));
            } else {
                // `comps` is dropped; the restored recon plane is unchanged.
            }
        }
        Some(best.expect("five chroma choices").1)
    }

    // ---- inter prediction: motion compensation, merge/AMVP, search ----

    /// Copy a rectangle of a reference plane with an integer-pel offset,
    /// clamping source coordinates to the reference picture edge.
    fn copy_ref_rect(plane: &Plane, x: usize, y: usize, w: usize, h: usize, dx: i32, dy: i32, out: &mut [u16]) {
        let max_x = plane.width as i32 - 1;
        let max_y = plane.height as i32 - 1;
        for yy in 0..h {
            let sy = (y as i32 + dy + yy as i32).clamp(0, max_y) as usize;
            let row = sy * plane.stride;
            for xx in 0..w {
                let sx = (x as i32 + dx + xx as i32).clamp(0, max_x) as usize;
                out[yy * w + xx] = plane.data[row + sx];
            }
        }
    }

    /// Motion-compensated prediction of one component block. All motion
    /// vectors are multiples of 8 quarter-luma samples, so every component
    /// position is integer: luma dx = mv/4, chroma dx = mv/(4 << sx) (the
    /// same scaling the decoder's interpolation kernel applies). A bi-pred
    /// block averages the two integer predictions with (a + b + 1) >> 1.
    #[allow(clippy::too_many_arguments)]
    fn mc_component(&self, c: usize, px: usize, py: usize, pw: usize, ph: usize, sx: usize, sy: usize, motion: &MotionEnc, out: &mut [u16]) {
        let mut p0 = vec![0u16; pw * ph];
        let mut p1 = vec![0u16; pw * ph];
        let mut n = 0u8;
        if motion.flags & 1 != 0 {
            let refs = self.ref_past.expect("P/B slice has a past reference");
            let dx = motion.mv[0][0] / (4 << sx);
            let dy = motion.mv[0][1] / (4 << sy);
            Self::copy_ref_rect(&refs[c], px, py, pw, ph, dx, dy, &mut p0);
            n += 1;
        }
        if motion.flags & 2 != 0 {
            let refs = self.ref_future.expect("B slice has a future reference");
            let dx = motion.mv[1][0] / (4 << sx);
            let dy = motion.mv[1][1] / (4 << sy);
            Self::copy_ref_rect(&refs[c], px, py, pw, ph, dx, dy, &mut p1);
            n += 1;
        }
        match n {
            1 => {
                if motion.flags & 1 != 0 {
                    out.copy_from_slice(&p0);
                } else {
                    out.copy_from_slice(&p1);
                }
            }
            2 => {
                for i in 0..out.len() {
                    out[i] = ((u32::from(p0[i]) + u32::from(p1[i]) + 1) >> 1) as u16;
                }
            }
            _ => out.fill(0),
        }
    }

    /// Predict all components of a CU from a motion vector.
    fn motion_predict(&self, x: usize, y: usize, n: usize, motion: &MotionEnc) -> PredSet {
        let mut luma = vec![0u16; n * n];
        self.mc_component(0, x, y, n, n, 0, 0, motion, &mut luma);
        let (sx, sy, subs) = self.chroma_geo(n);
        let nc = n >> sx;
        let xb = x >> sx;
        let mut cb = Vec::new();
        let mut cr = Vec::new();
        if self.chroma {
            for (ci, c) in (1..3usize).enumerate() {
                let mut blocks = Vec::with_capacity(subs);
                for sub in 0..subs {
                    let yc = (y >> sy) + sub * nc;
                    let mut data = vec![0u16; nc * nc];
                    self.mc_component(c, xb, yc, nc, nc, sx, sy, motion, &mut data);
                    blocks.push(ChromaPred { x: xb, y: yc, n: nc, data });
                }
                if ci == 0 {
                    cb = blocks;
                } else {
                    cr = blocks;
                }
            }
        }
        PredSet { luma, cb, cr }
    }

    fn luma_sad_motion(&self, x: usize, y: usize, n: usize, motion: &MotionEnc) -> u32 {
        let mut p = vec![0u16; n * n];
        self.mc_component(0, x, y, n, n, 0, 0, motion, &mut p);
        let src = &self.src[0];
        let mut sad = 0u32;
        for yy in 0..n {
            for xx in 0..n {
                sad += (i32::from(src.data[(y + yy) * src.stride + x + xx]) - i32::from(p[yy * n + xx])).unsigned_abs();
            }
        }
        sad
    }

    /// Luma SAD of a single-list integer motion vector (used by the search).
    fn luma_sad_single(&self, l: usize, x: usize, y: usize, n: usize, mv: [i32; 2]) -> u32 {
        let motion = if l == 0 {
            MotionEnc { flags: 1, mv: [mv, [0, 0]] }
        } else {
            MotionEnc { flags: 2, mv: [[0, 0], mv] }
        };
        self.luma_sad_motion(x, y, n, &motion)
    }

    /// Motion of an inter neighbour at luma position `(xn, yn)`, if it is
    /// available to the current block by z-scan order and is inter/skip.
    fn inter_neighbor(&self, xn: i32, yn: i32, cur_zs: u32) -> Option<MotionEnc> {
        if xn < 0 || yn < 0 || xn >= self.w as i32 || yn >= self.hgt as i32 {
            return None;
        }
        let (xu, yu) = (xn as usize, yn as usize);
        if self.zs(xu, yu) > cur_zs {
            return None;
        }
        let i = (yu >> 2) * self.w4 + (xu >> 2);
        (self.pred4[i] != 0).then(|| self.mv4[i])
    }

    /// Merge candidate list for a 2Nx2N CU, mirroring the decoder's
    /// `merge_motion` with temporal MVP off: A1, B1, B0, A0, B2, then for B
    /// the combined bi-predictive pairs, then zero candidates to five.
    /// Spatial MVs are only used when a neighbour is inter/skip and available.
    fn merge_candidates(&self, x: usize, y: usize, n: usize) -> Vec<MotionEnc> {
        let cur_zs = self.zs(x, y);
        let (xi, yi) = (x as i32, y as i32);
        let (wi, hi) = (n as i32, n as i32);
        let mut cands: Vec<MotionEnc> = Vec::with_capacity(5);
        let a1 = self.inter_neighbor(xi - 1, yi + hi - 1, cur_zs);
        if let Some(m) = a1 {
            cands.push(m);
        }
        let b1 = self.inter_neighbor(xi + wi - 1, yi - 1, cur_zs);
        if let Some(m) = b1 {
            if !a1.is_some_and(|a| a.same(&m)) {
                cands.push(m);
            }
        }
        if let Some(m) = self.inter_neighbor(xi + wi, yi - 1, cur_zs) {
            if !b1.is_some_and(|b| b.same(&m)) {
                cands.push(m);
            }
        }
        if let Some(m) = self.inter_neighbor(xi - 1, yi + hi, cur_zs) {
            if !a1.is_some_and(|a| a.same(&m)) {
                cands.push(m);
            }
        }
        if cands.len() != 4 {
            if let Some(m) = self.inter_neighbor(xi - 1, yi - 1, cur_zs) {
                if !a1.is_some_and(|a| a.same(&m)) && !b1.is_some_and(|b| b.same(&m)) {
                    cands.push(m);
                }
            }
        }
        let max = 5usize;
        let num_orig = cands.len();
        if self.slice_kind == SliceKind::B && num_orig > 1 && num_orig < max {
            let mut comb_idx = 0usize;
            while comb_idx < num_orig * (num_orig - 1) && cands.len() < max {
                let l0c = cands[MERGE_L0[comb_idx]];
                let l1c = cands[MERGE_L1[comb_idx]];
                if l0c.flags & 1 != 0 && l1c.flags & 2 != 0 {
                    // The two references are the distinct past and future
                    // anchor pictures, so their POCs always differ.
                    cands.push(MotionEnc { flags: 3, mv: [l0c.mv[0], l1c.mv[1]] });
                }
                comb_idx += 1;
            }
        }
        while cands.len() < max {
            cands.push(MotionEnc {
                flags: if self.slice_kind == SliceKind::B { 3 } else { 1 },
                mv: [[0, 0], [0, 0]],
            });
        }
        cands
    }

    /// AMVP predictor list for list `lx`, mirroring the decoder's `amvp` for
    /// our restricted motion field: every inter CU in a slice uses the same
    /// reference per list, so a neighbour's same-list MV is always a direct
    /// (unscaled) match. The result is always two entries, zero-filled.
    fn amvp_mvps(&self, x: usize, y: usize, n: usize, lx: usize) -> [[i32; 2]; 2] {
        let cur_zs = self.zs(x, y);
        let (xi, yi) = (x as i32, y as i32);
        let (wi, hi) = (n as i32, n as i32);
        let a_pos = [(xi - 1, yi + hi), (xi - 1, yi + hi - 1)];
        let b_pos = [(xi + wi, yi - 1), (xi + wi - 1, yi - 1), (xi - 1, yi - 1)];
        let cand_a: Vec<Option<MotionEnc>> = a_pos.iter().map(|&(px, py)| self.inter_neighbor(px, py, cur_zs)).collect();
        let cand_b: Vec<Option<MotionEnc>> = b_pos.iter().map(|&(px, py)| self.inter_neighbor(px, py, cur_zs)).collect();
        let direct = |m: &MotionEnc| -> Option<[i32; 2]> { (m.flags & (1 << lx) != 0).then_some(m.mv[lx]) };
        let any_a = cand_a.iter().any(Option::is_some);
        let mut mv_a: Option<[i32; 2]> = None;
        for m in cand_a.iter().flatten() {
            if mv_a.is_none() {
                mv_a = direct(m);
            }
        }
        let mut mv_b: Option<[i32; 2]> = None;
        for m in cand_b.iter().flatten() {
            if mv_b.is_none() {
                mv_b = direct(m);
            }
        }
        // Decoder: when no A candidate exists, the first B candidate becomes
        // the first predictor and the second is the same B candidate (dedup
        // leaves a zero for slot 1); when A exists, A and B are slots 0/1.
        if !any_a && mv_b.is_some() {
            mv_a = mv_b;
        }
        if !any_a {
            mv_b = None;
            for m in cand_b.iter().flatten() {
                if mv_b.is_none() {
                    mv_b = direct(m);
                }
            }
        }
        let mut out: Vec<[i32; 2]> = Vec::with_capacity(2);
        if let Some(a) = mv_a {
            out.push(a);
        }
        if let Some(b) = mv_b {
            if mv_a != Some(b) {
                out.push(b);
            }
        }
        while out.len() < 2 {
            out.push([0, 0]);
        }
        [out[0], out[1]]
    }

    /// Evaluate one inter CU candidate: motion-compensated prediction,
    /// transform/quantise/reconstruct all components, and return the RD cost
    /// and reconstruction. `merge_idx` is `Some(i)` when the motion is coded
    /// through merge index `i` (skip is then allowed if the residual is all
    /// zero); `None` means explicit AMVP motion. An all-zero residual for AMVP
    /// is represented as `skip == true, merge_idx == None` (`rqt_root_cbf` = 0).
    fn eval_inter(&self, x: usize, y: usize, n: usize, motion: MotionEnc, merge_idx: Option<usize>, motion_bits: f64) -> InterEval {
        let lambda = 0.3 * ((self.h.qp as f64 - 12.0) / 3.0).exp2();
        let preds = self.motion_predict(x, y, n, &motion);
        // Prediction SSE (used when the residual quantises to zero).
        let src0 = &self.src[0];
        let mut pred_sse = 0u64;
        for yy in 0..n {
            for xx in 0..n {
                let d = i32::from(src0.data[(y + yy) * src0.stride + x + xx]) - i32::from(preds.luma[yy * n + xx]);
                pred_sse += (d * d) as u64;
            }
        }
        let (sx, sy, subs) = self.chroma_geo(n);
        let nc = n >> sx;
        let xb = x >> sx;
        if self.chroma {
            for (ci, c) in (1..3usize).enumerate() {
                let plist = if ci == 0 { &preds.cb } else { &preds.cr };
                let sp = &self.src[c];
                for bp in plist {
                    for yy in 0..bp.n {
                        for xx in 0..bp.n {
                            let d = i32::from(sp.data[(bp.y + yy) * sp.stride + bp.x + xx]) - i32::from(bp.data[yy * bp.n + xx]);
                            pred_sse += (d * d) as u64;
                        }
                    }
                }
            }
        }
        // Luma residual.
        let mut residual = vec![0i32; n * n];
        for yy in 0..n {
            for xx in 0..n {
                residual[yy * n + xx] = i32::from(src0.data[(y + yy) * src0.stride + x + xx]) - i32::from(preds.luma[yy * n + xx]);
            }
        }
        let (luma_levels, luma_recon, luma_sse) = self.quant_recon(&residual, &preds.luma, n, self.qp_dequant_y, self.bd_y, 0, x, y);
        let mut total_abs: i64 = luma_levels.iter().map(|&l| i64::from(l.abs())).sum();
        let mut sse = luma_sse;
        // Chroma residual, in the same block layout as intra.
        let mut comps: Vec<Vec<ChromaBlock>> = Vec::with_capacity(2);
        if self.chroma {
            for (ci, c) in (1..3usize).enumerate() {
                let plist = if ci == 0 { &preds.cb } else { &preds.cr };
                let sp = &self.src[c];
                let mut blocks = Vec::with_capacity(subs);
                for bp in plist {
                    let mut r = vec![0i32; bp.n * bp.n];
                    for yy in 0..bp.n {
                        for xx in 0..bp.n {
                            r[yy * bp.n + xx] = i32::from(sp.data[(bp.y + yy) * sp.stride + bp.x + xx]) - i32::from(bp.data[yy * bp.n + xx]);
                        }
                    }
                    let (levels, recon, bsse) = self.quant_recon(&r, &bp.data, bp.n, self.qp_dequant_c, self.bd_c, c, bp.x, bp.y);
                    total_abs += levels.iter().map(|&l| i64::from(l.abs())).sum::<i64>();
                    sse += bsse;
                    blocks.push(ChromaBlock {
                        x: bp.x,
                        y: bp.y,
                        n: bp.n,
                        levels,
                        recon,
                    });
                }
                comps.push(blocks);
            }
        }
        let luma_zero = luma_levels.iter().all(|&l| l == 0);
        let chroma_zero = comps.iter().flatten().all(|b| b.levels.iter().all(|&l| l == 0));
        if luma_zero && chroma_zero {
            // No residual at all: skip for merge, rqt_root_cbf = 0 for AMVP.
            let chroma_blocks: Vec<Vec<ChromaBlock>> = if self.chroma {
                let mut out = Vec::with_capacity(2);
                for (ci, c) in (1..3usize).enumerate() {
                    let plist = if ci == 0 { &preds.cb } else { &preds.cr };
                    out.push(
                        plist
                            .iter()
                            .map(|bp| ChromaBlock {
                                x: bp.x,
                                y: bp.y,
                                n: bp.n,
                                levels: vec![0; bp.n * bp.n],
                                recon: bp.data.clone(),
                            })
                            .collect(),
                    );
                    let _ = c;
                }
                out
            } else {
                vec![Vec::new(), Vec::new()]
            };
            let cost = lambda.mul_add(2.0 + motion_bits, pred_sse as f64);
            return InterEval {
                motion,
                merge_idx,
                skip: true,
                luma_levels: Vec::new(),
                luma_recon: preds.luma,
                chroma: chroma_blocks,
                cost,
            };
        }
        // A chroma-only residual (`luma_zero && !chroma_zero`) is coded with
        // cbf_luma = 0 and no luma residual; the transform-tree writer below
        // emits that flag. (When both are zero we returned as skip /
        // rqt_root_cbf = 0 above, so an inter depth-0 CU never reaches the
        // inferred-cbf_luma = 1 case with an all-zero luma block.)
        let cost = lambda.mul_add(4.0 + total_abs as f64 + motion_bits, sse as f64);
        let _ = (xb, nc, sy);
        InterEval {
            motion,
            merge_idx,
            skip: false,
            luma_levels,
            luma_recon,
            chroma: comps,
            cost,
        }
    }

    /// Multi-scale coordinate-descent integer motion search on luma SAD for
    /// one reference list. MVs are in quarter-luma units and multiples of 8
    /// (2 luma samples), so every component prediction is integer-pel.
    fn search_mv(&self, l: usize, x: usize, y: usize, n: usize, starts: &[[i32; 2]]) -> [i32; 2] {
        let mut best = (self.luma_sad_single(l, x, y, n, starts[0]), starts[0]);
        for &mv in starts.iter().skip(1) {
            let sad = self.luma_sad_single(l, x, y, n, mv);
            if sad < best.0 {
                best = (sad, mv);
            }
        }
        // Coarse 8-luma-pixel steps, then 2-pixel steps; 8 neighbours each,
        // up to 6 improving iterations per scale, within +/-128 luma pixels.
        for step_luma in [8i32, 2i32] {
            let step = step_luma * 4;
            for _ in 0..6 {
                let cur = best;
                let mut improved = false;
                for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)] {
                    let mv = [(cur.1[0] + dx * step).clamp(-512, 512), (cur.1[1] + dy * step).clamp(-512, 512)];
                    if mv == cur.1 {
                        continue;
                    }
                    let sad = self.luma_sad_single(l, x, y, n, mv);
                    if sad < best.0 {
                        best = (sad, mv);
                        improved = true;
                    }
                }
                if !improved {
                    break;
                }
            }
        }
        best.1
    }

    /// Choose the best inter candidate for a CU: best two merge candidates by
    /// luma SAD, plus one AMVP motion found by integer search (P: one list;
    /// B: independent L0/L1 searches combined bi-predictively).
    fn choose_inter(&self, x: usize, y: usize, n: usize) -> Option<InterEval> {
        if self.slice_kind == SliceKind::I {
            return None;
        }
        let merge = self.merge_candidates(x, y, n);
        let mut ranked: Vec<(u32, usize)> = merge.iter().enumerate().map(|(i, m)| (self.luma_sad_motion(x, y, n, m), i)).collect();
        ranked.sort_unstable();
        let mut best: Option<InterEval> = None;
        for &(_, i) in ranked.iter().take(2) {
            let ev = self.eval_inter(x, y, n, merge[i], Some(i), 2.0 + i as f64);
            if best.as_ref().is_none_or(|b| ev.cost < b.cost) {
                best = Some(ev);
            }
        }
        let motion = if self.slice_kind == SliceKind::P {
            let mvps = self.amvp_mvps(x, y, n, 0);
            let starts = [[0, 0], mvps[0], mvps[1]];
            let mv = self.search_mv(0, x, y, n, &starts);
            MotionEnc { flags: 1, mv: [mv, [0, 0]] }
        } else {
            let mvps0 = self.amvp_mvps(x, y, n, 0);
            let mvps1 = self.amvp_mvps(x, y, n, 1);
            let s0 = [[0, 0], mvps0[0], mvps0[1]];
            let s1 = [[0, 0], mvps1[0], mvps1[1]];
            let mv0 = self.search_mv(0, x, y, n, &s0);
            let mv1 = self.search_mv(1, x, y, n, &s1);
            MotionEnc { flags: 3, mv: [mv0, mv1] }
        };
        let ev = self.eval_inter(x, y, n, motion, None, 12.0);
        if best.as_ref().is_none_or(|b| ev.cost < b.cost) {
            best = Some(ev);
        }
        best
    }

    /// Encode one leaf CU: try intra (and, in a P/B slice, inter candidates)
    /// and emit the cheaper one.
    fn encode_leaf(&mut self, x: usize, y: usize, log2cb: usize, depth: u8) {
        let n = 1usize << log2cb;
        let mut refs = RefSamples::new();
        let (luma_mode, luma_levels, luma_recon, luma_sse) = self.choose_luma(x, y, n, &mut refs);
        let chroma = self.choose_chroma(x, y, n, luma_mode, &mut refs);
        let lambda = 0.3 * ((self.h.qp as f64 - 12.0) / 3.0).exp2();
        let mut intra_abs: i64 = luma_levels.iter().map(|&l| i64::from(l.abs())).sum();
        if let Some(ch) = &chroma {
            for comp in &ch.comps {
                for blk in comp {
                    intra_abs += blk.levels.iter().map(|&l| i64::from(l.abs())).sum::<i64>();
                }
            }
        }
        let chroma_sse = chroma.as_ref().map_or(0, |c| c.sse);
        let intra_cost = lambda.mul_add(4.0 + intra_abs as f64, (luma_sse + chroma_sse) as f64);
        if self.slice_kind != SliceKind::I {
            if let Some(ev) = self.choose_inter(x, y, n) {
                if ev.cost <= intra_cost {
                    self.emit_inter(x, y, log2cb, depth, &ev);
                    return;
                }
            }
        }
        self.emit_intra(x, y, log2cb, depth, luma_mode, &luma_levels, &luma_recon, chroma);
    }

    /// Emit an intra CU: skip/pred-mode flag when the slice is inter, part
    /// mode at the minimum CU size, intra modes, chroma mode, transform tree
    /// and reconstruction commit.
    #[allow(clippy::too_many_arguments)]
    fn emit_intra(&mut self, x: usize, y: usize, log2cb: usize, depth: u8, luma_mode: u8, luma_levels: &[i32], luma_recon: &[u16], chroma: Option<ChromaChoice>) {
        let n = 1usize << log2cb;
        if self.slice_kind != SliceKind::I {
            let cond_l = x > 0 && self.skip4[(y >> 2) * self.w4 + ((x - 1) >> 2)];
            let cond_a = y > 0 && self.skip4[((y - 1) >> 2) * self.w4 + (x >> 2)];
            self.cab.bin(CTX_CU_SKIP + usize::from(cond_l) + usize::from(cond_a), 0);
            self.cab.bin(CTX_PRED_MODE, 1); // intra
        }
        // 8x8 is MinCbSizeY, so part_mode is coded; larger intra CUs have no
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
            let raw = raw.ok_or_else(|| crate::Error::invalid("encoder: mode not representable as rem_intra_luma_pred_mode")).unwrap_or(0);
            self.cab.bypass_bits(5, u32::from(raw));
        }
        if let Some(ch) = &chroma {
            if ch.icpm == 4 {
                self.cab.bin(CTX_INTRA_CHROMA_PRED_MODE, 0);
            } else {
                self.cab.bin(CTX_INTRA_CHROMA_PRED_MODE, 1);
                self.cab.bypass_bits(2, u32::from(ch.icpm));
            }
        }
        let chroma_sse = chroma.as_ref().map_or(0, |c| c.sse);
        self.sse += chroma_sse;
        self.encode_transform_tree_intra(x, y, log2cb, luma_mode, luma_levels, chroma.as_ref());

        for yy in 0..n {
            for xx in 0..n {
                self.recon[0].data[(y + yy) * self.recon[0].stride + x + xx] = luma_recon[yy * n + xx];
            }
        }
        if let Some(ch) = chroma {
            for (ci, comp) in ch.comps.iter().enumerate() {
                let c = ci + 1;
                for blk in comp {
                    let pl = &mut self.recon[c];
                    for yy in 0..blk.n {
                        pl.data[(blk.y + yy) * pl.stride + blk.x..(blk.y + yy) * pl.stride + blk.x + blk.n].copy_from_slice(&blk.recon[yy * blk.n..(yy + 1) * blk.n]);
                    }
                }
            }
        }
        crate::pic::PicState::fill4(&mut self.depth4, self.w4, x, y, n, n, depth);
        crate::pic::PicState::fill4(&mut self.mode4, self.w4, x, y, n, n, luma_mode);
        crate::pic::PicState::fill4(&mut self.pred4, self.w4, x, y, n, n, 0u8);
        crate::pic::PicState::fill4(&mut self.skip4, self.w4, x, y, n, n, false);
    }

    /// Transform-tree syntax for one intra CU (one TU per CU, depth 0) and
    /// residual coding of luma and every chroma block.
    fn encode_transform_tree_intra(&mut self, x: usize, y: usize, log2cb: usize, luma_mode: u8, luma_levels: &[i32], chroma: Option<&ChromaChoice>) {
        let (_, _, subs) = self.chroma_geo(1 << log2cb);
        let luma_cbf = !luma_levels.iter().all(|&l| l == 0);
        let fmt = self.h.chroma_format_idc;
        if let Some(ch) = &chroma {
            // At depth 0: one cbf per component for 4:2:0/4:4:4, two bits
            // (upper, lower square block) per component for 4:2:2.
            for ci in 0..2 {
                let nz: Vec<bool> = ch.comps[ci].iter().map(|b| !b.levels.iter().all(|&l| l == 0)).collect();
                for &v in nz.iter().take(subs) {
                    self.cab.bin(CTX_CBF_CHROMA, u8::from(v));
                }
            }
        }
        self.cab.bin(CTX_CBF_LUMA + 1, u8::from(luma_cbf));
        if luma_cbf {
            encode_residual_block(&mut self.cab, luma_levels, log2cb, 0, luma_mode, fmt);
        }
        if let Some(ch) = chroma {
            let log2c = if fmt == 1 || fmt == 2 { log2cb - 1 } else { log2cb };
            for (ci, comp) in ch.comps.iter().enumerate() {
                let c_idx = ci + 1;
                for blk in comp {
                    if !blk.levels.iter().all(|&l| l == 0) {
                        encode_residual_block(&mut self.cab, &blk.levels, log2c, c_idx, ch.mode, fmt);
                    }
                }
            }
        }
        let _ = (x, y);
    }

    /// Encode `merge_idx` for `max_num_merge_cand` = 5: one context bin for
    /// zero/nonzero, then truncated unary over the remaining 4 candidates.
    fn write_merge_idx(&mut self, idx: usize) {
        if idx == 0 {
            self.cab.bin(CTX_MERGE_IDX, 0);
        } else {
            self.cab.bin(CTX_MERGE_IDX, 1);
            let k = idx - 1;
            for _ in 0..k {
                self.cab.bypass(1);
            }
            if k < 3 {
                self.cab.bypass(0);
            }
        }
    }

    /// Bypass k-th order Exp-Golomb, matching the decoder's `eg_k`.
    fn write_eg_k(&mut self, k: u32, v: u32) {
        let mut m = 0u32;
        while ((1u32 << (m + 1)) - 1) << k <= v {
            m += 1;
        }
        for _ in 0..m {
            self.cab.bypass(1);
        }
        self.cab.bypass(0);
        let base = ((1u32 << m) - 1) << k;
        let bits = k + m;
        if bits > 0 {
            self.cab.bypass_bits(bits, v - base);
        }
    }

    /// `mvd_coding()` for one list, mirroring the decoder's bin order.
    fn write_mvd(&mut self, mvd: [i32; 2]) {
        let gt0 = [mvd[0] != 0, mvd[1] != 0];
        self.cab.bin(CTX_MVD_GT0, u8::from(gt0[0]));
        self.cab.bin(CTX_MVD_GT0, u8::from(gt0[1]));
        let mut gt1 = [false; 2];
        for c in 0..2 {
            if gt0[c] {
                gt1[c] = mvd[c].abs() > 1;
                self.cab.bin(CTX_MVD_GT1, u8::from(gt1[c]));
            }
        }
        for c in 0..2 {
            if gt0[c] {
                let abs = mvd[c].unsigned_abs();
                if gt1[c] {
                    self.write_eg_k(1, abs - 2);
                }
                self.cab.bypass(u8::from(mvd[c] < 0));
            }
        }
    }

    /// Emit a merge skip or inter CU, including its residual transform tree
    /// (unless it is a merge skip or an AMVP CU with `rqt_root_cbf` = 0), then
    /// commit reconstruction/motion/skip maps.
    fn emit_inter(&mut self, x: usize, y: usize, log2cb: usize, depth: u8, ev: &InterEval) {
        let n = 1usize << log2cb;
        let kind = self.slice_kind;
        let cond_l = x > 0 && self.skip4[(y >> 2) * self.w4 + ((x - 1) >> 2)];
        let cond_a = y > 0 && self.skip4[((y - 1) >> 2) * self.w4 + (x >> 2)];
        let skip_ctx = CTX_CU_SKIP + usize::from(cond_l) + usize::from(cond_a);
        let use_skip = ev.skip && ev.merge_idx.is_some();
        if use_skip {
            self.cab.bin(skip_ctx, 1);
            self.write_merge_idx(ev.merge_idx.unwrap_or(0));
        } else {
            self.cab.bin(skip_ctx, 0);
            self.cab.bin(CTX_PRED_MODE, 0); // inter
            self.cab.bin(CTX_PART_MODE, 1); // 2Nx2N
            match ev.merge_idx {
                Some(idx) => {
                    self.cab.bin(CTX_MERGE_FLAG, 1);
                    self.write_merge_idx(idx);
                }
                None => {
                    self.cab.bin(CTX_MERGE_FLAG, 0);
                    if kind == SliceKind::B {
                        // pred_idc = BI: first context bin 1.
                        self.cab.bin(CTX_INTER_PRED_IDC + depth as usize, 1);
                    }
                    for l in 0..2usize {
                        if ev.motion.flags & (1 << l) == 0 {
                            continue;
                        }
                        let mvps = self.amvp_mvps(x, y, n, l);
                        let target = ev.motion.mv[l];
                        let mut best_flag = 0u32;
                        let mut best_mvd = [target[0] - mvps[0][0], target[1] - mvps[0][1]];
                        let mut best_score = best_mvd[0].unsigned_abs() + best_mvd[1].unsigned_abs();
                        for f in 1..2u32 {
                            let mvd = [target[0] - mvps[f as usize][0], target[1] - mvps[f as usize][1]];
                            let score = mvd[0].unsigned_abs() + mvd[1].unsigned_abs();
                            if score < best_score {
                                best_score = score;
                                best_flag = f;
                                best_mvd = mvd;
                            }
                        }
                        self.write_mvd(best_mvd);
                        self.cab.bin(CTX_MVP_FLAG, best_flag as u8);
                    }
                    if ev.skip {
                        // All-zero residual on the AMVP path: no transform tree.
                        self.cab.bin(CTX_RQT_ROOT_CBF, 0);
                    } else {
                        self.cab.bin(CTX_RQT_ROOT_CBF, 1);
                    }
                }
            }
            if !ev.skip {
                self.encode_transform_tree_inter(x, y, log2cb, &ev.luma_levels, &ev.chroma);
            }
        }
        // Commit reconstruction.
        for yy in 0..n {
            for xx in 0..n {
                self.recon[0].data[(y + yy) * self.recon[0].stride + x + xx] = ev.luma_recon[yy * n + xx];
            }
        }
        if self.chroma {
            for (ci, comp) in ev.chroma.iter().enumerate() {
                let c = ci + 1;
                for blk in comp {
                    let pl = &mut self.recon[c];
                    for yy in 0..blk.n {
                        pl.data[(blk.y + yy) * pl.stride + blk.x..(blk.y + yy) * pl.stride + blk.x + blk.n].copy_from_slice(&blk.recon[yy * blk.n..(yy + 1) * blk.n]);
                    }
                }
            }
        }
        crate::pic::PicState::fill4(&mut self.depth4, self.w4, x, y, n, n, depth);
        crate::pic::PicState::fill4(&mut self.mode4, self.w4, x, y, n, n, 1u8);
        crate::pic::PicState::fill4(&mut self.pred4, self.w4, x, y, n, n, 1u8);
        crate::pic::PicState::fill4(&mut self.mv4, self.w4, x, y, n, n, ev.motion);
        let is_skip = use_skip;
        // PRED_SKIP only for actual skip; PRED_INTER otherwise. The skip
        // context reads this map, so both inter kinds must be distinguished.
        if is_skip {
            crate::pic::PicState::fill4(&mut self.skip4, self.w4, x, y, n, n, true);
        } else {
            crate::pic::PicState::fill4(&mut self.skip4, self.w4, x, y, n, n, false);
        }
    }

    /// Transform-tree and residual syntax for an inter CU at depth 0. The
    /// decoder codes `cbf_chroma` at the root (two bits per component for
    /// 4:2:2), then `cbf_luma` only when some chroma cbf is set; when all
    /// chroma cbf are zero, `cbf_luma` is inferred 1 (and [`Self::eval_inter`]
    /// returns the all-zero case as skip / `rqt_root_cbf = 0` instead).
    /// Inter luma residual scan mode is the decoder's cell default (DC = 1);
    /// inter chroma residual scan mode is always diagonal (0).
    fn encode_transform_tree_inter(&mut self, x: usize, y: usize, log2cb: usize, luma_levels: &[i32], chroma: &[Vec<ChromaBlock>]) {
        let fmt = self.h.chroma_format_idc;
        let (_, _, subs) = self.chroma_geo(1 << log2cb);
        let luma_cbf = !luma_levels.iter().all(|&l| l == 0);
        let mut chroma_any = false;
        if self.chroma {
            for comp in chroma.iter().take(2) {
                for sub in 0..subs {
                    let nz = comp.get(sub).is_some_and(|b| !b.levels.iter().all(|&l| l == 0));
                    chroma_any |= nz;
                    self.cab.bin(CTX_CBF_CHROMA, u8::from(nz));
                }
            }
        }
        if chroma_any {
            // Chroma residual present: cbf_luma is explicit and may be zero
            // for a chroma-only residual.
            self.cab.bin(CTX_CBF_LUMA + 1, u8::from(luma_cbf));
        } else {
            debug_assert!(luma_cbf, "encoder: inferred inter cbf_luma cannot be zero");
        }
        if luma_cbf {
            encode_residual_block(&mut self.cab, luma_levels, log2cb, 0, 1, fmt);
        }
        if self.chroma {
            let log2c = if fmt == 1 || fmt == 2 { log2cb - 1 } else { log2cb };
            // The decoder selects scanIdx = 0 (diagonal) for every inter CU
            // residual block (`scan_idx` is only mode-derived when cu_intra),
            // so pass a mode that maps to diagonal scan 0 for all components.
            let cmode = 0u8;
            for (ci, comp) in chroma.iter().enumerate().take(2) {
                for blk in comp {
                    if !blk.levels.iter().all(|&l| l == 0) {
                        encode_residual_block(&mut self.cab, &blk.levels, log2c, ci + 1, cmode, fmt);
                    }
                }
            }
        }
        let _ = (x, y);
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
            self.encode_leaf(x0, y0, log2cb, depth);
            Ok(())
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
    encode_picture(
        h,
        src,
        recon,
        SliceSpec {
            kind: SliceKind::I,
            poc: 0,
            past: None,
            future: None,
        },
    )
}

/// Encode one picture (I, P or B) and return its complete NAL unit. `spec`
/// supplies the slice kind, GOP-local POC and up to one past / future
/// reconstructed reference picture with its POC.
pub(crate) fn encode_picture(h: &EncoderHeaders, src: &[Plane; 3], recon: &mut [Plane; 3], spec: SliceSpec<'_>) -> crate::Result<Vec<u8>> {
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
    let (past_planes, past_poc) = match spec.past {
        Some((p, poc)) => (Some(p), poc),
        None => (None, 0),
    };
    let (future_planes, future_poc) = match spec.future {
        Some((p, poc)) => (Some(p), poc),
        None => (None, 0),
    };
    let kind = spec.kind;
    let poc = spec.poc;
    let mut pic = Pic {
        h,
        src,
        recon,
        cab: CabacEncoder::new(Contexts::init(
            match kind {
                SliceKind::I => 0,
                SliceKind::P => 1,
                SliceKind::B => 2,
            },
            h.qp,
        )),
        w,
        hgt,
        w4,
        ctb_w: w.div_ceil(CTU_SIZE),
        depth4: vec![0u8; w4 * h4],
        mode4: vec![1u8; w4 * h4],
        skip4: vec![false; w4 * h4],
        slice_kind: kind,
        pred4: vec![0u8; w4 * h4],
        mv4: vec![MotionEnc::default(); w4 * h4],
        ref_past: past_planes,
        ref_future: future_planes,
        qp_dequant_y: qp_y,
        qp_dequant_c: qp_c,
        bd_y: h.bit_depth_luma,
        bd_c: h.bit_depth_chroma,
        sse: 0,
        chroma: h.chroma_format_idc != 0,
    };
    pic.encode_slice()?;
    let cab_bytes = pic.cab.finish();
    let hdr = match kind {
        SliceKind::I => headers::idr_slice_header(h, 0),
        SliceKind::P => {
            debug_assert!(past_planes.is_some());
            headers::inter_slice_header(h, kind, (poc & 0xff) as u32, (poc - past_poc).max(1) as u32, 0)
        }
        SliceKind::B => {
            debug_assert!(past_planes.is_some() && future_planes.is_some());
            headers::inter_slice_header(h, kind, (poc & 0xff) as u32, (poc - past_poc).max(1) as u32, (future_poc - poc).max(1) as u32)
        }
    };
    let mut payload = Vec::with_capacity(hdr.len() + cab_bytes.len());
    payload.extend_from_slice(&hdr);
    payload.extend_from_slice(&cab_bytes);
    let mut nal = Vec::with_capacity(2 + payload.len() + payload.len() / 64);
    nal.extend_from_slice(&headers::slice_nal_header(kind));
    crate::nal::escape_into(&payload, &mut nal);
    Ok(nal)
}

#[cfg(test)]
mod recon_tests {
    use super::*;
    use crate::encoder::EncoderHeaders;
    use crate::frame::Plane;

    fn hdr(w: usize, h: usize, fmt: u8, bd: u8, qp: i32) -> EncoderHeaders {
        EncoderHeaders {
            width: w,
            height: h,
            coded_width: w.div_ceil(8) * 8,
            coded_height: h.div_ceil(8) * 8,
            chroma_format_idc: fmt,
            bit_depth_luma: bd,
            bit_depth_chroma: bd,
            qp,
            fps_num: 30,
            fps_den: 1,
            inter_coding: false,
            max_num_reorder_pics: 0,
            max_dec_pic_buffering_minus1: 1,
        }
    }

    fn pattern(w: usize, h: usize, fmt: u8, bd: u8, seed: usize) -> [Plane; 3] {
        let max = (1u32 << bd) - 1;
        let (cw, ch) = match fmt {
            0 => (0, 0),
            1 => (w / 2, h / 2),
            2 => (w / 2, h),
            _ => (w, h),
        };
        let mut ps = [Plane::new(w, h), Plane::new(cw, ch), Plane::new(cw, ch)];
        for (c, pl) in ps.iter_mut().enumerate() {
            for y in 0..pl.height {
                for x in 0..pl.width {
                    let v = ((3 * x + 5 * y + 13 * seed + 37 * c) as u32 * max / 255 + ((x * 7 + y * 3 + c * 11) % 23) as u32 * 3) % (max + 1);
                    pl.data[y * pl.stride + x] = v as u16;
                }
            }
        }
        ps
    }

    fn check(fmt: u8, bd: u8, w: usize, h: usize) {
        let h = hdr(w, h, fmt, bd, 26);
        let cw = h.coded_width;
        let ch = h.coded_height;
        let src = pattern(cw, ch, fmt, bd, 1);
        let mut recon = [Plane::new(cw, ch), Plane::new(0, 0), Plane::new(0, 0)];
        let (ccw, cch) = match fmt {
            0 => (0, 0),
            1 => (cw / 2, ch / 2),
            2 => (cw / 2, ch),
            _ => (cw, ch),
        };
        recon[1] = Plane::new(ccw, cch);
        recon[2] = Plane::new(ccw, cch);
        let nal = encode_idr_picture(&h, &src, &mut recon).expect("encode");
        let mut stream = Vec::new();
        for p in [headers::vps_nal(&h), headers::sps_nal(&h), headers::pps_nal(&h)] {
            stream.extend_from_slice(&[0, 0, 0, 1]);
            stream.extend_from_slice(&p);
        }
        stream.extend_from_slice(&[0, 0, 0, 1]);
        stream.extend_from_slice(&nal);
        let mut dec = crate::Decoder::new();
        dec.verify_sei = false;
        dec.push_annexb(&stream, None).unwrap();
        dec.flush();
        let f = dec.next_frame().expect("decoded frame");
        let pic = &f.picture;
        // Compare every coded sample of each plane.
        for c in 0..3 {
            if c > 0 && fmt == 0 {
                continue;
            }
            for y in 0..ch {
                for x in 0..cw {
                    let (pw, ph) = if c == 0 { (cw, ch) } else { (ccw, cch) };
                    if y >= ph || x >= pw {
                        continue;
                    }
                    let a = recon[c].data[y * recon[c].stride + x];
                    let b = pic.planes[c].data[y * pic.planes[c].stride + x];
                    assert_eq!(a, b, "recon mismatch fmt={fmt} bd={bd} at c={c} ({x},{y})");
                }
            }
        }
    }

    fn check_inter(fmt: u8, bd: u8, bframes: u32) {
        let h = EncoderHeaders {
            inter_coding: true,
            max_num_reorder_pics: bframes,
            max_dec_pic_buffering_minus1: if bframes == 0 { 1 } else { bframes + 1 },
            ..hdr(64, 48, fmt, bd, 26)
        };
        let (cw, ch) = (h.coded_width, h.coded_height);
        let (ccw, cch) = match fmt {
            0 => (0, 0),
            1 => (cw / 2, ch / 2),
            2 => (cw / 2, ch),
            _ => (cw, ch),
        };
        let len = 7usize;
        let mut srcs: Vec<[Plane; 3]> = Vec::new();
        for f in 0..len {
            let mut ps = pattern(cw, ch, fmt, bd, f + 1);
            // Shift luma/chroma horizontally by 2*f pixels so inter has real motion.
            for pl in &mut ps {
                let orig = pl.data.clone();
                for y in 0..pl.height {
                    for x in 0..pl.width {
                        let sx = (x + 2 * f) % pl.width;
                        pl.data[y * pl.stride + x] = orig[y * pl.stride + sx];
                    }
                }
            }
            srcs.push(ps);
        }
        let mut jobs: Vec<(usize, SliceKind, Option<usize>, Option<usize>)> = vec![(0, SliceKind::I, None, None)];
        if bframes == 0 {
            for i in 1..len {
                jobs.push((i, SliceKind::P, Some(i - 1), None));
            }
        } else {
            let stride = bframes as usize + 1;
            let mut anchor = 0usize;
            while anchor + stride < len {
                let next = anchor + stride;
                jobs.push((next, SliceKind::P, Some(anchor), None));
                for k in 1..stride {
                    jobs.push((anchor + k, SliceKind::B, Some(anchor), Some(next)));
                }
                anchor = next;
            }
            let mut prev = anchor;
            for i in anchor + 1..len {
                jobs.push((i, SliceKind::P, Some(prev), None));
                prev = i;
            }
        }
        let mut dpb: Vec<(i32, [Plane; 3])> = Vec::new();
        let mut recon_by_poc: Vec<Option<[Plane; 3]>> = vec![None; len];
        let mut stream = Vec::new();
        for p in [headers::vps_nal(&h), headers::sps_nal(&h), headers::pps_nal(&h)] {
            stream.extend_from_slice(&[0, 0, 0, 1]);
            stream.extend_from_slice(&p);
        }
        for &(display, kind, past, future) in &jobs {
            let mut recon = [Plane::new(cw, ch), Plane::new(ccw, cch), Plane::new(ccw, cch)];
            let p = past.map(|i| (&dpb.iter().find(|(q, _)| *q == i as i32).unwrap().1, i as i32));
            let f = future.map(|i| (&dpb.iter().find(|(q, _)| *q == i as i32).unwrap().1, i as i32));
            let nal = encode_picture(
                &h,
                &srcs[display],
                &mut recon,
                SliceSpec {
                    kind,
                    poc: display as i32,
                    past: p,
                    future: f,
                },
            )
            .expect("encode inter");
            stream.extend_from_slice(&[0, 0, 0, 1]);
            stream.extend_from_slice(&nal);
            if jobs.iter().any(|j| j.2 == Some(display) || j.3 == Some(display)) {
                dpb.push((display as i32, recon.clone()));
            }
            recon_by_poc[display] = Some(recon);
        }
        let mut dec = crate::Decoder::new();
        dec.verify_sei = false;
        dec.push_annexb(&stream, None).unwrap();
        dec.flush();
        let mut got = 0usize;
        while let Ok(frame) = dec.next_frame() {
            let poc = frame.poc as usize;
            let recon = recon_by_poc[poc].as_ref().expect("recon for poc");
            for c in 0..3 {
                if c > 0 && fmt == 0 {
                    continue;
                }
                let (pw, ph) = if c == 0 { (cw, ch) } else { (ccw, cch) };
                for y in 0..ph {
                    for x in 0..pw {
                        let a = recon[c].data[y * recon[c].stride + x];
                        let b = frame.picture.planes[c].data[y * frame.picture.planes[c].stride + x];
                        assert_eq!(a, b, "inter recon mismatch fmt={fmt} bd={bd} b={bframes} poc={poc} c={c} ({x},{y})");
                    }
                }
            }
            got += 1;
        }
        assert_eq!(got, len, "all pictures decoded fmt={fmt} bd={bd} b={bframes}");
    }

    #[test]
    fn encoder_inter_recon_matches_decoder() {
        check_inter(1, 8, 0);
        check_inter(1, 8, 2);
        check_inter(2, 10, 0);
        check_inter(3, 8, 2);
        check_inter(0, 8, 1);
    }

    #[test]
    fn encoder_recon_matches_decoder() {
        check(1, 8, 64, 48);
        check(1, 10, 64, 48);
        check(3, 8, 33, 17);
        check(3, 12, 48, 32);
        check(2, 8, 64, 48);
        check(2, 10, 33, 17);
        check(0, 8, 33, 17);
    }
}
