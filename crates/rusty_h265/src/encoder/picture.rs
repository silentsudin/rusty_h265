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
use super::mc_enc::{self, McMotion, McWeights};
use super::residual_enc::encode_residual_block;
use super::EncoderHeaders;
use crate::cabac::{
    Contexts, CTX_CBF_CHROMA, CTX_CBF_LUMA, CTX_CU_SKIP, CTX_INTER_PRED_IDC, CTX_INTRA_CHROMA_PRED_MODE, CTX_MERGE_FLAG, CTX_MERGE_IDX, CTX_MVD_GT0, CTX_MVD_GT1, CTX_MVP_FLAG, CTX_PART_MODE,
    CTX_PRED_MODE, CTX_PREV_INTRA_LUMA_PRED, CTX_REF_IDX, CTX_RQT_ROOT_CBF, CTX_SPLIT_CU,
};
use crate::frame::Plane;
use crate::intra::{self, PredFilters, RefSamples};
use crate::itx::{self, TransformKind};
use crate::pic::{Motion, SaoParams};
use crate::slice::{PredWeightTable, WeightEntry};
use crate::tables::{chroma_qp, DCT32, DST4, INTRA_MODE_422, LEVEL_SCALE};
use rusty_h265_accel as accel;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

const CTU_LOG2: usize = 5;
const CTU_SIZE: usize = 1 << CTU_LOG2;
const MIN_CB_LOG2: usize = 3;
const MIN_CB_SIZE: usize = 1 << MIN_CB_LOG2;

/// Everything the picture's syntax needs to know about the stream.
/// One leaf coding unit's chosen representation, recorded during the first
/// pass of a two-pass encode and replayed in the second (SAO syntax) pass.
/// Replaying skips all mode search, motion search and transform/quantise
/// work; only CABAC syntax, residual coding and reconstruction copies remain.
#[derive(Clone)]
enum CachedLeaf {
    Intra {
        luma_mode: u8,
        luma_levels: Vec<i32>,
        luma_recon: Vec<u16>,
        chroma: Option<ChromaChoice>,
    },
    NxN(NxNBest),
    Inter(InterEval),
}

/// Sampled mean absolute luma gradient. Synthetic high-detail content
/// (fractal/detail-heavy frames) sits well above ordinary motion clips and
/// selects the thorough inter profile.
fn luma_activity(src: &Plane, bit_depth: u8) -> f64 {
    let w = src.width;
    let h = src.height;
    let mut sum = 0u64;
    let mut n = 0u64;
    let step = 4usize;
    let mut y = 0usize;
    while y + step < h {
        let row = y * src.stride;
        let mut x = 0usize;
        while x + step + 2 < w {
            let a = i32::from(src.data[row + x]);
            let b = i32::from(src.data[row + x + step]);
            let c = i32::from(src.data[row + x + 1]);
            let d = i32::from(src.data[row + x + 2]);
            sum += (a - b).unsigned_abs() as u64 + (c - d).unsigned_abs() as u64;
            n += 2;
            x += step;
        }
        y += step;
    }
    if n == 0 {
        return 0.0;
    }
    let scale = f64::from(1u32 << bit_depth.saturating_sub(8));
    sum as f64 / n as f64 / scale
}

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
    /// High-detail frame: use thorough inter search, skip intra trials in
    /// inter leaves and allow broader candidate/ref evaluation.
    high_detail: bool,
    /// Per-4x4 flag: this cell's CU is inter (inter or skip).
    pred4: Vec<u8>,
    /// Per-4x4 motion of inter CUs.
    mv4: Vec<MotionEnc>,
    /// Per-4x4 luma coded-block flag (for deblocking boundary strength).
    nz4: Vec<u8>,
    /// Per-4x4 leaf-CU id (a CU/TU boundary exists where adjacent ids differ).
    cu_id4: Vec<u32>,
    next_cu_id: u32,
    /// Global luma origin and full coded picture size (for collocated TMVP
    /// coordinates when encoding one tile locally).
    gx0: usize,
    gy0: usize,
    gw: usize,
    gh: usize,
    /// Active reference picture lists (reconstructed + filtered pictures).
    refs_l0: &'a [&'a RefPic],
    refs_l1: &'a [&'a RefPic],
    /// Explicit weighted-prediction table for this slice, if enabled.
    weights: Option<PredWeightTable>,
    /// Collocated picture used for temporal MVP, if enabled.
    collocated: Option<&'a RefPic>,
    collocated_from_l0: bool,
    no_backward_pred: bool,
    /// Current picture POC (for temporal MV scaling).
    poc: i32,
    /// QP passed to `itx::dequant` for luma / chroma (slice QP plus the
    /// bit-depth offset, exactly what the decoder derives).
    qp_dequant_y: i32,
    qp_dequant_c: i32,
    bd_y: u8,
    bd_c: u8,
    /// Selected per-CTB SAO parameters (raster CTB index in the full picture)
    /// during the SAO-enabled encoding pass.
    sao: Option<&'a [[SaoParams; 3]]>,
    /// Raster-indexed tile id of every full-picture CTB (SAO merge context).
    tile_id: &'a [u32],
    /// Raster-indexed slice address of every full-picture CTB.
    slice_addr: &'a [i32],
    /// SSIM-free SSE accumulator kept for tests/diagnostics.
    sse: u64,
    chroma: bool,
    /// Second-pass replay of the first pass's leaf decisions, if supplied.
    replay: Option<&'a [CachedLeaf]>,
    replay_idx: usize,
    /// First-pass recording of leaf decisions for the SAO second pass.
    record: bool,
    cache: Vec<CachedLeaf>,
}

/// Best luma trial: `(rd_cost, mode, levels, reconstructed_block, sse)`.
type LumaBest = (f64, u8, Vec<i32>, Vec<u16>, u64);

/// One chroma transform block (square) and its reconstruction.
#[derive(Clone)]
struct ChromaBlock {
    x: usize,
    y: usize,
    n: usize,
    levels: Vec<i32>,
    recon: Vec<u16>,
}

/// Chosen chroma prediction for a CU. `comps[0]` is Cb, `comps[1]` is Cr;
/// each holds one block for 4:2:0/4:4:4 and two (upper, lower) for 4:2:2.
#[derive(Clone)]
struct ChromaChoice {
    icpm: u8,
    mode: u8,
    comps: Vec<Vec<ChromaBlock>>,
    sse: u64,
}

/// Chosen `NxN` (four 4x4 luma prediction blocks) intra coding of one 8x8 CU.
/// The transform tree splits into four 4x4 luma TUs (DST-VII) and, for
/// 4:2:0, one 4x4 chroma TU per component coded with the fourth luma TU.
#[derive(Clone)]
struct NxNBest {
    modes: [u8; 4],
    mpm: [[u8; 3]; 4],
    mpm_idx: [Option<u8>; 4],
    luma_levels: Vec<Vec<i32>>,
    luma_recon: Vec<Vec<u16>>,
    chroma: Option<ChromaChoice>,
    cost: f64,
}

/// One inter prediction block's motion: which lists are used, quarter-luma
/// motion vectors (sub-pel allowed), and reference indices within the slice's
/// active lists.
type MotionEnc = McMotion;

fn same_motion(a: &MotionEnc, b: &MotionEnc) -> bool {
    if a.flags != b.flags {
        return false;
    }
    for l in 0..2usize {
        if a.flags & (1 << l) != 0 && (a.mv[l] != b.mv[l] || a.ref_idx[l] != b.ref_idx[l]) {
            return false;
        }
    }
    true
}

/// A chroma prediction block produced by motion compensation.
/// Motion-compensated prediction for all components of a CU. Chroma tuples
/// are (x, y, n, samples) in local chroma-plane coordinates.
struct PredSet {
    luma: Vec<u16>,
    cb: Vec<(usize, usize, usize, Vec<u16>)>,
    cr: Vec<(usize, usize, usize, Vec<u16>)>,
}

impl PredSet {
    fn empty() -> Self {
        Self {
            luma: Vec::new(),
            cb: Vec::new(),
            cr: Vec::new(),
        }
    }
}

/// One decoded reference picture: its filtered reconstruction, POC, and the
/// 16x16 collocated motion field used by temporal MVP.
#[derive(Clone)]
pub(crate) struct RefPic {
    pub planes: [Plane; 3],
    pub poc: i32,
    /// Motion of the top-left 4x4 of each 16x16 block (section 8.5.3.2.9).
    pub motion16: Vec<Motion>,
    pub motion16_w: usize,
}

impl RefPic {
    pub(crate) fn new(planes: [Plane; 3], poc: i32, field: MotionField) -> Self {
        Self {
            planes,
            poc,
            motion16: field.data,
            motion16_w: field.w16,
        }
    }
}

/// Per-picture 16x16 motion field exported by the encoder for later pictures'
/// temporal MVP candidates.
#[derive(Clone, Default)]
pub(crate) struct MotionField {
    pub w16: usize,
    pub h16: usize,
    pub data: Vec<Motion>,
}

/// Reference and POC description for one picture to encode.
#[derive(Clone, Copy)]
pub(crate) struct SliceSpec<'a> {
    pub kind: SliceKind,
    pub poc: i32,
    /// Active L0 list (for P: past anchors; for B: past anchors), nearest first.
    pub l0: &'a [&'a RefPic],
    /// Active L1 list (B only: future anchors), nearest first.
    pub l1: &'a [&'a RefPic],
    /// Every reference picture that must remain marked in the decoder's DPB
    /// after this picture (active references plus any held for later jobs).
    pub live: &'a [&'a RefPic],
    /// Collocated picture selection for temporal MVP.
    pub collocated_from_l0: bool,
    pub collocated_ref_idx: u8,
    /// Optional explicit weight table; when `None` and weighted prediction is
    /// enabled, the encoder estimates one from source and references.
    pub weights: Option<&'a PredWeightTable>,
}

impl SliceSpec<'_> {
    pub(crate) fn intra(poc: i32) -> Self {
        Self {
            kind: SliceKind::I,
            poc,
            l0: &[],
            l1: &[],
            live: &[],
            collocated_from_l0: true,
            collocated_ref_idx: 0,
            weights: None,
        }
    }
}

/// Result of evaluating one inter CU candidate (merge or AMVP motion).
#[derive(Clone)]
struct InterEval {
    motion: MotionEnc,
    merge_idx: Option<usize>,
    skip: bool,
    luma_levels: Vec<i32>,
    luma_recon: Vec<u16>,
    chroma: Vec<Vec<ChromaBlock>>,
    cost: f64,
}

impl InterEval {
    fn empty() -> Self {
        Self {
            motion: MotionEnc::default(),
            merge_idx: None,
            skip: false,
            luma_levels: Vec::new(),
            luma_recon: Vec::new(),
            chroma: Vec::new(),
            cost: f64::INFINITY,
        }
    }
}

/// Combined bi-predictive merge candidate index tables (same as the
/// decoder's §8.5.3.2.3 tables; the in-order pair list is a fixed spec
/// constant, only the first 12 positions are ever used with max 5 candidates).
const MERGE_L0: [usize; 12] = [0, 1, 0, 2, 1, 2, 0, 3, 1, 3, 2, 3];
const MERGE_L1: [usize; 12] = [1, 0, 2, 0, 2, 1, 3, 0, 3, 1, 3, 2];

/// §8.5.3.2.7 / 8.5.3.2.8 motion-vector scaling by POC distances, matching
/// `ctu::inter::scale_mv`.
fn scale_mv(mv: [i32; 2], td: i32, tb: i32) -> [i32; 2] {
    let td = td.clamp(-128, 127);
    let tb = tb.clamp(-128, 127);
    if td == 0 {
        return mv;
    }
    let tx = (16384 + (td.abs() >> 1)) / td;
    let dsf = ((tb * tx + 32) >> 6).clamp(-4096, 4095);
    let s = |v: i32| -> i32 {
        let p = dsf * v;
        let r = (p.abs() + 127) >> 8;
        (if p < 0 { -r } else { r }).clamp(-32768, 32767)
    };
    [s(mv[0]), s(mv[1])]
}

#[inline]
fn round_div(num: i64, den: i64) -> i64 {
    debug_assert!(den > 0);
    if num >= 0 {
        (num + den / 2) / den
    } else {
        -((-num + den / 2) / den)
    }
}

/// 1-D forward transform `out[k] = sum_j DCT32[k*step][j] * x[j]`, exact and
/// invertible against the decoder's `itx` two-pass inverse transform.
/// `DCT32` entries are at most 90 in magnitude and residuals are at most
/// 12-bit, so every intermediate sum fits comfortably in `i32`; using 32-bit
/// arithmetic here halves the scratch footprint and lets the compiler use
/// wider SIMD lanes.
#[inline(always)]
fn forward_dct_1d_1(x: &[i32], out: &mut [i32]) {
    out[0] = x[0].wrapping_mul(i32::from(DCT32[0][0]));
}

#[inline(always)]
fn forward_dct_1d_2(x: &[i32], out: &mut [i32]) {
    let sym = x[0].wrapping_add(x[1]);
    let anti = x[0].wrapping_sub(x[1]);
    out[0] = sym.wrapping_mul(i32::from(DCT32[0][0]));
    out[1] = anti.wrapping_mul(i32::from(DCT32[16][0]));
}

/// Fixed-size forward DCT recursion: the transform length is a constant at
/// every level, so the scratch arrays have exactly `n/2` entries and LLVM
/// unrolls the butterflies and cosine contractions. The previous dynamic
/// recursion zeroed 16-entry scratch arrays at every level and stayed a
/// top-three inter-encode hotspot.
macro_rules! forward_dct_1d_fixed {
    ($name:ident, $half:ident, $n:expr, $step:expr) => {
        #[inline(always)]
        fn $name(x: &[i32], out: &mut [i32]) {
            let h = $n / 2;
            let mut sym = [0i32; $n / 2];
            let mut anti = [0i32; $n / 2];
            for j in 0..h {
                let a = x[j];
                let b = x[$n - 1 - j];
                sym[j] = a.wrapping_add(b);
                anti[j] = a.wrapping_sub(b);
            }
            let mut even = [0i32; $n / 2];
            $half(&sym[..h], &mut even[..h]);
            for m in 0..h {
                out[2 * m] = even[m];
            }
            for m in 0..h {
                let row = &DCT32[(2 * m + 1) * $step];
                let mut sum = 0i32;
                for j in 0..h {
                    sum = sum.wrapping_add(i32::from(row[j]).wrapping_mul(anti[j]));
                }
                out[2 * m + 1] = sum;
            }
        }
    };
}

// The row stride into DCT32 is fixed for each transform length (32 / N), so
// pass it as a literal: the row addresses and inner products then constant
// fold and unroll inside every specialised transform.
forward_dct_1d_fixed!(forward_dct_1d_4, forward_dct_1d_2, 4, 8);
forward_dct_1d_fixed!(forward_dct_1d_8, forward_dct_1d_4, 8, 4);
forward_dct_1d_fixed!(forward_dct_1d_16, forward_dct_1d_8, 16, 2);
forward_dct_1d_fixed!(forward_dct_1d_32, forward_dct_1d_16, 32, 1);

#[inline(always)]
fn forward_dct_1d(x: &[i32], out: &mut [i32], n: usize) {
    match n {
        1 => forward_dct_1d_1(x, out),
        2 => forward_dct_1d_2(x, out),
        4 => forward_dct_1d_4(x, out),
        8 => forward_dct_1d_8(x, out),
        16 => forward_dct_1d_16(x, out),
        32 => forward_dct_1d_32(x, out),
        _ => unreachable!("DCT size must be a power of two up to 32"),
    }
}

/// Unrolled 4-point Walsh-Hadamard butterfly (`v` in natural order).
#[inline(always)]
fn fwht4(v: [i32; 4]) -> [i32; 4] {
    let a0 = v[0].wrapping_add(v[1]);
    let a1 = v[0].wrapping_sub(v[1]);
    let a2 = v[2].wrapping_add(v[3]);
    let a3 = v[2].wrapping_sub(v[3]);
    [a0.wrapping_add(a2), a1.wrapping_add(a3), a0.wrapping_sub(a2), a1.wrapping_sub(a3)]
}

/// Unrolled 8-point Walsh-Hadamard butterfly.
#[inline(always)]
fn fwht8(v: [i32; 8]) -> [i32; 8] {
    let (a0, a1, a2, a3, a4, a5, a6, a7) = (v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
    let b0 = a0.wrapping_add(a1);
    let b1 = a0.wrapping_sub(a1);
    let b2 = a2.wrapping_add(a3);
    let b3 = a2.wrapping_sub(a3);
    let b4 = a4.wrapping_add(a5);
    let b5 = a4.wrapping_sub(a5);
    let b6 = a6.wrapping_add(a7);
    let b7 = a6.wrapping_sub(a7);
    let c0 = b0.wrapping_add(b2);
    let c1 = b1.wrapping_add(b3);
    let c2 = b0.wrapping_sub(b2);
    let c3 = b1.wrapping_sub(b3);
    let c4 = b4.wrapping_add(b6);
    let c5 = b5.wrapping_add(b7);
    let c6 = b4.wrapping_sub(b6);
    let c7 = b5.wrapping_sub(b7);
    [
        c0.wrapping_add(c4),
        c2.wrapping_add(c6),
        c1.wrapping_add(c5),
        c3.wrapping_add(c7),
        c0.wrapping_sub(c4),
        c2.wrapping_sub(c6),
        c1.wrapping_sub(c5),
        c3.wrapping_sub(c7),
    ]
}

/// 4x4 SATD over a stack residual block (rows and columns are transformed
/// in place; the final absolute sum does not depend on the butterfly's
/// within-pair output permutation).
#[inline(always)]
fn satd4(res: &[i32; 16]) -> u32 {
    let r0 = fwht4([res[0], res[1], res[2], res[3]]);
    let r1 = fwht4([res[4], res[5], res[6], res[7]]);
    let r2 = fwht4([res[8], res[9], res[10], res[11]]);
    let r3 = fwht4([res[12], res[13], res[14], res[15]]);
    let mut sum = 0u32;
    for x in 0..4 {
        let c = fwht4([r0[x], r1[x], r2[x], r3[x]]);
        for v in c {
            sum = sum.wrapping_add(v.unsigned_abs());
        }
    }
    sum
}

/// 8x8 SATD over a stack residual block.
#[inline(always)]
fn satd8(res: &[i32; 64]) -> u32 {
    let mut m = [[0i32; 8]; 8];
    for y in 0..8 {
        let row = fwht8([
            res[y * 8],
            res[y * 8 + 1],
            res[y * 8 + 2],
            res[y * 8 + 3],
            res[y * 8 + 4],
            res[y * 8 + 5],
            res[y * 8 + 6],
            res[y * 8 + 7],
        ]);
        m[y] = row;
    }
    let mut sum = 0u32;
    for x in 0..8 {
        let c = fwht8([m[0][x], m[1][x], m[2][x], m[3][x], m[4][x], m[5][x], m[6][x], m[7][x]]);
        for v in c {
            sum = sum.wrapping_add(v.unsigned_abs());
        }
    }
    sum
}

fn enc_lambda(qp: i32) -> f64 {
    0.3 * ((qp as f64 - 12.0) / 3.0).exp2()
}

/// Quantisation rounding offset in permille of the quantiser step. 400 leaves
/// a small deadzone around zero (vs 500 = nearest); tuned with the intra
/// lambda scale on the encoder-vs-x265 harness.
const QUANT_OFFSET_PERMILLE: i64 = 400;

/// Intra mode decisions use a slightly steeper lambda than inter; tuned on
/// the mandelbrot all-intra curve and neutral on testsrc2.
const INTRA_LAMBDA_SCALE: f64 = 1.5;

/// Mean sampled luma gradient above which a frame selects the thorough
/// high-detail inter profile (full search, no intra trials in inter leaves,
/// up to five full RD candidates and four references).
const HIGH_DETAIL_ACTIVITY: f64 = 2.0;

/// Partition-activity threshold scale for the quadtree heuristic.
const SPLIT_SCALE: f64 = 0.6;

/// Luma/chroma RD trial counts for the 4x4 `NxN` search. All-intra keeps a
/// longer shortlist (quality-sensitive); P/B leaves rarely select `NxN` and
/// use a shorter one to keep the inter search cheap.
const NXN_TRIALS_INTRA: usize = 8;
const NXN_TRIALS_INTER: usize = 4;

/// Mean absolute quantised residual level per pixel below which an inter CU
/// skips the intra search. Inter prediction with a small residual almost
/// never loses to intra, and avoiding the intra NxN/mode search on those CUs
/// was one of the largest encoder speed levers (~2x on P/B).
const INTRA_SKIP_LEVELS_PER_PIXEL: f64 = 0.15;

/// Skip AMVP motion search when the best merge candidate's mean luma SAD per
/// pixel is at most this. Merge is then almost always good enough, and the
/// saved search was the dominant remaining cost on P/B.
const ME_SKIP_SAD_PER_PIXEL: f64 = 0.5;

/// Pixel subsampling factor for the coarse integer-pel motion-search stages
/// (2 = every second row and column; fine stages always use full pixels).
const ME_COARSE_SUBSAMPLE: usize = 2;

/// Multi-scale coordinate-descent motion-search steps, in quarter-luma units
/// (32 = 8 luma pixels, 8 = 2 luma pixels, 2 = half-luma). The quarter-pel
/// step was measured not to change any chosen motion on the benchmark clips
/// after merge-skip pruning, so it is omitted.
const ME_STEPS: [i32; 3] = [32, 8, 2];

/// Number of full RD inter candidates evaluated after approximate ranking.
const INTER_TOP: usize = 3;

impl Pic<'_> {
    /// RD lambda for this picture's mode decisions. Intra frames use a
    /// slightly steeper lambda (tuned on mandelbrot all-intra); inter frames
    /// keep the base value.
    fn lambda(&self) -> f64 {
        let base = enc_lambda(self.h.qp);
        if self.slice_kind == SliceKind::I {
            base * INTRA_LAMBDA_SCALE
        } else {
            base
        }
    }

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
        let (w, h) = (plane.width, plane.height);
        let bl_count = if a_bl { n.min(h.saturating_sub(yb + n)) } else { 0 };
        let tr_count = if a_tr { n.min(w.saturating_sub(xb + n)) } else { 0 };
        debug_assert!(xb + n <= w && yb + n <= h);
        if a_left {
            let stride = plane.stride;
            let mut row = yb * stride + xb - 1;
            for dst in &mut refs.left[..n] {
                *dst = plane.data[row];
                row += stride;
            }
            for dst in &mut refs.left[n..n + bl_count] {
                *dst = plane.data[row];
                row += stride;
            }
        }
        if a_top {
            let tr = (yb - 1) * plane.stride + xb;
            refs.top[..n].copy_from_slice(&plane.data[tr..tr + n]);
        }
        if tr_count > 0 {
            let tr = (yb - 1) * plane.stride + xb + n;
            refs.top[n..n + tr_count].copy_from_slice(&plane.data[tr..tr + tr_count]);
        }
        if a_corner {
            refs.corner = plane.data[(yb - 1) * plane.stride + xb - 1];
        }
        let all_avail = a_left && a_corner && a_top && bl_count == n && tr_count == n;
        if !all_avail {
            // `gather_refs` is called once per intra mode trial, and in normal
            // picture interiors the below-left group is unavailable because it
            // is later in z-scan order. The span form fills the five reference
            // groups with slice fills instead of walking and flagging every
            // sample; `intra::predict` only reads the final values.
            refs.substitute_spans(n, bit_depth, a_left, bl_count, a_corner, a_top, tr_count);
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
    ///
    /// The 1-D forward transform uses the transpose of the decoder's partial
    /// butterfly. Rows of the DCT matrix are symmetric about the midpoint, so
    /// the even outputs need only the symmetric input sums and recurse into
    /// the next smaller DCT, while the odd outputs use the antisymmetric sums.
    /// This is exact integer arithmetic (i64 accumulators) and produces the
    /// same coefficients as the dense `T r T^T` product, with ~3x fewer
    /// multiplies.
    fn forward_quant<const N: usize>(res: &[i32], q_dequant: i32, kind: TransformKind, tmp: &mut [i32], levels: &mut [i32]) -> (usize, usize) {
        let mut nz_w = 0usize;
        let mut nz_h = 0usize;
        if kind == TransformKind::Dst {
            debug_assert_eq!(N, 4, "only the 4x4 intra luma transform uses DST");
            let scale = i64::from(LEVEL_SCALE[(q_dequant.rem_euclid(6)) as usize]) << (q_dequant / 6);
            let mut norms = [0i64; 4];
            for k in 0..4 {
                norms[k] = (0..4).map(|j| i64::from(DST4[k][j]) * i64::from(DST4[k][j])).sum();
            }
            // tmp[k][x] = sum_y DST[k][y] * r[y][x]. DST4 entries are at most
            // 84 and 12-bit residuals are at most 4095, so the two 4x4 sums
            // stay below 2^29 and fit in i32.
            for k in 0..4 {
                for x in 0..4 {
                    let mut sum = 0i32;
                    for y in 0..4 {
                        sum = sum.wrapping_add(i32::from(DST4[k][y]).wrapping_mul(res[y * 4 + x]));
                    }
                    tmp[k * 4 + x] = sum;
                }
            }
            // The decoder runs idst twice with shifts 7 and 20-bd, reaching
            // the same 2^(log2n+18) = 2^20 round-trip factor as the DCT.
            for k in 0..4 {
                for l in 0..4 {
                    let mut sum = 0i32;
                    for x in 0..4 {
                        sum = sum.wrapping_add(tmp[k * 4 + x].wrapping_mul(i32::from(DST4[l][x])));
                    }
                    let denom = scale.wrapping_mul(norms[k]).wrapping_mul(norms[l]);
                    let c = round_div(i64::from(sum).wrapping_shl(20), denom);
                    let q = c.clamp(-32768, 32767) as i32;
                    levels[k * 4 + l] = q;
                    if q != 0 {
                        nz_w = nz_w.max(l + 1);
                        nz_h = nz_h.max(k + 1);
                    }
                }
            }
            return (nz_w, nz_h);
        }
        let log2n = N.trailing_zeros();
        // `DCT32` row norms over this transform's `n` columns: row 0 is
        // 4096*n, the AC rows are close to 4096*n/2 but not exactly equal
        // (the table is a sampled 32-point matrix), and using the exact norm
        // is what makes the forward transform the inverse of `itx`'s two
        // passes to within rounding.
        // Row norms depend only on the transform length. They used to be
        // summed again on every block (n^2 multiplications per trial); cache
        // them once for all six sizes.
        static DCT_NORMS: std::sync::OnceLock<[[i64; 32]; 6]> = std::sync::OnceLock::new();
        let norms_all = DCT_NORMS.get_or_init(|| {
            let mut table = [[0i64; 32]; 6];
            for (lg, row) in table.iter_mut().enumerate().skip(1) {
                let n = 1usize << lg;
                let step = 32 / n;
                for (k, nu) in row.iter_mut().enumerate().take(n) {
                    let tk = &DCT32[k * step];
                    *nu = (0..n).map(|j| i64::from(tk[j]) * i64::from(tk[j])).sum();
                }
            }
            table
        });
        let norms_u = &norms_all[log2n as usize];
        let scale = i64::from(LEVEL_SCALE[(q_dequant.rem_euclid(6)) as usize]) << (q_dequant / 6);
        if N == 8 {
            let mut coef = [0i32; 64];
            if accel::fdct::fdct8(res, &mut coef[..]) {
                let num_shift = log2n + 18;
                let qoff = QUANT_OFFSET_PERMILLE;
                for k in 0..8 {
                    for l in 0..8 {
                        let f = coef[k * 8 + l];
                        let denom = scale.wrapping_mul(norms_u[k]).wrapping_mul(norms_u[l]);
                        let num = i64::from(f).wrapping_shl(num_shift);
                        let bias = denom.wrapping_mul(qoff) / 1000;
                        let c = if num.unsigned_abs().wrapping_add(bias as u64) < denom as u64 {
                            0
                        } else if num >= 0 {
                            num.wrapping_add(bias) / denom
                        } else {
                            -((num.wrapping_neg().wrapping_add(bias)) / denom)
                        };
                        let q = c.clamp(-32768, 32767) as i32;
                        levels[k * 8 + l] = q;
                        if q != 0 {
                            nz_w = nz_w.max(l + 1);
                            nz_h = nz_h.max(k + 1);
                        }
                    }
                }
                return (nz_w, nz_h);
            }
        }
        // `itx::inverse_transform` applies T^T d T with shifts 7 and 20-bd;
        // dequant supplies 16*scale/2^(bd+log2n-5), so the round trip is
        // r' = c * scale / 2^(log2n+18) * (T^T c T); with T T^T diagonal
        // (norm_u * norm_v) the forward coefficient is
        // c[u][v] = F[u][v] * 2^(log2n+18) / (scale * norm_u * norm_v).
        let num_shift = log2n + 18;
        if N == 16 {
            let mut coef = [0i32; 256];
            if accel::fdct::fdct16(res, &mut coef[..]) {
                let num_shift = log2n + 18;
                let qoff = QUANT_OFFSET_PERMILLE;
                for k in 0..16 {
                    for l in 0..16 {
                        let f = coef[k * 16 + l];
                        let denom = scale.wrapping_mul(norms_u[k]).wrapping_mul(norms_u[l]);
                        let num = i64::from(f).wrapping_shl(num_shift);
                        let bias = denom.wrapping_mul(qoff) / 1000;
                        let c = if num.unsigned_abs().wrapping_add(bias as u64) < denom as u64 {
                            0
                        } else if num >= 0 {
                            num.wrapping_add(bias) / denom
                        } else {
                            -((num.wrapping_neg().wrapping_add(bias)) / denom)
                        };
                        let q = c.clamp(-32768, 32767) as i32;
                        levels[k * 16 + l] = q;
                        if q != 0 {
                            nz_w = nz_w.max(l + 1);
                            nz_h = nz_h.max(k + 1);
                        }
                    }
                }
                return (nz_w, nz_h);
            }
        }
        // Stage 1: tmp[k][x] = sum_y T[k][y] * r[y][x], one 1-D transform per
        // column. Collect the column into a stack buffer so the butterfly
        // reads contiguous input.
        let mut col = [0i32; 32];
        let mut out = [0i32; 32];
        for x in 0..N {
            for y in 0..N {
                col[y] = res[y * N + x];
            }
            forward_dct_1d(&col[..N], &mut out[..N], N);
            for k in 0..N {
                tmp[k * N + x] = out[k];
            }
        }
        // Stage 2: F[k][l] = sum_x tmp[k][x] * T[l][x] (rows of tmp), then
        // quantise each coefficient.
        let qoff = QUANT_OFFSET_PERMILLE;
        for k in 0..N {
            forward_dct_1d(&tmp[k * N..k * N + N], &mut out[..N], N);
            for l in 0..N {
                let denom = scale.wrapping_mul(norms_u[k]).wrapping_mul(norms_u[l]);
                let num = i64::from(out[l]).wrapping_shl(num_shift);
                let bias = denom.wrapping_mul(qoff) / 1000;
                let c = if num.unsigned_abs().wrapping_add(bias as u64) < denom as u64 {
                    0
                } else if num >= 0 {
                    num.wrapping_add(bias) / denom
                } else {
                    -((num.wrapping_neg().wrapping_add(bias)) / denom)
                };
                let q = c.clamp(-32768, 32767) as i32;
                levels[k * N + l] = q;
                if q != 0 {
                    nz_w = nz_w.max(l + 1);
                    nz_h = nz_h.max(k + 1);
                }
            }
        }
        (nz_w, nz_h)
    }

    /// Quantise a residual block and reconstruct it against `src`, writing
    /// the levels and reconstruction into caller-provided scratch buffers and
    /// returning the SSE. Callers reuse one scratch pair across every RD trial
    /// and only materialise a `Vec` for the winning candidate; the previous
    /// implementation allocated two `Vec`s on every trial and showed up as a
    /// double-digit share of inter encode time in `malloc`/`memset` samples.
    #[allow(clippy::too_many_arguments)]
    fn quant_recon(
        residual: &[i32],
        pred: &[u16],
        n: usize,
        q_dequant: i32,
        bit_depth: u8,
        src_plane: usize,
        px: usize,
        py: usize,
        kind: TransformKind,
        levels_out: &mut [i32],
        recon_out: &mut [u16],
    ) -> u64 {
        match n {
            4 => Self::quant_recon_n::<4, 16>(residual, pred, q_dequant, bit_depth, src_plane, px, py, kind, levels_out, recon_out),
            8 => Self::quant_recon_n::<8, 64>(residual, pred, q_dequant, bit_depth, src_plane, px, py, kind, levels_out, recon_out),
            16 => Self::quant_recon_n::<16, 256>(residual, pred, q_dequant, bit_depth, src_plane, px, py, kind, levels_out, recon_out),
            32 => Self::quant_recon_n::<32, 1024>(residual, pred, q_dequant, bit_depth, src_plane, px, py, kind, levels_out, recon_out),
            _ => unreachable!("transform size must be 4, 8, 16 or 32"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn quant_recon_n<const N: usize, const NN: usize>(
        residual: &[i32],
        pred: &[u16],
        q_dequant: i32,
        bit_depth: u8,
        src_plane: usize,
        px: usize,
        py: usize,
        kind: TransformKind,
        levels_out: &mut [i32],
        recon_out: &mut [u16],
    ) -> u64 {
        debug_assert_eq!(N * N, NN);
        debug_assert!(levels_out.len() >= NN && recon_out.len() >= NN);
        // An exactly zero residual quantises to all-zero levels and
        // reconstructs as the prediction itself inside the bit-depth range;
        // skipping the forward transform for those blocks is bit-exact.
        if residual[..NN].iter().all(|&r| r == 0) {
            levels_out[..NN].fill(0);
            recon_out[..NN].copy_from_slice(&pred[..NN]);
            return 0;
        }
        let mut tmp = [0i32; NN];
        let (nz_w, nz_h) = Self::forward_quant::<N>(residual, q_dequant, kind, &mut tmp, &mut levels_out[..NN]);
        let max = (1i32 << bit_depth) - 1;
        // Last non-zero row/column: the decoder's dequant and inverse
        // transform are sparse over that rectangle (§8.6.3/§8.6.4); the
        // quantiser already tracked the bounds while writing levels.
        let mut sse = 0u64;
        let _ = (src_plane, px, py);
        if nz_w == 0 {
            // Every level quantised to zero: reconstruction is the prediction
            // and the SSE is simply the residual energy already in `residual`.
            for i in 0..NN {
                recon_out[i] = pred[i];
                let s = residual[i];
                sse = sse.wrapping_add((s.wrapping_mul(s)) as u64);
            }
        } else {
            let mut d = [0i32; NN];
            d.copy_from_slice(&levels_out[..NN]);
            itx::dequant(&mut d[..NN], N, nz_w, nz_h, q_dequant, bit_depth, None);
            let mut itmp = [0i32; NN];
            itx::inverse_transform(&mut d[..NN], &mut itmp[..NN], N, nz_w, nz_h, bit_depth, kind);
            // residual = src - pred, so src - recon = residual + pred - recon;
            // this avoids reloading the source plane for every sample.
            for i in 0..NN {
                let p = pred[i];
                let v = (i32::from(p).wrapping_add(d[i])).clamp(0, max) as u16;
                recon_out[i] = v;
                let s = residual[i].wrapping_add(i32::from(p)).wrapping_sub(i32::from(v));
                sse = sse.wrapping_add((s.wrapping_mul(s)) as u64);
            }
        }
        sse
    }

    /// Choose the luma prediction mode for one CU and produce its quantised
    /// residual and reconstruction.
    fn choose_luma(&self, x: usize, y: usize, n: usize, refs: &mut RefSamples) -> (u8, Vec<i32>, Vec<u16>, u64) {
        let cur_zs = self.zs(x, y);
        let [a_left, a_bl, a_top, a_tr, a_corner] = self.ref_avail(x, y, n, n, cur_zs);
        let src = &self.src[0];
        let mut pred_buf = [0u16; 1024];
        let pred = &mut pred_buf[..n * n];
        // `intra::predict` filters the reference samples in place, so every
        // trial must start from a fresh gather (exactly as the decoder does
        // for the one mode it actually uses).
        let gather = |refs: &mut RefSamples| {
            Self::gather_refs(&self.recon[0], x, y, n, self.bd_y, [a_left, a_bl, a_top, a_tr, a_corner], refs);
        };
        // SAD pre-selection. 8x8 CUs evaluate all 35 modes; larger CUs use the
        // representative subset (planar, DC, both diagonals and every other
        // angular mode) which keeps the 32x32 search affordable.
        let mut ranked = [(0u32, 0u8); 35];
        let mut ranked_len = 0usize;
        const ALL_MODES: [u8; 35] = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34,
        ];
        const SUBSET_MODES: [u8; 19] = [0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34];
        let modes: &[u8] = if n == 8 { &ALL_MODES } else { &SUBSET_MODES };
        // Reference gathering (plane reads plus span substitution) is identical
        // for every mode trial. Gather once, keep the unfiltered neighbour
        // samples, and restore only the `2n` entries `intra::predict` filters in
        // place before each trial; `refb`/`pl`/`pt` are recomputed per call.
        gather(refs);
        let clean_left = refs.left;
        let clean_top = refs.top;
        let clean_corner = refs.corner;
        let n2 = 2 * n;
        let restore = |refs: &mut RefSamples| {
            refs.left[..n2].copy_from_slice(&clean_left[..n2]);
            refs.top[..n2].copy_from_slice(&clean_top[..n2]);
            refs.corner = clean_corner;
        };
        for &mode in modes {
            restore(refs);
            let _ = intra::predict(refs, n, mode, 0, self.bd_y, true, pred, n, false);
            let metric = if n == 8 {
                let mut res = [0i32; 64];
                for yy in 0..8 {
                    let sr = (y + yy) * src.stride + x;
                    let srow = &src.data[sr..sr + 8];
                    let prow = &pred[yy * 8..(yy + 1) * 8];
                    let rrow = &mut res[yy * 8..(yy + 1) * 8];
                    for xx in 0..8 {
                        rrow[xx] = i32::from(srow[xx]) - i32::from(prow[xx]);
                    }
                }
                satd8(&res)
            } else {
                let mut sad = 0u32;
                for yy in 0..n {
                    let sr = (y + yy) * src.stride + x;
                    let srow = &src.data[sr..sr + n];
                    let prow = &pred[yy * n..(yy + 1) * n];
                    for xx in 0..n {
                        sad += (i32::from(srow[xx]) - i32::from(prow[xx])).unsigned_abs();
                    }
                }
                sad
            };
            ranked[ranked_len] = (metric, mode);
            ranked_len += 1;
        }
        let luma_candidates = if !self.high_detail && self.slice_kind == SliceKind::I && self.h.max_num_reorder_pics == 0 {
            1
        } else {
            2
        };
        // Only the first `luma_candidates` (one or two) are evaluated in full
        // RD; select them in linear time instead of sorting all 19/35 modes.
        let luma_take = luma_candidates.min(ranked_len);
        if luma_take > 0 {
            ranked[..ranked_len].select_nth_unstable(luma_take - 1);
            ranked[..luma_take].sort_unstable();
        }
        let lambda = self.lambda();
        let mut residual = [0i32; 1024];
        let residual = &mut residual[..n * n];
        let mut levels_buf = [0i32; 1024];
        let mut recon_buf = [0u16; 1024];
        let levels_scratch = &mut levels_buf[..n * n];
        let recon_scratch = &mut recon_buf[..n * n];
        let mut best: Option<LumaBest> = None;
        for &(_, mode) in ranked[..ranked_len].iter().take(luma_candidates) {
            restore(refs);
            let _ = intra::predict(refs, n, mode, 0, self.bd_y, true, pred, n, false);
            for yy in 0..n {
                let sr = (y + yy) * src.stride + x;
                let srow = &src.data[sr..sr + n];
                let prow = &pred[yy * n..(yy + 1) * n];
                let rrow = &mut residual[yy * n..(yy + 1) * n];
                for xx in 0..n {
                    rrow[xx] = i32::from(srow[xx]) - i32::from(prow[xx]);
                }
            }
            let sse = Self::quant_recon(residual, pred, n, self.qp_dequant_y, self.bd_y, 0, x, y, TransformKind::Dct, levels_scratch, recon_scratch);
            let sum_abs: i64 = levels_scratch.iter().map(|&l| i64::from(l.abs())).sum();
            let cost = lambda.mul_add(4.0 + sum_abs as f64, sse as f64);
            if best.as_ref().is_none_or(|b| cost < b.0) {
                best = Some((cost, mode, levels_scratch.to_vec(), recon_scratch.to_vec(), sse));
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
        let lambda = self.lambda();
        let fmt = self.h.chroma_format_idc;
        let mut pred_buf = [0u16; 1024];
        let pred = &mut pred_buf[..nc * nc];
        let mut residual_buf = [0i32; 1024];
        let residual = &mut residual_buf[..nc * nc];
        let mut levels_buf = [0i32; 1024];
        let mut recon_buf = [0u16; 1024];
        let levels_scratch = &mut levels_buf[..nc * nc];
        let recon_scratch = &mut recon_buf[..nc * nc];
        // Rank the five chroma modes by prediction SAD, then run the full
        // transform/quantise/reconstruct trial on only the two best. Chroma
        // residual trials dominated encode time while contributing little RD
        // separation between the worst candidates.
        let mut ranked = [(0u32, 0u8); 5];
        for (icpm, slot) in ranked.iter_mut().enumerate() {
            let icpm = icpm as u8;
            let raw_mode = Self::chroma_effective(luma, icpm);
            let mode = if fmt == 2 { INTRA_MODE_422[raw_mode as usize] } else { raw_mode };
            let mut sad = 0u32;
            for c in 1..3usize {
                for sub in 0..subs {
                    let yc = (y >> sy) + sub * nc;
                    {
                        let plane = &self.recon[c];
                        self.chroma_predict(plane, xb, yc, nc, mode, refs, pred);
                    }
                    let sp = &self.src[c];
                    for yy in 0..nc {
                        let sr = (yc + yy) * sp.stride + xb;
                        let srow = &sp.data[sr..sr + nc];
                        let prow = &pred[yy * nc..(yy + 1) * nc];
                        for xx in 0..nc {
                            sad += (i32::from(srow[xx]) - i32::from(prow[xx])).unsigned_abs();
                        }
                    }
                }
            }
            *slot = (sad, icpm);
        }
        ranked.sort_unstable();
        let mut best: Option<(f64, ChromaChoice)> = None;
        for &(_, icpm) in ranked.iter().take(2) {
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
                    {
                        let plane = &self.recon[c];
                        self.chroma_predict(plane, xb, yc, nc, mode, refs, pred);
                    }
                    let sp = &self.src[c];
                    for yy in 0..nc {
                        let sr = (yc + yy) * sp.stride + xb;
                        let srow = &sp.data[sr..sr + nc];
                        let prow = &pred[yy * nc..(yy + 1) * nc];
                        let rrow = &mut residual[yy * nc..(yy + 1) * nc];
                        for xx in 0..nc {
                            rrow[xx] = i32::from(srow[xx]) - i32::from(prow[xx]);
                        }
                    }
                    let sse = Self::quant_recon(residual, pred, nc, self.qp_dequant_c, self.bd_c, c, xb, yc, TransformKind::Dct, levels_scratch, recon_scratch);
                    total_sse += sse;
                    for &l in levels_scratch.iter() {
                        total_abs += i64::from(l.abs());
                    }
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
                            pl.data[(yc + yy) * pl.stride + xb..(yc + yy) * pl.stride + xb + nc].copy_from_slice(&recon_scratch[yy * nc..(yy + 1) * nc]);
                        }
                    }
                    blocks.push(ChromaBlock {
                        x: xb,
                        y: yc,
                        n: nc,
                        levels: levels_scratch.to_vec(),
                        recon: recon_scratch.to_vec(),
                    });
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

    /// Evaluate intra `NxN` coding for one 8x8 CU: four 4x4 luma prediction
    /// blocks with individual modes and DST-VII transforms, plus one chroma
    /// block/prediction mode for 4:2:0 (or none for 4:0:0). Returns `None` for
    /// 4:2:2/4:4:4, whose per-PU chroma syntax is not emitted yet.
    fn choose_intra_nxn(&mut self, x: usize, y: usize, refs: &mut RefSamples) -> Option<NxNBest> {
        let fmt = self.h.chroma_format_idc;
        if fmt > 1 {
            return None;
        }
        let w4 = self.w4;
        let mut old_recon = [0u16; 64];
        {
            let pl = &self.recon[0];
            for yy in 0..8 {
                old_recon[yy * 8..yy * 8 + 8].copy_from_slice(&pl.data[(y + yy) * pl.stride + x..(y + yy) * pl.stride + x + 8]);
            }
        }
        let mut old_modes = [0u8; 4];
        for yy in 0..2 {
            for xx in 0..2 {
                old_modes[yy * 2 + xx] = self.mode4[((y >> 2) + yy) * w4 + (x >> 2) + xx];
            }
        }
        let lambda = self.lambda();
        let trials = if self.slice_kind == SliceKind::I { NXN_TRIALS_INTRA } else { NXN_TRIALS_INTER };
        let mut modes = [0u8; 4];
        let mut mpm = [[0u8; 3]; 4];
        let mut mpm_idx: [Option<u8>; 4] = [None; 4];
        let mut luma_levels: Vec<Vec<i32>> = Vec::with_capacity(4);
        let mut luma_recon: Vec<Vec<u16>> = Vec::with_capacity(4);
        let mut total_mode_bits = 0.0f64;
        let mut total_abs = 0i64;
        let mut total_sse = 0u64;
        let mut residual = [0i32; 16];
        let mut levels_buf = [0i32; 16];
        let mut recon_buf = [0u16; 16];
        let levels_scratch = &mut levels_buf[..16];
        let recon_scratch = &mut recon_buf[..16];
        for p in 0..4usize {
            let xp = x + (p & 1) * 4;
            let yp = y + (p >> 1) * 4;
            let cur_zs = self.zs(xp, yp);
            let avail = self.ref_avail(xp, yp, 4, 4, cur_zs);
            let mut pred = [0u16; 16];
            let mut ranked = [(0u32, 0u8); 35];
            let mut ranked_len = 0usize;
            let all_modes = self.slice_kind == SliceKind::I;
            let mut res4 = [0i32; 16];
            Self::gather_refs(&self.recon[0], xp, yp, 4, self.bd_y, avail, refs);
            let clean_left = refs.left;
            let clean_top = refs.top;
            let clean_corner = refs.corner;
            let restore = |refs: &mut RefSamples| {
                refs.left[..8].copy_from_slice(&clean_left[..8]);
                refs.top[..8].copy_from_slice(&clean_top[..8]);
                refs.corner = clean_corner;
            };
            for mode in 0..35u8 {
                if !all_modes && mode > 2 && mode % 2 != 0 {
                    continue;
                }
                restore(refs);
                let _ = intra::predict(refs, 4, mode, 0, self.bd_y, true, &mut pred, 4, false);
                let sp = &self.src[0];
                for yy in 0..4 {
                    let sr = (yp + yy) * sp.stride + xp;
                    let srow = &sp.data[sr..sr + 4];
                    let prow = &pred[yy * 4..(yy + 1) * 4];
                    let rrow = &mut res4[yy * 4..(yy + 1) * 4];
                    for xx in 0..4 {
                        rrow[xx] = i32::from(srow[xx]) - i32::from(prow[xx]);
                    }
                }
                ranked[ranked_len] = (satd4(&res4), mode);
                ranked_len += 1;
            }
            // Trials only need the best `trials` modes, not a full sort.
            ranked[..ranked_len].select_nth_unstable(trials - 1);
            ranked[..trials].sort_unstable();
            let cand = self.mpm_candidates(xp, yp);
            type Trial = (f64, u8, Option<u8>, Vec<i32>, Vec<u16>, u64);
            let mut best: Option<Trial> = None;
            for &(_, mode) in ranked[..ranked_len].iter().take(trials) {
                restore(refs);
                let _ = intra::predict(refs, 4, mode, 0, self.bd_y, true, &mut pred, 4, false);
                let sp = &self.src[0];
                for yy in 0..4 {
                    let sr = (yp + yy) * sp.stride + xp;
                    let srow = &sp.data[sr..sr + 4];
                    let prow = &pred[yy * 4..(yy + 1) * 4];
                    let rrow = &mut residual[yy * 4..(yy + 1) * 4];
                    for xx in 0..4 {
                        rrow[xx] = i32::from(srow[xx]) - i32::from(prow[xx]);
                    }
                }
                let sse = Self::quant_recon(&residual, &pred, 4, self.qp_dequant_y, self.bd_y, 0, xp, yp, TransformKind::Dst, levels_scratch, recon_scratch);
                let sum_abs: i64 = levels_scratch.iter().map(|&l| i64::from(l.abs())).sum();
                let idx = cand.iter().position(|&m| m == mode).map(|i| i as u8);
                let mode_bits = if let Some(i) = idx { 1.5 + f64::from(i) } else { 6.0 };
                let cost = lambda.mul_add(mode_bits + sum_abs as f64, sse as f64);
                if best.as_ref().is_none_or(|b| cost < b.0) {
                    best = Some((cost, mode, idx, levels_scratch.to_vec(), recon_scratch.to_vec(), sse));
                }
            }
            let (_, mode, idx, levels, recon, sse) = best.expect("at least one 4x4 intra mode");
            total_mode_bits += if let Some(i) = idx { 1.5 + f64::from(i) } else { 6.0 };
            total_abs += levels.iter().map(|&l| i64::from(l.abs())).sum::<i64>();
            total_sse += sse;
            modes[p] = mode;
            mpm[p] = cand;
            mpm_idx[p] = idx;
            {
                let pl = &mut self.recon[0];
                for yy in 0..4 {
                    pl.data[(yp + yy) * pl.stride + xp..(yp + yy) * pl.stride + xp + 4].copy_from_slice(&recon[yy * 4..(yy + 1) * 4]);
                }
            }
            crate::pic::PicState::fill4(&mut self.mode4, w4, xp, yp, 4, 4, mode);
            luma_levels.push(levels);
            luma_recon.push(recon);
        }
        // Restore the CU footprint; the candidate carries its own blocks and
        // is only written back if it wins the leaf decision.
        {
            let pl = &mut self.recon[0];
            for yy in 0..8 {
                pl.data[(y + yy) * pl.stride + x..(y + yy) * pl.stride + x + 8].copy_from_slice(&old_recon[yy * 8..yy * 8 + 8]);
            }
        }
        for yy in 0..2 {
            for xx in 0..2 {
                self.mode4[((y >> 2) + yy) * w4 + (x >> 2) + xx] = old_modes[yy * 2 + xx];
            }
        }
        let chroma = self.choose_chroma(x, y, 8, modes[0], refs);
        let chroma_sse = chroma.as_ref().map_or(0, |c| c.sse);
        if let Some(ch) = &chroma {
            for comp in &ch.comps {
                for blk in comp {
                    total_abs += blk.levels.iter().map(|&l| i64::from(l.abs())).sum::<i64>();
                }
            }
        }
        let sse = total_sse + chroma_sse;
        let cost = lambda.mul_add(4.0 + total_mode_bits + total_abs as f64, sse as f64);
        Some(NxNBest {
            modes,
            mpm,
            mpm_idx,
            luma_levels,
            luma_recon,
            chroma,
            cost,
        })
    }

    // ---- inter prediction: motion compensation, merge/AMVP, search ----

    /// Copy a rectangle of a reference plane with an integer-pel offset,
    /// clamping source coordinates to the reference picture edge.
    fn mc_weights(&self) -> Option<McWeights<'_>> {
        self.weights.as_ref().map(|t| McWeights {
            luma_log2_denom: t.luma_log2_weight_denom,
            chroma_log2_denom: t.chroma_log2_weight_denom,
            l0: &t.l0,
            l1: &t.l1,
        })
    }

    /// Motion-compensated prediction of all components of one CU (luma and
    /// the matching chroma blocks), exact with the decoder's kernels.
    fn motion_predict_into(&self, x: usize, y: usize, n: usize, motion: &MotionEnc, out: &mut PredSet) {
        let weights = self.mc_weights();
        self.motion_predict_weighted_into(x, y, n, motion, weights.as_ref(), out);
    }

    fn motion_predict_weighted_into(&self, x: usize, y: usize, n: usize, motion: &MotionEnc, weights: Option<&McWeights<'_>>, out: &mut PredSet) {
        // Reference count is at most four; use stack slices instead of two
        // heap Vecs per prediction trial. The dummy entry is never read when
        // a list is unused.
        let dummy0: &[Plane; 3] = self.refs_l0.first().map_or(self.src, |r| &r.planes);
        let dummy1: &[Plane; 3] = self.refs_l1.first().map_or(dummy0, |r| &r.planes);
        let mut l0 = [dummy0; 4];
        let mut l1 = [dummy1; 4];
        for (slot, r) in l0.iter_mut().zip(self.refs_l0.iter()) {
            *slot = &r.planes;
        }
        for (slot, r) in l1.iter_mut().zip(self.refs_l1.iter()) {
            *slot = &r.planes;
        }
        let n0 = if motion.flags & 1 != 0 { self.refs_l0.len() } else { 0 };
        let n1 = if motion.flags & 2 != 0 { self.refs_l1.len() } else { 0 };
        // Motion compensation samples the full reference picture: a tile's
        // local (x, y) is offset by the tile origin (`gx0`, `gy0`) there.
        let (gx, gy) = (self.gx0 + x, self.gy0 + y);
        mc_enc::predict_block_into_parts(
            &l0[..n0],
            &l1[..n1],
            *motion,
            weights,
            gx,
            gy,
            n,
            self.h.chroma_format_idc,
            self.bd_y,
            self.bd_c,
            &mut out.luma,
            &mut out.cb,
            &mut out.cr,
        );
        let (sx, sy, _) = self.chroma_geo(n);
        let (ox, oy) = (self.gx0 >> sx, self.gy0 >> sy);
        for b in &mut out.cb {
            b.0 -= ox;
            b.1 -= oy;
        }
        for b in &mut out.cr {
            b.0 -= ox;
            b.1 -= oy;
        }
    }

    fn luma_sad_motion(&self, x: usize, y: usize, n: usize, motion: &MotionEnc) -> u32 {
        self.luma_sad_motion_limit(x, y, n, motion, u32::MAX)
    }

    fn luma_sad_motion_limit(&self, x: usize, y: usize, n: usize, motion: &MotionEnc, limit: u32) -> u32 {
        if self.weights.is_none() {
            if motion.flags == 1 {
                return self.luma_sad_single_fast_limit(0, motion.ref_idx[0], x, y, n, motion.mv[0], limit);
            }
            if motion.flags == 2 {
                return self.luma_sad_single_fast_limit(1, motion.ref_idx[1], x, y, n, motion.mv[1], limit);
            }
            if motion.flags == 3 {
                let r0 = &self.refs_l0[motion.ref_idx[0] as usize].planes;
                let r1 = &self.refs_l1[motion.ref_idx[1] as usize].planes;
                return mc_enc::luma_predict_sad(&self.src[0], [Some(r0), Some(r1)], motion, x, y, n, self.bd_y);
            }
        }
        let dummy0: &[Plane; 3] = self.refs_l0.first().map_or(self.src, |r| &r.planes);
        let dummy1: &[Plane; 3] = self.refs_l1.first().map_or(dummy0, |r| &r.planes);
        let mut l0 = [dummy0; 4];
        let mut l1 = [dummy1; 4];
        for (slot, r) in l0.iter_mut().zip(self.refs_l0.iter()) {
            *slot = &r.planes;
        }
        for (slot, r) in l1.iter_mut().zip(self.refs_l1.iter()) {
            *slot = &r.planes;
        }
        let n0 = if motion.flags & 1 != 0 { self.refs_l0.len() } else { 0 };
        let n1 = if motion.flags & 2 != 0 { self.refs_l1.len() } else { 0 };
        let wm = self.mc_weights();
        let (gx, gy) = (self.gx0 + x, self.gy0 + y);
        let blk = mc_enc::predict_block(&l0[..n0], &l1[..n1], *motion, wm.as_ref(), gx, gy, n, 0, self.bd_y, self.bd_c);
        mc_enc::luma_sad(&self.src[0], x, y, n, &blk.luma)
    }

    /// Luma SAD for one single-list MV without the `predict_block` temporary
    /// vectors, chroma machinery or thread-local scratch. Full-pel interior
    /// vectors compare directly against the reference plane; sub-pel vectors
    /// use the decoder's own `interp_luma` kernel, either straight on the
    /// reference plane when the 7-tap footprint is inside it or on a clamped
    /// stack footprint near the picture edge. Default (unweighted) streams
    /// take this path for nearly every motion-search trial.
    fn luma_sad_single_fast(&self, l: usize, ref_idx: u8, x: usize, y: usize, n: usize, mv: [i32; 2]) -> u32 {
        self.luma_sad_single_fast_limit(l, ref_idx, x, y, n, mv, u32::MAX)
    }

    fn luma_sad_single_fast_limit(&self, l: usize, ref_idx: u8, x: usize, y: usize, n: usize, mv: [i32; 2], limit: u32) -> u32 {
        let rp = if l == 0 {
            &self.refs_l0[ref_idx as usize].planes[0]
        } else {
            &self.refs_l1[ref_idx as usize].planes[0]
        };
        let src = &self.src[0];
        let xi = (self.gx0 + x) as i32 + (mv[0] >> 2);
        let yi = (self.gy0 + y) as i32 + (mv[1] >> 2);
        let fx = (mv[0] & 3) as usize;
        let fy = (mv[1] & 3) as usize;
        if fx == 0 && fy == 0 && xi >= 0 && yi >= 0 && xi as usize + n <= rp.width && yi as usize + n <= rp.height {
            let xr = xi as usize;
            let yr = yi as usize;
            return accel::pixel::sad_u16_limit(&src.data[y * src.stride + x..], src.stride, &rp.data[yr * rp.stride + xr..], rp.stride, n, n, limit);
        }
        if self.bd_y == 8 && xi >= 3 && yi >= 3 && xi as usize + n + 4 <= rp.width && yi as usize + n + 4 <= rp.height {
            if let Some(sad) = accel::mc::try_fused_sad(
                &src.data[y * src.stride + x..],
                src.stride,
                &rp.data[(yi as usize - 3) * rp.stride + xi as usize - 3..],
                rp.stride,
                n,
                fx,
                fy,
                limit,
            ) {
                return sad;
            }
        }
        match n {
            4 => self.luma_sad_subpel::<4, 16, 44>(rp, src, x, y, xi, yi, fx, fy, limit),
            8 => self.luma_sad_subpel::<8, 64, 120>(rp, src, x, y, xi, yi, fx, fy, limit),
            16 => self.luma_sad_subpel::<16, 256, 368>(rp, src, x, y, xi, yi, fx, fy, limit),
            32 => self.luma_sad_subpel::<32, 1024, 1248>(rp, src, x, y, xi, yi, fx, fy, limit),
            _ => unreachable!("luma block size must be 4, 8, 16 or 32"),
        }
    }

    /// Sub-pel luma SAD for one prediction block. The stack scratch is sized
    /// exactly to `N` so the common 8x8/16x16 trails do not zero several
    /// kilobytes of unused 32x32 buffers on every motion-search evaluation.
    #[allow(clippy::too_many_arguments)]
    fn luma_sad_subpel<const N: usize, const NN: usize, const TMP: usize>(&self, rp: &Plane, src: &Plane, x: usize, y: usize, xi: i32, yi: i32, fx: usize, fy: usize, limit: u32) -> u32 {
        let mut out = [0u16; NN];
        let mut tmp = [0i16; TMP];
        let mut dst = [0i16; NN];
        let fw = N + 7;
        if xi >= 3 && yi >= 3 && xi as usize + N + 4 <= rp.width && yi as usize + N + 4 <= rp.height {
            let off = (yi as usize - 3) * rp.stride + (xi as usize - 3);
            accel::mc::interp_luma(
                &rp.data[off..],
                rp.stride,
                fx,
                fy,
                N,
                N,
                self.bd_y,
                &mut dst[..NN],
                &mut tmp[..TMP],
                accel::mc::Out::Uni { pic: &mut out[..NN], stride: N },
            );
        } else {
            let mut pad = [0u16; 1600];
            let fh = N + 7;
            accel::pixel::pad_footprint(&mut pad, &rp.data, rp.stride, rp.width, rp.height, xi - 3, yi - 3, fw, fh);
            accel::mc::interp_luma(
                &pad,
                fw,
                fx,
                fy,
                N,
                N,
                self.bd_y,
                &mut dst[..NN],
                &mut tmp[..TMP],
                accel::mc::Out::Uni { pic: &mut out[..NN], stride: N },
            );
        }
        accel::pixel::sad_u16_limit(&src.data[y * src.stride + x..], src.stride, &out[..NN], N, N, N, limit)
    }

    /// Integer-pel luma SAD over a regular pixel subsample, used only for the
    /// coarse motion-search stages. The metric scale is consistent within a
    /// stage; the fine stages always use the full-pixel SAD.
    fn luma_sad_single_coarse(&self, l: usize, ref_idx: u8, x: usize, y: usize, n: usize, mv: [i32; 2], sub: usize, limit: u32) -> u32 {
        let rp = if l == 0 {
            &self.refs_l0[ref_idx as usize].planes[0]
        } else {
            &self.refs_l1[ref_idx as usize].planes[0]
        };
        let src = &self.src[0];
        let xi = (self.gx0 + x) as i32 + (mv[0] >> 2);
        let yi = (self.gy0 + y) as i32 + (mv[1] >> 2);
        if mv[0] & 3 != 0 || mv[1] & 3 != 0 || xi < 0 || yi < 0 || xi as usize + n > rp.width || yi as usize + n > rp.height {
            return self.luma_sad_single_fast(l, ref_idx, x, y, n, mv);
        }
        let xr = xi as usize;
        let yr = yi as usize;
        let mut sad = 0u32;
        let mut yy = 0usize;
        while yy < n {
            let srow = (y + yy) * src.stride + x;
            let rrow = (yr + yy) * rp.stride + xr;
            let srowd = &src.data[srow..srow + n];
            let rrowd = &rp.data[rrow..rrow + n];
            let mut xx = 0usize;
            while xx < n {
                sad = sad.wrapping_add(u32::from(srowd[xx].abs_diff(rrowd[xx])));
                xx += sub;
            }
            if sad > limit {
                return sad;
            }
            yy += sub;
        }
        sad
    }

    /// Luma SAD of a single-list motion vector (used by the search; any
    /// quarter-luma-sample vector is evaluated with the decoder's filters).
    fn luma_sad_single(&self, l: usize, ref_idx: u8, x: usize, y: usize, n: usize, mv: [i32; 2]) -> u32 {
        self.luma_sad_single_limit(l, ref_idx, x, y, n, mv, u32::MAX)
    }

    fn luma_sad_single_limit(&self, l: usize, ref_idx: u8, x: usize, y: usize, n: usize, mv: [i32; 2], limit: u32) -> u32 {
        if self.weights.is_none() {
            return self.luma_sad_single_fast_limit(l, ref_idx, x, y, n, mv, limit);
        }
        let motion = if l == 0 {
            MotionEnc {
                flags: 1,
                mv: [mv, [0, 0]],
                ref_idx: [ref_idx, 0],
            }
        } else {
            MotionEnc {
                flags: 2,
                mv: [[0, 0], mv],
                ref_idx: [0, ref_idx],
            }
        };
        self.luma_sad_motion(x, y, n, &motion)
    }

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

    /// §8.5.3.2.9 collocated motion vector for list `lx` and `ref_idx`.
    fn col_mv(&self, col: &RefPic, x: usize, y: usize, lx: usize, ref_idx: usize) -> Option<[i32; 2]> {
        if col.motion16_w == 0 {
            return None;
        }
        let m = col.motion16.get((y >> 4) * col.motion16_w + (x >> 4))?;
        if m.pred_flags == 0 {
            return None;
        }
        let (mv_col, ref_poc_col, lt_col) = if m.pred_flags & 1 == 0 {
            (m.mv[1], m.ref_poc[1], m.ref_lt & 2 != 0)
        } else if m.pred_flags & 2 == 0 {
            (m.mv[0], m.ref_poc[0], m.ref_lt & 1 != 0)
        } else {
            let n = if self.no_backward_pred { lx } else { usize::from(self.collocated_from_l0) };
            (m.mv[n], m.ref_poc[n], m.ref_lt & (1 << n) != 0)
        };
        if lt_col {
            return None;
        }
        let target = if lx == 0 { *self.refs_l0.get(ref_idx)? } else { *self.refs_l1.get(ref_idx)? };
        let mv = [i32::from(mv_col[0]), i32::from(mv_col[1])];
        let col_poc_diff = col.poc - ref_poc_col;
        let cur_poc_diff = self.poc - target.poc;
        if col_poc_diff == cur_poc_diff || col_poc_diff == 0 {
            Some(mv)
        } else {
            Some(scale_mv(mv, col_poc_diff, cur_poc_diff))
        }
    }

    /// §8.5.3.2.8 temporal luma motion vector prediction for list `lx`.
    fn temporal_mv(&self, x: usize, y: usize, n: usize, lx: usize, ref_idx: usize) -> Option<[i32; 2]> {
        let col = self.collocated?;
        let (gx, gy) = (self.gx0 + x, self.gy0 + y);
        let (xbr, ybr) = (gx + n, gy + n);
        let mut r = None;
        if (gy >> 5) == (ybr >> 5) && ybr < self.gh && xbr < self.gw {
            r = self.col_mv(col, (xbr >> 4) << 4, (ybr >> 4) << 4, lx, ref_idx);
        }
        if r.is_none() {
            let xc = gx + (n >> 1);
            let yc = gy + (n >> 1);
            r = self.col_mv(col, (xc >> 4) << 4, (yc >> 4) << 4, lx, ref_idx);
        }
        r
    }

    /// Merge candidate list for a 2Nx2N CU, mirroring the decoder's
    /// `merge_motion`: A1, B1, B0, A0, B2, temporal candidate when enabled,
    /// combined bi-predictive pairs for B, then zero candidates to five.
    fn merge_candidates(&self, x: usize, y: usize, n: usize) -> ([MotionEnc; 5], usize) {
        let cur_zs = self.zs(x, y);
        let (xi, yi) = (x as i32, y as i32);
        let (wi, hi) = (n as i32, n as i32);
        let mut cands = [MotionEnc::default(); 5];
        let mut len = 0usize;
        let a1 = self.inter_neighbor(xi - 1, yi + hi - 1, cur_zs);
        if let Some(m) = a1 {
            cands[len] = m;
            len += 1;
        }
        let b1 = self.inter_neighbor(xi + wi - 1, yi - 1, cur_zs);
        if let Some(m) = b1 {
            if !a1.is_some_and(|a| same_motion(&a, &m)) {
                cands[len] = m;
                len += 1;
            }
        }
        if let Some(m) = self.inter_neighbor(xi + wi, yi - 1, cur_zs) {
            if !b1.is_some_and(|b| same_motion(&b, &m)) {
                cands[len] = m;
                len += 1;
            }
        }
        if let Some(m) = self.inter_neighbor(xi - 1, yi + hi, cur_zs) {
            if !a1.is_some_and(|a| same_motion(&a, &m)) {
                cands[len] = m;
                len += 1;
            }
        }
        if len != 4 {
            if let Some(m) = self.inter_neighbor(xi - 1, yi - 1, cur_zs) {
                if !a1.is_some_and(|a| same_motion(&a, &m)) && !b1.is_some_and(|b| same_motion(&b, &m)) {
                    cands[len] = m;
                    len += 1;
                }
            }
        }
        let max = 5usize;
        if len < max && self.h.temporal_mvp && self.collocated.is_some() {
            let mut t = MotionEnc::default();
            if let Some(mv) = self.temporal_mv(x, y, n, 0, 0) {
                t.mv[0] = mv;
                t.ref_idx[0] = 0;
                t.flags |= 1;
            }
            if self.slice_kind == SliceKind::B {
                if let Some(mv) = self.temporal_mv(x, y, n, 1, 0) {
                    t.mv[1] = mv;
                    t.ref_idx[1] = 0;
                    t.flags |= 2;
                }
            }
            if t.flags != 0 {
                cands[len] = t;
                len += 1;
            }
        }
        let num_orig = len;
        if self.slice_kind == SliceKind::B && num_orig > 1 && num_orig < max {
            let mut comb_idx = 0usize;
            while comb_idx < num_orig * (num_orig - 1) && len < max {
                let l0c = cands[MERGE_L0[comb_idx]];
                let l1c = cands[MERGE_L1[comb_idx]];
                if l0c.flags & 1 != 0 && l1c.flags & 2 != 0 {
                    let p0 = self.refs_l0[l0c.ref_idx[0] as usize].poc;
                    let p1 = self.refs_l1[l1c.ref_idx[1] as usize].poc;
                    if p0 != p1 || l0c.mv[0] != l1c.mv[1] {
                        cands[len] = MotionEnc {
                            flags: 3,
                            mv: [l0c.mv[0], l1c.mv[1]],
                            ref_idx: [l0c.ref_idx[0], l1c.ref_idx[1]],
                        };
                        len += 1;
                    }
                }
                comb_idx += 1;
            }
        }
        let num_ref = if self.slice_kind == SliceKind::B {
            self.refs_l0.len().min(self.refs_l1.len())
        } else {
            self.refs_l0.len()
        };
        let mut zero_idx = 0usize;
        while len < max {
            let r = if zero_idx < num_ref { zero_idx as u8 } else { 0 };
            if self.slice_kind == SliceKind::B {
                cands[len] = MotionEnc {
                    flags: 3,
                    mv: [[0, 0]; 2],
                    ref_idx: [r, r],
                };
                len += 1;
            } else {
                cands[len] = MotionEnc {
                    flags: 1,
                    mv: [[0, 0]; 2],
                    ref_idx: [r, 0],
                };
                len += 1;
            }
            zero_idx += 1;
        }
        (cands, len)
    }

    /// AMVP predictor list for list `lx` and target reference `ref_idx`,
    /// mirroring decoder `amvp` including reference scaling and temporal MVP.
    fn amvp_mvps(&self, x: usize, y: usize, n: usize, lx: usize, ref_idx: usize) -> [[i32; 2]; 2] {
        let cur_zs = self.zs(x, y);
        let (xi, yi) = (x as i32, y as i32);
        let (wi, hi) = (n as i32, n as i32);
        let ly = 1 - lx;
        let list = |l: usize| -> &[&RefPic] {
            if l == 0 {
                self.refs_l0
            } else {
                self.refs_l1
            }
        };
        let target = list(lx)[ref_idx];
        let a_pos = [(xi - 1, yi + hi), (xi - 1, yi + hi - 1)];
        let b_pos = [(xi + wi, yi - 1), (xi + wi - 1, yi - 1), (xi - 1, yi - 1)];
        let cand_a: Vec<Option<MotionEnc>> = a_pos.iter().map(|&(px, py)| self.inter_neighbor(px, py, cur_zs)).collect();
        let cand_b: Vec<Option<MotionEnc>> = b_pos.iter().map(|&(px, py)| self.inter_neighbor(px, py, cur_zs)).collect();
        let direct = |m: &MotionEnc| -> Option<[i32; 2]> {
            if m.flags & (1 << lx) != 0 && list(lx)[m.ref_idx[lx] as usize].poc == target.poc {
                return Some(m.mv[lx]);
            }
            if m.flags & (1 << ly) != 0 && list(ly)[m.ref_idx[ly] as usize].poc == target.poc {
                return Some(m.mv[ly]);
            }
            None
        };
        let scaled = |m: &MotionEnc| -> Option<[i32; 2]> {
            for l in [lx, ly] {
                if m.flags & (1 << l) != 0 {
                    let r = list(l)[m.ref_idx[l] as usize];
                    if r.poc == target.poc {
                        return Some(m.mv[l]);
                    }
                    return Some(scale_mv(m.mv[l], self.poc - r.poc, self.poc - target.poc));
                }
            }
            None
        };
        let mut mv_a: Option<[i32; 2]> = None;
        for m in cand_a.iter().flatten() {
            if mv_a.is_none() {
                mv_a = direct(m);
            }
        }
        for m in cand_a.iter().flatten() {
            if mv_a.is_none() {
                mv_a = scaled(m);
            }
        }
        let any_a = cand_a.iter().any(Option::is_some);
        let mut mv_b: Option<[i32; 2]> = None;
        for m in cand_b.iter().flatten() {
            if mv_b.is_none() {
                mv_b = direct(m);
            }
        }
        if !any_a && mv_b.is_some() {
            mv_a = mv_b;
        }
        if !any_a {
            mv_b = None;
            for m in cand_b.iter().flatten() {
                if mv_b.is_none() {
                    mv_b = scaled(m);
                }
            }
        }
        let mut list_mvp: Vec<[i32; 2]> = Vec::with_capacity(3);
        if let Some(a) = mv_a {
            list_mvp.push(a);
        }
        if let Some(b) = mv_b {
            if mv_a != Some(b) {
                list_mvp.push(b);
            }
        }
        if list_mvp.len() < 2 && self.h.temporal_mvp && self.collocated.is_some() {
            if let Some(t) = self.temporal_mv(x, y, n, lx, ref_idx) {
                list_mvp.push(t);
            }
        }
        while list_mvp.len() < 2 {
            list_mvp.push([0, 0]);
        }
        [list_mvp[0], list_mvp[1]]
    }

    /// Evaluate one inter CU candidate: motion-compensated prediction,
    /// transform/quantise/reconstruct all components, and return the RD cost
    /// and reconstruction. `merge_idx` is `Some(i)` when the motion is coded
    /// through merge index `i` (skip is then allowed if the residual is all
    /// zero); `None` means explicit AMVP motion. An all-zero residual for AMVP
    /// is represented as `skip == true, merge_idx == None` (`rqt_root_cbf` = 0).
    fn eval_inter_into(&self, x: usize, y: usize, n: usize, motion: MotionEnc, merge_idx: Option<usize>, motion_bits: f64, cutoff: f64, preds: &mut PredSet, out: &mut InterEval) {
        let lambda = self.lambda();
        self.motion_predict_into(x, y, n, &motion, preds);
        // Prediction SSE (used when the residual quantises to zero) is
        // accumulated in the residual-extraction loops below: the previous
        // code walked source and prediction a second time just to sum d*d for
        // luma and both chroma components on every RD trial.
        let src0 = &self.src[0];
        let mut pred_sse = 0u64;
        let (sx, sy, _) = self.chroma_geo(n);
        let nc = n >> sx;
        let xb = x >> sx;
        // Luma residual. One stack residual/levels/recon scratch set is reused
        // for luma and every chroma block; only the candidate's final blocks
        // are copied into owned `Vec`s.
        let mut residual_buf = [0i32; 1024];
        let residual = &mut residual_buf[..n * n];
        for yy in 0..n {
            let sr = (y + yy) * src0.stride + x;
            let srow = &src0.data[sr..sr + n];
            let prow = &preds.luma[yy * n..(yy + 1) * n];
            let rrow = &mut residual[yy * n..(yy + 1) * n];
            for xx in 0..n {
                let d = i32::from(srow[xx]) - i32::from(prow[xx]);
                rrow[xx] = d;
                pred_sse += (d * d) as u64;
            }
        }
        out.luma_levels.resize(n * n, 0);
        out.luma_recon.resize(n * n, 0);
        let luma_sse = Self::quant_recon(
            residual,
            &preds.luma,
            n,
            self.qp_dequant_y,
            self.bd_y,
            0,
            x,
            y,
            TransformKind::Dct,
            &mut out.luma_levels[..n * n],
            &mut out.luma_recon[..n * n],
        );
        let mut total_abs: i64 = out.luma_levels.iter().map(|&l| i64::from(l.abs())).sum();
        // A nonzero luma level rules out skip. Chroma can only add
        // distortion and absolute levels. Ties keep the earlier candidate.
        let luma_zero = total_abs == 0;
        if !luma_zero && lambda.mul_add(4.0 + total_abs as f64 + motion_bits, luma_sse as f64) >= cutoff {
            out.skip = false;
            out.cost = f64::INFINITY;
            return;
        }
        let mut sse = luma_sse;
        // Chroma residual, in the same block layout as intra. Reuse the
        // candidate's outer/inner Vec allocations across RD trials.
        if self.chroma {
            if out.chroma.len() < 2 {
                out.chroma.resize_with(2, Vec::new);
            }
            for (ci, c) in (1..3usize).enumerate() {
                let plist = if ci == 0 { &preds.cb } else { &preds.cr };
                let sp = &self.src[c];
                let blocks = &mut out.chroma[ci];
                if blocks.len() < plist.len() {
                    blocks.resize_with(plist.len(), || ChromaBlock {
                        x: 0,
                        y: 0,
                        n: 0,
                        levels: Vec::new(),
                        recon: Vec::new(),
                    });
                }
                for (bi, bp) in plist.iter().enumerate() {
                    let (bx, by, bn, bdata) = (bp.0, bp.1, bp.2, &bp.3);
                    let area = bn * bn;
                    for yy in 0..bn {
                        let sr = (by + yy) * sp.stride + bx;
                        let srow = &sp.data[sr..sr + bn];
                        let prow = &bdata[yy * bn..(yy + 1) * bn];
                        let rrow = &mut residual_buf[yy * bn..(yy + 1) * bn];
                        for xx in 0..bn {
                            let d = i32::from(srow[xx]) - i32::from(prow[xx]);
                            rrow[xx] = d;
                            pred_sse += (d * d) as u64;
                        }
                    }
                    let blk = &mut blocks[bi];
                    blk.x = bx;
                    blk.y = by;
                    blk.n = bn;
                    blk.levels.resize(area, 0);
                    blk.recon.resize(area, 0);
                    let bsse = Self::quant_recon(
                        &residual_buf[..area],
                        bdata,
                        bn,
                        self.qp_dequant_c,
                        self.bd_c,
                        c,
                        bx,
                        by,
                        TransformKind::Dct,
                        &mut blk.levels[..area],
                        &mut blk.recon[..area],
                    );
                    total_abs += blk.levels.iter().map(|&l| i64::from(l.abs())).sum::<i64>();
                    sse += bsse;
                }
                blocks.truncate(plist.len());
            }
        } else {
            out.chroma.clear();
        }
        if total_abs == 0 {
            // No residual at all: skip for merge, rqt_root_cbf = 0 for AMVP.
            out.luma_levels.clear();
            out.luma_recon.clear();
            out.luma_recon.extend_from_slice(&preds.luma);
            if self.chroma {
                if out.chroma.len() < 2 {
                    out.chroma.resize_with(2, Vec::new);
                }
                for (ci, c) in (1..3usize).enumerate() {
                    let plist = if ci == 0 { &preds.cb } else { &preds.cr };
                    let blocks = &mut out.chroma[ci];
                    if blocks.len() < plist.len() {
                        blocks.resize_with(plist.len(), || ChromaBlock {
                            x: 0,
                            y: 0,
                            n: 0,
                            levels: Vec::new(),
                            recon: Vec::new(),
                        });
                    }
                    for (bi, bp) in plist.iter().enumerate() {
                        let area = bp.2 * bp.2;
                        let blk = &mut blocks[bi];
                        blk.x = bp.0;
                        blk.y = bp.1;
                        blk.n = bp.2;
                        blk.levels.clear();
                        blk.levels.resize(area, 0);
                        blk.recon.clear();
                        blk.recon.extend_from_slice(&bp.3);
                    }
                    blocks.truncate(plist.len());
                    let _ = c;
                }
            } else {
                out.chroma.clear();
            }
            out.motion = motion;
            out.merge_idx = merge_idx;
            out.skip = true;
            out.cost = lambda.mul_add(2.0 + motion_bits, pred_sse as f64);
            return;
        }
        // A chroma-only residual (`luma_zero && !chroma_zero`) is coded with
        // cbf_luma = 0 and no luma residual; the transform-tree writer below
        // emits that flag. (When both are zero we returned as skip /
        // rqt_root_cbf = 0 above, so an inter depth-0 CU never reaches the
        // inferred-cbf_luma = 1 case with an all-zero luma block.)
        let cost = lambda.mul_add(4.0 + total_abs as f64 + motion_bits, sse as f64);
        let _ = (xb, nc, sy);
        out.motion = motion;
        out.merge_idx = merge_idx;
        out.skip = false;
        out.cost = cost;
    }

    /// Multi-scale search in quarter-luma units. Both schedules end
    /// with full-resolution SAD, so the caller can reuse the winning score.
    fn search_mv(&self, l: usize, ref_idx: u8, x: usize, y: usize, n: usize, starts: &[[i32; 2]]) -> (u32, [i32; 2]) {
        self.search_mv_steps(l, ref_idx, x, y, n, starts, &ME_STEPS)
    }

    fn search_mv_steps(&self, l: usize, ref_idx: u8, x: usize, y: usize, n: usize, starts: &[[i32; 2]], steps: &[i32]) -> (u32, [i32; 2]) {
        let mut best = (self.luma_sad_single(l, ref_idx, x, y, n, starts[0]), starts[0]);
        for (i, &mv) in starts.iter().enumerate().skip(1) {
            if starts[..i].contains(&mv) {
                continue;
            }
            let sad = self.luma_sad_single_limit(l, ref_idx, x, y, n, mv, best.0);
            if sad < best.0 {
                best = (sad, mv);
            }
        }
        let sub = ME_COARSE_SUBSAMPLE;
        let dirs: &[(i32, i32)] = &[(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)];
        let mut was_coarse = false;
        for &step in steps {
            // Coarse integer stages may use a subsampled SAD. From here on
            // the centre is integer-pel, so every neighbour stays integer.
            let coarse = sub > 1 && step >= 8;
            let mut best_mv = if coarse { [best.1[0] & !3, best.1[1] & !3] } else { best.1 };
            let sad_of = |this: &Self, mv: [i32; 2], limit: u32| -> u32 {
                if coarse {
                    this.luma_sad_single_coarse(l, ref_idx, x, y, n, mv, sub, limit)
                } else {
                    this.luma_sad_single_limit(l, ref_idx, x, y, n, mv, limit)
                }
            };
            let mut cur_sad = if coarse == was_coarse && best_mv == best.1 { best.0 } else { sad_of(self, best_mv, u32::MAX) };
            was_coarse = coarse;
            let mut previous: Option<[i32; 2]> = None;
            let iterations = if step >= 8 { 6 } else { 4 };
            for _ in 0..iterations {
                let cur = best_mv;
                let mut improved = false;
                for &(dx, dy) in dirs {
                    let mv = [(cur[0] + dx * step).clamp(-512, 512), (cur[1] + dy * step).clamp(-512, 512)];
                    if mv == cur {
                        continue;
                    }
                    // Same metric and step: the previous neighbourhood
                    // cannot beat the incumbent, even for a partial SAD
                    // rejected above the earlier (higher) threshold.
                    if let Some(p) = previous {
                        if [0, 1].iter().all(|&i| mv[i] == p[i] || mv[i] == p[i] + step || mv[i] == p[i] - step) {
                            continue;
                        }
                    }
                    let sad = sad_of(self, mv, cur_sad);
                    if sad < cur_sad {
                        best_mv = mv;
                        cur_sad = sad;
                        improved = true;
                    }
                }
                previous = Some(cur);
                if !improved {
                    break;
                }
            }
            best = (cur_sad, best_mv);
        }
        best
    }

    /// Choose the best inter candidate for a CU. Merge candidates and the
    /// searched AMVP / bi-predictive motions are first ranked by a cheap
    /// luma-SAD distortion estimate plus their motion-syntax bits; only the
    /// best `INTER_TOP` candidates are fully
    /// transform/quantise evaluated. This replaces up to eight full RD trials
    /// per leaf and is the main inter speed lever.
    fn choose_inter(&self, x: usize, y: usize, n: usize) -> Option<InterEval> {
        if self.slice_kind == SliceKind::I {
            return None;
        }
        let (merge_n, l0_n, l1_n, bi_n) = (2usize, 2usize, 2usize, 2usize);
        let lambda = self.lambda();
        let (merge, merge_len) = self.merge_candidates(x, y, n);
        // All ranking buffers are fixed-size stack arrays: this function runs
        // for every inter leaf, and the previous five heap `Vec`s per leaf
        // showed up in malloc/free profile samples.
        let mut ranked = [(0u32, 0usize); 5];
        let mut top2 = [u32::MAX; 2];
        for (i, m) in merge[..merge_len].iter().enumerate() {
            let limit = if i < 2 { u32::MAX } else { top2[1] };
            let sad = self.luma_sad_motion_limit(x, y, n, m, limit);
            ranked[i] = (sad, i);
            if sad < top2[1] {
                top2[1] = sad;
                if top2[1] < top2[0] {
                    top2.swap(0, 1);
                }
            }
        }
        let ranked = &mut ranked[..merge_len];
        ranked.sort_unstable();
        let approx_cost = |sad: u32, bits: f64| -> f64 {
            let nn = (n * n) as f64;
            lambda.mul_add(bits, (sad as f64) * (sad as f64) / nn)
        };
        // (approx RD cost, motion, merge index, motion bits); max 2 merge + 2
        // L0 + 2 L1 + 4 bi combinations = 10.
        let mut approx = [(0.0f64, MotionEnc::default(), None::<usize>, 0.0f64); 12];
        let mut alen = 0usize;
        for &(sad, i) in ranked.iter().take(merge_n.min(2)) {
            let bits = 2.0 + i as f64;
            approx[alen] = (approx_cost(sad, bits), merge[i], Some(i), bits);
            alen += 1;
        }
        let extra_ref_bits = if self.refs_l0.len() + self.refs_l1.len() > 2 { 2.0 } else { 0.0 };
        let merge_best_sad = ranked.first().map_or(u32::MAX, |&(s, _)| s);
        let skip_thresh = if self.high_detail {
            // High-detail inter benefits from the same merge-SAD search skip
            // as low-detail content; measured on mandelbrot it cuts P/B time
            // by ~1.6-1.8x while staying inside the 1% BD-rate budget.
            0.5
        } else if self.slice_kind == SliceKind::P && self.h.max_num_reorder_pics == 0 {
            // Single-slice low-detail P streams have compression headroom from
            // the P-only tuning (measured BD-rate -3.62% before this change);
            // tiled streams do not (2x2 tiles sit at +0.07%), so only the
            // single-slice path takes the earlier merge/skip exit.
            if self.h.tiles == 1 {
                // 2.2 measured BD-rate +0.29% on the QP22..30 P-only sweep
                // (better than 2.0's +0.42%) with the same runtime.
                2.2
            } else {
                1.0
            }
        } else {
            ME_SKIP_SAD_PER_PIXEL
        };
        let skip_search = skip_thresh > 0.0 && (merge_best_sad as f64) <= skip_thresh * (n * n) as f64;
        if !skip_search {
            debug_assert!(self.refs_l0.len() <= 4 && self.refs_l1.len() <= 4);
            let mut best_l0 = [(u32::MAX, 0u8, [0i32; 2]); 4];
            let mut shared_mv = [0i32; 2];
            for (r, slot) in best_l0.iter_mut().enumerate().take(self.refs_l0.len()) {
                let r = r as u8;
                let mvps = self.amvp_mvps(x, y, n, 0, r as usize);
                let starts = [[0, 0], mvps[0], mvps[1]];
                // Ref0 gets the full multi-scale search. Additional refs start
                // from ref0's motion and the ordinary predictors, then refine
                // locally: motion is highly correlated across references, so
                // the full [32,8,2] sweep is redundant on refs 1..3.
                let (sad, mv) = if r > 0 {
                    let local_starts = [shared_mv, starts[0], starts[1], starts[2]];
                    self.search_mv_steps(0, r, x, y, n, &local_starts, &[4, 2])
                } else {
                    self.search_mv(0, r, x, y, n, &starts)
                };
                if r == 0 {
                    shared_mv = mv;
                }
                *slot = (sad, r, mv);
            }
            let l0_len = self.refs_l0.len();
            best_l0[..l0_len].sort_unstable_by_key(|e| e.0);
            let l0_take = l0_len.min(l0_n);
            let mut best_l1 = [(u32::MAX, 0u8, [0i32; 2]); 4];
            let mut l1_len = 0usize;
            if self.slice_kind == SliceKind::B {
                let mut shared_mv = [0i32; 2];
                for (r, slot) in best_l1.iter_mut().enumerate().take(self.refs_l1.len()) {
                    let r = r as u8;
                    let mvps = self.amvp_mvps(x, y, n, 1, r as usize);
                    let starts = [[0, 0], mvps[0], mvps[1]];
                    let (sad, mv) = if r > 0 {
                        let local_starts = [shared_mv, starts[0], starts[1], starts[2]];
                        self.search_mv_steps(1, r, x, y, n, &local_starts, &[4, 2])
                    } else {
                        self.search_mv(1, r, x, y, n, &starts)
                    };
                    if r == 0 {
                        shared_mv = mv;
                    }
                    *slot = (sad, r, mv);
                }
                l1_len = self.refs_l1.len();
                best_l1[..l1_len].sort_unstable_by_key(|e| e.0);
            }
            let l1_take = l1_len.min(l1_n);
            for &(sad, r, mv) in &best_l0[..l0_take] {
                let bits = 12.0 + extra_ref_bits;
                let motion = MotionEnc {
                    flags: 1,
                    mv: [mv, [0, 0]],
                    ref_idx: [r, 0],
                };
                approx[alen] = (approx_cost(sad, bits), motion, None, bits);
                alen += 1;
            }
            if self.slice_kind == SliceKind::B {
                for &(sad, r, mv) in &best_l1[..l1_take] {
                    let bits = 12.0 + extra_ref_bits;
                    let motion = MotionEnc {
                        flags: 2,
                        mv: [[0, 0], mv],
                        ref_idx: [0, r],
                    };
                    approx[alen] = (approx_cost(sad, bits), motion, None, bits);
                    alen += 1;
                }
                // Bi-predictive combinations of the best L0/L1 motions. SAD of
                // the averaged prediction is estimated from the two uni SADs.
                for i in 0..l0_take.min(bi_n) {
                    for j in 0..l1_take.min(bi_n) {
                        let (s0, r0, mv0) = best_l0[i];
                        let (s1, r1, mv1) = best_l1[j];
                        let bits = 12.0 + 6.0 + extra_ref_bits + if i + j > 0 { 2.0 } else { 0.0 };
                        let motion = MotionEnc {
                            flags: 3,
                            mv: [mv0, mv1],
                            ref_idx: [r0, r1],
                        };
                        // Average prediction usually has lower error than either
                        // source; use the smaller uni SAD as a conservative proxy.
                        approx[alen] = (approx_cost(s0.min(s1), bits), motion, None, bits);
                        alen += 1;
                    }
                }
            }
        }
        approx[..alen].sort_by(|a, b| a.0.total_cmp(&b.0));
        let top = if self.high_detail {
            4
        } else if self.slice_kind == SliceKind::P && self.h.max_num_reorder_pics == 0 {
            // One full trial on the single-slice low-detail P path; 2x2
            // tiled P keeps two because its RD margin is spent on tile
            // boundaries. A 3x3/4x4 grid gets a third trial to recover the
            // tile-boundary RD loss while still cutting per-tile work.
            if self.h.tiles == 1 {
                2
            } else if self.h.tiles >= 3 {
                INTER_TOP
            } else {
                2
            }
        } else if self.h.tiles == 1 && self.h.tile_rows_eff() == 1 {
            4
        } else {
            INTER_TOP
        };
        // At coarse quantisation (high QP) the stream is small and each mode
        // decision matters proportionally more, so spend one extra full RD
        // trial to close the gap to x265's exhaustive search. Gated on QP so
        // the QP26 speed operating point is unchanged.
        let top = if self.h.qp >= 30 { (top + 1).min(5) } else { top };
        let mut best = InterEval::empty();
        let mut scratch = InterEval::empty();
        let mut preds = PredSet::empty();
        let mut have_best = false;
        for (_, motion, merge_idx, bits) in approx[..alen].iter().take(top) {
            self.eval_inter_into(x, y, n, *motion, *merge_idx, *bits, if have_best { best.cost } else { f64::INFINITY }, &mut preds, &mut scratch);
            let is_skip = scratch.skip;
            if !have_best || scratch.cost < best.cost {
                std::mem::swap(&mut best, &mut scratch);
                have_best = true;
            }
            if is_skip {
                break;
            }
        }
        have_best.then_some(best)
    }

    /// Encode one leaf CU: try intra (and, in a P/B slice, inter candidates)
    /// and emit the cheaper one.
    fn encode_leaf(&mut self, x: usize, y: usize, log2cb: usize, depth: u8) {
        if let Some(replay) = self.replay {
            let leaf = &replay[self.replay_idx];
            self.replay_idx += 1;
            match leaf {
                CachedLeaf::Intra {
                    luma_mode,
                    luma_levels,
                    luma_recon,
                    chroma,
                } => {
                    self.emit_intra(x, y, log2cb, depth, *luma_mode, luma_levels, luma_recon, chroma.as_ref());
                }
                CachedLeaf::NxN(candidate) => {
                    self.emit_intra_nxn(x, y, log2cb, depth, candidate);
                }
                CachedLeaf::Inter(ev) => {
                    self.emit_inter(x, y, log2cb, depth, ev);
                }
            }
            return;
        }
        let n = 1usize << log2cb;
        let mut inter_eval: Option<InterEval> = None;
        if self.slice_kind != SliceKind::I {
            if let Some(ev) = self.choose_inter(x, y, n) {
                let skip_intra = if ev.skip {
                    true
                } else {
                    let mut abs_sum: i64 = ev.luma_levels.iter().map(|&l| i64::from(l.abs())).sum();
                    for comp in &ev.chroma {
                        for blk in comp {
                            abs_sum += blk.levels.iter().map(|&l| i64::from(l.abs())).sum::<i64>();
                        }
                    }
                    let th = if self.high_detail {
                        f64::INFINITY
                    } else if self.slice_kind == SliceKind::P && self.h.max_num_reorder_pics == 0 && self.h.tiles == 1 {
                        // Single-slice P leaves with mild residual skip the
                        // intra RD search; the P-only BD-rate margin pays for
                        // it, while the tiled 8T path keeps the original
                        // threshold to stay within 1% of x265.
                        1.0
                    } else {
                        INTRA_SKIP_LEVELS_PER_PIXEL
                    };
                    (abs_sum as f64) <= th * (n * n) as f64
                };
                if skip_intra {
                    if self.record {
                        self.cache.push(CachedLeaf::Inter(ev.clone()));
                    }
                    self.emit_inter(x, y, log2cb, depth, &ev);
                    return;
                }
                inter_eval = Some(ev);
            }
        }
        let mut refs = RefSamples::new();
        let (luma_mode, luma_levels, luma_recon, luma_sse) = self.choose_luma(x, y, n, &mut refs);
        let chroma = self.choose_chroma(x, y, n, luma_mode, &mut refs);
        let lambda = self.lambda();
        let mut intra_abs: i64 = luma_levels.iter().map(|&l| i64::from(l.abs())).sum();
        if let Some(ch) = &chroma {
            for comp in &ch.comps {
                for blk in comp {
                    intra_abs += blk.levels.iter().map(|&l| i64::from(l.abs())).sum::<i64>();
                }
            }
        }
        let chroma_sse = chroma.as_ref().map_or(0, |c| c.sse);
        let mut intra_cost = lambda.mul_add(4.0 + intra_abs as f64, (luma_sse + chroma_sse) as f64);
        // Intra NxN is only available at the minimum CU size. x265 spends
        // most of its intra bits on such 4x4 partitions, so evaluate them for
        // 4:2:0/4:0:0 whenever the leaf is chosen.
        let mut nxn: Option<NxNBest> = None;
        if log2cb == MIN_CB_LOG2 && (self.h.chroma_format_idc == 1 || self.h.chroma_format_idc == 0) {
            if let Some(candidate) = self.choose_intra_nxn(x, y, &mut refs) {
                if candidate.cost < intra_cost {
                    intra_cost = candidate.cost;
                    nxn = Some(candidate);
                }
            }
        }
        if let Some(ev) = inter_eval {
            if ev.cost <= intra_cost {
                if self.record {
                    self.cache.push(CachedLeaf::Inter(ev.clone()));
                }
                self.emit_inter(x, y, log2cb, depth, &ev);
                return;
            }
        }
        if let Some(candidate) = nxn {
            if self.record {
                self.cache.push(CachedLeaf::NxN(candidate.clone()));
            }
            self.emit_intra_nxn(x, y, log2cb, depth, &candidate);
            return;
        }
        if self.record {
            self.cache.push(CachedLeaf::Intra {
                luma_mode,
                luma_levels: luma_levels.clone(),
                luma_recon: luma_recon.clone(),
                chroma: chroma.clone(),
            });
        }
        self.emit_intra(x, y, log2cb, depth, luma_mode, &luma_levels, &luma_recon, chroma.as_ref());
    }

    /// Emit an intra CU: skip/pred-mode flag when the slice is inter, part
    /// mode at the minimum CU size, intra modes, chroma mode, transform tree
    /// and reconstruction commit.
    #[allow(clippy::too_many_arguments)]
    fn emit_intra(&mut self, x: usize, y: usize, log2cb: usize, depth: u8, luma_mode: u8, luma_levels: &[i32], luma_recon: &[u16], chroma: Option<&ChromaChoice>) {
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
        self.encode_transform_tree_intra(x, y, log2cb, luma_mode, luma_levels, chroma);

        for yy in 0..n {
            let dr = (y + yy) * self.recon[0].stride + x;
            let dst = &mut self.recon[0].data[dr..dr + n];
            let src = &luma_recon[yy * n..(yy + 1) * n];
            dst.copy_from_slice(src);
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
        let nz = u8::from(luma_levels.iter().any(|&l| l != 0));
        crate::pic::PicState::fill4(&mut self.nz4, self.w4, x, y, n, n, nz);
        let id = self.next_cu_id;
        self.next_cu_id += 1;
        crate::pic::PicState::fill4(&mut self.cu_id4, self.w4, x, y, n, n, id);
    }

    /// Emit an `NxN` intra CU: four 4x4 luma prediction blocks with their own
    /// modes (each a DST-VII transform), one chroma prediction mode, and the
    /// forced transform split into four 4x4 luma TUs. For 4:2:0 the single
    /// 4x4 chroma TU of each component is coded with the fourth luma TU, after
    /// the chroma CBF flags at the 8x8 root.
    fn emit_intra_nxn(&mut self, x: usize, y: usize, log2cb: usize, depth: u8, best: &NxNBest) {
        debug_assert_eq!(log2cb, MIN_CB_LOG2);
        let n = 1usize << log2cb;
        if self.slice_kind != SliceKind::I {
            let cond_l = x > 0 && self.skip4[(y >> 2) * self.w4 + ((x - 1) >> 2)];
            let cond_a = y > 0 && self.skip4[((y - 1) >> 2) * self.w4 + (x >> 2)];
            self.cab.bin(CTX_CU_SKIP + usize::from(cond_l) + usize::from(cond_a), 0);
            self.cab.bin(CTX_PRED_MODE, 1);
        }
        // part_mode: 0 = NxN for an intra CU at MinCbSizeY.
        self.cab.bin(CTX_PART_MODE, 0);
        // All prev_intra_luma_pred_flag bins come before any mode itself.
        for j in 0..4 {
            self.cab.bin(CTX_PREV_INTRA_LUMA_PRED, u8::from(best.mpm_idx[j].is_some()));
        }
        for j in 0..4 {
            let mode = best.modes[j];
            if let Some(idx) = best.mpm_idx[j] {
                for _ in 0..idx.min(2) {
                    self.cab.bypass(1);
                }
                if idx < 2 {
                    self.cab.bypass(0);
                }
            } else {
                let mut sorted = best.mpm[j];
                sorted.sort_unstable();
                let mut raw = None;
                for r in 0..32u8 {
                    let mut m = r;
                    for &cm in &sorted {
                        if m >= cm {
                            m += 1;
                        }
                    }
                    if m == mode {
                        raw = Some(r);
                        break;
                    }
                }
                let raw = raw.ok_or_else(|| crate::Error::invalid("encoder: mode not representable as rem_intra_luma_pred_mode")).unwrap_or(0);
                self.cab.bypass_bits(5, u32::from(raw));
            }
        }
        if let Some(ch) = &best.chroma {
            if ch.icpm == 4 {
                self.cab.bin(CTX_INTRA_CHROMA_PRED_MODE, 0);
            } else {
                self.cab.bin(CTX_INTRA_CHROMA_PRED_MODE, 1);
                self.cab.bypass_bits(2, u32::from(ch.icpm));
            }
        }
        let fmt = self.h.chroma_format_idc;
        let chroma_sse = best.chroma.as_ref().map_or(0, |c| c.sse);
        self.sse += chroma_sse;
        // Transform tree, root (8x8): chroma CBFs only; the split itself is
        // implied by intra NxN, so no split_transform_flag is coded.
        if let Some(ch) = &best.chroma {
            for ci in 0..2 {
                let nz = !ch.comps[ci][0].levels.iter().all(|&l| l == 0);
                self.cab.bin(CTX_CBF_CHROMA, u8::from(nz));
            }
        }
        for p in 0..4 {
            let levels = &best.luma_levels[p];
            let luma_cbf = !levels.iter().all(|&l| l == 0);
            self.cab.bin(CTX_CBF_LUMA, u8::from(luma_cbf));
            if luma_cbf {
                encode_residual_block(&mut self.cab, levels, 2, 0, best.modes[p], fmt);
            }
            if p == 3 {
                if let Some(ch) = &best.chroma {
                    for (ci, comp) in ch.comps.iter().enumerate() {
                        let blk = &comp[0];
                        if !blk.levels.iter().all(|&l| l == 0) {
                            encode_residual_block(&mut self.cab, &blk.levels, 2, ci + 1, ch.mode, fmt);
                        }
                    }
                }
            }
        }
        // Commit reconstruction and per-4x4 coding state.
        for p in 0..4 {
            let xp = x + (p & 1) * 4;
            let yp = y + (p >> 1) * 4;
            let recon = &best.luma_recon[p];
            let pl = &mut self.recon[0];
            for yy in 0..4 {
                pl.data[(yp + yy) * pl.stride + xp..(yp + yy) * pl.stride + xp + 4].copy_from_slice(&recon[yy * 4..(yy + 1) * 4]);
            }
        }
        if let Some(ch) = &best.chroma {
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
        let id = self.next_cu_id;
        self.next_cu_id += 1;
        crate::pic::PicState::fill4(&mut self.depth4, self.w4, x, y, n, n, depth);
        crate::pic::PicState::fill4(&mut self.pred4, self.w4, x, y, n, n, 0u8);
        crate::pic::PicState::fill4(&mut self.skip4, self.w4, x, y, n, n, false);
        crate::pic::PicState::fill4(&mut self.cu_id4, self.w4, x, y, n, n, id);
        for p in 0..4 {
            let xp = x + (p & 1) * 4;
            let yp = y + (p >> 1) * 4;
            crate::pic::PicState::fill4(&mut self.mode4, self.w4, xp, yp, 4, 4, best.modes[p]);
            let nz = u8::from(best.luma_levels[p].iter().any(|&l| l != 0));
            crate::pic::PicState::fill4(&mut self.nz4, self.w4, xp, yp, 4, 4, nz);
        }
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
                        // inter_pred_idc: 0=L0, 1=L1, 2=BI. For 2Nx2N
                        // (w+h != 12): BI is bin 1 in CTX_INTER_PRED_IDC+depth;
                        // otherwise a second bin (0=L0, 1=L1) in ctx+4.
                        if ev.motion.flags == 3 {
                            self.cab.bin(CTX_INTER_PRED_IDC + depth as usize, 1);
                        } else {
                            self.cab.bin(CTX_INTER_PRED_IDC + depth as usize, 0);
                            self.cab.bin(CTX_INTER_PRED_IDC + 4, u8::from(ev.motion.flags == 2));
                        }
                    }
                    for l in 0..2usize {
                        if ev.motion.flags & (1 << l) == 0 {
                            continue;
                        }
                        let active = if l == 0 { self.refs_l0.len() } else { self.refs_l1.len() };
                        let r = ev.motion.ref_idx[l] as usize;
                        // ref_idx_lX: truncated unary, first two bins context-coded.
                        if active > 1 {
                            let cmax = active - 1;
                            let mut i = 0usize;
                            while i < cmax {
                                let bin = u8::from(r > i);
                                if i < 2 {
                                    self.cab.bin(CTX_REF_IDX + i, bin);
                                } else {
                                    self.cab.bypass(bin);
                                }
                                if bin == 0 {
                                    break;
                                }
                                i += 1;
                            }
                        }
                        let mvps = self.amvp_mvps(x, y, n, l, r);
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
            let dr = (y + yy) * self.recon[0].stride + x;
            let dst = &mut self.recon[0].data[dr..dr + n];
            let src = &ev.luma_recon[yy * n..(yy + 1) * n];
            dst.copy_from_slice(src);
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
        let nz = u8::from(ev.luma_levels.iter().any(|&l| l != 0));
        crate::pic::PicState::fill4(&mut self.nz4, self.w4, x, y, n, n, nz);
        let id = self.next_cu_id;
        self.next_cu_id += 1;
        crate::pic::PicState::fill4(&mut self.cu_id4, self.w4, x, y, n, n, id);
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
        let x1 = x0 + size;
        let y1 = y0 + size;
        // A strong local edge inside the block is the thing a large DCT
        // cannot represent cheaply (ringing around the discontinuity). Flat
        // or gently varying blocks (the mean activity test) stay whole.
        // `max_diff` only grows, so once the edge threshold is crossed the
        // answer is already true and the rest of the block need not be read.
        let edge_threshold = ((12 + self.h.qp / 2) as f64 * SPLIT_SCALE) as u64;
        if self.h.bit_depth_luma <= 8 {
            // 8-bit fast path: every difference is at most 255 and a block
            // contributes at most 2*1024*255 < 2^19, so u32 accumulation is
            // exact. The accel helper vectorises the row scan where available
            // and preserves the per-row edge early exit.
            let thr = edge_threshold.min(u64::from(u32::MAX)) as u32;
            let (sum32, count32, max32, over) = accel::pixel::split_grad_8bit(&plane.data, stride, x0, y0, size, thr);
            if over {
                return true;
            }
            sum = u64::from(sum32);
            count = u64::from(count32);
            max_diff = u64::from(max32);
        } else {
            for y in y0..y1 {
                for x in x0..x1 {
                    let c = i64::from(plane.data[y * stride + x]);
                    if x + 1 < x1 {
                        let d = c.abs_diff(i64::from(plane.data[y * stride + x + 1]));
                        sum += d;
                        max_diff = max_diff.max(d);
                        count += 1;
                    }
                    if y + 1 < y1 {
                        let d = c.abs_diff(i64::from(plane.data[(y + 1) * stride + x]));
                        sum += d;
                        max_diff = max_diff.max(d);
                        count += 1;
                    }
                }
            }
        }
        if count == 0 {
            return false;
        }
        let activity = sum as f64 / count as f64;
        let qscale = 0.6 + self.h.qp as f64 / 32.0;
        let mean_threshold = if size == 32 { 14.0 * qscale * SPLIT_SCALE } else { 20.0 * qscale * SPLIT_SCALE };
        max_diff > edge_threshold || activity > mean_threshold
    }

    fn encode_quadtree(&mut self, x0: usize, y0: usize, log2cb: usize, depth: u8) -> crate::Result<()> {
        let size = 1usize << log2cb;
        let fits = x0 + size <= self.w && y0 + size <= self.hgt;
        let split = if log2cb > MIN_CB_LOG2 {
            if fits {
                let cond_l = x0 > 0 && self.depth4[(y0 >> 2) * self.w4 + ((x0 - 1) >> 2)] > depth;
                let cond_a = y0 > 0 && self.depth4[((y0 - 1) >> 2) * self.w4 + (x0 >> 2)] > depth;
                let mut want = self.want_split(x0, y0, size);
                // Early temporal-skip termination: when a large block's best
                // merge candidate is already (near) zero-residual, coding it
                // as one skip CU beats splitting it into many small CUs in
                // both bits and time. P is more aggressive than B because its
                // merge prediction is steadier; high-detail streams keep the
                // thorough split heuristic.
                let early_skip = if self.slice_kind == SliceKind::P && self.h.max_num_reorder_pics == 0 { 0.2 } else { 0.1 };
                if want && !self.high_detail && size >= 16 && self.slice_kind != SliceKind::I {
                    let (merge, merge_len) = self.merge_candidates(x0, y0, size);
                    let mut best = u32::MAX;
                    for m in &merge[..merge_len] {
                        best = best.min(self.luma_sad_motion_limit(x0, y0, size, m, best));
                    }
                    if (best as f64) <= early_skip * (size * size) as f64 {
                        want = false;
                    }
                }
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

    /// Encode one tile's CTBs (local raster within the tile) with its own
    /// CABAC stream. The tile is a complete slice segment, so the last CTB
    /// ends it with a terminate(1) bin.
    fn encode_slice_tile(&mut self) -> crate::Result<()> {
        let ctb_w = self.w.div_ceil(CTU_SIZE);
        let ctb_h = self.hgt.div_ceil(CTU_SIZE);
        let total = ctb_w * ctb_h;
        for rs in 0..total {
            self.write_ctb_sao(rs);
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

    /// Write the per-CTU SAO syntax before a CTU's CABAC data.
    fn write_ctb_sao(&mut self, rs: usize) {
        let Some(sao) = self.sao else {
            return;
        };
        let local_cw = self.w.div_ceil(CTU_SIZE);
        let global_cw = self.gw.div_ceil(CTU_SIZE);
        let global_ch = self.gh.div_ceil(CTU_SIZE);
        let grs = (self.gy0 / CTU_SIZE + rs / local_cw) * global_cw + self.gx0 / CTU_SIZE + rs % local_cw;
        let default = [SaoParams::default(); 3];
        let left = if grs % global_cw > 0 { sao[grs - 1] } else { default };
        let up = if grs >= global_cw { sao[grs - global_cw] } else { default };
        super::filter_enc::write_sao_ctb(
            &mut self.cab,
            grs,
            global_cw,
            global_ch,
            &left,
            &up,
            &sao[grs],
            self.h.sao,
            self.h.sao && self.chroma,
            self.chroma,
            self.bd_y,
            self.bd_c,
            self.tile_id,
            self.slice_addr,
            self.slice_addr[grs],
        );
    }

    fn encode_slice(&mut self) -> crate::Result<()> {
        let ctb_w = self.w.div_ceil(CTU_SIZE);
        let ctb_h = self.hgt.div_ceil(CTU_SIZE);
        let total = ctb_w * ctb_h;
        for rs in 0..total {
            self.write_ctb_sao(rs);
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
    encode_picture(h, src, recon, SliceSpec::intra(0))
}

/// Encode one picture (I, P or B) and return its complete NAL unit, without
/// exposing the motion field. `spec` supplies the slice kind, GOP-local POC,
/// active reference lists and live-reference set.
pub(crate) fn encode_picture(h: &EncoderHeaders, src: &[Plane; 3], recon: &mut [Plane; 3], spec: SliceSpec<'_>) -> crate::Result<Vec<u8>> {
    let mut field = MotionField::default();
    encode_picture_tracked(h, src, recon, spec, &mut field)
}

fn chroma_shift(chroma_format_idc: u8) -> (usize, usize) {
    match chroma_format_idc {
        1 => (1, 1),
        2 => (1, 0),
        _ => (0, 0),
    }
}

fn alloc_tile_planes(h: &EncoderHeaders, w: usize, hgt: usize) -> [Plane; 3] {
    let (sx, sy) = chroma_shift(h.chroma_format_idc);
    if h.chroma_format_idc == 0 {
        [Plane::new(w, hgt), Plane::new(0, 0), Plane::new(0, 0)]
    } else {
        let cw = w >> sx;
        let ch = hgt >> sy;
        [Plane::new(w, hgt), Plane::new(cw, ch), Plane::new(cw, ch)]
    }
}

/// Per-4×4 coding decisions of one encoded picture, kept so the loop-filter
/// pass can rebuild the decoder's filter state after the CABAC pass.
struct DecisionMaps {
    pred4: Vec<u8>,
    mv4: Vec<MotionEnc>,
    nz4: Vec<u8>,
    cu_id4: Vec<u32>,
    depth4: Vec<u8>,
    cu_count: u32,
}

/// Output of one tile worker: its CABAC substream, local reconstruction and
/// per-4x4 syntax maps (to merge into the global picture/filter state).
struct TileResult {
    cabac: Vec<u8>,
    recon: [Plane; 3],
    pred4: Vec<u8>,
    mv4: Vec<MotionEnc>,
    nz4: Vec<u8>,
    cu_id4: Vec<u32>,
    depth4: Vec<u8>,
    field: MotionField,
    cu_count: u32,
    /// First-pass leaf decisions, empty in the SAO replay pass.
    cache: Vec<CachedLeaf>,
}

/// Encode one tile into its own CABAC substream. The tile is treated as a
/// local picture for prediction/availability purposes (tile boundaries make
/// neighbours unavailable exactly as the decoder's tile rules do); temporal
/// MVP coordinates are kept global via `gx0/gy0/gw/gh`.
#[allow(clippy::too_many_arguments)]
fn encode_tile_payload(
    h: &EncoderHeaders,
    src_full: &[Plane; 3],
    spec: &SliceSpec<'_>,
    weights: Option<&PredWeightTable>,
    collocated: Option<&RefPic>,
    no_backward_pred: bool,
    tx0: usize,
    ty0: usize,
    tw: usize,
    th: usize,
    sao: Option<&[[SaoParams; 3]]>,
    tile_id: &[u32],
    slice_addr: &[i32],
    replay: Option<&[CachedLeaf]>,
    record: bool,
) -> crate::Result<TileResult> {
    let kind = spec.kind;
    let (sx, sy) = chroma_shift(h.chroma_format_idc);
    let mut tsrc = alloc_tile_planes(h, tw, th);
    for (c, plane) in tsrc.iter_mut().enumerate() {
        if c > 0 && h.chroma_format_idc == 0 {
            continue;
        }
        let (px, py) = (if c == 0 { tx0 } else { tx0 >> sx }, if c == 0 { ty0 } else { ty0 >> sy });
        let (lw, lh) = (plane.width, plane.height);
        for y in 0..lh {
            let src_row = (py + y) * src_full[c].stride + px;
            plane.data[y * plane.stride..y * plane.stride + lw].copy_from_slice(&src_full[c].data[src_row..src_row + lw]);
        }
    }
    let mut trecon = alloc_tile_planes(h, tw, th);
    let w4 = tw / 4;
    let h4 = th / 4;
    let qp_y = h.qp + 6 * (i32::from(h.bit_depth_luma) - 8);
    let qp_c = if h.chroma_format_idc == 0 {
        0
    } else {
        let qpi = h.qp.clamp(0, 57);
        chroma_qp(qpi, h.chroma_format_idc) + 6 * (i32::from(h.bit_depth_chroma) - 8)
    };
    let mut pic = Pic {
        h,
        src: &tsrc,
        recon: &mut trecon,
        cab: CabacEncoder::new(Contexts::init(
            match kind {
                SliceKind::I => 0,
                SliceKind::P => 1,
                SliceKind::B => 2,
            },
            h.qp,
        )),
        w: tw,
        hgt: th,
        w4,
        ctb_w: tw.div_ceil(CTU_SIZE),
        depth4: vec![0u8; w4 * h4],
        mode4: vec![1u8; w4 * h4],
        skip4: vec![false; w4 * h4],
        slice_kind: kind,
        high_detail: luma_activity(&tsrc[0], h.bit_depth_luma) > HIGH_DETAIL_ACTIVITY,
        pred4: vec![0u8; w4 * h4],
        mv4: vec![MotionEnc::default(); w4 * h4],
        nz4: vec![0u8; w4 * h4],
        cu_id4: vec![0u32; w4 * h4],
        next_cu_id: 1,
        gx0: tx0,
        gy0: ty0,
        gw: h.coded_width,
        gh: h.coded_height,
        refs_l0: spec.l0,
        refs_l1: spec.l1,
        weights: weights.cloned(),
        collocated,
        collocated_from_l0: spec.collocated_from_l0,
        no_backward_pred,
        poc: spec.poc,
        qp_dequant_y: qp_y,
        qp_dequant_c: qp_c,
        bd_y: h.bit_depth_luma,
        bd_c: h.bit_depth_chroma,
        sao,
        tile_id,
        slice_addr,
        sse: 0,
        chroma: h.chroma_format_idc != 0,
        replay,
        replay_idx: 0,
        record,
        cache: Vec::new(),
    };
    pic.encode_slice_tile()?;
    let w16 = tw.div_ceil(16);
    let h16 = th.div_ceil(16);
    let mut mdata = Vec::with_capacity(w16 * h16);
    for by in 0..h16 {
        for bx in 0..w16 {
            let i = (by * 4) * w4 + bx * 4;
            let mut m = Motion::default();
            if pic.pred4[i] != 0 {
                let e = pic.mv4[i];
                m.pred_flags = e.flags;
                for l in 0..2usize {
                    if e.flags & (1 << l) != 0 {
                        let r = if l == 0 { spec.l0[e.ref_idx[l] as usize] } else { spec.l1[e.ref_idx[l] as usize] };
                        m.mv[l] = [e.mv[l][0] as i16, e.mv[l][1] as i16];
                        m.ref_idx[l] = e.ref_idx[l] as i8;
                        m.ref_poc[l] = r.poc;
                    } else {
                        m.ref_idx[l] = -1;
                    }
                }
            }
            mdata.push(m);
        }
    }
    let field = MotionField { w16, h16, data: mdata };
    let cu_count = pic.next_cu_id;
    let pred4 = std::mem::take(&mut pic.pred4);
    let mv4 = std::mem::take(&mut pic.mv4);
    let nz4 = std::mem::take(&mut pic.nz4);
    let cu_id4 = std::mem::take(&mut pic.cu_id4);
    let depth4 = std::mem::take(&mut pic.depth4);
    let cabac = pic.cab.finish();
    let cache = std::mem::take(&mut pic.cache);
    Ok(TileResult {
        cabac,
        recon: trecon,
        pred4,
        mv4,
        nz4,
        cu_id4,
        depth4,
        field,
        cu_count,
        cache,
    })
}

/// Like [`encode_picture`], also filling `field` with the 16x16 collocated
/// motion map later pictures use for temporal MVP.
/// Parse the SPS/PPS this header description writes, for the loop-filter
/// wrapper's `PicState` construction and SAO selection.
fn parsed_ps(h: &EncoderHeaders) -> crate::Result<(crate::ps::Sps, crate::ps::Pps)> {
    let sps_nal = headers::sps_nal(h);
    let sps = crate::ps::parse_sps(&crate::nal::unescape(&sps_nal[2..]).data)?;
    let pps_nal = headers::pps_nal(h);
    let pps = crate::ps::parse_pps(&crate::nal::unescape(&pps_nal[2..]).data)?;
    Ok((sps, pps))
}

/// Rebuild the loop-filter input cells from a pass's decision maps.
fn filter_cells(maps: &DecisionMaps, spec: &SliceSpec<'_>, qp: i32) -> Vec<super::filter_enc::FilterCell> {
    let mut cells = vec![super::filter_enc::FilterCell::default(); maps.pred4.len()];
    for (i, cell) in cells.iter_mut().enumerate() {
        let e = maps.mv4[i];
        cell.pred_mode = u8::from(maps.pred4[i] != 0);
        cell.nz = maps.nz4[i];
        cell.qp_y = qp as i8;
        cell.cu_id = maps.cu_id4[i];
        cell.pred_flags = e.flags;
        for l in 0..2usize {
            cell.mv[l] = [e.mv[l][0].clamp(-32768, 32767) as i16, e.mv[l][1].clamp(-32768, 32767) as i16];
            if e.flags & (1 << l) != 0 {
                cell.ref_idx[l] = e.ref_idx[l] as i8;
                let r = if l == 0 { spec.l0.get(e.ref_idx[l] as usize) } else { spec.l1.get(e.ref_idx[l] as usize) };
                if let Some(r) = r {
                    cell.ref_poc[l] = r.poc;
                }
            } else {
                cell.ref_idx[l] = -1;
            }
        }
    }
    cells
}

/// Encode one picture: deblocking and SAO selection/application are wired here
/// around the pure coding pass. With SAO enabled the picture is coded twice -
/// the first pass supplies the unfiltered reconstruction that SAO parameters
/// are selected from against the source; the second pass carries the selected
/// SAO syntax and writes the final NAL. Decisions are deterministic and
/// independent of CABAC state, so both passes pick identical coding modes.
pub(crate) fn encode_picture_tracked(h: &EncoderHeaders, src: &[Plane; 3], recon: &mut [Plane; 3], spec: SliceSpec<'_>, field: &mut MotionField) -> crate::Result<Vec<u8>> {
    encode_tracked_inner(h, src, recon, spec, field, None, true)
}

/// Decision data owned by a pending single-slice CABAC pass.
pub(super) struct Deferred {
    chosen: Vec<[SaoParams; 3]>,
    tile_id: Vec<u32>,
    slice_addr: Vec<i32>,
    rows: Vec<Vec<CachedLeaf>>,
}
impl Deferred {
    pub(super) fn replay(self, h: &EncoderHeaders, src: &[Plane; 3], spec: SliceSpec<'_>) -> crate::Result<Vec<u8>> {
        let replay: Vec<_> = self.rows.into_iter().flatten().collect();
        let mut recon = super::alloc_recon(h);
        encode_picture_pass(
            h,
            src,
            &mut recon,
            spec,
            &mut MotionField::default(),
            Some(&self.chosen),
            &self.tile_id,
            &self.slice_addr,
            &mut None,
            Some(&replay),
            &mut None,
            None,
            &mut None,
            true,
        )
    }
}
/// Deferring transfers the reference now and emits the NAL via replay.
/// Only disposable B pictures may set `keep_reference` to false.
pub(super) fn encode_tracked_inner(
    h: &EncoderHeaders,
    src: &[Plane; 3],
    recon: &mut [Plane; 3],
    spec: SliceSpec<'_>,
    field: &mut MotionField,
    defer: Option<&mut Option<Deferred>>,
    keep_reference: bool,
) -> crate::Result<Vec<u8>> {
    if !h.loop_filter && !h.sao {
        let mut maps = None;
        let mut unused_cache = None;
        let mut unused_tile_cache = None;
        return encode_picture_pass(h, src, recon, spec, field, None, &[], &[], &mut maps, None, &mut unused_cache, None, &mut unused_tile_cache, true);
    }
    let (sps, pps) = parsed_ps(h)?;
    let tl = crate::ps::TileLayout::new(&sps, &pps)?;
    let ctb_w = sps.pic_width_in_ctbs as usize;
    let ctb_h = sps.pic_height_in_ctbs as usize;
    let nctb = ctb_w * ctb_h;
    let tile_id: Vec<u32> = (0..nctb).map(|rs| tl.tile_id[tl.rs_to_ts[rs] as usize]).collect();
    let mut slice_addr = vec![0i32; nctb];
    for tr in 0..tl.row_bd.len() - 1 {
        for tc in 0..tl.col_bd.len() - 1 {
            let start = tl.row_bd[tr] * ctb_w as u32 + tl.col_bd[tc];
            for y in tl.row_bd[tr]..tl.row_bd[tr + 1] {
                for x in tl.col_bd[tc]..tl.col_bd[tc + 1] {
                    slice_addr[(y as usize) * ctb_w + x as usize] = start as i32;
                }
            }
        }
    }
    let mut maps: Option<DecisionMaps> = None;
    let tiles_enabled = h.tiles > 1 || h.tile_rows_eff() > 1;
    let parallel_decisions = h.threads > 1 && !h.wpp && !tiles_enabled;
    let row_cache = tiles_enabled || h.wpp || parallel_decisions;
    let mut leaf_cache: Option<Vec<CachedLeaf>> = if row_cache { None } else { Some(Vec::new()) };
    let mut tile_cache: Option<Vec<Vec<CachedLeaf>>> = if row_cache { Some(Vec::new()) } else { None };
    let result = if h.sao {
        let mut raw_recon = alloc_tile_planes(h, h.coded_width, h.coded_height);
        let mut raw_field = MotionField::default();
        if parallel_decisions {
            let dh = EncoderHeaders { wpp: true, ..h.clone() };
            let mut decision_leaf = None;
            encode_picture_pass(
                &dh,
                src,
                &mut raw_recon,
                spec,
                &mut raw_field,
                None,
                &tile_id,
                &slice_addr,
                &mut maps,
                None,
                &mut decision_leaf,
                None,
                &mut tile_cache,
                false,
            )?;
        } else {
            encode_picture_pass(
                h,
                src,
                &mut raw_recon,
                spec,
                &mut raw_field,
                None,
                &tile_id,
                &slice_addr,
                &mut maps,
                None,
                &mut leaf_cache,
                None,
                &mut tile_cache,
                false,
            )?;
        }
        let cells = filter_cells(maps.as_ref().expect("maps from pass 1"), &spec, h.qp);
        let info = super::filter_enc::EncFilterInfo {
            width: h.coded_width,
            height: h.coded_height,
            cells: &cells,
            qp: h.qp,
            deblock: h.loop_filter,
            sao_luma: false,
            sao_chroma: false,
            sao: &[],
        };
        let st = super::filter_enc::build_state(&sps, &pps, &info);
        let mut deblocked = raw_recon;
        let mut scratch = Vec::new();
        super::filter_enc::apply_loop_filters(&mut deblocked, &sps, &pps, &st, &mut scratch);
        // SAO edge search: the four edge classes cost the most on low-detail
        // all-intra/P CTBs, where two classes (horizontal/vertical) retain the
        // RD result. B pictures and high-detail content keep all four.
        let low_detail_420 = h.bit_depth_luma == 8 && h.chroma_format_idc == 1 && luma_activity(&src[0], h.bit_depth_luma) <= HIGH_DETAIL_ACTIVITY;
        let edge_aux = if low_detail_420 && h.max_num_reorder_pics == 0 && matches!(spec.kind, SliceKind::I | SliceKind::P) {
            if spec.kind == SliceKind::P && h.tiles == 1 {
                1
            } else {
                2
            }
        } else {
            4
        };
        let chosen = super::filter_enc::select_sao(src, &deblocked, &sps, &pps, enc_lambda(h.qp), &tile_id, &slice_addr, edge_aux, h.threads as usize);
        // 4:4:4 keeps the replay reconstruction as the reference and runs the
        // final filter pass on it; its WPP chroma rows are full width.
        if keep_reference && h.chroma_format_idc != 3 {
            // Apply SAO once to the first-pass reference. CABAC replay
            // needs its own unfiltered picture, even on the synchronous path.
            let mut st = st;
            for f in &mut st.ctb_filter {
                f.deblock_disabled = true;
                f.sao_luma = true;
                f.sao_chroma = h.chroma_format_idc != 0;
            }
            st.sao.copy_from_slice(&chosen);
            super::filter_enc::apply_loop_filters(&mut deblocked, &sps, &pps, &st, &mut scratch);
        }
        if let Some(slot) = defer {
            *field = raw_field;
            *recon = deblocked;
            *slot = Some(Deferred {
                chosen,
                tile_id,
                slice_addr,
                rows: tile_cache.take().ok_or_else(|| crate::Error::invalid("encoder: missing decision rows"))?,
            });
            return Ok(Vec::new());
        }
        let flat_replay = if parallel_decisions {
            Some(tile_cache.take().unwrap_or_default().into_iter().flatten().collect::<Vec<_>>())
        } else {
            None
        };
        let replay_arg = if parallel_decisions { flat_replay.as_deref() } else { leaf_cache.as_deref() };
        let tile_replay_arg = if parallel_decisions { None } else { tile_cache.as_deref() };
        let nal = encode_picture_pass(
            h,
            src,
            recon,
            spec,
            field,
            Some(&chosen),
            &tile_id,
            &slice_addr,
            &mut maps,
            replay_arg,
            &mut None,
            tile_replay_arg,
            &mut None,
            true,
        )?;
        // The deblocked picture was needed for SAO selection, but no
        // final filter pass is needed on non-reference B pictures.
        if !keep_reference {
            return Ok(nal);
        }
        if h.chroma_format_idc == 3 {
            let cells = filter_cells(maps.as_ref().expect("maps from pass 2"), &spec, h.qp);
            let info = super::filter_enc::EncFilterInfo {
                width: h.coded_width,
                height: h.coded_height,
                cells: &cells,
                qp: h.qp,
                deblock: h.loop_filter,
                sao_luma: true,
                sao_chroma: h.chroma_format_idc != 0,
                sao: &chosen,
            };
            let st = super::filter_enc::build_state(&sps, &pps, &info);
            let mut scratch = Vec::new();
            super::filter_enc::apply_loop_filters(recon, &sps, &pps, &st, &mut scratch);
        } else {
            *recon = deblocked;
        }
        Ok(nal)
    } else {
        let mut unused_cache = None;
        let mut unused_tile_cache = None;
        let flat_replay = if parallel_decisions {
            let dh = EncoderHeaders { wpp: true, ..h.clone() };
            let mut raw_recon = alloc_tile_planes(h, h.coded_width, h.coded_height);
            let mut raw_field = MotionField::default();
            let mut decision_leaf = None;
            let mut decision_tile = Some(Vec::new());
            encode_picture_pass(
                &dh,
                src,
                &mut raw_recon,
                spec,
                &mut raw_field,
                None,
                &tile_id,
                &slice_addr,
                &mut maps,
                None,
                &mut decision_leaf,
                None,
                &mut decision_tile,
                false,
            )?;
            Some(decision_tile.unwrap_or_default().into_iter().flatten().collect::<Vec<_>>())
        } else {
            None
        };
        let nal = encode_picture_pass(
            h,
            src,
            recon,
            spec,
            field,
            None,
            &tile_id,
            &slice_addr,
            &mut maps,
            flat_replay.as_deref(),
            &mut unused_cache,
            None,
            &mut unused_tile_cache,
            true,
        )?;
        let cells = filter_cells(maps.as_ref().expect("maps"), &spec, h.qp);
        let info = super::filter_enc::EncFilterInfo {
            width: h.coded_width,
            height: h.coded_height,
            cells: &cells,
            qp: h.qp,
            deblock: true,
            sao_luma: false,
            sao_chroma: false,
            sao: &[],
        };
        let st = super::filter_enc::build_state(&sps, &pps, &info);
        let mut scratch = Vec::new();
        super::filter_enc::apply_loop_filters(recon, &sps, &pps, &st, &mut scratch);
        Ok(nal)
    };
    result
}

/// Encode one picture as WPP row substreams. Each CTB row is a fresh CABAC
/// substream; rows after the first start from the context snapshot taken after
/// the previous row's second CTU, exactly as the decoder's WPP synchronisation
/// does. Reconstruction and mode decisions stay full-picture, so WPP preserves
/// prediction across row boundaries (unlike tiles or independent slices).
#[allow(clippy::too_many_arguments)]
fn encode_wpp_pass(
    h: &EncoderHeaders,
    src: &[Plane; 3],
    recon: &mut [Plane; 3],
    spec: &SliceSpec<'_>,
    field: &mut MotionField,
    sao: Option<&[[SaoParams; 3]]>,
    tile_id: &[u32],
    slice_addr: &[i32],
    maps: &mut Option<DecisionMaps>,
    replay: Option<&[CachedLeaf]>,
    leaf_cache: &mut Option<Vec<CachedLeaf>>,
    tile_replay: Option<&[Vec<CachedLeaf>]>,
    tile_cache: &mut Option<Vec<Vec<CachedLeaf>>>,
    emit_cabac: bool,
    weights: Option<&PredWeightTable>,
    collocated: Option<&RefPic>,
    no_backward_pred: bool,
    qp_y: i32,
    qp_c: i32,
    rps_neg: &[(u32, bool)],
    rps_pos: &[(u32, bool)],
) -> crate::Result<Vec<u8>> {
    let w = h.coded_width;
    let hgt = h.coded_height;
    let w4 = w / 4;
    let h4 = hgt / 4;
    let ctb_w = w.div_ceil(CTU_SIZE);
    let ctb_h = hgt.div_ceil(CTU_SIZE);
    let init_type = match spec.kind {
        SliceKind::I => 0,
        SliceKind::P => 1,
        SliceKind::B => 2,
    };
    let mut wrecon = super::alloc_recon(h);
    let mut pic = Pic {
        h,
        src,
        recon: &mut wrecon,
        cab: CabacEncoder::new(Contexts::init(init_type, h.qp)),
        w,
        hgt,
        w4,
        ctb_w,
        depth4: vec![0u8; w4 * h4],
        mode4: vec![1u8; w4 * h4],
        skip4: vec![false; w4 * h4],
        slice_kind: spec.kind,
        high_detail: luma_activity(&src[0], h.bit_depth_luma) > HIGH_DETAIL_ACTIVITY,
        pred4: vec![0u8; w4 * h4],
        mv4: vec![MotionEnc::default(); w4 * h4],
        nz4: vec![0u8; w4 * h4],
        cu_id4: vec![0u32; w4 * h4],
        next_cu_id: 1,
        gx0: 0,
        gy0: 0,
        gw: w,
        gh: hgt,
        refs_l0: spec.l0,
        refs_l1: spec.l1,
        weights: weights.cloned(),
        collocated,
        collocated_from_l0: spec.collocated_from_l0,
        no_backward_pred,
        poc: spec.poc,
        qp_dequant_y: qp_y,
        qp_dequant_c: qp_c,
        bd_y: h.bit_depth_luma,
        bd_c: h.bit_depth_chroma,
        sao,
        tile_id,
        slice_addr,
        sse: 0,
        chroma: h.chroma_format_idc != 0,
        replay,
        replay_idx: 0,
        record: tile_cache.is_some() && replay.is_none(),
        cache: Vec::new(),
    };
    pic.cab.active = emit_cabac;
    let mut row_bytes = Vec::with_capacity(ctb_h);
    let mut row_caches = Vec::with_capacity(ctb_h);
    let mut wpp_ctx: Option<Contexts> = None;
    for row in 0..ctb_h {
        pic.replay = tile_replay.and_then(|r| r.get(row)).map(Vec::as_slice);
        pic.replay_idx = 0;
        if row > 0 {
            let ctx = wpp_ctx.clone().unwrap_or_else(|| Contexts::init(init_type, h.qp));
            pic.cab = CabacEncoder::new(ctx);
            pic.cab.active = emit_cabac;
        }
        for x in 0..ctb_w {
            let rs = row * ctb_w + x;
            pic.write_ctb_sao(rs);
            pic.encode_quadtree(x * CTU_SIZE, row * CTU_SIZE, CTU_LOG2, 0)?;
            if x == 1 && ctb_w >= 2 {
                wpp_ctx = Some(pic.cab.ctx.clone());
            }
            // Non-final CTUs carry end_of_slice_segment_flag = 0. The last
            // CTU of a non-final row also carries 0, followed by a separate
            // terminate(1) for end_of_subset_one_bit below; the last CTU of
            // the picture carries end_of_slice_segment_flag = 1 directly.
            if x + 1 < ctb_w || row + 1 < ctb_h {
                pic.cab.terminate_zero();
            } else {
                pic.cab.terminate();
            }
        }
        if row + 1 < ctb_h {
            pic.cab.terminate();
        }
        let done = std::mem::replace(&mut pic.cab, CabacEncoder::new(Contexts::init(init_type, h.qp)));
        let bytes = if row + 1 < ctb_h { done.finish_substream() } else { done.finish() };
        row_bytes.push(bytes);
        row_caches.push(std::mem::take(&mut pic.cache));
    }
    if let Some(out) = tile_cache {
        *out = row_caches;
    }
    if let Some(out) = leaf_cache {
        *out = Vec::new();
    }
    // Export the collocated motion field from the per-4x4 motion map.
    let w16 = w.div_ceil(16);
    let h16 = hgt.div_ceil(16);
    let mut mdata = Vec::with_capacity(w16 * h16);
    for by in 0..h16 {
        for bx in 0..w16 {
            let i = (by * 4) * w4 + bx * 4;
            let mut m = Motion::default();
            if pic.pred4[i] != 0 {
                let e = pic.mv4[i];
                m.pred_flags = e.flags;
                for l in 0..2usize {
                    if e.flags & (1 << l) != 0 {
                        let r = if l == 0 { spec.l0[e.ref_idx[l] as usize] } else { spec.l1[e.ref_idx[l] as usize] };
                        m.mv[l] = [e.mv[l][0] as i16, e.mv[l][1] as i16];
                        m.ref_idx[l] = e.ref_idx[l] as i8;
                        m.ref_poc[l] = r.poc;
                    } else {
                        m.ref_idx[l] = -1;
                    }
                }
            }
            mdata.push(m);
        }
    }
    *field = MotionField { w16, h16, data: mdata };
    *maps = Some(DecisionMaps {
        pred4: std::mem::take(&mut pic.pred4),
        mv4: std::mem::take(&mut pic.mv4),
        nz4: std::mem::take(&mut pic.nz4),
        cu_id4: std::mem::take(&mut pic.cu_id4),
        depth4: std::mem::take(&mut pic.depth4),
        cu_count: pic.next_cu_id,
    });
    *recon = wrecon;
    // Escape row substreams sequentially so emulation-prevention bytes at a
    // row boundary are counted in the correct entry-point delta.
    let mut escaped_rows = Vec::new();
    let mut sizes = Vec::with_capacity(ctb_h);
    for row in &row_bytes {
        let before = escaped_rows.len();
        crate::nal::escape_into(row, &mut escaped_rows);
        sizes.push(escaped_rows.len() - before);
    }
    let mut entry_offsets = Vec::with_capacity(ctb_h.saturating_sub(1));
    let mut cumulative = 0usize;
    for &sz in sizes.iter().take(ctb_h.saturating_sub(1)) {
        cumulative += sz;
        entry_offsets.push(cumulative as u32);
    }
    let params = headers::SliceHeaderParams {
        kind: spec.kind,
        poc: spec.poc,
        first_slice: true,
        slice_segment_address: 0,
        pic_size_in_ctbs: 0,
        rps_neg,
        rps_pos,
        active_l0: spec.l0.len() as u8,
        active_l1: spec.l1.len() as u8,
        weights: if spec.kind != SliceKind::I { weights } else { None },
        collocated_from_l0: spec.collocated_from_l0,
        collocated_ref_idx: spec.collocated_ref_idx,
        sao_luma: h.sao,
        sao_chroma: h.sao && h.chroma_format_idc != 0,
        entry_point_offsets: &entry_offsets,
    };
    let hdr = headers::slice_header(h, &params);
    let mut nal = Vec::with_capacity(2 + hdr.len() + escaped_rows.len());
    nal.extend_from_slice(&headers::slice_nal_header(spec.kind));
    crate::nal::escape_into(&hdr, &mut nal);
    nal.extend_from_slice(&escaped_rows);
    Ok(nal)
}

/// Per-CTB boundary data published by a WPP row for the row below it.
#[derive(Clone)]
struct WppBoundary {
    luma: [u16; CTU_SIZE],
    cb: [u16; CTU_SIZE],
    cr: [u16; CTU_SIZE],
    depth: [u8; 8],
    mode: [u8; 8],
    skip: [bool; 8],
    pred: [u8; 8],
    mv: [MotionEnc; 8],
    nz: [u8; 8],
    cu_id: [u32; 8],
}

impl WppBoundary {
    fn from_pic(pic: &Pic<'_>, row: usize, x: usize) -> Self {
        let mut out = Self {
            luma: [0; CTU_SIZE],
            cb: [0; CTU_SIZE],
            cr: [0; CTU_SIZE],
            depth: [0; 8],
            mode: [0; 8],
            skip: [false; 8],
            pred: [0; 8],
            mv: [MotionEnc::default(); 8],
            nz: [0; 8],
            cu_id: [0; 8],
        };
        let y = ((row + 1) * CTU_SIZE).min(pic.hgt) - 1;
        let x0 = x * CTU_SIZE;
        let n = (pic.w - x0).min(CTU_SIZE);
        out.luma[..n].copy_from_slice(&pic.recon[0].data[y * pic.recon[0].stride + x0..][..n]);
        let (sx, sy) = chroma_shift(pic.h.chroma_format_idc);
        if pic.chroma {
            let copy_chroma = |dst: &mut [u16; CTU_SIZE], c: usize| {
                let cw = pic.recon[c].width;
                let cx = x0 >> sx;
                let cn = (cw - cx).min(CTU_SIZE >> sx);
                let cy = (((row + 1) * CTU_SIZE) >> sy).min(pic.recon[c].height) - 1;
                dst[..cn].copy_from_slice(&pic.recon[c].data[cy * pic.recon[c].stride + cx..][..cn]);
            };
            copy_chroma(&mut out.cb, 1);
            copy_chroma(&mut out.cr, 2);
        }
        let y4 = ((row + 1) * 8).min(pic.hgt / 4) - 1;
        let x4 = x * 8;
        let n4 = (pic.w4 - x4).min(8);
        let base = y4 * pic.w4 + x4;
        out.depth[..n4].copy_from_slice(&pic.depth4[base..][..n4]);
        out.mode[..n4].copy_from_slice(&pic.mode4[base..][..n4]);
        out.skip[..n4].copy_from_slice(&pic.skip4[base..][..n4]);
        out.pred[..n4].copy_from_slice(&pic.pred4[base..][..n4]);
        out.mv[..n4].copy_from_slice(&pic.mv4[base..][..n4]);
        out.nz[..n4].copy_from_slice(&pic.nz4[base..][..n4]);
        out.cu_id[..n4].copy_from_slice(&pic.cu_id4[base..][..n4]);
        out
    }
}

struct WppRowState {
    ctbs: Vec<Option<WppBoundary>>,
    ctx: Option<Contexts>,
}

struct WppSync {
    rows: Vec<(Mutex<WppRowState>, Condvar)>,
    failed: AtomicBool,
}

fn wpp_lock(sync: &WppSync, row: usize) -> std::sync::MutexGuard<'_, WppRowState> {
    sync.rows[row].0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn wait_wpp_ctb(sync: &WppSync, row: usize, x: usize) -> crate::Result<WppBoundary> {
    let mut st = wpp_lock(sync, row);
    loop {
        if let Some(b) = &st.ctbs[x] {
            return Ok(b.clone());
        }
        if sync.failed.load(Ordering::Acquire) {
            return Err(crate::Error::invalid("encoder: WPP row failed"));
        }
        st = sync.rows[row].1.wait(st).unwrap_or_else(std::sync::PoisonError::into_inner);
    }
}

fn wait_wpp_ctx(sync: &WppSync, row: usize) -> crate::Result<Contexts> {
    let mut st = wpp_lock(sync, row);
    loop {
        if let Some(c) = &st.ctx {
            return Ok(c.clone());
        }
        if sync.failed.load(Ordering::Acquire) {
            return Err(crate::Error::invalid("encoder: WPP row failed"));
        }
        st = sync.rows[row].1.wait(st).unwrap_or_else(std::sync::PoisonError::into_inner);
    }
}

fn publish_wpp_ctb(sync: &WppSync, row: usize, x: usize, boundary: WppBoundary, ctx: Option<Contexts>) {
    {
        let mut st = wpp_lock(sync, row);
        st.ctbs[x] = Some(boundary);
        if ctx.is_some() {
            st.ctx = ctx;
        }
    }
    sync.rows[row].1.notify_all();
}

fn copy_wpp_top(pic: &mut Pic<'_>, b: &WppBoundary, row: usize, x: usize) {
    if row == 0 {
        return;
    }
    let y4 = row * 8 - 1;
    let x4 = x * 8;
    let n4 = (pic.w4 - x4).min(8);
    let base = y4 * pic.w4 + x4;
    pic.depth4[base..][..n4].copy_from_slice(&b.depth[..n4]);
    pic.mode4[base..][..n4].copy_from_slice(&b.mode[..n4]);
    pic.skip4[base..][..n4].copy_from_slice(&b.skip[..n4]);
    pic.pred4[base..][..n4].copy_from_slice(&b.pred[..n4]);
    pic.mv4[base..][..n4].copy_from_slice(&b.mv[..n4]);
    pic.nz4[base..][..n4].copy_from_slice(&b.nz[..n4]);
    pic.cu_id4[base..][..n4].copy_from_slice(&b.cu_id[..n4]);
    let y = row * CTU_SIZE - 1;
    let x0 = x * CTU_SIZE;
    let n = (pic.w - x0).min(CTU_SIZE);
    let stride = pic.recon[0].stride;
    pic.recon[0].data[y * stride + x0..][..n].copy_from_slice(&b.luma[..n]);
    if pic.chroma {
        let (sx, sy) = chroma_shift(pic.h.chroma_format_idc);
        let cx = x0 >> sx;
        let cy = ((row * CTU_SIZE) >> sy) - 1;
        let cn = (pic.recon[1].width - cx).min(CTU_SIZE >> sx);
        let stride = pic.recon[1].stride;
        pic.recon[1].data[cy * stride + cx..][..cn].copy_from_slice(&b.cb[..cn]);
        let stride = pic.recon[2].stride;
        pic.recon[2].data[cy * stride + cx..][..cn].copy_from_slice(&b.cr[..cn]);
    }
}

struct WppCommon<'a> {
    h: &'a EncoderHeaders,
    src: &'a [Plane; 3],
    spec: &'a SliceSpec<'a>,
    sao: Option<&'a [[SaoParams; 3]]>,
    tile_id: &'a [u32],
    slice_addr: &'a [i32],
    weights: Option<&'a PredWeightTable>,
    collocated: Option<&'a RefPic>,
    no_backward_pred: bool,
    qp_y: i32,
    qp_c: i32,
    emit_cabac: bool,
    record: bool,
    high_detail: bool,
}

struct WppBuffers {
    recon: [Plane; 3],
    pred4: Vec<u8>,
    mv4: Vec<MotionEnc>,
    nz4: Vec<u8>,
    cu_id4: Vec<u32>,
    depth4: Vec<u8>,
    mode4: Vec<u8>,
    skip4: Vec<bool>,
}

impl WppBuffers {
    fn new(h: &EncoderHeaders) -> Self {
        let w = h.coded_width;
        let hgt = h.coded_height;
        let w4 = w / 4;
        let h4 = hgt / 4;
        Self {
            recon: super::alloc_recon(h),
            pred4: vec![0u8; w4 * h4],
            mv4: vec![MotionEnc::default(); w4 * h4],
            nz4: vec![0u8; w4 * h4],
            cu_id4: vec![0u32; w4 * h4],
            depth4: vec![0u8; w4 * h4],
            mode4: vec![1u8; w4 * h4],
            skip4: vec![false; w4 * h4],
        }
    }

    fn fits(&self, h: &EncoderHeaders) -> bool {
        let n4 = (h.coded_width / 4) * (h.coded_height / 4);
        let (sx, sy) = chroma_shift(h.chroma_format_idc);
        let chroma = if h.chroma_format_idc == 0 { (0, 0) } else { (h.coded_width >> sx, h.coded_height >> sy) };
        let dims = |p: &Plane| (p.width, p.height);
        dims(&self.recon[0]) == (h.coded_width, h.coded_height) && dims(&self.recon[1]) == chroma && self.pred4.len() == n4
    }

    /// Return CTB row `row`, and the line above it that `copy_wpp_top` fills, to
    /// the state `new` creates. A worker reads and writes nothing else, so a
    /// recycled buffer behaves exactly like a fresh one without touching the
    /// rest of the picture.
    fn reset_row(&mut self, h: &EncoderHeaders, row: usize) {
        let (_, sy) = chroma_shift(h.chroma_format_idc);
        for (c, p) in self.recon.iter_mut().enumerate() {
            let sy = if c == 0 { 0 } else { sy };
            let y0 = ((row * CTU_SIZE) >> sy).saturating_sub(1).min(p.height);
            let y1 = (((row + 1) * CTU_SIZE) >> sy).min(p.height);
            p.data[y0 * p.stride..y1 * p.stride].fill(0);
        }
        let w4 = h.coded_width / 4;
        let band = (row * 8).saturating_sub(1) * w4..((row + 1) * 8).min(h.coded_height / 4) * w4;
        self.pred4[band.clone()].fill(0);
        self.mv4[band.clone()].fill(MotionEnc::default());
        self.nz4[band.clone()].fill(0);
        self.cu_id4[band.clone()].fill(0);
        self.depth4[band.clone()].fill(0);
        self.mode4[band.clone()].fill(1);
        self.skip4[band].fill(false);
    }
}

/// Row-worker buffers kept for the next picture.
///
/// Each worker needs picture-sized planes and maps but only touches the rows it
/// encodes. Allocating them per worker per picture made the kernel map, zero and
/// unmap megabytes thousands of times; with dozens of threads sharing one address
/// space, most CPU time went to page faults and TLB shootdowns. The pool holds at
/// most as many entries as workers ever ran at once.
#[derive(Default)]
pub(crate) struct ScratchPool(Mutex<Vec<WppBuffers>>);

impl std::fmt::Debug for ScratchPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ScratchPool")
    }
}

impl ScratchPool {
    fn take(&self, h: &EncoderHeaders) -> WppBuffers {
        let pooled = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).pop();
        pooled.filter(|b| b.fits(h)).unwrap_or_else(|| WppBuffers::new(h))
    }

    fn put(&self, buf: WppBuffers) {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(buf);
    }
}

struct WppRowResult {
    row: usize,
    cabac: Vec<u8>,
    recon_y: Vec<u16>,
    recon_cb: Vec<u16>,
    recon_cr: Vec<u16>,
    pred4: Vec<u8>,
    mv4: Vec<MotionEnc>,
    nz4: Vec<u8>,
    cu_id4: Vec<u32>,
    depth4: Vec<u8>,
    cu_count: u32,
    cache: Vec<CachedLeaf>,
}

fn encode_wpp_row(common: &WppCommon<'_>, sync: &WppSync, row: usize, replay: Option<&[CachedLeaf]>, buf: &mut WppBuffers, cache: &mut Vec<CachedLeaf>) -> crate::Result<WppRowResult> {
    let h = common.h;
    let w = h.coded_width;
    let hgt = h.coded_height;
    let w4 = w / 4;
    let h4 = hgt / 4;
    let ctb_w = w.div_ceil(CTU_SIZE);
    buf.reset_row(h, row);
    let ctb_h = hgt.div_ceil(CTU_SIZE);
    let init_type = match common.spec.kind {
        SliceKind::I => 0,
        SliceKind::P => 1,
        SliceKind::B => 2,
    };
    let mut pic = Pic {
        h,
        src: common.src,
        recon: &mut buf.recon,
        cab: CabacEncoder::new(Contexts::init(init_type, h.qp)),
        w,
        hgt,
        w4,
        ctb_w,
        depth4: std::mem::take(&mut buf.depth4),
        mode4: std::mem::take(&mut buf.mode4),
        skip4: std::mem::take(&mut buf.skip4),
        slice_kind: common.spec.kind,
        high_detail: common.high_detail,
        pred4: std::mem::take(&mut buf.pred4),
        mv4: std::mem::take(&mut buf.mv4),
        nz4: std::mem::take(&mut buf.nz4),
        cu_id4: std::mem::take(&mut buf.cu_id4),
        next_cu_id: row as u32 * 0x10_0000 + 1,
        gx0: 0,
        gy0: 0,
        gw: w,
        gh: hgt,
        refs_l0: common.spec.l0,
        refs_l1: common.spec.l1,
        weights: common.weights.cloned(),
        collocated: common.collocated,
        collocated_from_l0: common.spec.collocated_from_l0,
        no_backward_pred: common.no_backward_pred,
        poc: common.spec.poc,
        qp_dequant_y: common.qp_y,
        qp_dequant_c: common.qp_c,
        bd_y: h.bit_depth_luma,
        bd_c: h.bit_depth_chroma,
        sao: common.sao,
        tile_id: common.tile_id,
        slice_addr: common.slice_addr,
        sse: 0,
        chroma: h.chroma_format_idc != 0,
        replay,
        replay_idx: 0,
        record: common.record,
        cache: std::mem::take(cache),
    };
    pic.cab.active = common.emit_cabac;
    if row > 0 {
        let ctx = wait_wpp_ctx(sync, row - 1)?;
        pic.cab = CabacEncoder::new(ctx);
        pic.cab.active = common.emit_cabac;
    }
    for x in 0..ctb_w {
        if row > 0 {
            if x == 0 {
                let b = wait_wpp_ctb(sync, row - 1, 0)?;
                copy_wpp_top(&mut pic, &b, row, 0);
            }
            if x + 1 < ctb_w {
                let b = wait_wpp_ctb(sync, row - 1, x + 1)?;
                copy_wpp_top(&mut pic, &b, row, x + 1);
            }
        }
        let rs = row * ctb_w + x;
        pic.write_ctb_sao(rs);
        pic.encode_quadtree(x * CTU_SIZE, row * CTU_SIZE, CTU_LOG2, 0)?;
        let ctx = (x == 1 && ctb_w >= 2).then(|| pic.cab.ctx.clone());
        publish_wpp_ctb(sync, row, x, WppBoundary::from_pic(&pic, row, x), ctx);
        if x + 1 < ctb_w || row + 1 < ctb_h {
            pic.cab.terminate_zero();
        } else {
            pic.cab.terminate();
        }
    }
    if row + 1 < ctb_h {
        pic.cab.terminate();
    }
    let cabac = if row + 1 < ctb_h { pic.cab.finish_substream() } else { pic.cab.finish() };
    let pred4 = std::mem::take(&mut pic.pred4);
    let mv4 = std::mem::take(&mut pic.mv4);
    let nz4 = std::mem::take(&mut pic.nz4);
    let cu_id4 = std::mem::take(&mut pic.cu_id4);
    let depth4 = std::mem::take(&mut pic.depth4);
    let mode4 = std::mem::take(&mut pic.mode4);
    let skip4 = std::mem::take(&mut pic.skip4);
    let cache = std::mem::take(&mut pic.cache);
    let cu_count = pic.next_cu_id;
    let y0 = row * CTU_SIZE;
    let y1 = (y0 + CTU_SIZE).min(hgt);
    let (sx, sy) = chroma_shift(h.chroma_format_idc);
    let mut recon_y = Vec::with_capacity((y1 - y0) * w);
    for y in y0..y1 {
        recon_y.extend_from_slice(&buf.recon[0].data[y * buf.recon[0].stride..][..w]);
    }
    let mut recon_cb = Vec::new();
    let mut recon_cr = Vec::new();
    if h.chroma_format_idc != 0 {
        let cw = w >> sx;
        let cy0 = y0 >> sy;
        let cy1 = y1 >> sy;
        recon_cb.reserve((cy1 - cy0) * cw);
        recon_cr.reserve((cy1 - cy0) * cw);
        for y in cy0..cy1 {
            recon_cb.extend_from_slice(&buf.recon[1].data[y * buf.recon[1].stride..][..cw]);
            recon_cr.extend_from_slice(&buf.recon[2].data[y * buf.recon[2].stride..][..cw]);
        }
    }
    let my0 = row * 8;
    let my1 = ((row + 1) * 8).min(h4);
    let band = (my1 - my0) * w4;
    let mut pred_band = Vec::with_capacity(band);
    let mut mv_band = Vec::with_capacity(band);
    let mut nz_band = Vec::with_capacity(band);
    let mut cu_band = Vec::with_capacity(band);
    let mut depth_band = Vec::with_capacity(band);
    for y in my0..my1 {
        let base = y * w4;
        pred_band.extend_from_slice(&pred4[base..base + w4]);
        mv_band.extend_from_slice(&mv4[base..base + w4]);
        nz_band.extend_from_slice(&nz4[base..base + w4]);
        cu_band.extend_from_slice(&cu_id4[base..base + w4]);
        depth_band.extend_from_slice(&depth4[base..base + w4]);
    }
    buf.pred4 = pred4;
    buf.mv4 = mv4;
    buf.nz4 = nz4;
    buf.cu_id4 = cu_id4;
    buf.depth4 = depth4;
    buf.mode4 = mode4;
    buf.skip4 = skip4;
    Ok(WppRowResult {
        row,
        cabac,
        recon_y,
        recon_cb,
        recon_cr,
        pred4: pred_band,
        mv4: mv_band,
        nz4: nz_band,
        cu_id4: cu_band,
        depth4: depth_band,
        cu_count,
        cache,
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_wpp_parallel(
    h: &EncoderHeaders,
    src: &[Plane; 3],
    recon: &mut [Plane; 3],
    spec: &SliceSpec<'_>,
    field: &mut MotionField,
    sao: Option<&[[SaoParams; 3]]>,
    tile_id: &[u32],
    slice_addr: &[i32],
    maps: &mut Option<DecisionMaps>,
    replay: Option<&[CachedLeaf]>,
    leaf_cache: &mut Option<Vec<CachedLeaf>>,
    tile_replay: Option<&[Vec<CachedLeaf>]>,
    tile_cache: &mut Option<Vec<Vec<CachedLeaf>>>,
    emit_cabac: bool,
    weights: Option<&PredWeightTable>,
    collocated: Option<&RefPic>,
    no_backward_pred: bool,
    qp_y: i32,
    qp_c: i32,
    rps_neg: &[(u32, bool)],
    rps_pos: &[(u32, bool)],
) -> crate::Result<Vec<u8>> {
    let w = h.coded_width;
    let hgt = h.coded_height;
    let w4 = w / 4;
    let h4 = hgt / 4;
    let ctb_w = w.div_ceil(CTU_SIZE);
    let ctb_h = hgt.div_ceil(CTU_SIZE);
    let common = WppCommon {
        h,
        src,
        spec,
        sao,
        tile_id,
        slice_addr,
        weights,
        collocated,
        no_backward_pred,
        qp_y,
        qp_c,
        emit_cabac,
        record: tile_cache.is_some() && replay.is_none(),
        high_detail: luma_activity(&src[0], h.bit_depth_luma) > HIGH_DETAIL_ACTIVITY,
    };
    let sync = WppSync {
        rows: (0..ctb_h).map(|_| (Mutex::new(WppRowState { ctbs: vec![None; ctb_w], ctx: None }), Condvar::new())).collect(),
        failed: AtomicBool::new(false),
    };
    let next = AtomicUsize::new(0);
    // A row trails the one above by two CTBs, so at most half a picture width of
    // rows can run at once; further workers would only wait.
    let nworkers = (h.threads as usize).clamp(1, ctb_h.min(ctb_w.div_ceil(2)));
    let mut all: Vec<WppRowResult> = Vec::with_capacity(ctb_h);
    std::thread::scope(|scope| -> crate::Result<()> {
        let mut handles = Vec::with_capacity(nworkers);
        for _ in 0..nworkers {
            let common = &common;
            let sync = &sync;
            let next = &next;
            handles.push(scope.spawn(move || -> crate::Result<Vec<WppRowResult>> {
                let mut buf = h.scratch.take(h);
                let mut cache = Vec::new();
                let mut out = Vec::new();
                loop {
                    let row = next.fetch_add(1, Ordering::Relaxed);
                    if row >= ctb_h {
                        break;
                    }
                    let row_replay = tile_replay.and_then(|r| r.get(row)).map(Vec::as_slice);
                    match encode_wpp_row(common, sync, row, row_replay, &mut buf, &mut cache) {
                        Ok(t) => out.push(t),
                        Err(e) => {
                            sync.failed.store(true, Ordering::Release);
                            return Err(e);
                        }
                    }
                }
                h.scratch.put(buf);
                Ok(out)
            }));
        }
        for handle in handles {
            let mut rows = handle.join().unwrap_or_else(|_| Err(crate::Error::invalid("encoder: WPP worker panicked")))?;
            all.append(&mut rows);
        }
        Ok(())
    })?;
    all.sort_unstable_by_key(|r| r.row);
    let mut wrecon = super::alloc_recon(h);
    let mut pred4 = vec![0u8; w4 * h4];
    let mut mv4 = vec![MotionEnc::default(); w4 * h4];
    let mut nz4 = vec![0u8; w4 * h4];
    let mut cu_id4 = vec![0u32; w4 * h4];
    let mut depth4 = vec![0u8; w4 * h4];
    let mut row_caches = Vec::with_capacity(ctb_h);
    let mut max_cu_count = 0;
    let mut row_cabac: Vec<Option<Vec<u8>>> = (0..ctb_h).map(|_| None).collect();
    let mut flat_cache = Vec::new();
    for r in all {
        let row = r.row;
        row_cabac[row] = Some(r.cabac);
        let y0 = row * CTU_SIZE;
        let y1 = (y0 + CTU_SIZE).min(hgt);
        let (sx, sy) = chroma_shift(h.chroma_format_idc);
        for y in y0..y1 {
            let dst = y * wrecon[0].stride;
            let src = (y - y0) * w;
            wrecon[0].data[dst..dst + w].copy_from_slice(&r.recon_y[src..src + w]);
        }
        if h.chroma_format_idc != 0 {
            // Rows carry `w >> sx` chroma samples (4:4:4 is full width).
            let cw = w >> sx;
            let cy0 = y0 >> sy;
            let cy1 = y1 >> sy;
            for y in cy0..cy1 {
                let src = (y - cy0) * cw;
                let dst = y * wrecon[1].stride;
                wrecon[1].data[dst..dst + cw].copy_from_slice(&r.recon_cb[src..src + cw]);
                let dst = y * wrecon[2].stride;
                wrecon[2].data[dst..dst + cw].copy_from_slice(&r.recon_cr[src..src + cw]);
            }
        }
        let my0 = row * 8;
        let my1 = ((row + 1) * 8).min(h4);
        let band = (my1 - my0) * w4;
        let base = my0 * w4;
        pred4[base..base + band].copy_from_slice(&r.pred4);
        mv4[base..base + band].copy_from_slice(&r.mv4);
        nz4[base..base + band].copy_from_slice(&r.nz4);
        cu_id4[base..base + band].copy_from_slice(&r.cu_id4);
        depth4[base..base + band].copy_from_slice(&r.depth4);
        max_cu_count = max_cu_count.max(r.cu_count);
        row_caches.push(r.cache);
    }
    if let Some(out) = leaf_cache {
        for row in &row_caches {
            flat_cache.extend_from_slice(row);
        }
        *out = flat_cache;
    }
    if let Some(out) = tile_cache {
        *out = row_caches;
    }
    let row_bytes: Vec<Vec<u8>> = row_cabac.into_iter().map(Option::unwrap_or_default).collect();
    // Export the collocated motion field from the merged per-4x4 map.
    let w16 = w.div_ceil(16);
    let h16 = hgt.div_ceil(16);
    let mut mdata = Vec::with_capacity(w16 * h16);
    for by in 0..h16 {
        for bx in 0..w16 {
            let i = (by * 4) * w4 + bx * 4;
            let mut m = Motion::default();
            if pred4[i] != 0 {
                let e = mv4[i];
                m.pred_flags = e.flags;
                for l in 0..2usize {
                    if e.flags & (1 << l) != 0 {
                        let r = if l == 0 { spec.l0[e.ref_idx[l] as usize] } else { spec.l1[e.ref_idx[l] as usize] };
                        m.mv[l] = [e.mv[l][0] as i16, e.mv[l][1] as i16];
                        m.ref_idx[l] = e.ref_idx[l] as i8;
                        m.ref_poc[l] = r.poc;
                    } else {
                        m.ref_idx[l] = -1;
                    }
                }
            }
            mdata.push(m);
        }
    }
    *field = MotionField { w16, h16, data: mdata };
    *maps = Some(DecisionMaps {
        pred4,
        mv4,
        nz4,
        cu_id4,
        depth4,
        cu_count: max_cu_count,
    });
    *recon = wrecon;
    // Escape row substreams in order so EPB state is continuous across row
    // boundaries; entry offsets are the escaped byte sizes.
    let mut escaped_rows = Vec::new();
    let mut sizes = Vec::with_capacity(ctb_h);
    for row in &row_bytes {
        let before = escaped_rows.len();
        crate::nal::escape_into(row, &mut escaped_rows);
        sizes.push(escaped_rows.len() - before);
    }
    let mut entry_offsets = Vec::with_capacity(ctb_h.saturating_sub(1));
    let mut cumulative = 0usize;
    for &sz in sizes.iter().take(ctb_h.saturating_sub(1)) {
        cumulative += sz;
        entry_offsets.push(cumulative as u32);
    }
    let params = headers::SliceHeaderParams {
        kind: spec.kind,
        poc: spec.poc,
        first_slice: true,
        slice_segment_address: 0,
        pic_size_in_ctbs: 0,
        rps_neg,
        rps_pos,
        active_l0: spec.l0.len() as u8,
        active_l1: spec.l1.len() as u8,
        weights: if spec.kind != SliceKind::I { weights } else { None },
        collocated_from_l0: spec.collocated_from_l0,
        collocated_ref_idx: spec.collocated_ref_idx,
        sao_luma: h.sao,
        sao_chroma: h.sao && h.chroma_format_idc != 0,
        entry_point_offsets: &entry_offsets,
    };
    let hdr = headers::slice_header(h, &params);
    let mut nal = Vec::with_capacity(2 + hdr.len() + escaped_rows.len());
    nal.extend_from_slice(&headers::slice_nal_header(spec.kind));
    crate::nal::escape_into(&hdr, &mut nal);
    nal.extend_from_slice(&escaped_rows);
    Ok(nal)
}

#[allow(clippy::too_many_arguments)]
fn encode_picture_pass(
    h: &EncoderHeaders,
    src: &[Plane; 3],
    recon: &mut [Plane; 3],
    spec: SliceSpec<'_>,
    field: &mut MotionField,
    sao: Option<&[[SaoParams; 3]]>,
    tile_id: &[u32],
    slice_addr: &[i32],
    maps: &mut Option<DecisionMaps>,
    replay: Option<&[CachedLeaf]>,
    leaf_cache: &mut Option<Vec<CachedLeaf>>,
    tile_replay: Option<&[Vec<CachedLeaf>]>,
    tile_cache: &mut Option<Vec<Vec<CachedLeaf>>>,
    emit_cabac: bool,
) -> crate::Result<Vec<u8>> {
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
    let kind = spec.kind;
    let poc = spec.poc;
    let collocated_ref_idx = usize::from(spec.collocated_ref_idx);
    let collocated = if h.temporal_mvp && kind != SliceKind::I {
        let list = if kind == SliceKind::B && !spec.collocated_from_l0 { spec.l1 } else { spec.l0 };
        list.get(collocated_ref_idx).copied()
    } else {
        None
    };
    let no_backward_pred = spec.l0.iter().chain(spec.l1.iter()).all(|r| r.poc <= poc);
    // Reference POCs, in the order the default HEVC ref lists use.
    let used_l0: Vec<i32> = spec.l0.iter().map(|r| r.poc).collect();
    let used_l1: Vec<i32> = spec.l1.iter().map(|r| r.poc).collect();
    let mut live_pocs: Vec<i32> = spec.live.iter().map(|r| r.poc).collect();
    for p in used_l0.iter().chain(used_l1.iter()) {
        if !live_pocs.contains(p) {
            live_pocs.push(*p);
        }
    }
    live_pocs.sort_unstable();
    live_pocs.dedup();
    let mut neg_pocs: Vec<i32> = live_pocs.iter().copied().filter(|&p| p < poc).collect();
    neg_pocs.sort_unstable_by(|a, b| b.cmp(a));
    let pos_pocs: Vec<i32> = live_pocs.iter().copied().filter(|&p| p > poc).collect();
    let mut rps_neg: Vec<(u32, bool)> = Vec::with_capacity(neg_pocs.len());
    let mut prev = poc;
    for p in neg_pocs {
        rps_neg.push(((prev - p) as u32, used_l0.contains(&p)));
        prev = p;
    }
    let mut rps_pos: Vec<(u32, bool)> = Vec::with_capacity(pos_pocs.len());
    let mut prev = poc;
    for p in pos_pocs {
        rps_pos.push(((p - prev) as u32, used_l1.contains(&p)));
        prev = p;
    }
    // Explicit weighted-prediction table: caller override or estimated from
    // source/reference sample statistics (linear fit per list entry/component).
    let weights: Option<PredWeightTable> = if h.weighted_pred && kind != SliceKind::I {
        Some(spec.weights.cloned().unwrap_or_else(|| estimate_weights(h, src, spec.l0, spec.l1)))
    } else {
        None
    };
    if h.wpp {
        // The replay pass is cheap (no mode search), so running it through the
        // wavefront costs more than it saves. Encode it sequentially; the
        // analysis/no-SAO passes still use row parallelism.
        let replay_only = emit_cabac && tile_replay.is_some();
        if h.threads > 1 && !replay_only {
            return encode_wpp_parallel(
                h,
                src,
                recon,
                &spec,
                field,
                sao,
                tile_id,
                slice_addr,
                maps,
                replay,
                leaf_cache,
                tile_replay,
                tile_cache,
                emit_cabac,
                weights.as_ref(),
                collocated,
                no_backward_pred,
                qp_y,
                qp_c,
                &rps_neg,
                &rps_pos,
            );
        }
        return encode_wpp_pass(
            h,
            src,
            recon,
            &spec,
            field,
            sao,
            tile_id,
            slice_addr,
            maps,
            replay,
            leaf_cache,
            tile_replay,
            tile_cache,
            emit_cabac,
            weights.as_ref(),
            collocated,
            no_backward_pred,
            qp_y,
            qp_c,
            &rps_neg,
            &rps_pos,
        );
    }
    let ncols = h.tiles.max(1) as usize;
    let nrows = h.tile_rows_eff() as usize;
    if ncols > 1 || nrows > 1 {
        // Tile-parallel encoding: every tile is an independent CABAC
        // substream and an independent prediction region. Tiles are encoded
        // on worker threads when `threads > 1`; the bitstream depends only on
        // the tile grid, never on the worker count.
        let ctb_w = w.div_ceil(CTU_SIZE);
        let ctb_h = hgt.div_ceil(CTU_SIZE);
        let col_bd: Vec<usize> = (0..=ncols).map(|i| i * ctb_w / ncols).collect();
        let row_bd: Vec<usize> = (0..=nrows).map(|i| i * ctb_h / nrows).collect();
        let mut geoms: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(ncols * nrows);
        for tr in 0..nrows {
            for tc in 0..ncols {
                let tx0 = col_bd[tc] * CTU_SIZE;
                let ty0 = row_bd[tr] * CTU_SIZE;
                // Last tile columns/rows may end inside a CTB: use the actual
                // coded picture extent, not the CTB-rounded boundary.
                let tw = ((col_bd[tc + 1] * CTU_SIZE).min(w)) - tx0;
                let th = ((row_bd[tr + 1] * CTU_SIZE).min(hgt)) - ty0;
                geoms.push((tx0, ty0, tw, th));
            }
        }
        let ntiles = geoms.len();
        let threads = (h.threads.max(1) as usize).min(ntiles);
        let record_tiles = tile_replay.is_none() && tile_cache.is_some();
        let mut tiles: Vec<TileResult> = Vec::with_capacity(ntiles);
        if threads <= 1 {
            for (ti, &(tx0, ty0, tw, th)) in geoms.iter().enumerate() {
                let tr = tile_replay.and_then(|v| v.get(ti)).map(Vec::as_slice);
                tiles.push(encode_tile_payload(
                    h,
                    src,
                    &spec,
                    weights.as_ref(),
                    collocated,
                    no_backward_pred,
                    tx0,
                    ty0,
                    tw,
                    th,
                    sao,
                    tile_id,
                    slice_addr,
                    tr,
                    record_tiles,
                )?);
            }
        } else {
            let chunk = ntiles.div_ceil(threads);
            let chunks: Vec<Vec<usize>> = (0..ntiles).collect::<Vec<_>>().chunks(chunk).map(<[usize]>::to_vec).collect();
            let results: Vec<crate::Result<Vec<(usize, TileResult)>>> = std::thread::scope(|scope| {
                #[allow(clippy::needless_collect)]
                let handles: Vec<_> = chunks
                    .iter()
                    .map(|chunk| {
                        let spec = &spec;
                        let weights = &weights;
                        let geoms = &geoms;
                        scope.spawn(move || -> crate::Result<Vec<(usize, TileResult)>> {
                            let mut out = Vec::with_capacity(chunk.len());
                            for &ti in chunk {
                                let (tx0, ty0, tw, th) = geoms[ti];
                                let tr = tile_replay.and_then(|v| v.get(ti)).map(Vec::as_slice);
                                out.push((
                                    ti,
                                    encode_tile_payload(
                                        h,
                                        src,
                                        spec,
                                        weights.as_ref(),
                                        collocated,
                                        no_backward_pred,
                                        tx0,
                                        ty0,
                                        tw,
                                        th,
                                        sao,
                                        tile_id,
                                        slice_addr,
                                        tr,
                                        record_tiles,
                                    )?,
                                ));
                            }
                            Ok(out)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|_| Err(crate::Error::invalid("encoder worker panicked"))))
                    .collect()
            });
            for r in results {
                let mut v = r?;
                v.sort_unstable_by_key(|(i, _)| *i);
                for (_, t) in v {
                    tiles.push(t);
                }
            }
        }
        // Merge tile reconstructions into the full picture.
        let (sx, sy) = chroma_shift(h.chroma_format_idc);
        for (ti, t) in tiles.iter().enumerate() {
            let (tx0, ty0, _, _) = geoms[ti];
            for c in 0..3usize {
                if c > 0 && h.chroma_format_idc == 0 {
                    continue;
                }
                let (px, py) = (if c == 0 { tx0 } else { tx0 >> sx }, if c == 0 { ty0 } else { ty0 >> sy });
                let (lw, lh) = (t.recon[c].width, t.recon[c].height);
                for y in 0..lh {
                    let dst_row = (py + y) * recon[c].stride + px;
                    recon[c].data[dst_row..dst_row + lw].copy_from_slice(&t.recon[c].data[y * t.recon[c].stride..y * t.recon[c].stride + lw]);
                }
            }
        }
        // Merge the 16x16 motion field (tile boundaries sit on 32-luma grid).
        let w16 = w.div_ceil(16);
        let h16 = hgt.div_ceil(16);
        let mut gf = MotionField {
            w16,
            h16,
            data: vec![Motion::default(); w16 * h16],
        };
        for (ti, t) in tiles.iter().enumerate() {
            let (tx0, ty0, _, _) = geoms[ti];
            let fw = t.field.w16;
            let fh = t.field.h16;
            for yy in 0..fh {
                for xx in 0..fw {
                    gf.data[((ty0 / 16) + yy) * w16 + (tx0 / 16) + xx] = t.field.data[yy * fw + xx];
                }
            }
        }
        *field = gf;
        {
            let w4g = w / 4;
            let h4g = hgt / 4;
            let mut m = DecisionMaps {
                pred4: vec![0u8; w4g * h4g],
                mv4: vec![MotionEnc::default(); w4g * h4g],
                nz4: vec![0u8; w4g * h4g],
                cu_id4: vec![0u32; w4g * h4g],
                depth4: vec![0u8; w4g * h4g],
                cu_count: 0,
            };
            let mut cu_off = 0u32;
            for (ti, t) in tiles.iter().enumerate() {
                let (tx0, ty0, tw, th) = geoms[ti];
                let (tw4, th4) = (tw / 4, th / 4);
                for yy in 0..th4 {
                    for xx in 0..tw4 {
                        let si = yy * tw4 + xx;
                        let di = ((ty0 / 4) + yy) * w4g + (tx0 / 4) + xx;
                        m.pred4[di] = t.pred4[si];
                        m.mv4[di] = t.mv4[si];
                        m.nz4[di] = t.nz4[si];
                        m.cu_id4[di] = t.cu_id4[si] + cu_off;
                        m.depth4[di] = t.depth4[si];
                    }
                }
                cu_off += t.cu_count;
            }
            m.cu_count = cu_off;
            *maps = Some(m);
        }
        // One independent slice segment per tile: first the first-slice and
        // address syntax in the slice header, then the tile's complete CABAC
        // substream ending in terminate(1). This keeps tile boundaries
        // NAL-aligned for every decoder (no end_of_subset bit-alignment
        // dependence) while still using the PPS tile grid.
        let mut out = Vec::new();
        for (ti, t) in tiles.iter().enumerate() {
            let (tx0, ty0, _, _) = geoms[ti];
            let rs = ((ty0 / CTU_SIZE) * ctb_w + tx0 / CTU_SIZE) as u32;
            let params = headers::SliceHeaderParams {
                kind,
                poc,
                first_slice: ti == 0,
                slice_segment_address: rs,
                pic_size_in_ctbs: (ctb_w * ctb_h) as u32,
                rps_neg: &rps_neg,
                rps_pos: &rps_pos,
                active_l0: spec.l0.len() as u8,
                active_l1: spec.l1.len() as u8,
                weights: if kind != SliceKind::I { weights.as_ref() } else { None },
                collocated_from_l0: spec.collocated_from_l0,
                collocated_ref_idx: spec.collocated_ref_idx,
                sao_luma: h.sao,
                sao_chroma: h.sao && h.chroma_format_idc != 0,
                entry_point_offsets: &[],
            };
            let hdr = headers::slice_header(h, &params);
            let mut payload = Vec::with_capacity(hdr.len() + t.cabac.len());
            payload.extend_from_slice(&hdr);
            payload.extend_from_slice(&t.cabac);
            let mut nal = Vec::with_capacity(2 + payload.len() + payload.len() / 64);
            nal.extend_from_slice(&headers::slice_nal_header(kind));
            crate::nal::escape_into(&payload, &mut nal);
            if ti > 0 {
                out.extend_from_slice(&[0, 0, 0, 1]);
            }
            out.extend_from_slice(&nal);
        }
        if let Some(tc) = tile_cache {
            *tc = tiles.iter_mut().map(|t| std::mem::take(&mut t.cache)).collect();
        }
        return Ok(out);
    }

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
        high_detail: luma_activity(&src[0], h.bit_depth_luma) > HIGH_DETAIL_ACTIVITY,
        pred4: vec![0u8; w4 * h4],
        mv4: vec![MotionEnc::default(); w4 * h4],
        nz4: vec![0u8; w4 * h4],
        cu_id4: vec![0u32; w4 * h4],
        next_cu_id: 1,
        gx0: 0,
        gy0: 0,
        gw: w,
        gh: hgt,
        refs_l0: spec.l0,
        refs_l1: spec.l1,
        weights,
        collocated,
        collocated_from_l0: spec.collocated_from_l0,
        no_backward_pred,
        poc,
        qp_dequant_y: qp_y,
        qp_dequant_c: qp_c,
        bd_y: h.bit_depth_luma,
        bd_c: h.bit_depth_chroma,
        sao,
        tile_id,
        slice_addr,
        sse: 0,
        chroma: h.chroma_format_idc != 0,
        replay,
        replay_idx: 0,
        record: leaf_cache.is_some() && replay.is_none(),
        cache: Vec::new(),
    };
    pic.cab.active = emit_cabac;
    pic.encode_slice()?;
    if let Some(out) = leaf_cache {
        *out = std::mem::take(&mut pic.cache);
    }
    // Export the collocated motion field from the per-4x4 motion map.
    let w16 = w.div_ceil(16);
    let h16 = hgt.div_ceil(16);
    let mut mdata = Vec::with_capacity(w16 * h16);
    for by in 0..h16 {
        for bx in 0..w16 {
            let i = (by * 4) * w4 + bx * 4;
            let mut m = Motion::default();
            if pic.pred4[i] != 0 {
                let e = pic.mv4[i];
                m.pred_flags = e.flags;
                for l in 0..2usize {
                    if e.flags & (1 << l) != 0 {
                        let r = if l == 0 { spec.l0[e.ref_idx[l] as usize] } else { spec.l1[e.ref_idx[l] as usize] };
                        m.mv[l] = [e.mv[l][0] as i16, e.mv[l][1] as i16];
                        m.ref_idx[l] = e.ref_idx[l] as i8;
                        m.ref_poc[l] = r.poc;
                    } else {
                        m.ref_idx[l] = -1;
                    }
                }
            }
            mdata.push(m);
        }
    }
    *field = MotionField { w16, h16, data: mdata };
    *maps = Some(DecisionMaps {
        pred4: pic.pred4,
        mv4: pic.mv4,
        nz4: pic.nz4,
        cu_id4: pic.cu_id4,
        depth4: pic.depth4,
        cu_count: pic.next_cu_id,
    });
    let cab_bytes = pic.cab.finish();
    let params = headers::SliceHeaderParams {
        kind,
        poc,
        first_slice: true,
        slice_segment_address: 0,
        pic_size_in_ctbs: 0,
        rps_neg: &rps_neg,
        rps_pos: &rps_pos,
        active_l0: spec.l0.len() as u8,
        active_l1: spec.l1.len() as u8,
        weights: if kind != SliceKind::I { pic.weights.as_ref() } else { None },
        collocated_from_l0: spec.collocated_from_l0,
        collocated_ref_idx: spec.collocated_ref_idx,
        sao_luma: h.sao,
        sao_chroma: h.sao && h.chroma_format_idc != 0,
        entry_point_offsets: &[],
    };
    let hdr = headers::slice_header(h, &params);
    let mut payload = Vec::with_capacity(hdr.len() + cab_bytes.len());
    payload.extend_from_slice(&hdr);
    payload.extend_from_slice(&cab_bytes);
    let mut nal = Vec::with_capacity(2 + payload.len() + payload.len() / 64);
    nal.extend_from_slice(&headers::slice_nal_header(kind));
    crate::nal::escape_into(&payload, &mut nal);
    Ok(nal)
}

/// Fit one component's `source ≈ w * reference + offset` by least squares on
/// a subsampled grid. The offset is returned in 8-bit units (the syntax unit
/// with `high_precision_offsets_enabled_flag = 0`); the weight is an integer
/// in the Q6 fixed-point format used by the weighted-prediction table.
#[allow(clippy::suspicious_operation_groupings, clippy::suboptimal_flops)]
fn fit_weight(src: &Plane, reff: &Plane, bit_depth: u8, denom: u32, chroma: bool) -> (i32, i32) {
    let wdt = src.width.min(reff.width);
    let hgt = src.height.min(reff.height);
    let step = if wdt * hgt > 65536 { 2 } else { 1 };
    let (mut n, mut sr, mut ss, mut srr, mut srs) = (0f64, 0f64, 0f64, 0f64, 0f64);
    let mut y = 0usize;
    while y < hgt {
        let mut x = 0usize;
        while x < wdt {
            let r = f64::from(reff.data[y * reff.stride + x]);
            let sv = f64::from(src.data[y * src.stride + x]);
            n += 1.0;
            sr += r;
            ss += sv;
            srr += r * r;
            srs += r * sv;
            x += step;
        }
        y += step;
    }
    let _ = chroma;
    let (base, max_w) = (1i32 << denom, 191i32);
    if n < 8.0 {
        return (base, 0);
    }
    let mean_r = sr / n;
    let mean_s = ss / n;
    let var = srr / n - mean_r * mean_r;
    let cov = srs / n - mean_r * mean_s;
    let scale = if var > 1e-6 { (cov / var).clamp(0.15, 2.9) } else { 1.0 };
    let wi = (scale * f64::from(1u32 << denom)).round().clamp(0.0, f64::from(max_w)) as i32;
    let bias = mean_s - scale * mean_r;
    let offset_unit = f64::from(1u32 << (bit_depth - 8));
    let off8 = (bias / offset_unit).round().clamp(-128.0, 127.0) as i32;
    (wi, off8 << (bit_depth - 8))
}

/// Estimate explicit weights for every active reference entry in both lists.
fn estimate_weights(h: &EncoderHeaders, src: &[Plane; 3], l0: &[&RefPic], l1: &[&RefPic]) -> PredWeightTable {
    const DENOM: u32 = 6;
    let fit_entry = |r: &RefPic| -> WeightEntry {
        let (lw, lo) = fit_weight(&src[0], &r.planes[0], h.bit_depth_luma, DENOM, false);
        let mut e = WeightEntry {
            luma_weight: lw,
            luma_offset: lo,
            chroma_weight: [1 << DENOM; 2],
            chroma_offset: [0; 2],
        };
        if h.chroma_format_idc != 0 {
            for c in 1..3usize {
                let (cw, co) = fit_weight(&src[c], &r.planes[c], h.bit_depth_chroma, DENOM, true);
                e.chroma_weight[c - 1] = cw;
                e.chroma_offset[c - 1] = co;
            }
        }
        e
    };
    PredWeightTable {
        luma_log2_weight_denom: DENOM,
        chroma_log2_weight_denom: DENOM,
        l0: l0.iter().map(|r| fit_entry(r)).collect(),
        l1: l1.iter().map(|r| fit_entry(r)).collect(),
    }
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
            sao: false,
            temporal_mvp: false,
            weighted_pred: false,
            loop_filter: false,
            tiles: 1,
            tile_rows: 0,
            wpp: false,
            refs: 1,
            threads: 1,
            scratch: std::sync::Arc::default(),
        }
    }

    /// A recycled row buffer must be indistinguishable from a new one over the
    /// rows its worker uses, and must not be handed to another geometry.
    #[test]
    fn recycled_wpp_buffers_match_fresh_ones() {
        for fmt in 0..=3u8 {
            let h = hdr(72, 88, fmt, 8, 30);
            let fresh = WppBuffers::new(&h);
            for row in 0..h.coded_height.div_ceil(CTU_SIZE) {
                let mut dirty = WppBuffers::new(&h);
                for p in &mut dirty.recon {
                    p.data.fill(77);
                }
                dirty.pred4.fill(1);
                dirty.nz4.fill(1);
                dirty.cu_id4.fill(9);
                dirty.depth4.fill(3);
                dirty.mode4.fill(26);
                dirty.skip4.fill(true);
                h.scratch.put(dirty);
                let mut buf = h.scratch.take(&h);
                assert_eq!(buf.cu_id4[0], 9, "the pool returned a new buffer");
                buf.reset_row(&h, row);
                let w4 = h.coded_width / 4;
                let cells = (row * 8).saturating_sub(1) * w4..((row + 1) * 8).min(h.coded_height / 4) * w4;
                assert_eq!(buf.pred4[cells.clone()], fresh.pred4[cells.clone()]);
                assert_eq!(buf.nz4[cells.clone()], fresh.nz4[cells.clone()]);
                assert_eq!(buf.cu_id4[cells.clone()], fresh.cu_id4[cells.clone()]);
                assert_eq!(buf.depth4[cells.clone()], fresh.depth4[cells.clone()]);
                assert_eq!(buf.mode4[cells.clone()], fresh.mode4[cells.clone()]);
                assert_eq!(buf.skip4[cells.clone()], fresh.skip4[cells]);
                let y0 = (row * CTU_SIZE).saturating_sub(1);
                let y1 = ((row + 1) * CTU_SIZE).min(h.coded_height);
                assert!(buf.recon[0].data[y0 * h.coded_width..y1 * h.coded_width].iter().all(|&v| v == 0));
            }
        }
        let small = hdr(64, 64, 1, 8, 30);
        small.scratch.put(WppBuffers::new(&hdr(128, 64, 1, 8, 30)));
        assert_eq!(small.scratch.take(&small).recon[0].width, 64);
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
        check_filters(fmt, bd, w, h, false, false, 1);
    }

    fn check_filters(fmt: u8, bd: u8, w: usize, h: usize, loop_filter: bool, sao: bool, tiles: u32) {
        eprintln!("CHECK_FILTERS fmt={fmt} bd={bd} {w}x{h} lf={loop_filter} sao={sao} tiles={tiles}");
        let h = EncoderHeaders {
            sao,
            loop_filter,
            tiles,
            ..hdr(w, h, fmt, bd, 26)
        };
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

    fn check_inter(fmt: u8, bd: u8, bframes: u32, refs: u32, tmvp: bool, weights: bool) {
        check_inter_tiles(64, 48, fmt, bd, bframes, refs, tmvp, weights, 1, 0, 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn check_inter_tiles(w: usize, h0: usize, fmt: u8, bd: u8, bframes: u32, refs: u32, tmvp: bool, weights: bool, tiles: u32, tile_rows: u32, threads: u32) {
        let dpb_extra = if bframes == 0 { refs } else { refs * 2 + bframes - 1 };
        let h = EncoderHeaders {
            inter_coding: true,
            max_num_reorder_pics: bframes,
            max_dec_pic_buffering_minus1: dpb_extra,
            temporal_mvp: tmvp,
            weighted_pred: weights,
            loop_filter: true,
            sao: true,
            refs,
            tiles,
            tile_rows,
            threads,
            ..hdr(w, h0, fmt, bd, 26)
        };
        let (cw, ch) = (h.coded_width, h.coded_height);
        let (ccw, cch) = match fmt {
            0 => (0, 0),
            1 => (cw / 2, ch / 2),
            2 => (cw / 2, ch),
            _ => (cw, ch),
        };
        let len = 9usize;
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
        let jobs = crate::encoder::plan_gop(len, bframes as usize, refs, refs);
        let mut dpb: Vec<RefPic> = Vec::new();
        let mut recon_by_poc: Vec<Option<[Plane; 3]>> = vec![None; len];
        let mut stream = Vec::new();
        for p in [headers::vps_nal(&h), headers::sps_nal(&h), headers::pps_nal(&h)] {
            stream.extend_from_slice(&[0, 0, 0, 1]);
            stream.extend_from_slice(&p);
        }
        for (pos, job) in jobs.iter().enumerate() {
            let mut recon = [Plane::new(cw, ch), Plane::new(ccw, cch), Plane::new(ccw, cch)];
            let l0: Vec<&RefPic> = job.l0.iter().map(|d| dpb.iter().find(|r| r.poc == *d as i32).expect("L0 in DPB")).collect();
            let l1: Vec<&RefPic> = job.l1.iter().map(|d| dpb.iter().find(|r| r.poc == *d as i32).expect("L1 in DPB")).collect();
            let live_disp = crate::encoder::live_displays(&jobs, pos);
            let live: Vec<&RefPic> = live_disp.iter().filter_map(|d| dpb.iter().find(|r| r.poc == *d as i32)).collect();
            let mut field = MotionField::default();
            let nal = encode_picture_tracked(
                &h,
                &srcs[job.display],
                &mut recon,
                SliceSpec {
                    kind: job.kind,
                    poc: job.display as i32,
                    l0: &l0,
                    l1: &l1,
                    live: &live,
                    collocated_from_l0: true,
                    collocated_ref_idx: 0,
                    weights: None,
                },
                &mut field,
            )
            .expect("encode inter");
            stream.extend_from_slice(&[0, 0, 0, 1]);
            stream.extend_from_slice(&nal);
            let after = crate::encoder::live_displays(&jobs, pos + 1);
            if after.contains(&job.display) {
                dpb.push(RefPic::new(recon.clone(), job.display as i32, field));
            }
            dpb.retain(|r| after.contains(&(r.poc as usize)));
            recon_by_poc[job.display] = Some(recon);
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
                        assert_eq!(
                            a, b,
                            "inter recon mismatch fmt={fmt} bd={bd} b={bframes} refs={refs} tmvp={tmvp} wp={weights} poc={poc} c={c} ({x},{y})"
                        );
                    }
                }
            }
            got += 1;
        }
        assert_eq!(got, len, "all pictures decoded fmt={fmt} bd={bd} b={bframes} refs={refs}");
    }

    #[test]
    fn encoder_intra_tiles_recon_matches_decoder() {
        for (w, hgt, tiles, threads) in [(64usize, 64usize, 2u32, 1u32), (128, 96, 2, 2), (128, 128, 4, 4), (100, 70, 2, 2)] {
            let h = EncoderHeaders {
                tiles,
                threads,
                loop_filter: true,
                sao: true,
                ..hdr(w, hgt, 1, 8, 26)
            };
            let (cw, ch) = (h.coded_width, h.coded_height);
            let mut stream = Vec::new();
            for p in [headers::vps_nal(&h), headers::sps_nal(&h), headers::pps_nal(&h)] {
                stream.extend_from_slice(&[0, 0, 0, 1]);
                stream.extend_from_slice(&p);
            }
            let mut recons = Vec::new();
            for f in 0..3usize {
                let src = pattern(cw, ch, 1, 8, f + 1);
                let mut recon = [Plane::new(cw, ch), Plane::new(cw / 2, ch / 2), Plane::new(cw / 2, ch / 2)];
                let nal = encode_idr_picture(&h, &src, &mut recon).expect("encode tiled idr");
                stream.extend_from_slice(&[0, 0, 0, 1]);
                stream.extend_from_slice(&nal);
                recons.push(recon);
            }
            let mut dec = crate::Decoder::new();
            dec.verify_sei = false;
            dec.push_annexb(&stream, None).unwrap();
            dec.flush();
            let mut idx = 0usize;
            while let Ok(fr) = dec.next_frame() {
                let recon = &recons[idx];
                let pic = &fr.picture;
                let mut per_tile = vec![0usize; 16];
                let mut first = None;
                for c in 0..3 {
                    for y in 0..pic.planes[c].height {
                        for x in 0..pic.planes[c].width {
                            let a = recon[c].data[y * recon[c].stride + x];
                            let b = pic.planes[c].data[y * pic.planes[c].stride + x];
                            if a != b {
                                if first.is_none() {
                                    first = Some((c, x, y, a, b));
                                }
                                if c == 0 {
                                    let t = (x / 32).min(3) + 4 * (y / 32).min(3);
                                    per_tile[t] += 1;
                                }
                            }
                        }
                    }
                }
                if let Some(f) = first {
                    eprintln!("MISMATCH w={w} h={hgt} tiles={tiles} f={idx} first={f:?} per_tile={per_tile:?}");
                    panic!("tile mismatch");
                }
                idx += 1;
            }
            assert_eq!(idx, 3);
        }
    }

    #[test]
    fn encoder_inter_recon_matches_decoder() {
        check_inter(1, 8, 0, 1, false, false);
        check_inter(1, 8, 2, 1, false, false);
        check_inter(2, 10, 0, 2, true, true);
        check_inter(3, 8, 2, 2, true, true);
        check_inter(0, 8, 1, 1, false, false);
        check_inter(1, 8, 2, 2, true, true);
        check_inter(1, 8, 0, 2, true, true);
        check_inter_tiles(64, 64, 1, 8, 0, 2, true, true, 2, 0, 2);
        check_inter_tiles(64, 64, 1, 8, 2, 2, true, true, 2, 0, 2);
        check_inter_tiles(128, 96, 1, 8, 2, 2, true, true, 2, 0, 4);
        check_inter_tiles(128, 128, 1, 8, 2, 2, true, true, 4, 0, 4);
        check_inter_tiles(128, 96, 1, 10, 1, 1, false, false, 2, 0, 2);
        check_inter_tiles(100, 70, 1, 8, 1, 2, true, true, 2, 0, 2);
        // Rectangular grids: 2x1, 4x2 and 2x2 at different sizes/bit depths.
        check_inter_tiles(128, 96, 1, 8, 2, 2, true, true, 2, 1, 2);
        check_inter_tiles(128, 128, 1, 8, 2, 2, true, true, 4, 2, 4);
        check_inter_tiles(100, 70, 1, 10, 1, 2, true, true, 2, 2, 2);
    }

    #[test]
    fn encoder_loop_filters_recon_matches_decoder() {
        check_filters(1, 8, 64, 64, true, false, 1);
        check_filters(1, 8, 64, 64, true, true, 1);
        check_filters(1, 8, 64, 64, false, true, 1);
        check_filters(2, 10, 64, 64, true, true, 1);
        check_filters(3, 8, 48, 32, true, true, 1);
        check_filters(0, 8, 48, 32, true, false, 1);
        check_filters(1, 12, 64, 64, true, true, 2);
        check_filters(1, 8, 128, 96, true, true, 2);
        check_filters(1, 8, 128, 128, true, true, 4);
        check_filters(1, 8, 100, 70, true, true, 2);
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
