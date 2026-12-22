//! One IDR picture: coding-tree quadtree, intra prediction, forward
//! transform / quantisation, syntax coding and the reconstruction loop.
//!
//! The encoder is deliberately built out of the decoder's own building
//! blocks (`crate::intra`, `crate::itx`, `crate::tables`), so its
//! reconstruction is the decoder's reconstruction, not an approximation of
//! it: an intra reference sample here is exactly the sample the decoder will
//! have when it reaches the same block.
//!
//! Picture layout: 32x32 CTUs, quadtree down to 8x8 CUs, one 2Nx2N prediction
//! block and one transform block per CU (so a CU's luma transform is 8/16/32
//! and its chroma transform is half that for 4:2:0 or the same for 4:4:4), or
//! four 4x4 luma blocks for an 8x8 intra CU. [`decide`] chooses the quadtree
//! and the modes; this module holds prediction, syntax and the pass structure.

use super::cabac_enc::CabacEncoder;
use super::headers::{self, SliceKind};
use super::mc_enc::{self, McMotion, McWeights};
use super::residual_enc::encode_residual_block;
use super::EncoderHeaders;
use crate::cabac::{
    Contexts, CTX_CBF_CHROMA, CTX_CBF_LUMA, CTX_CU_QP_DELTA, CTX_CU_SKIP, CTX_INTER_PRED_IDC, CTX_INTRA_CHROMA_PRED_MODE, CTX_MERGE_FLAG, CTX_MERGE_IDX, CTX_MVD_GT0, CTX_MVD_GT1, CTX_MVP_FLAG,
    CTX_PART_MODE, CTX_PRED_MODE, CTX_PREV_INTRA_LUMA_PRED, CTX_REF_IDX, CTX_RQT_ROOT_CBF, CTX_SPLIT_CU,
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

mod decide;

const CTU_LOG2: usize = 5;
const CTU_SIZE: usize = 1 << CTU_LOG2;
/// 4x4 blocks along a CTU edge.
const CTU_CELLS: usize = CTU_SIZE / 4;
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
    /// The node at this point of the quadtree is split; its four children
    /// follow.
    Split,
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

/// Luma QP bookkeeping of §8.6.1, for the 16x16 quantisation groups the
/// encoder signals.
#[derive(Clone, Copy)]
struct QpTrack<'a> {
    /// Wanted QP per 16x16 luma block of the whole picture; `None` codes the
    /// slice QP everywhere without any syntax.
    wanted: Option<&'a [u8]>,
    /// Blocks per row of `wanted`, and the origin of this coding region.
    w16: usize,
    origin: (usize, usize),
    slice_qp: i32,
    /// QP of the last coding unit in decoding order; `None` after a reset.
    last: Option<i32>,
    /// Predicted and wanted QP of the current group.
    pred: i32,
    target: i32,
    /// `cu_qp_delta` was already sent in this group.
    coded: bool,
    /// Actual QP of every 4x4 of the current CTU.
    ctu: [u8; CTU_CELLS * CTU_CELLS],
}

impl<'a> QpTrack<'a> {
    fn new(wanted: Option<&'a [u8]>, coded_width: usize, origin: (usize, usize), slice_qp: i32) -> Self {
        Self {
            wanted,
            w16: coded_width.div_ceil(16),
            origin,
            slice_qp,
            last: None,
            pred: slice_qp,
            target: slice_qp,
            coded: false,
            ctu: [0; CTU_CELLS * CTU_CELLS],
        }
    }

    fn cell(x: usize, y: usize) -> usize {
        (y % CTU_SIZE / 4) * CTU_CELLS + x % CTU_SIZE / 4
    }

    /// Start the quantisation group of an `n x n` node.
    fn enter(&mut self, x: usize, y: usize, n: usize) {
        let Some(wanted) = self.wanted else { return };
        let prev = self.last.unwrap_or(self.slice_qp);
        let left = if x % CTU_SIZE > 0 { i32::from(self.ctu[Self::cell(x - 1, y)]) } else { prev };
        let above = if y % CTU_SIZE > 0 { i32::from(self.ctu[Self::cell(x, y - 1)]) } else { prev };
        self.pred = (left + above + 1) >> 1;
        self.coded = false;
        let (bx, by) = ((self.origin.0 + x) / 16, (self.origin.1 + y) / 16);
        let blocks = (n / 16).max(1);
        let sum: usize = (0..blocks * blocks).map(|i| usize::from(wanted[(by + i / blocks) * self.w16 + bx + i % blocks])).sum();
        self.target = ((sum + blocks * blocks / 2) / (blocks * blocks)) as i32;
    }

    /// Actual QP of a coding unit at this point of the group.
    fn actual(&self) -> i32 {
        if self.wanted.is_none() {
            self.slice_qp
        } else if self.coded {
            self.target
        } else {
            self.pred
        }
    }

    /// Record the finished coding unit at `(x, y)`.
    fn commit(&mut self, x: usize, y: usize, n: usize) {
        if self.wanted.is_none() {
            return;
        }
        let qp = self.actual();
        self.last = Some(qp);
        for row in 0..n / 4 {
            let c = Self::cell(x, y + 4 * row);
            self.ctu[c..c + n / 4].fill(qp as u8);
        }
    }
}

impl CachedLeaf {
    fn has_residual(&self) -> bool {
        let any = |l: &[i32]| l.iter().any(|&v| v != 0);
        let chroma = |c: &Option<ChromaChoice>| c.as_ref().is_some_and(|c| c.comps.iter().flatten().any(|b| any(&b.levels)));
        match self {
            Self::Intra { luma_levels, chroma: c, .. } => any(luma_levels) || chroma(c),
            Self::NxN(b) => b.luma_levels.iter().any(|l| any(l)) || chroma(&b.chroma),
            Self::Inter(ev) => !ev.skip,
            Self::Split => false,
        }
    }
}

/// Actual luma QP of every 4x4 block, as the decoder will derive it from the
/// final coding order. `lists` holds the leaves of the independently coded
/// parts of the picture: CTU rows (`rows`), or tiles at the given rectangles.
fn actual_qps(h: &EncoderHeaders, wanted: Option<&[u8]>, lists: &[Vec<CachedLeaf>], rects: &[(usize, usize, usize, usize)], reset_each: bool) -> Vec<u8> {
    fn node(t: &mut QpTrack<'_>, out: &mut [u8], w4: usize, rect: (usize, usize, usize, usize), x: usize, y: usize, log2cb: usize, leaves: &mut std::slice::Iter<'_, CachedLeaf>) {
        let size = 1usize << log2cb;
        let fits = x + size <= rect.2 && y + size <= rect.3;
        let mut leaf = None;
        if fits {
            leaf = leaves.next();
        }
        if log2cb == 4 || (log2cb > 4 && fits && !matches!(leaf, Some(CachedLeaf::Split))) {
            t.enter(x, y, size);
        }
        match leaf {
            Some(l) if !matches!(l, CachedLeaf::Split) => {
                t.coded |= l.has_residual();
                t.commit(x, y, size);
                let qp = t.actual() as u8;
                for row in 0..size / 4 {
                    let at = ((rect.1 + y) / 4 + row) * w4 + (rect.0 + x) / 4;
                    out[at..at + size / 4].fill(qp);
                }
            }
            _ => {
                let half = size / 2;
                for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
                    if x + dx < rect.2 && y + dy < rect.3 && half >= MIN_CB_SIZE {
                        node(t, out, w4, rect, x + dx, y + dy, log2cb - 1, leaves);
                    }
                }
            }
        }
    }
    let w4 = h.coded_width / 4;
    let mut out = vec![h.qp as u8; w4 * (h.coded_height / 4)];
    if wanted.is_none() {
        return out;
    }
    let whole = (0, 0, h.coded_width, h.coded_height);
    let mut track = QpTrack::new(wanted, h.coded_width, (0, 0), h.qp);
    for (i, list) in lists.iter().enumerate() {
        let rect = rects.get(i).copied().unwrap_or(whole);
        if reset_each {
            track = QpTrack::new(wanted, h.coded_width, (rect.0, rect.1), h.qp);
        }
        let rows = if rects.is_empty() { i..i + 1 } else { 0..rect.3.div_ceil(CTU_SIZE) };
        let mut leaves = list.iter();
        for row in rows {
            for col in 0..rect.2.div_ceil(CTU_SIZE) {
                node(&mut track, &mut out, w4, rect, col * CTU_SIZE, row * CTU_SIZE, CTU_LOG2, &mut leaves);
            }
        }
    }
    out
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
    /// See [`SliceSpec::disposable`].
    disposable: bool,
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
    chroma: bool,
    /// Second-pass replay of the first pass's leaf decisions, if supplied.
    replay: Option<&'a [CachedLeaf]>,
    replay_idx: usize,
    /// First-pass recording of leaf decisions for the SAO second pass.
    record: bool,
    cache: Vec<CachedLeaf>,
    /// Count syntax only: the emit functions leave reconstruction and maps
    /// alone.
    dry: bool,
    qpt: QpTrack<'a>,
    /// QP the quantiser fields and `rd_lambda` are set for.
    quant_qp: i32,
    /// Last searched vector per list and reference, a start for the next
    /// search in the same CTU row.
    me_hint: [[[i32; 2]; 4]; 2],
    /// References worth searching per list, from the enclosing block's best.
    ref_mask: [u8; 2],
    /// Best estimated cost (SATD plus rate) of the last inter search.
    inter_satd: u32,
    rd_lambda: f64,
    /// Weight that brings chroma squared error to the luma lambda.
    chroma_weight: f64,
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

impl ChromaChoice {
    /// Whether any block has a non-zero level.
    fn coded(&self) -> bool {
        self.comps.iter().flatten().any(|b| b.levels.iter().any(|&l| l != 0))
    }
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
    pub live: &'a [i32],
    /// Collocated picture selection for temporal MVP.
    pub collocated_from_l0: bool,
    pub collocated_ref_idx: u8,
    /// Optional explicit weight table; when `None` and weighted prediction is
    /// enabled, the encoder estimates one from source and references.
    pub weights: Option<&'a PredWeightTable>,
    /// Wanted luma QP per 16x16 block (raster order over the coded picture).
    pub qps: Option<&'a [u8]>,
    /// No other picture refers to this one, so it may be decided faster.
    pub disposable: bool,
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
            qps: None,
            disposable: false,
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
    /// Bits of the complete leaf, part of `cost`.
    bits: f64,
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
            bits: 0.0,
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

/// Lagrangian multiplier at QP 12, 8 bits. Flat optimum between 0.45 and 0.6.
const LAMBDA_SCALE: f64 = 0.55;

/// Lagrangian multiplier for squared error at `qp`. Squared error grows with
/// the square of the sample scale, so it follows the bit depth.
fn enc_lambda(qp: i32, bit_depth: u8) -> f64 {
    let depth = f64::from(1u32 << (2 * (bit_depth.max(8) - 8)));
    LAMBDA_SCALE * ((f64::from(qp) - 12.0) / 3.0).exp2() * depth
}

/// Mean sampled luma gradient above which a frame selects the thorough
/// high-detail inter profile (full search, no intra trials in inter leaves,
/// up to five full RD candidates and four references).
const HIGH_DETAIL_ACTIVITY: f64 = 2.0;

impl Pic<'_> {
    /// Lagrangian multiplier of this picture's mode decisions.
    fn lambda(&self) -> f64 {
        self.rd_lambda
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
        self.encode_transform_tree_intra(x, y, log2cb, luma_mode, luma_levels, chroma);
        if self.dry {
            return;
        }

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
        self.qpt.commit(x, y, n);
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
            if luma_cbf || best.chroma.as_ref().is_some_and(ChromaChoice::coded) {
                self.write_qp_delta();
            }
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
        if self.dry {
            return;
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
        self.qpt.commit(x, y, n);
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
        if luma_cbf || chroma.is_some_and(ChromaChoice::coded) {
            self.write_qp_delta();
        }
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

    /// `cu_qp_delta_abs` and its sign, once per quantisation group.
    fn write_qp_delta(&mut self) {
        if self.qpt.wanted.is_none() || self.qpt.coded {
            return;
        }
        self.qpt.coded = true;
        // `CuQpDeltaVal` has a limited range, but the decoder adds it modulo
        // the number of QPs, so every QP can be reached from every other.
        let offset = 6 * (i32::from(self.bd_y) - 8);
        let low = 26 + offset / 2;
        let delta = (self.qpt.target - self.qpt.pred + low).rem_euclid(52 + offset) - low;
        let abs = delta.unsigned_abs();
        for i in 0..5 {
            let bin = u8::from(abs > i);
            self.cab.bin(CTX_CU_QP_DELTA + usize::from(i > 0), bin);
            if bin == 0 {
                break;
            }
        }
        if abs >= 5 {
            self.write_eg_k(0, abs - 5);
        }
        if abs > 0 {
            self.cab.bypass(u8::from(delta < 0));
        }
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
        if self.dry {
            return;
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
        self.qpt.commit(x, y, n);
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
        self.write_qp_delta();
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
            self.encode_ctu(x0, y0)?;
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
            self.encode_ctu(x0, y0)?;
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

fn chroma_weight(qp_y: i32, qp_c: i32) -> f64 {
    (f64::from(qp_y - qp_c) / 3.0).exp2()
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
        disposable: spec.disposable,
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
        chroma: h.chroma_format_idc != 0,
        replay,
        replay_idx: 0,
        record,
        cache: Vec::new(),
        dry: false,
        qpt: QpTrack::new(spec.qps, h.coded_width, (tx0, ty0), h.qp),
        quant_qp: h.qp,
        me_hint: [[[0; 2]; 4]; 2],
        ref_mask: [u8::MAX; 2],
        inter_satd: 0,
        rd_lambda: enc_lambda(h.qp, h.bit_depth_luma),
        chroma_weight: chroma_weight(qp_y, qp_c),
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

/// Luma rectangles of the tiles in coding order; empty without tiles.
fn tile_rects(h: &EncoderHeaders, tl: &crate::ps::TileLayout, tiles: bool) -> Vec<(usize, usize, usize, usize)> {
    if !tiles {
        return Vec::new();
    }
    let edges = |bd: &[u32], max: usize| bd.windows(2).map(|p| (p[0] as usize * CTU_SIZE, (p[1] as usize * CTU_SIZE).min(max))).collect::<Vec<_>>();
    let cols = edges(&tl.col_bd, h.coded_width);
    edges(&tl.row_bd, h.coded_height)
        .iter()
        .flat_map(|r| cols.iter().map(move |c| (c.0, r.0, c.1 - c.0, r.1 - r.0)))
        .collect()
}

/// Lagrangian multiplier of one CTB, following its blocks' wanted QPs.
fn ctb_lambda(h: &EncoderHeaders, qps: Option<&[u8]>, rs: usize) -> f64 {
    let Some(qps) = qps else {
        return enc_lambda(h.qp, h.bit_depth_luma);
    };
    let (w16, ctb_w) = (h.coded_width.div_ceil(16), h.coded_width.div_ceil(CTU_SIZE));
    let (x, y, n) = (rs % ctb_w * CTU_SIZE / 16, rs / ctb_w * CTU_SIZE / 16, CTU_SIZE / 16);
    let rows = qps.chunks(w16).skip(y).take(n);
    let (sum, count) = rows.flat_map(|r| &r[x..(x + n).min(w16)]).fold((0u32, 0u32), |a, &q| (a.0 + u32::from(q), a.1 + 1));
    enc_lambda(((sum + count / 2) / count.max(1)) as i32, h.bit_depth_luma)
}

/// Rebuild the loop-filter input cells from a pass's decision maps.
fn filter_cells(maps: &DecisionMaps, spec: &SliceSpec<'_>, qps: &[u8]) -> Vec<super::filter_enc::FilterCell> {
    let mut cells = vec![super::filter_enc::FilterCell::default(); maps.pred4.len()];
    for (i, cell) in cells.iter_mut().enumerate() {
        let e = maps.mv4[i];
        cell.pred_mode = u8::from(maps.pred4[i] != 0);
        cell.nz = maps.nz4[i];
        cell.qp_y = qps[i] as i8;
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
/// SAO syntax and writes the final NAL by replaying the first pass's leaves.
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
    // Mode decisions depend on the live CABAC contexts. A single slice always
    // takes them in wavefront order, so the stream is the same for every
    // thread count.
    let parallel_decisions = !h.wpp && !tiles_enabled;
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
        let rects = tile_rects(h, &tl, tiles_enabled);
        let qps = actual_qps(h, spec.qps, tile_cache.as_deref().unwrap_or_default(), &rects, tiles_enabled || h.wpp);
        let cells = filter_cells(maps.as_ref().expect("maps from pass 1"), &spec, &qps);
        let info = super::filter_enc::EncFilterInfo {
            width: h.coded_width,
            height: h.coded_height,
            cells: &cells,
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
        let chosen = super::filter_enc::select_sao(src, &deblocked, &sps, &pps, &|rs| ctb_lambda(h, spec.qps, rs), &tile_id, &slice_addr, edge_aux, h.threads as usize);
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
            let cells = filter_cells(maps.as_ref().expect("maps from pass 2"), &spec, &qps);
            let info = super::filter_enc::EncFilterInfo {
                width: h.coded_width,
                height: h.coded_height,
                cells: &cells,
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
            decision_tile
        } else {
            unused_tile_cache = Some(Vec::new());
            None
        };
        let (mut qps, rects) = (Vec::new(), tile_rects(h, &tl, tiles_enabled));
        let flat_replay = flat_replay.map(|rows| {
            qps = actual_qps(h, spec.qps, &rows, &rects, false);
            rows.into_iter().flatten().collect::<Vec<_>>()
        });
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
        if let Some(lists) = &unused_tile_cache {
            qps = actual_qps(h, spec.qps, lists, &rects, true);
        }
        let cells = filter_cells(maps.as_ref().expect("maps"), &spec, &qps);
        let info = super::filter_enc::EncFilterInfo {
            width: h.coded_width,
            height: h.coded_height,
            cells: &cells,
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
        disposable: spec.disposable,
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
        chroma: h.chroma_format_idc != 0,
        replay,
        replay_idx: 0,
        record: tile_cache.is_some() && replay.is_none(),
        cache: Vec::new(),
        dry: false,
        qpt: QpTrack::new(spec.qps, h.coded_width, (0, 0), h.qp),
        quant_qp: h.qp,
        me_hint: [[[0; 2]; 4]; 2],
        ref_mask: [u8::MAX; 2],
        inter_satd: 0,
        rd_lambda: enc_lambda(h.qp, h.bit_depth_luma),
        chroma_weight: chroma_weight(qp_y, qp_c),
    };
    pic.cab.set_emit(emit_cabac);
    let mut row_bytes = Vec::with_capacity(ctb_h);
    let mut row_caches = Vec::with_capacity(ctb_h);
    let mut wpp_ctx: Option<Contexts> = None;
    for row in 0..ctb_h {
        pic.replay = tile_replay.and_then(|r| r.get(row)).map(Vec::as_slice);
        pic.replay_idx = 0;
        if row > 0 {
            let ctx = wpp_ctx.clone().unwrap_or_else(|| Contexts::init(init_type, h.qp));
            pic.cab = CabacEncoder::new(ctx);
            pic.cab.set_emit(emit_cabac);
            pic.qpt.last = None;
        }
        for x in 0..ctb_w {
            let rs = row * ctb_w + x;
            pic.write_ctb_sao(rs);
            pic.encode_ctu(x * CTU_SIZE, row * CTU_SIZE)?;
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
        disposable: common.spec.disposable,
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
        chroma: h.chroma_format_idc != 0,
        replay,
        replay_idx: 0,
        record: common.record,
        cache: std::mem::take(cache),
        dry: false,
        qpt: QpTrack::new(common.spec.qps, h.coded_width, (0, 0), h.qp),
        quant_qp: h.qp,
        me_hint: [[[0; 2]; 4]; 2],
        ref_mask: [u8::MAX; 2],
        inter_satd: 0,
        rd_lambda: enc_lambda(h.qp, h.bit_depth_luma),
        chroma_weight: chroma_weight(common.qp_y, common.qp_c),
    };
    pic.cab.set_emit(common.emit_cabac);
    if row > 0 {
        let ctx = wait_wpp_ctx(sync, row - 1)?;
        pic.cab = CabacEncoder::new(ctx);
        pic.cab.set_emit(common.emit_cabac);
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
        pic.encode_ctu(x * CTU_SIZE, row * CTU_SIZE)?;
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
    let mut live_pocs: Vec<i32> = spec.live.to_vec();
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
        rps_neg.push(((prev - p) as u32, used_l0.contains(&p) || used_l1.contains(&p)));
        prev = p;
    }
    let mut rps_pos: Vec<(u32, bool)> = Vec::with_capacity(pos_pocs.len());
    let mut prev = poc;
    for p in pos_pocs {
        rps_pos.push(((p - prev) as u32, used_l0.contains(&p) || used_l1.contains(&p)));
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
        disposable: spec.disposable,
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
        chroma: h.chroma_format_idc != 0,
        replay,
        replay_idx: 0,
        record: leaf_cache.is_some() && replay.is_none(),
        cache: Vec::new(),
        dry: false,
        qpt: QpTrack::new(spec.qps, h.coded_width, (0, 0), h.qp),
        quant_qp: h.qp,
        me_hint: [[[0; 2]; 4]; 2],
        ref_mask: [u8::MAX; 2],
        inter_satd: 0,
        rd_lambda: enc_lambda(h.qp, h.bit_depth_luma),
        chroma_weight: chroma_weight(qp_y, qp_c),
    };
    pic.cab.set_emit(emit_cabac);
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
            adaptive_qp: false,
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
        let base = EncoderHeaders {
            temporal_mvp: tmvp,
            weighted_pred: weights,
            refs,
            tiles,
            tile_rows,
            threads,
            ..hdr(w, h0, fmt, bd, 26)
        };
        for (adaptive_qp, sao) in [(false, true), (true, true), (false, false), (true, false)] {
            check_gop(&EncoderHeaders { sao, adaptive_qp, ..base.clone() }, bframes);
        }
        if tiles == 1 {
            check_gop(
                &EncoderHeaders {
                    adaptive_qp: true,
                    wpp: true,
                    sao: true,
                    ..base
                },
                bframes,
            );
        }
    }

    fn check_gop(base: &EncoderHeaders, bframes: u32) {
        let (fmt, bd, refs) = (base.chroma_format_idc, base.bit_depth_luma, base.refs);
        let jobs = crate::encoder::plan_gop(9, bframes as usize, refs);
        let (dpb, reorder) = crate::encoder::dpb_needs(&jobs);
        let h = EncoderHeaders {
            inter_coding: true,
            max_num_reorder_pics: reorder,
            max_dec_pic_buffering_minus1: dpb - 1,
            loop_filter: true,
            ..base.clone()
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
        // Quantisers from fine to coarse, so that groups with and without a
        // residual alternate.
        let mut seed = 77u32;
        let mut qps = Vec::new();
        for _ in 0..len {
            qps.push(
                (0..cw.div_ceil(16) * ch.div_ceil(16))
                    .map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (18 + (seed >> 16) % 34) as u8
                    })
                    .collect::<Vec<u8>>(),
            );
        }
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
            let live = crate::encoder::already_coded(&jobs, pos);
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
                    qps: h.adaptive_qp.then_some(&qps[job.display]),
                    disposable: !job.reference,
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
                            "inter recon mismatch fmt={fmt} bd={bd} b={bframes} refs={refs} aq={} sao={} wpp={} poc={poc} c={c} ({x},{y})",
                            h.adaptive_qp, h.sao, h.wpp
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
        check_inter(1, 10, 3, 2, true, false);
        check_inter(1, 10, 7, 3, true, false);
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
