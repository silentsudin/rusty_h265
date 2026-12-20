//! Encoder-side in-loop filters: build the decoder's [`PicState`] view of the
//! encoder's per-4×4 decisions, run the decoder's exact deblock + SAO kernels,
//! and choose/write the per-CTU SAO syntax.
//!
//! The filters themselves live in [`crate::filters`]; this module only
//! translates the encoder's compact decision maps into the state the shared
//! kernels read, selects SAO parameters against the source picture, and
//! serialises the syntax `crates/rusty_h265/src/ctu.rs::parse_sao` reads.

use crate::encoder::cabac_enc::CabacEncoder;
use crate::filters::{apply_filters_raw, boundary_strength, edge_allowed};
use crate::frame::Plane;
use crate::pic::{Cell, CtbFilterParams, Motion, PicState, SaoParams, SeqTables, PRED_INTER, PRED_INTRA};
use crate::ps::{Pps, Sps, TileLayout};
use rusty_h265_accel as accel;

/// One leaf coding unit's decision as the loop filters see it, replicated over
/// the 4×4 blocks the CU covers.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FilterCell {
    /// `0` = intra, `1` = inter (inter or skip).
    pub pred_mode: u8,
    /// Luma coded-block flag (`nz`).
    pub nz: u8,
    /// Slice `QpY` (`0..=51`).
    pub qp_y: i8,
    /// Unique leaf-CU id: an edge is a CU/TU boundary iff the ids differ.
    pub cu_id: u32,
    /// L0/L1 motion vectors (`1/4` luma sample units, as in the bitstream).
    pub mv: [[i16; 2]; 2],
    /// L0/L1 reference indices.
    pub ref_idx: [i8; 2],
    /// Bit 0 = L0 used, bit 1 = L1 used.
    pub pred_flags: u8,
    /// POC of the L0/L1 reference pictures (boundary-strength "same picture").
    pub ref_poc: [i32; 2],
}

/// Everything `build_state` needs to reconstruct the decoder's filter state.
pub(crate) struct EncFilterInfo<'a> {
    /// Coded luma width in samples.
    pub width: usize,
    /// Coded luma height in samples.
    pub height: usize,
    /// Per-4×4 decisions, `w4 * h4`, row-major.
    pub cells: &'a [FilterCell],
    /// Slice `QP_Y`.
    pub qp: i32,
    /// Whether deblocking is enabled for the slice.
    pub deblock: bool,
    /// Whether `slice_sao_luma_flag` is set.
    pub sao_luma: bool,
    /// Whether `slice_sao_chroma_flag` is set.
    pub sao_chroma: bool,
    /// Per-CTB SAO parameters in raster order; ignored when both SAO flags are
    /// off.
    pub sao: &'a [[SaoParams; 3]],
}

/// Build the decoder `PicState` the shared filters read from the encoder's
/// compact per-4×4 decisions.
///
/// Boundary strengths are set only on leaf-CU boundaries on the 8×8 luma grid
/// (`cu_id` differs), and only where the tile/slice rules allow the edge to be
/// filtered. Every CU is one TU, so every CU edge is a TU edge.
pub(crate) fn build_state(sps: &Sps, pps: &Pps, info: &EncFilterInfo<'_>) -> PicState {
    let w4 = info.width.div_ceil(4);
    let h4 = info.height.div_ceil(4);
    let ctb_w = info.width.div_ceil(32);
    let ctb_h = info.height.div_ceil(32);
    let nctb = ctb_w * ctb_h;
    assert_eq!(info.cells.len(), w4 * h4, "FilterCell map must be w4*h4");
    let tiles = TileLayout::new(sps, pps).expect("encoder PPS tile layout must be valid");
    // The z-scan and tile-id tables depend only on the picture geometry and
    // tile layout, not on the picture contents, so each worker thread keeps
    // the last one and reuses it across pictures when `matches` confirms the
    // geometry is unchanged.
    thread_local! {
        static SEQ_TABLES: std::cell::RefCell<Option<SeqTables>> = const { std::cell::RefCell::new(None) };
    }
    let mut st = SEQ_TABLES.with(|cell| {
        let mut cell = cell.borrow_mut();
        let stale = cell.as_ref().is_none_or(|t| !t.matches(sps, &tiles));
        if stale {
            *cell = Some(SeqTables::build(sps, &tiles));
        }
        PicState::with_tables(sps, cell.as_ref().expect("sequence tables just populated"))
    });
    // The encoder codes 32×32 CTUs; `with_tables` derives the same geometry
    // from the SPS (which the encoder wrote with CTU size 32).
    assert_eq!(
        (st.w4, st.h4, st.ctb_w, st.ctb_h, st.log2_ctb),
        (w4, h4, ctb_w, ctb_h, 5),
        "FilterCell/EncFilterInfo geometry must match the SPS"
    );
    st.slice_addr = vec![0; nctb];
    st.ctb_slice = vec![0; nctb];
    st.ctb_done = vec![true; nctb];
    st.any_bypass = false;

    for y4 in 0..h4 {
        for x4 in 0..w4 {
            let i = y4 * w4 + x4;
            let fc = &info.cells[i];
            debug_assert_eq!(i32::from(fc.qp_y), info.qp, "FilterCell qp_y must be the slice QP");
            let pred_mode = if fc.pred_mode == 0 { PRED_INTRA } else { PRED_INTER };
            st.cell[i] = Cell {
                pred_mode,
                qp_y: fc.qp_y,
                nz: fc.nz,
                ..Cell::default()
            };
            if pred_mode == PRED_INTER {
                st.motion[i] = Motion {
                    mv: fc.mv,
                    ref_idx: fc.ref_idx,
                    pred_flags: fc.pred_flags,
                    ref_poc: fc.ref_poc,
                    ref_lt: 0,
                };
            }
        }
    }

    // Boundary strengths on the 8×8 luma grid: vertical edges at even x4 > 0
    // (the block's left edge), horizontal edges at even y4 > 0 (its top edge).
    // The deblock scan only visits those positions, so an odd-4×4 `cu_id`
    // change must not create a strength (and cannot occur for 8×8-minimum CUs).
    for y4 in 0..h4 {
        for x4 in 0..w4 {
            let i = y4 * w4 + x4;
            if x4 > 0 && x4 % 2 == 0 {
                let p = i - 1;
                let cp = st.ctb_of((x4 - 1) << 2, y4 << 2);
                let cq = st.ctb_of(x4 << 2, y4 << 2);
                if info.cells[p].cu_id != info.cells[i].cu_id && edge_allowed(&st, pps, cp, cq, true) {
                    st.bs_v[i] = boundary_strength(&st, p, i, true);
                }
            }
            if y4 > 0 && y4 % 2 == 0 {
                let p = i - w4;
                let cp = st.ctb_of(x4 << 2, (y4 - 1) << 2);
                let cq = st.ctb_of(x4 << 2, y4 << 2);
                if info.cells[p].cu_id != info.cells[i].cu_id && edge_allowed(&st, pps, cp, cq, true) {
                    st.bs_h[i] = boundary_strength(&st, p, i, true);
                }
            }
        }
    }

    for rs in 0..nctb {
        st.ctb_filter[rs] = CtbFilterParams {
            deblock_disabled: !info.deblock,
            beta_offset_div2: 0,
            tc_offset_div2: 0,
            lf_across_slices: true,
            cb_qp_offset: 0,
            cr_qp_offset: 0,
            sao_luma: info.sao_luma,
            sao_chroma: info.sao_chroma,
        };
        st.sao[rs] = info.sao.get(rs).copied().unwrap_or_default();
    }
    st
}

/// Run deblocking then SAO on `planes` in place, bit-exact with the decoder
/// filters. The caller supplies the state from [`build_state`].
pub(crate) fn apply_loop_filters(planes: &mut [Plane; 3], sps: &Sps, pps: &Pps, st: &PicState, sao_scratch: &mut Vec<u16>) {
    apply_filters_raw(planes, st, sps, pps, sao_scratch);
}

/// `edgeIdx` (Table 8-19) mapped to an offset index, `0` meaning "no offset":
/// the same table `crates/rusty_h265/src/filters.rs::sao` uses.
const EDGE_CATEGORY: [u8; 5] = [1, 2, 0, 3, 4];

/// `(da, db)` neighbour offsets for edge class `aux` (0..=3), matching
/// `filters.rs::sao`: horizontal, vertical, 135°, 45°.
fn edge_dirs(aux: u8) -> ((i32, i32), (i32, i32)) {
    match aux {
        0 => ((-1, 0), (1, 0)),
        1 => ((0, -1), (0, 1)),
        2 => ((-1, -1), (1, 1)),
        _ => ((1, -1), (-1, 1)),
    }
}

/// Round `sum / count` to nearest, ties away from zero.
fn round_mean(sum: i64, count: u32) -> i32 {
    if count == 0 {
        return 0;
    }
    let c = i64::from(count);
    let half = c / 2;
    if sum >= 0 {
        ((sum + half) / c) as i32
    } else {
        -(((-sum) + half) / c) as i32
    }
}

/// Whether a sample's neighbour in the same component is usable for SAO edge
/// offset: the encoder codes one slice per picture, so only tile boundaries can
/// make a neighbour unusable, and only when the PPS disables filtering across
/// tiles. `tile_ids` is `None` whenever every neighbour in the picture is usable.
struct EdgeCtx<'a> {
    tile_ids: Option<&'a [u32]>,
    ctb_w: usize,
    sx: usize,
    sy: usize,
}

impl EdgeCtx<'_> {
    #[inline]
    fn usable(&self, x: usize, y: usize, nx: usize, ny: usize) -> bool {
        let Some(tile_ids) = self.tile_ids else {
            return true;
        };
        let cur = ((y << self.sy) >> 5) * self.ctb_w + ((x << self.sx) >> 5);
        let nb = ((ny << self.sy) >> 5) * self.ctb_w + ((nx << self.sx) >> 5);
        tile_ids[cur] == tile_ids[nb]
    }
}

/// Squared error of `rec` against `src` over a CTB region.
fn region_sse(src: &Plane, rec: &Plane, x0: usize, y0: usize, x1: usize, y1: usize) -> u64 {
    let mut sse = 0u64;
    let n = x1 - x0;
    for y in y0..y1 {
        let srow = y * src.stride + x0;
        let rrow = y * rec.stride + x0;
        let srowd = &src.data[srow..srow + n];
        let rrowd = &rec.data[rrow..rrow + n];
        for i in 0..n {
            let d = i64::from(i32::from(srowd[i]) - i32::from(rrowd[i]));
            sse += (d * d) as u64;
        }
    }
    sse
}

/// Best band-offset candidate for one CTB/component. Per-band offsets are the
/// rounded mean error of the band; a 4-band window (`aux..aux+4` mod 32) is
/// chosen by its actual filtered SSE.
fn best_band(src: &Plane, rec: &Plane, x0: usize, y0: usize, x1: usize, y1: usize, bit_depth: u8, cmax: i32) -> (u64, SaoParams, u64) {
    let shift = u32::from(bit_depth - 5);
    let max = (1i32 << bit_depth) - 1;
    let mut count = [0u32; 32];
    let mut sum = [0i64; 32];
    let mut sumsq = [0i64; 32];
    if bit_depth <= 8 {
        // 8-bit: |d| <= 255 and at most 1024 samples per CTB, so each band's
        // sum fits i32 and sumsq fits i32 (66M). The 32-bit accumulation is
        // exactly equal to the i64 form but avoids 64-bit multiply/add in the
        // per-sample statistics pass.
        let mut sum32 = [0i32; 32];
        let mut sumsq32 = [0i32; 32];
        // Four independent accumulator banks break the loop-carried store
        // dependency on the variable band index.
        let mut count4 = [[0u32; 32]; 4];
        let mut sum4 = [[0i32; 32]; 4];
        let mut sumsq4 = [[0i32; 32]; 4];
        let n = x1 - x0;
        macro_rules! accum {
            ($bank:expr, $i:expr, $rrowd:expr, $srowd:expr) => {{
                let r = i32::from($rrowd[$i]);
                let s = i32::from($srowd[$i]);
                let b = (r >> shift) as usize;
                let d = s - r;
                count4[$bank][b] += 1;
                sum4[$bank][b] += d;
                sumsq4[$bank][b] += d * d;
            }};
        }
        for y in y0..y1 {
            let srow = y * src.stride + x0;
            let rrow = y * rec.stride + x0;
            let srowd = &src.data[srow..srow + n];
            let rrowd = &rec.data[rrow..rrow + n];
            let mut i = 0usize;
            while i + 4 <= n {
                accum!(0, i, rrowd, srowd);
                accum!(1, i + 1, rrowd, srowd);
                accum!(2, i + 2, rrowd, srowd);
                accum!(3, i + 3, rrowd, srowd);
                i += 4;
            }
            while i < n {
                accum!(0, i, rrowd, srowd);
                i += 1;
            }
        }
        for b in 0..32 {
            count[b] = count4[0][b] + count4[1][b] + count4[2][b] + count4[3][b];
            sum32[b] = sum4[0][b] + sum4[1][b] + sum4[2][b] + sum4[3][b];
            sumsq32[b] = sumsq4[0][b] + sumsq4[1][b] + sumsq4[2][b] + sumsq4[3][b];
            sum[b] = i64::from(sum32[b]);
            sumsq[b] = i64::from(sumsq32[b]);
        }
    } else {
        let n = x1 - x0;
        for y in y0..y1 {
            let srow = y * src.stride + x0;
            let rrow = y * rec.stride + x0;
            let srowd = &src.data[srow..srow + n];
            let rrowd = &rec.data[rrow..rrow + n];
            for i in 0..n {
                let r = i32::from(rrowd[i]);
                let s = i32::from(srowd[i]);
                let b = (r >> shift) as usize;
                let d = i64::from(s - r);
                count[b] += 1;
                sum[b] += d;
                sumsq[b] += d * d;
            }
        }
    }
    let mut off = [0i32; 32];
    for b in 0..32 {
        if count[b] > 0 {
            off[b] = round_mean(sum[b], count[b]).clamp(-cmax, cmax);
        }
    }
    // Per-band filtered SSE. The clamp at [0, max] is ignored in this estimate
    // (the real filter still clamps; only the RD ranking is approximate), which
    // lets band scoring finish in the same pass as the statistics collection.
    let mut base_band = [0i64; 32];
    let mut sse_band = [0i64; 32];
    for b in 0..32 {
        let o = i64::from(off[b]);
        let c = i64::from(count[b]);
        base_band[b] = sumsq[b];
        sse_band[b] = (sumsq[b] - 2 * o * sum[b] + c * o * o).max(0);
        let _ = max;
    }
    let base_total: u64 = base_band.iter().map(|&v| v as u64).sum();
    let mut best_sse = base_total;
    let mut best_aux = 0u8;
    for aux in 0..32usize {
        let mut sse = base_total as i64;
        for k in 0..4usize {
            let b = (aux + k) & 31;
            sse = sse - base_band[b] + sse_band[b];
        }
        if sse < best_sse as i64 {
            best_sse = sse as u64;
            best_aux = aux as u8;
        }
    }
    let mut offset = [0i16; 4];
    for k in 0..4usize {
        offset[k] = off[(best_aux as usize + k) & 31] as i16;
    }
    (best_sse, SaoParams { type_idx: 1, aux: best_aux, offset }, base_total)
}

/// Best offsets for one fixed edge class: category means clamped to the sign
/// convention of the syntax (categories 1/2 non-negative, 3/4 non-positive).
fn edge_candidate(src: &Plane, rec: &Plane, x0: usize, y0: usize, x1: usize, y1: usize, aux: u8, bit_depth: u8, cmax: i32, ctx: &EdgeCtx<'_>, base_known: Option<u64>) -> (u64, [i16; 4], u64) {
    let (da, db) = edge_dirs(aux);
    let max = (1i32 << bit_depth) - 1;
    let (pw, ph) = (rec.width, rec.height);
    let (sstride, rstride) = (src.stride, rec.stride);
    let mut counts = [0u32; 4];
    let base_total = base_known.unwrap_or_else(|| region_sse(src, rec, x0, y0, x1, y1));
    // A CTB strictly inside the picture with no tile boundaries has every
    // neighbour usable for all four edge classes. 87% of 720p CTBs take this
    // branch; it removes two bounds tests and two tile-id lookups from every
    // sample for every aux candidate.
    let interior = ctx.tile_ids.is_none() && x0 > 0 && y0 > 0 && x1 < pw && y1 < ph;
    macro_rules! accumulate {
        ($acc:ty) => {{
            let mut sums = [0 as $acc; 4];
            let mut sumsq = [0 as $acc; 4];
            if interior {
                let off_a = da.1 as isize * rstride as isize + da.0 as isize;
                let off_b = db.1 as isize * rstride as isize + db.0 as isize;
                let n = x1 - x0;
                for y in y0..y1 {
                    let rrow = y * rstride + x0;
                    let srow = y * sstride + x0;
                    let vrow = &rec.data[rrow..rrow + n];
                    let srowd = &src.data[srow..srow + n];
                    let a0 = rrow.wrapping_add_signed(off_a);
                    let b0 = rrow.wrapping_add_signed(off_b);
                    let arow = &rec.data[a0..a0 + n];
                    let brow = &rec.data[b0..b0 + n];
                    for i in 0..n {
                        let v = i32::from(vrow[i]);
                        let a = i32::from(arow[i]);
                        let b = i32::from(brow[i]);
                        let e = 2 + (v > a) as i32 - (v < a) as i32 + (v > b) as i32 - (v < b) as i32;
                        let k = EDGE_CATEGORY[e as usize];
                        if k != 0 {
                            let d = i32::from(srowd[i]) - v;
                            let idx = (k as usize - 1) & 3;
                            sums[idx] += d as $acc;
                            sumsq[idx] += (d * d) as $acc;
                            counts[idx] += 1;
                        }
                    }
                }
            } else {
                for y in y0..y1 {
                    for x in x0..x1 {
                        let (ax, ay) = (x as i32 + da.0, y as i32 + da.1);
                        let (bx, by) = (x as i32 + db.0, y as i32 + db.1);
                        if ax < 0 || ay < 0 || bx < 0 || by < 0 || ax >= pw as i32 || ay >= ph as i32 || bx >= pw as i32 || by >= ph as i32 {
                            continue;
                        }
                        let (ax, ay, bx, by) = (ax as usize, ay as usize, bx as usize, by as usize);
                        if !ctx.usable(x, y, ax, ay) || !ctx.usable(x, y, bx, by) {
                            continue;
                        }
                        let v = i32::from(rec.data[y * rstride + x]);
                        let a = i32::from(rec.data[ay * rstride + ax]);
                        let b = i32::from(rec.data[by * rstride + bx]);
                        let e = 2 + (v > a) as i32 - (v < a) as i32 + (v > b) as i32 - (v < b) as i32;
                        let k = EDGE_CATEGORY[e as usize];
                        if k != 0 {
                            let d = i32::from(src.data[y * sstride + x]) - v;
                            let idx = (k as usize - 1) & 3;
                            sums[idx] += d as $acc;
                            sumsq[idx] += (d * d) as $acc;
                            counts[idx] += 1;
                        }
                    }
                }
            }
            (sums.map(|v| v as i64), sumsq.map(|v| v as i64))
        }};
    }
    let (sums, sumsq) = if bit_depth <= 8 { accumulate!(i32) } else { accumulate!(i64) };
    let mut off = [0i32; 4];
    let mut sse = base_total as i64;
    for (k, &cnt) in counts.iter().enumerate() {
        if cnt > 0 {
            let m = round_mean(sums[k], cnt);
            off[k] = if k < 2 { m.clamp(0, cmax) } else { m.clamp(-cmax, 0) };
            let o = i64::from(off[k]);
            let c = i64::from(cnt);
            let filtered = (sumsq[k] - 2 * o * sums[k] + c * o * o).max(0);
            sse = sse - sumsq[k] + filtered;
        }
    }
    let _ = max;
    (sse.max(0) as u64, [off[0] as i16, off[1] as i16, off[2] as i16, off[3] as i16], base_total)
}

/// Best edge-offset candidate over all edge directions for one CTB/component.
/// One raster pass accumulates all four direction statistics; each direction
/// keeps its own counts/sums/sumsq in raster order, and selection keeps the
/// lowest-aux tie-break, so the result matches four separate calls.
#[allow(clippy::too_many_arguments)]
fn best_edge_candidate(src: &Plane, rec: &Plane, x0: usize, y0: usize, x1: usize, y1: usize, edge_aux: u8, bit_depth: u8, cmax: i32, ctx: &EdgeCtx<'_>, base_total: u64) -> (u64, SaoParams, u64) {
    let aux_n = (edge_aux as usize).min(4);
    let dirs: [((i32, i32), (i32, i32)); 4] = std::array::from_fn(|a| edge_dirs(a as u8));
    let (pw, ph) = (rec.width, rec.height);
    let (sstride, rstride) = (src.stride, rec.stride);
    let mut counts = [[0u32; 4]; 4];
    let mut sums = [[0i64; 4]; 4];
    let mut sumsq = [[0i64; 4]; 4];
    let interior = ctx.tile_ids.is_none() && x0 > 0 && y0 > 0 && x1 < pw && y1 < ph;
    if interior && bit_depth <= 8 {
        let stats = accel::sao_stats::edge_stats_8bit4(&src.data, src.stride, &rec.data, rec.stride, rec.width, rec.height, x0, y0, x1, y1, &dirs[..aux_n]);
        for a in 0..aux_n {
            counts[a] = stats[a].count;
            sums[a] = stats[a].sum;
            sumsq[a] = stats[a].sumsq;
        }
    } else if interior {
        let offsets: [(isize, isize); 4] = std::array::from_fn(|a| {
            let (da, db) = dirs[a];
            (da.1 as isize * rstride as isize + da.0 as isize, db.1 as isize * rstride as isize + db.0 as isize)
        });
        let n = x1 - x0;
        for y in y0..y1 {
            let rrow = y * rstride + x0;
            let srow = y * sstride + x0;
            let vrow = &rec.data[rrow..rrow + n];
            let srowd = &src.data[srow..srow + n];
            for i in 0..n {
                let v = i32::from(vrow[i]);
                let d = i32::from(srowd[i]) - v;
                for a in 0..aux_n {
                    let (oa, ob) = offsets[a];
                    let av = i32::from(rec.data[rrow.wrapping_add_signed(oa) + i]);
                    let bv = i32::from(rec.data[rrow.wrapping_add_signed(ob) + i]);
                    let e = 2 + (v > av) as i32 - (v < av) as i32 + (v > bv) as i32 - (v < bv) as i32;
                    let k = EDGE_CATEGORY[e as usize];
                    if k != 0 {
                        let idx = (k as usize - 1) & 3;
                        sums[a][idx] += i64::from(d);
                        sumsq[a][idx] += i64::from(d * d);
                        counts[a][idx] += 1;
                    }
                }
            }
        }
    } else {
        for y in y0..y1 {
            for x in x0..x1 {
                let v = i32::from(rec.data[y * rstride + x]);
                let d = i32::from(src.data[y * sstride + x]) - v;
                for a in 0..aux_n {
                    let (da, db) = dirs[a];
                    let (ax, ay) = (x as i32 + da.0, y as i32 + da.1);
                    let (bx, by) = (x as i32 + db.0, y as i32 + db.1);
                    if ax < 0 || ay < 0 || bx < 0 || by < 0 || ax >= pw as i32 || ay >= ph as i32 || bx >= pw as i32 || by >= ph as i32 {
                        continue;
                    }
                    let (ax, ay, bx, by) = (ax as usize, ay as usize, bx as usize, by as usize);
                    if !ctx.usable(x, y, ax, ay) || !ctx.usable(x, y, bx, by) {
                        continue;
                    }
                    let av = i32::from(rec.data[ay * rstride + ax]);
                    let bv = i32::from(rec.data[by * rstride + bx]);
                    let e = 2 + (v > av) as i32 - (v < av) as i32 + (v > bv) as i32 - (v < bv) as i32;
                    let k = EDGE_CATEGORY[e as usize];
                    if k != 0 {
                        let idx = (k as usize - 1) & 3;
                        sums[a][idx] += i64::from(d);
                        sumsq[a][idx] += i64::from(d * d);
                        counts[a][idx] += 1;
                    }
                }
            }
        }
    }
    let mut best_sse = base_total;
    let mut best_aux = 0u8;
    let mut best_off = [0i16; 4];
    for a in 0..aux_n {
        let mut off = [0i32; 4];
        let mut sse = base_total as i64;
        for k in 0..4 {
            let c = counts[a][k];
            if c > 0 {
                let m = round_mean(sums[a][k], c);
                off[k] = if k < 2 { m.clamp(0, cmax) } else { m.clamp(-cmax, 0) };
                let o = i64::from(off[k]);
                let filtered = (sumsq[a][k] - 2 * o * sums[a][k] + i64::from(c) * o * o).max(0);
                sse = sse - sumsq[a][k] + filtered;
            }
        }
        if sse < best_sse as i64 {
            best_sse = sse as u64;
            best_aux = a as u8;
            best_off = [off[0] as i16, off[1] as i16, off[2] as i16, off[3] as i16];
        }
    }
    (
        best_sse,
        SaoParams {
            type_idx: 2,
            aux: best_aux,
            offset: best_off,
        },
        base_total,
    )
}

/// Best legal candidate for a component free to choose off, band, or edge.
#[allow(clippy::too_many_arguments)]
fn choose_component(src: &Plane, rec: &Plane, x0: usize, y0: usize, x1: usize, y1: usize, bit_depth: u8, cmax: i32, ctx: &EdgeCtx<'_>, edge_aux: u8) -> (SaoParams, u64, u64) {
    let (band_sse, band, base_sse) = best_band(src, rec, x0, y0, x1, y1, bit_depth, cmax);
    if base_sse == 0 {
        return (SaoParams::default(), 0, 0);
    }
    let mut best_sse = base_sse;
    let mut best = SaoParams::default();
    if band_sse < best_sse {
        best_sse = band_sse;
        best = band;
    }
    if best_sse == 0 {
        return (best, base_sse, base_sse);
    }
    if edge_aux > 1 {
        let (sse, params, _) = best_edge_candidate(src, rec, x0, y0, x1, y1, edge_aux, bit_depth, cmax, ctx, base_sse);
        if sse < best_sse {
            best_sse = sse;
            best = params;
        }
    } else if edge_aux == 1 {
        let (sse, offset, _) = edge_candidate(src, rec, x0, y0, x1, y1, 0, bit_depth, cmax, ctx, Some(base_sse));
        if sse < best_sse {
            best_sse = sse;
            best = SaoParams { type_idx: 2, aux: 0, offset };
        }
    }
    (best, base_sse.saturating_sub(best_sse), base_sse)
}

/// Approximate SAO syntax bits for one component's parameters (bypass bins,
/// plus the context bins for the type flags). Used to trade SAO distortion
/// against the rate its offsets and band/edge index actually cost.
fn component_bits(params: &SaoParams, c: usize, bit_depth: u8) -> f64 {
    if params.type_idx == 0 {
        // Y and Cb always code their `sao_type_idx` bin; Cr inherits Cb's
        // type and codes nothing when Cb is off.
        return if c < 2 { 1.5 } else { 0.0 };
    }
    let cmax = (1u32 << (bit_depth.min(10) - 5)) - 1;
    let mut bits = 0.0;
    if c < 2 {
        bits += 1.5;
        if params.type_idx == 2 {
            bits += 1.0;
        }
    }
    for &o in &params.offset {
        let a = u32::from(o.unsigned_abs()).min(cmax);
        bits += f64::from(a) + if a < cmax { 1.0 } else { 0.0 };
        if params.type_idx == 1 && o != 0 {
            bits += 1.0; // band sign bin
        }
    }
    if params.type_idx == 1 {
        bits += 5.0;
    } else if c < 2 {
        bits += 2.0;
    }
    bits
}

fn chroma_component(src: &Plane, rec: &Plane, x0: usize, y0: usize, x1: usize, y1: usize, bd: u8, cmax: i32, ctx: &EdgeCtx<'_>, cb: &SaoParams) -> (SaoParams, u64, u64) {
    match cb.type_idx {
        0 => {
            let base = region_sse(src, rec, x0, y0, x1, y1);
            (SaoParams::default(), 0, base)
        }
        1 => {
            let (sse, band, base) = best_band(src, rec, x0, y0, x1, y1, bd, cmax);
            (band, base.saturating_sub(sse), base)
        }
        _ => {
            let (sse, offset, base) = edge_candidate(src, rec, x0, y0, x1, y1, cb.aux, bd, cmax, ctx, None);
            (SaoParams { type_idx: 2, aux: cb.aux, offset }, base.saturating_sub(sse), base)
        }
    }
}

/// SSE of applying an arbitrary legal parameter set to one component's CTB.
/// Used by the merge post-pass: candidate parameter sets come from the left
/// or upper CTB, so their distortion must be evaluated on this CTB rather
/// than inherited from the region they were chosen for.
fn component_params_sse(src: &Plane, rec: &Plane, x0: usize, y0: usize, x1: usize, y1: usize, params: &SaoParams, bit_depth: u8, ctx: &EdgeCtx<'_>) -> u64 {
    if params.type_idx == 0 {
        return region_sse(src, rec, x0, y0, x1, y1);
    }
    let max = (1i32 << bit_depth) - 1;
    let (sstride, rstride) = (src.stride, rec.stride);
    // 8-bit: |d| <= 255 and at most 1024 samples per CTB, so an i32
    // accumulator (66M max) is exact and avoids 64-bit multiply/add in the
    // merge re-evaluation hot loop.
    macro_rules! compute {
        ($acc:ty) => {{
            let mut sse: $acc = 0 as $acc;
            if params.type_idx == 1 {
                let shift = u32::from(bit_depth - 5);
                let n = x1 - x0;
                if bit_depth <= 8 {
                    let mut lut = [0i32; 256];
                    for (r, f) in lut.iter_mut().enumerate() {
                        let b = (r as u32 >> shift) as usize;
                        let k = (b + 32 - (params.aux as usize & 31)) & 31;
                        *f = if k < 4 { (r as i32 + i32::from(params.offset[k])).clamp(0, max) } else { r as i32 };
                    }
                    for y in y0..y1 {
                        let srow = y * sstride + x0;
                        let rrow = y * rstride + x0;
                        let srowd = &src.data[srow..srow + n];
                        let rrowd = &rec.data[rrow..rrow + n];
                        for i in 0..n {
                            let f = lut[rrowd[i] as usize];
                            let d = i32::from(srowd[i]) - f;
                            sse += (d * d) as $acc;
                        }
                    }
                } else {
                    for y in y0..y1 {
                        let srow = y * sstride + x0;
                        let rrow = y * rstride + x0;
                        let srowd = &src.data[srow..srow + n];
                        let rrowd = &rec.data[rrow..rrow + n];
                        for i in 0..n {
                            let r = i32::from(rrowd[i]);
                            let b = (r >> shift) as usize;
                            let k = (b + 32 - (params.aux as usize & 31)) & 31;
                            let f = if k < 4 { (r + i32::from(params.offset[k])).clamp(0, max) } else { r };
                            let d = i32::from(srowd[i]) - f;
                            sse += (d * d) as $acc;
                        }
                    }
                }
            } else {
                let (da, db) = edge_dirs(params.aux);
                let (pw, ph) = (rec.width, rec.height);
                let interior = ctx.tile_ids.is_none() && x0 > 0 && y0 > 0 && x1 < pw && y1 < ph;
                let mut edge_off = [0i32; 5];
                for (e, slot) in edge_off.iter_mut().enumerate() {
                    let k = EDGE_CATEGORY[e];
                    *slot = if k != 0 { i32::from(params.offset[k as usize - 1]) } else { 0 };
                }
                if interior {
                    let off_a = da.1 as isize * rstride as isize + da.0 as isize;
                    let off_b = db.1 as isize * rstride as isize + db.0 as isize;
                    let n = x1 - x0;
                    for y in y0..y1 {
                        let srow = y * sstride + x0;
                        let rrow = y * rstride + x0;
                        let srowd = &src.data[srow..srow + n];
                        let vrow = &rec.data[rrow..rrow + n];
                        let a0 = rrow.wrapping_add_signed(off_a);
                        let b0 = rrow.wrapping_add_signed(off_b);
                        let arow = &rec.data[a0..a0 + n];
                        let brow = &rec.data[b0..b0 + n];
                        for i in 0..n {
                            let s = i32::from(srowd[i]);
                            let v = i32::from(vrow[i]);
                            let a = i32::from(arow[i]);
                            let b = i32::from(brow[i]);
                            let e = 2 + (v > a) as i32 - (v < a) as i32 + (v > b) as i32 - (v < b) as i32;
                            let vf = (v + edge_off[e as usize]).clamp(0, max);
                            let d = s - vf;
                            sse += (d * d) as $acc;
                        }
                    }
                } else {
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let s = i32::from(src.data[y * sstride + x]);
                            let v = i32::from(rec.data[y * rstride + x]);
                            let mut vf = v;
                            let (ax, ay) = (x as i32 + da.0, y as i32 + da.1);
                            let (bx, by) = (x as i32 + db.0, y as i32 + db.1);
                            if ax >= 0 && ay >= 0 && bx >= 0 && by >= 0 && ax < pw as i32 && ay < ph as i32 && bx < pw as i32 && by < ph as i32 {
                                let (ax, ay, bx, by) = (ax as usize, ay as usize, bx as usize, by as usize);
                                if ctx.usable(x, y, ax, ay) && ctx.usable(x, y, bx, by) {
                                    let a = i32::from(rec.data[ay * rstride + ax]);
                                    let b = i32::from(rec.data[by * rstride + bx]);
                                    let e = 2 + (v > a) as i32 - (v < a) as i32 + (v > b) as i32 - (v < b) as i32;
                                    let off = edge_off[e as usize];
                                    if off != 0 {
                                        vf = (v + off).clamp(0, max);
                                    }
                                }
                            }
                            let d = s - vf;
                            sse += (d * d) as $acc;
                        }
                    }
                }
            }
            sse as u64
        }};
    }
    if bit_depth <= 8 {
        compute!(u32)
    } else {
        compute!(u64)
    }
}

/// Choose per-CTU SAO parameters for source vs already-deblocked reconstructed
/// planes. Returns one `[SaoParams; 3]` per CTB in raster order.
///
/// Every candidate is legal syntax: types `0..=2`, `aux` 0..=31 for band and
/// `0..=3` for edge, offsets within `cmax = (1 << (min(bd, 10) - 5)) - 1`, and
/// edge offsets stored with the decoder's sign convention (categories 1/2
/// non-negative, 3/4 non-positive, because the syntax codes only magnitudes).
/// `Cr` gets the same type as `Cb`, and for edge offset the same class; band
/// `aux` is chosen independently for `Cr` (the syntax codes it separately).
/// SAO results for one worker chunk: `(tx0, ty0, tw, th, local_ctb_params)`.
type SaoTileResult = (usize, usize, usize, usize, Vec<[SaoParams; 3]>);

/// Per-CTB candidate chosen before the merge post-pass.
type SaoLocal = ([SaoParams; 3], u64, u64, u64);

pub(crate) fn select_sao(src: &[Plane; 3], deblocked: &[Plane; 3], sps: &Sps, pps: &Pps, lambda: f64, tile_id: &[u32], slice_addr: &[i32], edge_aux: u8, threads: usize) -> Vec<[SaoParams; 3]> {
    let ctb_size = 1usize << sps.log2_ctb_size;
    let ctb_w = sps.pic_width_in_ctbs as usize;
    let ctb_h = sps.pic_height_in_ctbs as usize;
    let nctb = ctb_w * ctb_h;
    let chroma = sps.chroma_array_type != 0;
    let mut out = vec![[SaoParams::default(); 3]; nctb];
    // Tile ids are only needed when filtering across tile boundaries is off;
    // the encoder enables it, so this is normally `None`.
    let tile_ids: Option<Vec<u32>> = if pps.tiles_enabled && !pps.loop_filter_across_tiles_enabled {
        TileLayout::new(sps, pps).ok().map(|tl| (0..nctb).map(|rs| tl.tile_id[tl.rs_to_ts[rs] as usize]).collect::<Vec<u32>>())
    } else {
        None
    };
    let nthreads = threads.max(1);
    // Phase 1: the locally chosen parameters and their distortions depend only
    // on this CTB. Evaluate them for all CTBs in parallel; this is the bulk of
    // the SAO search (band histograms plus all edge classes), and it is
    // independent even for tile-free pictures (B streams).
    let choose_local = |rx: usize, ry: usize| -> SaoLocal {
        let mut chosen = [SaoParams::default(); 3];
        let bounds = |c: usize| -> Option<(usize, usize, usize, usize)> {
            let (sx, sy) = if c == 0 {
                (0usize, 0usize)
            } else {
                ((sps.sub_width_c >> 1) as usize, (sps.sub_height_c >> 1) as usize)
            };
            let srcp = &src[c];
            if srcp.width == 0 || srcp.height == 0 {
                return None;
            }
            let x0 = (rx * ctb_size) >> sx;
            let y0 = (ry * ctb_size) >> sy;
            let x1 = (((rx + 1) * ctb_size) >> sx).min(srcp.width);
            let y1 = (((ry + 1) * ctb_size) >> sy).min(srcp.height);
            (x0 < x1 && y0 < y1).then_some((x0, y0, x1, y1))
        };
        let ctx_luma = EdgeCtx {
            tile_ids: tile_ids.as_deref(),
            ctb_w,
            sx: 0,
            sy: 0,
        };
        let ctx_chroma = EdgeCtx {
            tile_ids: tile_ids.as_deref(),
            ctb_w,
            sx: if chroma { (sps.sub_width_c >> 1) as usize } else { 0 },
            sy: if chroma { (sps.sub_height_c >> 1) as usize } else { 0 },
        };
        let bd_y = sps.bit_depth_luma;
        let cmax_y = (1i32 << (bd_y.min(10) - 5)) - 1;
        // Luma: include the syntax cost of the chosen type/offsets in the
        // decision instead of always taking the minimum-SSE candidate. Track
        // each component's chosen-distortion so the merge post-pass only has
        // to evaluate neighbour parameters on components that actually differ.
        let mut y_sse = 0u64;
        let mut cb_sse = 0u64;
        let mut cr_sse = 0u64;
        if let Some((x0, y0, x1, y1)) = bounds(0) {
            let (params, gain, base) = choose_component(&src[0], &deblocked[0], x0, y0, x1, y1, bd_y, cmax_y, &ctx_luma, edge_aux);
            y_sse = base;
            if gain as f64 > lambda * component_bits(&params, 0, bd_y) {
                chosen[0] = params;
                y_sse = base.saturating_sub(gain);
            }
        }
        if chroma {
            let bd_c = sps.bit_depth_chroma;
            let cmax_c = (1i32 << (bd_c.min(10) - 5)) - 1;
            if let (Some((x0, y0, x1, y1)), Some((x2, y2, x3, y3))) = (bounds(1), bounds(2)) {
                let (cb, cb_gain, cb_base) = choose_component(&src[1], &deblocked[1], x0, y0, x1, y1, bd_c, cmax_c, &ctx_chroma, edge_aux);
                let (cr, cr_gain, cr_base) = chroma_component(&src[2], &deblocked[2], x2, y2, x3, y3, bd_c, cmax_c, &ctx_chroma, &cb);
                cb_sse = cb_base;
                cr_sse = cr_base;
                let gain = cb_gain + cr_gain;
                let bits = component_bits(&cb, 1, bd_c) + component_bits(&cr, 2, bd_c);
                if gain as f64 > lambda * bits {
                    chosen[1] = cb;
                    chosen[2] = cr;
                    cb_sse = cb_base.saturating_sub(cb_gain);
                    cr_sse = cr_base.saturating_sub(cr_gain);
                }
            }
        }
        (chosen, y_sse, cb_sse, cr_sse)
    };
    let local: Vec<SaoLocal> = if nthreads > 1 && nctb > 1 {
        let nchunks = nthreads.min(nctb);
        let chunk = nctb.div_ceil(nchunks);
        let choose_ref = &choose_local;
        let ctbs: Vec<usize> = (0..nctb).collect();
        std::thread::scope(|scope| {
            #[allow(clippy::needless_collect)]
            let handles: Vec<_> = ctbs
                .chunks(chunk)
                .map(|chunk| {
                    scope.spawn(move || {
                        chunk
                            .iter()
                            .map(|&rs| {
                                let rx = rs % ctb_w;
                                let ry = rs / ctb_w;
                                choose_ref(rx, ry)
                            })
                            .collect::<Vec<SaoLocal>>()
                    })
                })
                .collect();
            let parts: Vec<Vec<SaoLocal>> = handles.into_iter().map(|h| h.join().expect("SAO local worker panicked")).collect();
            parts.into_iter().flatten().collect()
        })
    } else {
        (0..nctb).map(|rs| choose_local(rs % ctb_w, rs / ctb_w)).collect()
    };
    // Phase 2: merge post-pass over the RD cost including SAO syntax bits. Try
    // the locally selected parameters, the left CTB's final parameters
    // (merge_left: one bin) and the upper CTB's (merge_up: two bins).
    let merge = |rx: usize, ry: usize, left_nb: Option<[SaoParams; 3]>, up_nb: Option<[SaoParams; 3]>, (chosen, y_sse, cb_sse, cr_sse): SaoLocal| -> [SaoParams; 3] {
        let bounds = |c: usize| -> Option<(usize, usize, usize, usize)> {
            let (sx, sy) = if c == 0 {
                (0usize, 0usize)
            } else {
                ((sps.sub_width_c >> 1) as usize, (sps.sub_height_c >> 1) as usize)
            };
            let srcp = &src[c];
            if srcp.width == 0 || srcp.height == 0 {
                return None;
            }
            let x0 = (rx * ctb_size) >> sx;
            let y0 = (ry * ctb_size) >> sy;
            let x1 = (((rx + 1) * ctb_size) >> sx).min(srcp.width);
            let y1 = (((ry + 1) * ctb_size) >> sy).min(srcp.height);
            (x0 < x1 && y0 < y1).then_some((x0, y0, x1, y1))
        };
        let ctx_luma = EdgeCtx {
            tile_ids: tile_ids.as_deref(),
            ctb_w,
            sx: 0,
            sy: 0,
        };
        let ctx_chroma = EdgeCtx {
            tile_ids: tile_ids.as_deref(),
            ctb_w,
            sx: if chroma { (sps.sub_width_c >> 1) as usize } else { 0 },
            sy: if chroma { (sps.sub_height_c >> 1) as usize } else { 0 },
        };
        let bd_y = sps.bit_depth_luma;
        // Merge post-pass over the RD cost including SAO syntax bits. Try the
        // locally selected parameters, the left CTB's final parameters
        // (merge_left: one bin) and the upper CTB's (merge_up: two bins).
        // Reusing a neighbour's parameters avoids four offsets + band/edge
        // index per component, which dominated our SAO bit cost; x265 merges
        // nearly every CTB this way.
        let mut candidates: Vec<([SaoParams; 3], u64)> = Vec::with_capacity(3);
        candidates.push((chosen, y_sse + cb_sse + cr_sse));
        let c_bounds = (bounds(1), bounds(2));
        for nb in [left_nb, up_nb] {
            let Some(cand) = nb else { continue };
            if candidates.iter().any(|(c, _)| *c == cand) {
                continue;
            }
            let mut total = 0u64;
            if let Some((x0, y0, x1, y1)) = bounds(0) {
                if cand[0] == chosen[0] {
                    total += y_sse;
                } else {
                    total += component_params_sse(&src[0], &deblocked[0], x0, y0, x1, y1, &cand[0], bd_y, &ctx_luma);
                }
            }
            if chroma {
                let bd_c = sps.bit_depth_chroma;
                if let (Some((x0, y0, x1, y1)), Some((x2, y2, x3, y3))) = c_bounds {
                    if cand[1] == chosen[1] {
                        total += cb_sse;
                    } else {
                        total += component_params_sse(&src[1], &deblocked[1], x0, y0, x1, y1, &cand[1], bd_c, &ctx_chroma);
                    }
                    if cand[2] == chosen[2] {
                        total += cr_sse;
                    } else {
                        total += component_params_sse(&src[2], &deblocked[2], x2, y2, x3, y3, &cand[2], bd_c, &ctx_chroma);
                    }
                }
            }
            candidates.push((cand, total));
        }
        let syntax_bits = |cand: &[SaoParams; 3]| -> f64 {
            let bd_c = sps.bit_depth_chroma;
            if let Some(l) = left_nb {
                if cand == &l {
                    return 1.0;
                }
            }
            if let Some(u) = up_nb {
                if cand == &u {
                    return f64::from(left_nb.is_some()) + 1.0;
                }
            }
            let mut bits = f64::from(left_nb.is_some()) + f64::from(up_nb.is_some());
            bits += component_bits(&cand[0], 0, bd_y);
            if chroma {
                bits += component_bits(&cand[1], 1, bd_c);
                bits += component_bits(&cand[2], 2, bd_c);
            }
            bits
        };
        let mut best_rd = f64::INFINITY;
        let mut best_cand = [SaoParams::default(); 3];
        for (cand, sse) in &candidates {
            let rd = lambda.mul_add(syntax_bits(cand), *sse as f64);
            if rd < best_rd {
                best_rd = rd;
                best_cand = *cand;
            }
        }
        best_cand
    };
    // Tiles are independent in SAO selection: merge candidates never cross a
    // tile boundary (`left_ok`/`up_ok` require the same tile id and slice), so
    // each tile's CTBs can be merged in raster order on their own worker.
    if pps.tiles_enabled && nthreads > 1 {
        if let Ok(tl) = TileLayout::new(sps, pps) {
            let cols = tl.col_bd.len().saturating_sub(1);
            let rows = tl.row_bd.len().saturating_sub(1);
            let mut tiles: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(cols * rows);
            for tr in 0..rows {
                for tc in 0..cols {
                    tiles.push((tl.col_bd[tc] as usize, tl.row_bd[tr] as usize, tl.col_bd[tc + 1] as usize, tl.row_bd[tr + 1] as usize));
                }
            }
            if tiles.len() > 1 {
                let nthreads = nthreads.min(tiles.len());
                let chunk = tiles.len().div_ceil(nthreads);
                let merge_ref = &merge;
                let local_ref = &local;
                let results: Vec<Vec<SaoTileResult>> = std::thread::scope(|scope| {
                    #[allow(clippy::needless_collect)]
                    let handles: Vec<_> = tiles
                        .chunks(chunk)
                        .map(|chunk| {
                            scope.spawn(move || {
                                let mut res = Vec::with_capacity(chunk.len());
                                for &(tx0, ty0, tx1, ty1) in chunk {
                                    let tw = tx1 - tx0;
                                    let th = ty1 - ty0;
                                    let mut tile_out = vec![[SaoParams::default(); 3]; tw * th];
                                    for ly in 0..th {
                                        for lx in 0..tw {
                                            let rx = tx0 + lx;
                                            let ry = ty0 + ly;
                                            let rs = ry * ctb_w + rx;
                                            let l_ok = lx > 0 && (slice_addr.is_empty() || (rs < slice_addr.len() && rs as i32 > slice_addr[rs]));
                                            let u_ok = ly > 0 && (slice_addr.is_empty() || (rs < slice_addr.len() && (rs - ctb_w) as i32 >= slice_addr[rs]));
                                            let left = if l_ok { Some(tile_out[ly * tw + lx - 1]) } else { None };
                                            let up = if u_ok { Some(tile_out[(ly - 1) * tw + lx]) } else { None };
                                            tile_out[ly * tw + lx] = merge_ref(rx, ry, left, up, local_ref[rs]);
                                        }
                                    }
                                    res.push((tx0, ty0, tw, th, tile_out));
                                }
                                res
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().expect("SAO tile worker panicked")).collect()
                });
                for chunk in results {
                    for (tx0, ty0, tw, th, tile_out) in chunk {
                        for ly in 0..th {
                            for lx in 0..tw {
                                let rs = (ty0 + ly) * ctb_w + tx0 + lx;
                                out[rs] = tile_out[ly * tw + lx];
                            }
                        }
                    }
                }
                return out;
            }
        }
    }

    // A CTB reads only its final left and upper neighbours. Each row
    // sends at most ctb_w results in order. Rows assigned to the same
    // worker run top to bottom, so no worker waits for a later row.
    if !pps.tiles_enabled && nthreads > 1 && ctb_h >= 4 && ctb_w >= 8 && (slice_addr.is_empty() || slice_addr.iter().all(|&s| s == 0)) && (tile_id.is_empty() || tile_id.iter().all(|&s| s == 0)) {
        let workers = nthreads.min(ctb_h).min(5);
        let mut tasks: Vec<Vec<_>> = (0..workers).map(|_| Vec::new()).collect();
        let mut above = None;
        for (ry, row) in out.chunks_mut(ctb_w).enumerate() {
            let (tx, rx) = std::sync::mpsc::channel::<[SaoParams; 3]>();
            tasks[ry % workers].push((ry, row, above, tx));
            above = Some(rx);
        }
        let merge_ref = &merge;
        let locals = &local;
        std::thread::scope(|scope| {
            for rows in tasks {
                scope.spawn(move || {
                    for (ry, row, above, tx) in rows {
                        let mut left = None;
                        for (rx, dst) in row.iter_mut().enumerate() {
                            let up = above.as_ref().map(|q: &std::sync::mpsc::Receiver<_>| q.recv().expect("upper SAO row ended early"));
                            *dst = merge_ref(rx, ry, left, up, locals[ry * ctb_w + rx]);
                            left = Some(*dst);
                            if ry + 1 < ctb_h {
                                tx.send(*dst).expect("lower SAO row ended early");
                            }
                        }
                    }
                });
            }
        });
        return out;
    }
    for rs in 0..nctb {
        let rx = rs % ctb_w;
        let ry = rs / ctb_w;
        let l_ok = rx > 0 && (tile_id.is_empty() || (rs < tile_id.len() && tile_id[rs] == tile_id[rs - 1])) && (slice_addr.is_empty() || (rs < slice_addr.len() && rs as i32 > slice_addr[rs]));
        let u_ok =
            ry > 0 && (tile_id.is_empty() || (rs < tile_id.len() && tile_id[rs] == tile_id[rs - ctb_w])) && (slice_addr.is_empty() || (rs < slice_addr.len() && (rs - ctb_w) as i32 >= slice_addr[rs]));
        let left = if l_ok { Some(out[rs - 1]) } else { None };
        let up = if u_ok { Some(out[rs - ctb_w]) } else { None };
        out[rs] = merge(rx, ry, left, up, local[rs]);
    }
    out
}

/// Write the per-CTU SAO syntax at the start of a CTU, mirroring
/// `crates/rusty_h265/src/ctu.rs::parse_sao`:
///
/// 1. merge-left bin (ctx `CTX_SAO_MERGE`) when the left neighbour is in the
///    same slice and tile; if set, `cur` must equal `prev_left` and nothing
///    else follows;
/// 2. otherwise merge-up bin when the above neighbour is in the same slice and
///    tile; if set, `cur` must equal `prev_up`;
/// 3. otherwise, for each enabled component: type (`CTX_SAO_TYPE` bin for Y/Cb,
///    then bypass `type == 2`; Cr reuses Cb's type), four truncated-unary
///    magnitudes (`bypass_ones(cmax)`; edge magnitudes are `|offset|`), then
///    band sign bins + 5-bit `aux`, or a 2-bit edge class for Y/Cb (Cr reuses
///    Cb's class).
///
/// Callers must only call this when at least one slice SAO flag is set (the
/// decoder only calls `parse_sao` then); when both are off this returns without
/// writing anything.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_sao_ctb(
    cab: &mut CabacEncoder,
    rs: usize,
    ctb_w: usize,
    ctb_h: usize,
    prev_left: &[SaoParams; 3],
    prev_up: &[SaoParams; 3],
    cur: &[SaoParams; 3],
    sao_luma: bool,
    sao_chroma: bool,
    chroma: bool,
    bit_depth_luma: u8,
    bit_depth_chroma: u8,
    tile_id: &[u32],
    slice_addr: &[i32],
    slice_addr_rs: i32,
) {
    use crate::cabac::{CTX_SAO_MERGE, CTX_SAO_TYPE};

    let chroma_enabled = sao_chroma && chroma;
    if !sao_luma && !chroma_enabled {
        return;
    }
    let rx = rs % ctb_w;
    let ry = rs / ctb_w;
    debug_assert!(ry < ctb_h && rs < tile_id.len() && rs < slice_addr.len());
    if rx > 0 {
        let left_in_slice = rs as i32 > slice_addr_rs;
        let left_in_tile = tile_id[rs] == tile_id[rs - 1];
        if left_in_slice && left_in_tile {
            let merge_left = cur == prev_left;
            cab.bin(CTX_SAO_MERGE, u8::from(merge_left));
            if merge_left {
                return;
            }
        }
    }
    if ry > 0 {
        let up_rs = rs - ctb_w;
        let up_in_slice = up_rs as i32 >= slice_addr_rs;
        let up_in_tile = tile_id[rs] == tile_id[up_rs];
        if up_in_slice && up_in_tile {
            let merge_up = cur == prev_up;
            cab.bin(CTX_SAO_MERGE, u8::from(merge_up));
            if merge_up {
                return;
            }
        }
    }
    for c in 0..3usize {
        let enabled = if c == 0 { sao_luma } else { chroma_enabled };
        if !enabled {
            continue;
        }
        let params = &cur[c];
        // Cr does not code a type: it inherits Cb's (decoder `params[1]`).
        let type_idx = if c < 2 { params.type_idx } else { cur[1].type_idx };
        if c < 2 {
            cab.bin(CTX_SAO_TYPE, u8::from(type_idx != 0));
            if type_idx != 0 {
                cab.bypass(u8::from(type_idx == 2));
            }
        }
        if type_idx == 0 {
            continue;
        }
        let bd = if c == 0 { bit_depth_luma } else { bit_depth_chroma };
        let cmax = (1u32 << (bd.min(10) - 5)) - 1;
        let offs = params.offset;
        // `sao_offset_abs`: truncated unary, `v` ones then a zero if `v < cmax`.
        for &o in &offs {
            let a = u32::from(o.unsigned_abs()).min(cmax);
            let mut k = 0u32;
            while k < a {
                cab.bypass(1);
                k += 1;
            }
            if a < cmax {
                cab.bypass(0);
            }
        }
        if type_idx == 1 {
            // Band: sign bin for each nonzero magnitude, then 5-bit band start.
            for &o in &offs {
                if o != 0 {
                    cab.bypass(u8::from(o < 0));
                }
            }
            cab.bypass_bits(5, u32::from(params.aux));
        } else if c < 2 {
            // Edge: class 2 bits only for Y and Cb; no sign bins (the decoder
            // derives signed offsets from the class: `+abs0,+abs1,-abs2,-abs3`).
            cab.bypass_bits(2, u32::from(params.aux));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cabac::{Cabac, Contexts, CTX_SAO_MERGE, CTX_SAO_TYPE};
    use crate::ctu::CtxStore;
    use crate::decoder::{CurrentPicture, FilterScratch};
    use crate::encoder::EncoderConfig;
    use crate::frame::Picture;
    use crate::nal::NalType;
    use std::sync::Arc;

    fn make_params(w: usize, h: usize, cf: u8, bd: u8, deblock: bool, sao: bool) -> (Sps, Pps) {
        let cfg = EncoderConfig {
            width: w,
            height: h,
            chroma_format_idc: cf,
            bit_depth_luma: bd,
            bit_depth_chroma: bd,
            qp: 26,
            loop_filter: deblock,
            sao,
            ..EncoderConfig::default()
        };
        let hdrs = cfg.headers();
        (crate::encoder::headers::parsed_sps(&hdrs), crate::encoder::headers::parsed_pps(&hdrs))
    }

    fn plane_dims(w: usize, h: usize, cf: u8) -> [(usize, usize); 3] {
        let (cw, ch) = match cf {
            0 => (0, 0),
            1 => (w.div_ceil(2), h.div_ceil(2)),
            2 => (w.div_ceil(2), h),
            _ => (w, h),
        };
        [(w, h), (cw, ch), (cw, ch)]
    }

    fn new_planes(w: usize, h: usize, cf: u8) -> [Plane; 3] {
        let d = plane_dims(w, h, cf);
        [Plane::new(d[0].0, d[0].1), Plane::new(d[1].0, d[1].1), Plane::new(d[2].0, d[2].1)]
    }

    fn uniform_cells(w: usize, h: usize, pred: u8, qp: i8) -> Vec<FilterCell> {
        let w4 = w.div_ceil(4);
        let h4 = h.div_ceil(4);
        let mut cells = vec![FilterCell::default(); w4 * h4];
        for y4 in 0..h4 {
            for x4 in 0..w4 {
                // One leaf CU per CTB (32×32): enough for the filters to run.
                cells[y4 * w4 + x4] = FilterCell {
                    pred_mode: pred,
                    qp_y: qp,
                    cu_id: (x4 / 8) as u32,
                    ..FilterCell::default()
                };
            }
        }
        cells
    }

    /// Deblocking touches only the CU boundary and nothing else.
    #[test]
    fn deblock_changes_only_the_cu_boundary() {
        let (w, h, cf, bd) = (64usize, 32usize, 1u8, 8u8);
        let (sps, pps) = make_params(w, h, cf, bd, true, false);
        let w4 = w / 4;
        let h4 = h / 4;
        let mut cells = vec![FilterCell::default(); w4 * h4];
        for y4 in 0..h4 {
            for x4 in 0..w4 {
                cells[y4 * w4 + x4] = FilterCell {
                    pred_mode: 0,
                    qp_y: 26,
                    nz: 0,
                    cu_id: (x4 / 8) as u32, // left / right 32×32 CTB-sized CUs
                    ..FilterCell::default()
                };
            }
        }
        let mut planes = new_planes(w, h, cf);
        for pl in &mut planes {
            let half = if pl.width == w { 32 } else { 16 };
            for y in 0..pl.height {
                for x in 0..pl.width {
                    pl.data[y * pl.stride + x] = if x < half { 100 } else { 103 };
                }
            }
        }
        let before = planes.clone();
        let info = EncFilterInfo {
            width: w,
            height: h,
            cells: &cells,
            qp: 26,
            deblock: true,
            sao_luma: false,
            sao_chroma: false,
            sao: &[],
        };
        let st = build_state(&sps, &pps, &info);
        for y4 in 0..h4 {
            assert_eq!(st.bs_v[y4 * w4 + 8], 2, "intra CU edge at x4=8, y4={y4}");
        }
        for i in 0..w4 * h4 {
            if i % w4 != 8 {
                assert_eq!(st.bs_v[i], 0, "no other vertical edge at {i}");
            }
            assert_eq!(st.bs_h[i], 0, "no horizontal CU edges at {i}");
        }
        let mut scratch = Vec::new();
        apply_loop_filters(&mut planes, &sps, &pps, &st, &mut scratch);
        let mut changed_luma = false;
        for y in 0..h {
            for x in 0..w {
                let a = before[0].data[y * w + x];
                let b = planes[0].data[y * w + x];
                if a != b {
                    assert!((24..40).contains(&x), "luma changed at x={x} y={y}: {a}->{b}");
                    changed_luma = true;
                }
            }
        }
        assert!(changed_luma, "deblock must touch the step at the CU boundary");
        let (cw, ch) = plane_dims(w, h, cf)[1];
        let mut changed_chroma = false;
        for c in 1..3 {
            for y in 0..ch {
                for x in 0..cw {
                    let a = before[c].data[y * cw + x];
                    let b = planes[c].data[y * cw + x];
                    if a != b {
                        assert!((10..24).contains(&x), "chroma c={c} changed at x={x} y={y}: {a}->{b}");
                        changed_chroma = true;
                    }
                }
            }
        }
        assert!(changed_chroma, "bS=2 chroma edge should be filtered");
    }

    /// An odd-4×4 `cu_id` change is not on the 8×8 grid the deblock scan walks,
    /// and equal CU ids produce no strength: no strength means no change.
    #[test]
    fn cu_ids_off_the_8_grid_or_equal_produce_no_edges() {
        let (w, h, cf, bd) = (64usize, 32usize, 1u8, 8u8);
        let (sps, pps) = make_params(w, h, cf, bd, true, false);
        let w4 = w / 4;
        let h4 = h / 4;
        let mut planes = new_planes(w, h, cf);
        for pl in &mut planes {
            for y in 0..pl.height {
                for x in 0..pl.width {
                    pl.data[y * pl.stride + x] = if x < pl.width / 2 { 100 } else { 103 };
                }
            }
        }
        for (label, cu_of) in [
            ("odd 4x4 boundary", (|x4: usize, _y4: usize| u32::from(x4 >= 1)) as fn(usize, usize) -> u32),
            ("all one CU", |_x4: usize, _y4: usize| 0u32),
        ] {
            let mut cells = vec![FilterCell::default(); w4 * h4];
            for y4 in 0..h4 {
                for x4 in 0..w4 {
                    cells[y4 * w4 + x4] = FilterCell {
                        pred_mode: 0,
                        qp_y: 26,
                        cu_id: cu_of(x4, y4),
                        ..FilterCell::default()
                    };
                }
            }
            let info = EncFilterInfo {
                width: w,
                height: h,
                cells: &cells,
                qp: 26,
                deblock: true,
                sao_luma: false,
                sao_chroma: false,
                sao: &[],
            };
            let st = build_state(&sps, &pps, &info);
            assert!(st.bs_v.iter().all(|&b| b == 0), "{label}: bs_v must be all zero");
            assert!(st.bs_h.iter().all(|&b| b == 0), "{label}: bs_h must be all zero");
            let mut got = planes.clone();
            let mut scratch = Vec::new();
            apply_loop_filters(&mut got, &sps, &pps, &st, &mut scratch);
            for c in 0..3 {
                assert_eq!(got[c].data, planes[c].data, "{label}: c={c} unchanged without edges");
            }
        }
    }

    /// The decoder entry point (`filters::apply_in_loop_filters`) and the
    /// encoder entry point over the same `build_state` output produce bit-exact
    /// planes, including mixed boundary strengths and band/edge SAO.
    #[test]
    fn decoder_and_encoder_filters_agree_bit_exact() {
        let (w, h, cf, bd) = (64usize, 32usize, 1u8, 8u8);
        let (sps, pps) = make_params(w, h, cf, bd, true, true);
        let w4 = w / 4;
        let h4 = h / 4;
        // 8×8 leaf CUs: varied intra/inter/nz/motion so bS takes 0, 1 and 2.
        let mut cells = vec![FilterCell::default(); w4 * h4];
        for y4 in 0..h4 {
            for x4 in 0..w4 {
                let cu = (y4 / 2) * 8 + (x4 / 2);
                let inter = cu % 3 != 0;
                let mut fc = FilterCell {
                    pred_mode: u8::from(inter),
                    nz: u8::from(cu % 5 == 1),
                    qp_y: 26,
                    cu_id: cu as u32,
                    ..FilterCell::default()
                };
                if inter {
                    fc.pred_flags = if cu % 2 == 0 { 3 } else { 1 };
                    fc.mv = [[((cu % 4) * 6) as i16, 0], [8, 0]];
                    fc.ref_idx = [0, 0];
                    fc.ref_poc = [0, 4];
                }
                cells[y4 * w4 + x4] = fc;
            }
        }
        let src = new_planes(w, h, cf);
        let mut original = src;
        for c in 0..3 {
            let (pw, ph) = (original[c].width, original[c].height);
            for y in 0..ph {
                for x in 0..pw {
                    let v = (x * 7 + y * 13 + (x / 8) * 37 + (y / 8) * 19 + c * 29) % 256;
                    original[c].data[y * pw + x] = ((v + 40) % 256) as u16;
                }
            }
        }
        let sao = [
            [
                SaoParams {
                    type_idx: 1,
                    aux: 10,
                    offset: [2, -1, 3, -2],
                },
                SaoParams {
                    type_idx: 2,
                    aux: 1,
                    offset: [3, 0, -2, -1],
                },
                SaoParams {
                    type_idx: 2,
                    aux: 1,
                    offset: [1, 1, -1, -1],
                },
            ],
            [
                SaoParams {
                    type_idx: 2,
                    aux: 3,
                    offset: [7, 7, -7, -7],
                },
                SaoParams {
                    type_idx: 1,
                    aux: 0,
                    offset: [1, 0, -1, 0],
                },
                SaoParams {
                    type_idx: 1,
                    aux: 31,
                    offset: [0, 2, 0, -2],
                },
            ],
        ];
        let info = EncFilterInfo {
            width: w,
            height: h,
            cells: &cells,
            qp: 26,
            deblock: true,
            sao_luma: true,
            sao_chroma: true,
            sao: &sao,
        };
        let st_enc = build_state(&sps, &pps, &info);
        assert!(st_enc.bs_v.contains(&1) && st_enc.bs_v.contains(&2), "test needs bS 1 and 2 edges");
        let mut enc_planes = original.clone();
        let mut scratch = Vec::new();
        apply_loop_filters(&mut enc_planes, &sps, &pps, &st_enc, &mut scratch);
        assert_ne!(enc_planes[0].data, original[0].data, "filters must change the picture");

        let tiles = Arc::new(TileLayout::new(&sps, &pps).expect("tile layout"));
        let tables = Arc::new(SeqTables::build(&sps, &tiles));
        let st_dec = build_state(&sps, &pps, &info);
        let mut cur = CurrentPicture {
            pic: Picture::new(w, h, cf, bd, bd),
            poc: 0,
            sps: Arc::new(sps.clone()),
            pps: Arc::new(pps.clone()),
            tiles,
            nal_type: NalType::IdrWRadl,
            temporal_id: 0,
            output_flag: true,
            pts: None,
            last_indep_header: None,
            ref_lists: Vec::new(),
            slice_segments: 0,
            num_refs: 0,
            errored: false,
            state: st_dec,
            store: CtxStore::default(),
            headers: Vec::new(),
            slice_addr_rs: 0,
            expected_hash: None,
            scaling: None,
            tables,
        };
        cur.pic.planes = original.clone();
        let mut fs = FilterScratch::default();
        crate::filters::apply_in_loop_filters(&mut cur, &mut fs);
        for c in 0..3 {
            assert_eq!(cur.pic.planes[c].data, enc_planes[c].data, "decoder vs encoder filter mismatch in plane {c}");
        }
    }

    fn assert_legal_sao(p: &[SaoParams; 3], cf: u8, bd_y: u8, bd_c: u8) {
        for c in 0..3 {
            if c > 0 && cf == 0 {
                assert_eq!(p[c], SaoParams::default(), "4:0:0 leaves chroma SAO off");
                continue;
            }
            let bd = if c == 0 { bd_y } else { bd_c };
            let cmax = (1i32 << (bd.min(10) - 5)) - 1;
            let q = p[c];
            assert!(q.type_idx <= 2, "bad SAO type {}", q.type_idx);
            match q.type_idx {
                0 => {}
                1 => {
                    assert!(q.aux <= 31);
                    for o in q.offset {
                        assert!(i32::from(o).abs() <= cmax, "band offset {o} exceeds cmax {cmax}");
                    }
                }
                2 => {
                    assert!(q.aux <= 3);
                    for o in q.offset {
                        assert!(i32::from(o).abs() <= cmax, "edge offset {o} exceeds cmax {cmax}");
                    }
                    assert!(
                        q.offset[0] >= 0 && q.offset[1] >= 0 && q.offset[2] <= 0 && q.offset[3] <= 0,
                        "edge signs must follow the decoder convention: {:?}",
                        q.offset
                    );
                }
                _ => unreachable!(),
            }
        }
        if cf != 0 {
            assert_eq!(p[2].type_idx, p[1].type_idx, "Cr type must match Cb");
            if p[1].type_idx == 2 {
                assert_eq!(p[2].aux, p[1].aux, "Cr edge class must match Cb");
            }
        }
    }

    /// A value-band bias is removed exactly by the chosen band offsets, and
    /// the filtered output reproduces the source.
    #[test]
    fn select_sao_band_removes_band_bias() {
        let (w, h, cf, bd) = (64usize, 32usize, 1u8, 8u8);
        let (sps, pps) = make_params(w, h, cf, bd, true, true);
        let mut src = new_planes(w, h, cf);
        let mut deblocked = new_planes(w, h, cf);
        for c in 0..3 {
            let (pw, ph) = (src[c].width, src[c].height);
            let ctb_cols = if c == 0 { 32 } else { 16 };
            let cols_per_band = ctb_cols / 8;
            for y in 0..ph {
                for x in 0..pw {
                    // Band centres (band*8 + 2) in bands 8..=15; a +4 bias on
                    // bands 8..=11 stays inside each band (band*8 + 6 < next).
                    let band = 8 + ((x % ctb_cols) / cols_per_band) as u16;
                    let v = band * 8 + 2;
                    let bias = if band <= 11 { 4u16 } else { 0 };
                    src[c].data[y * pw + x] = v;
                    deblocked[c].data[y * pw + x] = v + bias;
                }
            }
        }
        let sel = select_sao(&src, &deblocked, &sps, &pps, 0.0, &[], &[], 4, 1);
        assert_eq!(sel.len(), 2);
        for (rs, p) in sel.iter().enumerate() {
            assert_legal_sao(p, cf, bd, bd);
            assert_eq!(p[0].type_idx, 1, "luma should choose band at rs={rs}");
            assert_eq!(p[0].aux, 8);
            assert_eq!(p[0].offset, [-4, -4, -4, -4]);
            assert_eq!(p[1].type_idx, 1);
            assert_eq!(p[1].aux, 8);
            assert_eq!(p[1].offset, [-4, -4, -4, -4]);
            assert_eq!(p[2].type_idx, 1, "Cr inherits Cb's band type");
            assert_eq!(p[2].aux, 8);
            assert_eq!(p[2].offset, [-4, -4, -4, -4]);
        }
        let cells = uniform_cells(w, h, 0, 26);
        let info = EncFilterInfo {
            width: w,
            height: h,
            cells: &cells,
            qp: 26,
            deblock: false,
            sao_luma: true,
            sao_chroma: true,
            sao: &sel,
        };
        let st = build_state(&sps, &pps, &info);
        let mut planes = deblocked.clone();
        let mut scratch = Vec::new();
        apply_loop_filters(&mut planes, &sps, &pps, &st, &mut scratch);
        for c in 0..3 {
            assert_eq!(planes[c].data, src[c].data, "band SAO should restore the source in plane {c}");
        }
    }

    /// An alternating high-contrast pattern favours edge offset over band; Cr
    /// is forced to Cb's edge class even when its own preferred class differs.
    #[test]
    fn select_sao_edge_and_cr_syntax_constraints() {
        let (w, h, cf, bd) = (64usize, 32usize, 1u8, 8u8);
        let (sps, pps) = make_params(w, h, cf, bd, true, true);
        let mut src = new_planes(w, h, cf);
        let mut deblocked = new_planes(w, h, cf);
        for c in 0..3 {
            let (pw, ph) = (src[c].width, src[c].height);
            for y in 0..ph {
                for x in 0..pw {
                    src[c].data[y * pw + x] = 120;
                    let rec = if c == 2 {
                        if y % 2 == 0 {
                            60
                        } else {
                            180
                        }
                    } else if x % 2 == 0 {
                        60
                    } else {
                        180
                    };
                    deblocked[c].data[y * pw + x] = rec;
                }
            }
        }
        let sel = select_sao(&src, &deblocked, &sps, &pps, 0.0, &[], &[], 4, 1);
        assert_eq!(sel.len(), 2);
        for (rs, p) in sel.iter().enumerate() {
            assert_legal_sao(p, cf, bd, bd);
            assert_eq!(p[0].type_idx, 2, "luma edge should beat band at rs={rs}");
            assert_eq!(p[0].aux, 0);
            assert_eq!(p[0].offset, [7, 0, 0, -7], "luma clamps category means to cmax");
            assert_eq!(p[1].type_idx, 2);
            assert_eq!(p[1].aux, 0);
            assert_eq!(p[1].offset, [7, 0, 0, -7]);
            assert_eq!(p[2].type_idx, 2);
            assert_eq!(p[2].aux, 0, "Cr must reuse Cb's edge class");
            assert_eq!(p[2].offset, [0, 0, 0, 0], "Cr alternates vertically, so the horizontal class is a plateau");
        }
        let cells = uniform_cells(w, h, 0, 26);
        let info = EncFilterInfo {
            width: w,
            height: h,
            cells: &cells,
            qp: 26,
            deblock: false,
            sao_luma: true,
            sao_chroma: true,
            sao: &sel,
        };
        let st = build_state(&sps, &pps, &info);
        let mut planes = deblocked.clone();
        let mut scratch = Vec::new();
        apply_loop_filters(&mut planes, &sps, &pps, &st, &mut scratch);
        // Luma: interior alternating samples get +/-7; picture-edge columns do not.
        assert_eq!(planes[0].data[0], 60, "x=0 has no left neighbour");
        assert_eq!(planes[0].data[1], 173, "x=1 local max gets -7");
        assert_eq!(planes[0].data[2], 67, "x=2 local min gets +7");
        assert_eq!(planes[0].data[63], 180, "x=63 has no right neighbour");
        // Cr was coded with the plateau class: unchanged.
        assert_eq!(planes[2].data, deblocked[2].data, "Cr plateau must not change");
    }

    /// SAO selection stays within syntax ranges for every chroma format and bit
    /// depth, and `build_state` + `apply_loop_filters` runs on each combination.
    #[test]
    fn select_sao_is_legal_across_formats_and_bit_depths() {
        let (w, h) = (64usize, 32usize);
        for cf in [0u8, 1, 2, 3] {
            for bd in [8u8, 10, 12] {
                let (sps, pps) = make_params(w, h, cf, bd, true, true);
                assert_eq!(sps.chroma_array_type, if cf == 3 { 3 } else { cf });
                let max = (1i32 << bd) - 1;
                let mut src = new_planes(w, h, cf);
                let mut deblocked = new_planes(w, h, cf);
                for c in 0..3 {
                    let (pw, ph) = (src[c].width, src[c].height);
                    for y in 0..ph {
                        for x in 0..pw {
                            let s = ((x * 37 + y * 53 + c * 17) % (max as usize + 1)) as i32;
                            let noise = ((x * 11 + y * 7 + c * 5) % 9) as i32 - 4;
                            src[c].data[y * pw + x] = s as u16;
                            deblocked[c].data[y * pw + x] = (s + noise).clamp(0, max) as u16;
                        }
                    }
                }
                let sel = select_sao(&src, &deblocked, &sps, &pps, 0.0, &[], &[], 4, 1);
                assert_eq!(sel.len(), 2);
                for p in &sel {
                    assert_legal_sao(p, cf, bd, bd);
                }
                let cells = uniform_cells(w, h, 0, 26);
                let info = EncFilterInfo::<'_> {
                    width: w,
                    height: h,
                    cells: &cells,
                    qp: 26,
                    deblock: true,
                    sao_luma: true,
                    sao_chroma: cf != 0,
                    sao: &sel,
                };
                let st = build_state(&sps, &pps, &info);
                let mut planes = deblocked.clone();
                let mut scratch = Vec::new();
                apply_loop_filters(&mut planes, &sps, &pps, &st, &mut scratch);
                // Every sample must remain in range for the chosen bit depth.
                for (c, pl) in planes.iter().enumerate() {
                    assert!(pl.data.iter().all(|&v| i32::from(v) <= max), "cf={cf} bd={bd} c={c} out of range");
                }
            }
        }
    }

    /// Test-side transcription of `ctu.rs::parse_sao`, used to decode the
    /// written SAO bins and compare effective parameters.
    #[allow(clippy::too_many_arguments)]
    fn parse_sao_mirror(
        cab: &mut Cabac,
        rs: usize,
        ctb_w: usize,
        ctb_h: usize,
        eff: &mut [[SaoParams; 3]],
        tile_id: &[u32],
        slice_addr_rs: i32,
        sao_luma: bool,
        sao_chroma: bool,
        chroma: bool,
        bd_y: u8,
        bd_c: u8,
    ) {
        let rx = rs % ctb_w;
        let ry = rs / ctb_w;
        debug_assert!(ry < ctb_h);
        let mut merge_left = false;
        let mut merge_up = false;
        if rx > 0 {
            let left_in_slice = rs as i32 > slice_addr_rs;
            let left_in_tile = tile_id[rs] == tile_id[rs - 1];
            if left_in_slice && left_in_tile {
                merge_left = cab.decode(CTX_SAO_MERGE) == 1;
            }
        }
        if ry > 0 && !merge_left {
            let up_rs = rs - ctb_w;
            let up_in_slice = up_rs as i32 >= slice_addr_rs;
            let up_in_tile = tile_id[rs] == tile_id[up_rs];
            if up_in_slice && up_in_tile {
                merge_up = cab.decode(CTX_SAO_MERGE) == 1;
            }
        }
        if merge_left {
            eff[rs] = eff[rs - 1];
            return;
        }
        if merge_up {
            eff[rs] = eff[rs - ctb_w];
            return;
        }
        let mut params = [SaoParams::default(); 3];
        let chroma_enabled = sao_chroma && chroma;
        for c in 0..3usize {
            let enabled = if c == 0 { sao_luma } else { chroma_enabled };
            if !enabled {
                continue;
            }
            let type_idx = if c < 2 {
                if cab.decode(CTX_SAO_TYPE) == 0 {
                    0
                } else if cab.bypass() == 0 {
                    1
                } else {
                    2
                }
            } else {
                params[1].type_idx
            };
            params[c].type_idx = type_idx;
            if type_idx == 0 {
                continue;
            }
            let bd = if c == 0 { bd_y } else { bd_c };
            let cmax = (1u32 << (bd.min(10) - 5)) - 1;
            let mut abs = [0i32; 4];
            for a in &mut abs {
                *a = cab.bypass_ones(cmax) as i32;
            }
            if type_idx == 1 {
                for a in &mut abs {
                    if *a != 0 && cab.bypass() == 1 {
                        *a = -*a;
                    }
                }
                params[c].aux = cab.bypass_bits(5) as u8;
                for i in 0..4 {
                    params[c].offset[i] = abs[i] as i16;
                }
            } else {
                params[c].aux = if c < 2 { cab.bypass_bits(2) as u8 } else { params[1].aux };
                params[c].offset = [abs[0] as i16, abs[1] as i16, (-abs[2]) as i16, (-abs[3]) as i16];
            }
        }
        eff[rs] = params;
    }

    /// `write_sao_ctb` encodes merge-left/up, band signs and aux, edge classes
    /// and Cr inheritance in the exact order the decoder reads.
    #[test]
    fn write_sao_ctb_roundtrips_through_decoder_parse() {
        let (ctb_w, ctb_h) = (3usize, 2usize);
        let (bd_y, bd_c, qp) = (8u8, 8u8, 26i32);
        let edge_a = [
            SaoParams {
                type_idx: 2,
                aux: 2,
                offset: [7, 3, -5, -7],
            },
            SaoParams {
                type_idx: 2,
                aux: 2,
                offset: [7, 3, -5, -7],
            },
            SaoParams {
                type_idx: 2,
                aux: 2,
                offset: [1, 0, -2, -3],
            },
        ];
        let band_b = [
            SaoParams {
                type_idx: 1,
                aux: 30,
                offset: [1, -2, 3, -4],
            },
            SaoParams {
                type_idx: 1,
                aux: 4,
                offset: [5, 0, -5, 7],
            },
            SaoParams {
                type_idx: 1,
                aux: 20,
                offset: [2, 2, -2, -2],
            },
        ];
        let run = |cur: &[[SaoParams; 3]], tile_id: &[u32]| -> Vec<[SaoParams; 3]> {
            let n = cur.len();
            let slice_addr = vec![0i32; n];
            let mut enc = CabacEncoder::new(Contexts::init(0, qp));
            let eff = vec![[SaoParams::default(); 3]; n];
            for rs in 0..n {
                let rx = rs % ctb_w;
                let ry = rs / ctb_w;
                let prev_left = if rx > 0 { eff[rs - 1] } else { [SaoParams::default(); 3] };
                let prev_up = if ry > 0 { eff[rs - ctb_w] } else { [SaoParams::default(); 3] };
                write_sao_ctb(&mut enc, rs, ctb_w, ctb_h, &prev_left, &prev_up, &cur[rs], true, true, true, bd_y, bd_c, tile_id, &slice_addr, 0);
            }
            enc.terminate();
            let bytes = enc.finish();
            let mut dec = Cabac::new(&bytes, 0, Contexts::init(0, qp));
            let mut got = vec![[SaoParams::default(); 3]; n];
            for rs in 0..n {
                parse_sao_mirror(&mut dec, rs, ctb_w, ctb_h, &mut got, tile_id, 0, true, true, true, bd_y, bd_c);
            }
            assert!(dec.terminate(), "CABAC terminate must decode true");
            got
        };

        // Single tile: exercise merge-left (rs1), no-merge (rs2, rs4),
        // merge-up (rs3), and merge-left after a different CTB (rs5).
        let tile_one = vec![0u32; 6];
        let cur = [edge_a, edge_a, band_b, edge_a, band_b, band_b];
        assert_eq!(run(&cur, &tile_one), cur);

        // Tile boundary between columns 0 and 1: rs1 has no left merge bin;
        // rs4 must skip the left bin and still read the up merge bin.
        let tile_two = vec![0u32, 1, 1, 0, 1, 1];
        let cur_all = [edge_a; 6];
        assert_eq!(run(&cur_all, &tile_two), cur_all);

        // Monochrome: `chroma = false` writes only the luma component.
        let mono = [
            SaoParams {
                type_idx: 1,
                aux: 5,
                offset: [1, -1, 2, -2],
            },
            SaoParams::default(),
            SaoParams::default(),
        ];
        let mut enc = CabacEncoder::new(Contexts::init(0, qp));
        let zero = [SaoParams::default(); 3];
        write_sao_ctb(&mut enc, 0, 1, 1, &zero, &zero, &mono, true, true, false, bd_y, bd_c, &[0], &[0], 0);
        enc.terminate();
        let bytes = enc.finish();
        let mut dec = Cabac::new(&bytes, 0, Contexts::init(0, qp));
        let mut got = vec![[SaoParams::default(); 3]; 1];
        parse_sao_mirror(&mut dec, 0, 1, 1, &mut got, &[0], 0, true, true, false, bd_y, bd_c);
        assert!(dec.terminate());
        assert_eq!(got[0], mono);

        // Chroma-only SAO (sao_luma = false): Cb codes the type, Cr inherits it.
        let chroma_only = [
            SaoParams::default(),
            SaoParams {
                type_idx: 2,
                aux: 3,
                offset: [2, 1, -1, -2],
            },
            SaoParams {
                type_idx: 2,
                aux: 3,
                offset: [3, 0, 0, -3],
            },
        ];
        let mut enc = CabacEncoder::new(Contexts::init(0, qp));
        write_sao_ctb(&mut enc, 0, 1, 1, &zero, &zero, &chroma_only, false, true, true, bd_y, bd_c, &[0], &[0], 0);
        enc.terminate();
        let bytes = enc.finish();
        let mut dec = Cabac::new(&bytes, 0, Contexts::init(0, qp));
        let mut got = vec![[SaoParams::default(); 3]; 1];
        parse_sao_mirror(&mut dec, 0, 1, 1, &mut got, &[0], 0, false, true, true, bd_y, bd_c);
        assert!(dec.terminate());
        assert_eq!(got[0], chroma_only);

        // Both flags off: the decoder does not call parse_sao; writer must
        // write nothing so the same terminate-only stream still decodes.
        let mut enc = CabacEncoder::new(Contexts::init(0, qp));
        write_sao_ctb(&mut enc, 0, 1, 1, &zero, &zero, &zero, false, false, true, bd_y, bd_c, &[0], &[0], 0);
        enc.terminate();
        let bytes = enc.finish();
        let mut dec = Cabac::new(&bytes, 0, Contexts::init(0, qp));
        assert!(dec.terminate(), "no SAO bins should have been written");
    }

    #[test]
    fn fused_edge_candidate_matches_individual_directions() {
        fn fill(plane: &mut Plane, mut state: u32, mask: u16) {
            for v in &mut plane.data {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                *v = (state as u16) & mask;
            }
        }
        for &(bit_depth, mask) in &[(8u8, 0xFFu16), (10, 0x3FF), (12, 0xFFF)] {
            let mut src = Plane::new(64, 64);
            let mut rec = Plane::new(64, 64);
            fill(&mut src, 0x1234_5678 ^ u32::from(bit_depth), mask);
            fill(&mut rec, 0x9ABC_DEF0 ^ u32::from(bit_depth), mask);
            let ctx = EdgeCtx {
                tile_ids: None,
                ctb_w: 2,
                sx: 0,
                sy: 0,
            };
            let cmax = (1i32 << (bit_depth.min(10) - 5)) - 1;
            let base = region_sse(&src, &rec, 1, 1, 33, 33);
            for edge_aux in 1..=4u8 {
                let fused = best_edge_candidate(&src, &rec, 1, 1, 33, 33, edge_aux, bit_depth, cmax, &ctx, base);
                let mut best_sse = base;
                let mut best_aux = 0u8;
                let mut best_off = [0i16; 4];
                for aux in 0..edge_aux {
                    let (sse, off, _) = edge_candidate(&src, &rec, 1, 1, 33, 33, aux, bit_depth, cmax, &ctx, Some(base));
                    if sse < best_sse {
                        best_sse = sse;
                        best_aux = aux;
                        best_off = off;
                    }
                }
                assert_eq!(fused.0, best_sse, "bit_depth={bit_depth} edge_aux={edge_aux}");
                assert_eq!(fused.1.type_idx, if best_sse < base { 2 } else { 0 });
                if best_sse < base {
                    assert_eq!(fused.1.aux, best_aux);
                    assert_eq!(fused.1.offset, best_off);
                }
                assert_eq!(fused.2, base);
            }
        }
    }
}
