//! Within-picture parallel decoding for WPP and tiles.
//!
//! A slice segment with entry points is a sequence of independent CABAC
//! substreams: tile rows under `entropy_coding_sync_enabled_flag`, tiles under
//! `tiles_enabled_flag`, or a mix. Each substream is handed to a worker with
//! its own full-geometry state (`Picture` + `PicState`), so the decoder core
//! stays `#![forbid(unsafe_code)]` and every worker is an ordinary
//! [`SliceDecoder::decode_segment`] run over a contiguous CTB range.
//!
//! # Dependencies
//!
//! A CTB's syntax and reconstruction can only read a few CTBs outside its own
//! substream, and every one of them is earlier in CTB raster order:
//!
//! * the CTB directly above — but only its **bottom 4×4 row** of syntax
//!   (`Cell`: depth, mode, QP, `nz`) and motion, and its **bottom pixel row**
//!   of each plane: every cross-row read is `y - 1` for a block whose top edge
//!   is the first row of the current CTB row (intra top/above-right/corner
//!   samples, split/QP context, SAO merge-up, deblocking boundary strength);
//! * the above-right CTB when it is in the same tile (the WPP wavefront
//!   guarantee): the same bottom-row slices cover intra above-right samples
//!   and block-availability tests;
//! * the CTB to the left **only when it belongs to the previous tile**: only
//!   its rightmost 4×4 column of syntax/motion, for deblocking boundary
//!   strength across the tile edge.
//!
//! So each worker publishes a small fixed-size [`CtbPub`] after every CTB
//! (a few hundred bytes, no per-field allocation) and the row below copies
//! just that boundary data into its local state before decoding the next CTB.
//! A row starts as soon as the row above has finished its second CTB — the
//! classic WPP wavefront — and tiles run independently, waiting only on the
//! boundary-strength edge. The finished worker state is merged into the
//! global picture in run order after every substream completed cleanly; the
//! in-loop filters then run on the global state exactly as before.
//!
//! # Failure and fallback
//!
//! Workers never touch the shared picture: nothing is merged unless every
//! substream completed cleanly. If any worker reports an error (or a malformed
//! entry-point layout shows up), all waiters are woken, the partial work is
//! discarded and [`try_decode_parallel`] returns `None`; `decode_slice_work`
//! then runs the ordinary sequential decoder, so error and truncated streams
//! behave exactly as before and can never deadlock.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::{Ablate, CtxStore, ScalingFactors, SliceDecoder, SliceInputs};
use crate::cabac::Contexts;
use crate::decoder::{CurrentPicture, RefLists};
use crate::error::{Error, Result};
use crate::frame::Picture;
use crate::nal::Rbsp;
use crate::parallel::HelperGate;
use crate::pic::{Cell, CtbFilterParams, Motion, PicState, SaoParams, SeqTables};
use crate::ps::{Pps, Sps, TileLayout};
use crate::slice::SliceHeader;

/// Per-decoder pool of row-worker state buffers, reused across pictures.
pub(crate) type RowBufPool = Arc<Mutex<Vec<RowBuf>>>;

/// A running picture's within-picture scheduling inputs.
pub(crate) struct RowRuntime {
    /// Borrows idle thread capacity from the frame-level pool.
    pub gate: HelperGate,
    /// Recycled worker buffers.
    pub bufs: RowBufPool,
    /// Requested thread count (`Decoder::threads`).
    pub threads: usize,
}

/// One worker's geometry state, reused across pictures and substreams.
pub(crate) struct RowBuf {
    pub pic: Picture,
    pub st: PicState,
}

/// Maximum CTB width/height in samples (`Log2CtbSizeY` is 4..=6).
const MAX_CTB: usize = 64;
/// Maximum CTB width/height in 4×4 units.
const MAX_CTB4: usize = 16;

/// Cross-substream boundary data of one completed CTB.
///
/// Fixed-size and `Clone` so a publication is one lock-protected memcpy, not
/// an allocation per CTB field. Only the data that a later substream can
/// actually read is kept: a block above the CTB row only touches the bottom
/// 4×4 row, and a block in the next tile only touches the rightmost 4×4
/// column for boundary strength.
#[derive(Clone)]
struct CtbPub {
    /// Last pixel row of each plane inside this CTB's clipped rect.
    pix: [[u16; MAX_CTB]; 3],
    pix_w: [usize; 3],
    pix_x: [usize; 3],
    pix_y: [usize; 3],
    // Bottom 4×4 row of the clipped CTB rect.
    bottom_cell: [Cell; MAX_CTB4],
    bottom_motion: [Motion; MAX_CTB4],
    bottom_x4: usize,
    bottom_y4: usize,
    bottom_w4: usize,
    // Rightmost 4×4 column of the clipped CTB rect (tiles only).
    right_cell: [Cell; MAX_CTB4],
    right_motion: [Motion; MAX_CTB4],
    right_x4: usize,
    right_y4: usize,
    right_h4: usize,
    /// Top-left 4×4 cell of the CTB: the WPP context-sync check
    /// (`available(x0, y0, x0 + ctb, y0 - ctb)`) reads the above-right CTB's
    /// top-left cell, not its bottom row.
    tl_cell: Cell,
    tl_x4: usize,
    tl_y4: usize,
    slice_addr: i32,
    sao: [SaoParams; 3],
    ctb_done: bool,
}

impl CtbPub {
    fn empty() -> Self {
        Self {
            pix: [[0; MAX_CTB]; 3],
            pix_w: [0; 3],
            pix_x: [0; 3],
            pix_y: [0; 3],
            bottom_cell: [Cell::default(); MAX_CTB4],
            bottom_motion: [Motion::default(); MAX_CTB4],
            bottom_x4: 0,
            bottom_y4: 0,
            bottom_w4: 0,
            right_cell: [Cell::default(); MAX_CTB4],
            right_motion: [Motion::default(); MAX_CTB4],
            right_x4: 0,
            right_y4: 0,
            right_h4: 0,
            tl_cell: Cell::default(),
            tl_x4: 0,
            tl_y4: 0,
            slice_addr: 0,
            sao: [SaoParams::default(); 3],
            ctb_done: false,
        }
    }
}

/// One scheduled substream run.
struct UnitPlan {
    /// First CTB (tile-scan index) of the run.
    start_ts: usize,
    /// Nominal exclusive end: the next entry point, or the picture end for the
    /// last run.
    end_ts: usize,
    /// Entry point index this run starts at.
    substream_idx: usize,
    /// Preceding run whose WPP context snapshot this run starts from.
    wpp_from: Option<usize>,
}

struct Plan {
    units: Vec<UnitPlan>,
    /// Raster CTB -> owning run (`usize::MAX` outside every run).
    owner: Vec<usize>,
    /// First CTB of the slice segment.
    slice_start_ts: usize,
}

/// Cross-worker publication board for one slice.
///
/// Readiness is published with `AtomicBool` release stores and waited for
/// with a bounded spin (then `yield_now`) instead of a condition variable: a
/// CTB publication and the waits on it are separated by microseconds, and a
/// `notify_all` per CTB (waking every waiter, most of them for other CTBs)
/// cost more than the decode work it coordinated. The data itself sits behind
/// a mutex and is only locked once its ready flag is observed.
struct Coord {
    ctbs: Mutex<Vec<Option<Arc<CtbPub>>>>,
    ctb_ready: Vec<AtomicBool>,
    wpp: Mutex<Vec<Option<Contexts>>>,
    wpp_ready: Vec<AtomicBool>,
    failed: AtomicBool,
}

impl Coord {
    fn new(nctb: usize, nunits: usize) -> Self {
        Self {
            ctbs: Mutex::new((0..nctb).map(|_| None).collect()),
            ctb_ready: (0..nctb).map(|_| AtomicBool::new(false)).collect(),
            wpp: Mutex::new((0..nunits).map(|_| None).collect()),
            wpp_ready: (0..nunits).map(|_| AtomicBool::new(false)).collect(),
            failed: AtomicBool::new(false),
        }
    }

    /// Abort every waiter; idempotent.
    fn fail(&self) {
        self.failed.store(true, Ordering::Release);
    }

    fn is_failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    fn publish_ctb(&self, rs: usize, p: Arc<CtbPub>) -> Result<()> {
        if self.failed.load(Ordering::Acquire) {
            return Err(Error::invalid("parallel decode aborted"));
        }
        {
            let mut st = self.ctbs.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if self.failed.load(Ordering::Acquire) {
                return Err(Error::invalid("parallel decode aborted"));
            }
            st[rs] = Some(p);
        }
        self.ctb_ready[rs].store(true, Ordering::Release);
        Ok(())
    }

    fn publish_wpp(&self, unit: usize, ctx: Contexts) -> Result<()> {
        if self.failed.load(Ordering::Acquire) {
            return Err(Error::invalid("parallel decode aborted"));
        }
        {
            let mut st = self.wpp.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if self.failed.load(Ordering::Acquire) {
                return Err(Error::invalid("parallel decode aborted"));
            }
            st[unit] = Some(ctx);
        }
        self.wpp_ready[unit].store(true, Ordering::Release);
        Ok(())
    }

    fn spin_pause(spins: &mut u32) {
        *spins = spins.wrapping_add(1);
        if *spins < 1024 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }

    fn wait_ctb(&self, rs: usize) -> Result<Arc<CtbPub>> {
        let mut spins = 0u32;
        loop {
            if self.ctb_ready[rs].load(Ordering::Acquire) {
                let st = self.ctbs.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(p) = &st[rs] {
                    return Ok(Arc::clone(p));
                }
            }
            if self.failed.load(Ordering::Acquire) {
                return Err(Error::invalid("parallel decode aborted"));
            }
            Self::spin_pause(&mut spins);
        }
    }

    fn wait_wpp(&self, unit: usize) -> Result<Contexts> {
        let mut spins = 0u32;
        loop {
            if self.wpp_ready[unit].load(Ordering::Acquire) {
                let st = self.wpp.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(c) = &st[unit] {
                    return Ok(c.clone());
                }
            }
            if self.failed.load(Ordering::Acquire) {
                return Err(Error::invalid("parallel decode aborted"));
            }
            Self::spin_pause(&mut spins);
        }
    }
}

/// What a worker reports for its run. On success it carries its state buffer
/// back for the ordered merge; on failure the buffer is already returned to
/// the pool.
struct UnitOut {
    idx: usize,
    end_ts: usize,
    hit_slice_end: bool,
    final_ctx: Contexts,
    final_last_cu_qp: i32,
    last_trigger: Option<Contexts>,
    any_bypass: bool,
    buf: Option<RowBuf>,
    error: Option<Error>,
}

impl UnitOut {
    fn failed(idx: usize, error: Error) -> Self {
        Self {
            idx,
            end_ts: 0,
            hit_slice_end: false,
            final_ctx: Contexts::init(0, 0),
            final_last_cu_qp: 0,
            last_trigger: None,
            any_bypass: false,
            buf: None,
            error: Some(error),
        }
    }
}

/// Shared, immutable inputs plus scheduler handles handed to every worker.
#[derive(Clone)]
struct WorkerCtx<'a> {
    sps: &'a Sps,
    pps: &'a Pps,
    tiles: &'a TileLayout,
    tables: &'a SeqTables,
    sh: &'a SliceHeader,
    rbsp: &'a Rbsp,
    scaling: Option<&'a ScalingFactors>,
    refs: &'a RefLists,
    poc: i32,
    ablate: Ablate,
    slice_addr_rs: i32,
    slice_idx: u16,
    range: bool,
    plan: &'a Plan,
    coord: &'a Coord,
    bufs: &'a Mutex<Vec<RowBuf>>,
    next_unit: &'a AtomicUsize,
    tx: std::sync::mpsc::Sender<UnitOut>,
}

fn first_in_tile(tiles: &TileLayout, ts: usize) -> bool {
    ts == 0 || tiles.tile_id[ts] != tiles.tile_id[ts - 1]
}

fn row_start(tiles: &TileLayout, ctb_w: usize, rs: usize, ts: usize) -> bool {
    rs % ctb_w == 0 || (ts > 0 && tiles.tile_id[ts] != tiles.tile_id[tiles.rs_to_ts[rs - 1] as usize])
}

static PARALLEL_SLICES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Number of slice segments scheduled through this module (diagnostics and
/// the integration test that checks these fixtures really take this path).
pub(crate) fn parallel_slice_count() -> u64 {
    PARALLEL_SLICES.load(Ordering::Relaxed)
}

/// `RH265_ROW_TRACE=1`: one line per within-picture scheduled slice.
fn row_trace() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var_os("RH265_ROW_TRACE").is_some())
}

/// Splits the first slice segment into its entry-point-delimited runs.
///
/// The entry points count the tile and WPP row boundaries the slice has, so
/// the first `num_entry_point_offsets` boundaries in tile-scan order are the
/// run starts (after the slice start). The last run is left open-ended: it
/// decodes until `end_of_slice_segment_flag`, exactly like the sequential
/// loop, so a multi-slice picture's first slice does not need to know where
/// the next slice starts.
fn build_plan(sps: &Sps, pps: &Pps, tiles: &TileLayout, sh: &SliceHeader) -> Option<Plan> {
    let ctb_w = sps.pic_width_in_ctbs as usize;
    let ctb_h = sps.pic_height_in_ctbs as usize;
    let nctb = ctb_w.checked_mul(ctb_h)?;
    if nctb == 0 || tiles.ts_to_rs.len() != nctb || tiles.rs_to_ts.len() != nctb {
        return None;
    }
    let addr = sh.segment_address as usize;
    if addr >= nctb {
        return None;
    }
    let start_ts = tiles.rs_to_ts[addr] as usize;
    if start_ts >= nctb {
        return None;
    }
    let k = sh.entry_point_offsets.len();
    if k == 0 {
        return None;
    }
    let wpp = pps.entropy_coding_sync_enabled;
    let mut bounds: Vec<usize> = Vec::with_capacity(k);
    let mut ts = start_ts + 1;
    while ts < nctb && bounds.len() < k {
        let rs = tiles.ts_to_rs[ts] as usize;
        let is_boundary = (pps.tiles_enabled && first_in_tile(tiles, ts)) || (wpp && row_start(tiles, ctb_w, rs, ts));
        if is_boundary {
            bounds.push(ts);
        }
        ts += 1;
    }
    if bounds.len() != k {
        return None;
    }
    let mut units = Vec::with_capacity(k + 1);
    units.push(UnitPlan {
        start_ts,
        end_ts: bounds[0],
        substream_idx: 0,
        wpp_from: None,
    });
    for i in 1..=k {
        let s = bounds[i - 1];
        let e = if i < k { bounds[i] } else { nctb };
        if e <= s {
            return None;
        }
        let rs = tiles.ts_to_rs[s] as usize;
        let wpp_from = if wpp && !first_in_tile(tiles, s) && row_start(tiles, ctb_w, rs, s) { Some(i - 1) } else { None };
        units.push(UnitPlan {
            start_ts: s,
            end_ts: e,
            substream_idx: i,
            wpp_from,
        });
    }
    let mut owner = vec![usize::MAX; nctb];
    for (i, u) in units.iter().enumerate() {
        for t in u.start_ts..u.end_ts {
            owner[tiles.ts_to_rs[t] as usize] = i;
        }
    }
    Some(Plan {
        units,
        owner,
        slice_start_ts: start_ts,
    })
}

/// Takes a geometry-matching buffer from the pool (or builds one). The pool is
/// not cleared here: [`SliceDecoder::decode_segment`] resets each CTU's maps
/// before decoding it, and the worker only publishes/merges CTBs it decoded.
fn take_buf(bufs: &Mutex<Vec<RowBuf>>, sps: &Sps, tables: &SeqTables) -> RowBuf {
    let w = sps.width as usize;
    let h = sps.height as usize;
    let w4 = w.div_ceil(4);
    let h4 = h.div_ceil(4);
    let ctb_w = sps.pic_width_in_ctbs as usize;
    let ctb_h = sps.pic_height_in_ctbs as usize;
    let mut pool = bufs.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    while let Some(mut b) = pool.pop() {
        if !b.pic.reuse(w, h, sps.chroma_format_idc, sps.bit_depth_luma, sps.bit_depth_chroma) {
            continue;
        }
        if b.st.w4 != w4 || b.st.h4 != h4 || b.st.ctb_w != ctb_w || b.st.ctb_h != ctb_h {
            continue;
        }
        b.st.width = w;
        b.st.height = h;
        b.st.log2_ctb = sps.log2_ctb_size as usize;
        b.st.zs = Arc::clone(&tables.zs);
        b.st.tile_id = Arc::clone(&tables.tile_id);
        return b;
    }
    drop(pool);
    let pic = Picture::new(w, h, sps.chroma_format_idc, sps.bit_depth_luma, sps.bit_depth_chroma);
    let st = PicState::with_tables(sps, tables);
    RowBuf { pic, st }
}

fn put_buf(bufs: &Mutex<Vec<RowBuf>>, b: RowBuf) {
    let mut pool = bufs.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // Bounded like the picture pool: one buffer per possible participant is
    // all a decoder can use, plus slack for a helper that finished late.
    if pool.len() < 16 {
        pool.push(b);
    }
}

/// Copies the cross-substream boundary data of one completed CTB out of a
/// worker's local state.
fn publish_from(pic: &Picture, st: &PicState, rs: usize, sps: &Sps, tiles_enabled: bool) -> CtbPub {
    let mut out = CtbPub::empty();
    let ctb = 1usize << st.log2_ctb;
    let ctb4 = ctb >> 2;
    let ctb_w = st.ctb_w;
    let rx = rs % ctb_w;
    let ry = rs / ctb_w;
    let (ssx, ssy) = ((sps.sub_width_c >> 1) as usize, (sps.sub_height_c >> 1) as usize);
    for c in 0..3usize {
        let (sx, sy) = if c == 0 { (0, 0) } else { (ssx, ssy) };
        let pw = ctb >> sx;
        let ph = ctb >> sy;
        let x0 = rx * pw;
        let y0 = ry * ph;
        let plane = &pic.planes[c];
        if x0 >= plane.width || y0 >= plane.height {
            continue;
        }
        let w = (plane.width - x0).min(pw);
        let h = (plane.height - y0).min(ph);
        let py = y0 + h - 1;
        let o = py * plane.stride + x0;
        out.pix[c][..w].copy_from_slice(&plane.data[o..o + w]);
        out.pix_w[c] = w;
        out.pix_x[c] = x0;
        out.pix_y[c] = py;
    }
    let x4 = rx * ctb4;
    let y4 = ry * ctb4;
    let w4 = (st.w4 - x4).min(ctb4);
    let h4 = (st.h4 - y4).min(ctb4);
    if w4 > 0 && h4 > 0 {
        let by4 = y4 + h4 - 1;
        for j in 0..w4 {
            let o = by4 * st.w4 + x4 + j;
            out.bottom_cell[j] = st.cell[o];
            out.bottom_motion[j] = st.motion[o];
        }
        out.bottom_x4 = x4;
        out.bottom_y4 = by4;
        out.bottom_w4 = w4;
        if tiles_enabled {
            let bx4 = x4 + w4 - 1;
            for i in 0..h4 {
                let o = (y4 + i) * st.w4 + bx4;
                out.right_cell[i] = st.cell[o];
                out.right_motion[i] = st.motion[o];
            }
            out.right_x4 = bx4;
            out.right_y4 = y4;
            out.right_h4 = h4;
        }
    }
    if x4 < st.w4 && y4 < st.h4 {
        out.tl_cell = st.cell[y4 * st.w4 + x4];
        out.tl_x4 = x4;
        out.tl_y4 = y4;
    }
    out.slice_addr = st.slice_addr[rs];
    out.sao = st.sao[rs];
    out.ctb_done = st.ctb_done[rs];
    out
}

/// Copies an earlier CTB's bottom row into a worker's local state. This is the
/// only part of the row above any block in the current CTB row can read.
fn pull_above(pic: &mut Picture, st: &mut PicState, p: &CtbPub, rs: usize) {
    for c in 0..3usize {
        let w = p.pix_w[c];
        if w == 0 {
            continue;
        }
        let plane = &mut pic.planes[c];
        let o = p.pix_y[c] * plane.stride + p.pix_x[c];
        plane.data[o..o + w].copy_from_slice(&p.pix[c][..w]);
    }
    let stride = st.w4;
    for j in 0..p.bottom_w4 {
        let o = p.bottom_y4 * stride + p.bottom_x4 + j;
        st.cell[o] = p.bottom_cell[j];
        st.motion[o] = p.bottom_motion[j];
    }
    // The above-right CTB's top-left cell is what the WPP context-sync
    // `available(x0, y0, x0 + ctb, y0 - ctb)` reads.
    st.cell[p.tl_y4 * stride + p.tl_x4] = p.tl_cell;
    st.slice_addr[rs] = p.slice_addr;
    st.sao[rs] = p.sao;
}

/// Copies the rightmost 4×4 column of the CTB immediately to the left (in the
/// previous tile) into a worker's local state, for cross-tile boundary
/// strength. No prediction reference crosses a tile edge.
fn pull_left(st: &mut PicState, p: &CtbPub, rs: usize) {
    let stride = st.w4;
    for i in 0..p.right_h4 {
        let o = (p.right_y4 + i) * stride + p.right_x4;
        st.cell[o] = p.right_cell[i];
        st.motion[o] = p.right_motion[i];
    }
    st.slice_addr[rs] = p.slice_addr;
}

/// One CTB row of the global picture/state, as disjoint `&mut` slices, so
/// worker threads can merge their decoded CTBs into it in parallel.
struct RowBand<'a> {
    row: usize,
    /// Full-width sample rows of each plane, starting at this CTB row.
    planes: [&'a mut [u16]; 3],
    /// Full-width 4×4 rows of the per-4×4 maps.
    cell: &'a mut [Cell],
    motion: &'a mut [Motion],
    bs_v: &'a mut [u8],
    bs_h: &'a mut [u8],
    /// This CTB row's per-CTB entries.
    slice_addr: &'a mut [i32],
    ctb_slice: &'a mut [u16],
    ctb_filter: &'a mut [CtbFilterParams],
    ctb_done: &'a mut [bool],
    sao: &'a mut [[SaoParams; 3]],
}

struct MergeInput<'a> {
    bufs: &'a [Option<&'a RowBuf>],
    plan: &'a Plan,
    ends: &'a [usize],
    tiles: &'a TileLayout,
    sps: &'a Sps,
    ctb_w: usize,
    w4: usize,
    h4: usize,
}

fn split_bands<T>(data: &mut [T], chunk: usize, nbands: usize) -> Vec<&mut [T]> {
    let mut out = Vec::with_capacity(nbands);
    let mut rest = data;
    for _ in 0..nbands {
        let len = chunk.min(rest.len());
        let (head, tail) = rest.split_at_mut(len);
        out.push(head);
        rest = tail;
    }
    out
}

/// Splits the global picture and state into exclusive CTB-row bands.
fn split_rows<'a>(cur: &'a mut CurrentPicture, sps: &Sps) -> Vec<RowBand<'a>> {
    let ctb = 1usize << sps.log2_ctb_size;
    let ctb4 = ctb >> 2;
    let ctb_w = sps.pic_width_in_ctbs as usize;
    let ctb_h = sps.pic_height_in_ctbs as usize;
    let w = cur.state.width;
    let h = cur.state.height;
    let w4 = cur.state.w4;
    let (ssx, ssy) = ((sps.sub_width_c >> 1) as usize, (sps.sub_height_c >> 1) as usize);
    let (cw, ch) = match sps.chroma_format_idc {
        0 => (0, 0),
        1 => (w.div_ceil(2), h.div_ceil(2)),
        2 => (w.div_ceil(2), h),
        _ => (w, h),
    };
    let dims = [(w, h), (cw, ch), (cw, ch)];
    let [p0, p1, p2] = &mut cur.pic.planes;
    let pb0 = split_bands(&mut p0.data, ctb * dims[0].0, ctb_h);
    let pb1 = split_bands(&mut p1.data, (ctb >> ssy) * dims[1].0, ctb_h);
    let pb2 = split_bands(&mut p2.data, (ctb >> ssy) * dims[2].0, ctb_h);
    let _ = ssx;
    let st = &mut cur.state;
    let cb = split_bands(&mut st.cell, ctb4 * w4, ctb_h);
    let mb = split_bands(&mut st.motion, ctb4 * w4, ctb_h);
    let vb = split_bands(&mut st.bs_v, ctb4 * w4, ctb_h);
    let hb = split_bands(&mut st.bs_h, ctb4 * w4, ctb_h);
    let sab = split_bands(&mut st.slice_addr, ctb_w, ctb_h);
    let csb = split_bands(&mut st.ctb_slice, ctb_w, ctb_h);
    let cfb = split_bands(&mut st.ctb_filter, ctb_w, ctb_h);
    let cdb = split_bands(&mut st.ctb_done, ctb_w, ctb_h);
    let so = split_bands(&mut st.sao, ctb_w, ctb_h);
    let (mut i0, mut i1, mut i2) = (pb0.into_iter(), pb1.into_iter(), pb2.into_iter());
    let (mut ic, mut im, mut iv, mut ih) = (cb.into_iter(), mb.into_iter(), vb.into_iter(), hb.into_iter());
    let (mut isa, mut ics, mut icf, mut icd, mut iso) = (sab.into_iter(), csb.into_iter(), cfb.into_iter(), cdb.into_iter(), so.into_iter());
    (0..ctb_h)
        .map(|row| RowBand {
            row,
            planes: [i0.next().expect("band"), i1.next().expect("band"), i2.next().expect("band")],
            cell: ic.next().expect("band"),
            motion: im.next().expect("band"),
            bs_v: iv.next().expect("band"),
            bs_h: ih.next().expect("band"),
            slice_addr: isa.next().expect("band"),
            ctb_slice: ics.next().expect("band"),
            ctb_filter: icf.next().expect("band"),
            ctb_done: icd.next().expect("band"),
            sao: iso.next().expect("band"),
        })
        .collect()
}

/// Copies every decoded CTB of one CTB row into the global state. The row's
/// CTBs may come from several runs (tiles), so each is looked up through the
/// schedule; CTBs no run decoded keep the picture's reset defaults.
fn merge_row(band: &mut RowBand<'_>, mi: &MergeInput<'_>) {
    let sps = mi.sps;
    let ctb = 1usize << sps.log2_ctb_size;
    let ctb4 = ctb >> 2;
    let (ssx, ssy) = ((sps.sub_width_c >> 1) as usize, (sps.sub_height_c >> 1) as usize);
    let (w, h) = (sps.width as usize, sps.height as usize);
    let (cw, ch) = match sps.chroma_format_idc {
        0 => (0, 0),
        1 => (w.div_ceil(2), h.div_ceil(2)),
        2 => (w.div_ceil(2), h),
        _ => (w, h),
    };
    let dims = [(w, h), (cw, ch), (cw, ch)];
    let row = band.row;
    for rx in 0..mi.ctb_w {
        let rs = row * mi.ctb_w + rx;
        let ts = mi.tiles.rs_to_ts[rs] as usize;
        let u = mi.plan.owner[rs];
        if u == usize::MAX {
            continue;
        }
        if ts < mi.plan.units[u].start_ts || ts >= mi.ends[u] {
            continue;
        }
        let Some(buf) = mi.bufs[u] else {
            continue;
        };
        for c in 0..3usize {
            let (sx, sy) = if c == 0 { (0, 0) } else { (ssx, ssy) };
            let pw = ctb >> sx;
            let ph = ctb >> sy;
            let (pwid, pheight) = dims[c];
            let x0 = rx * pw;
            let y0 = row * ph;
            if x0 >= pwid || y0 >= pheight {
                continue;
            }
            let ww = (pwid - x0).min(pw);
            let hh = (pheight - y0).min(ph);
            let src = &buf.pic.planes[c].data;
            let dst = &mut *band.planes[c];
            for yy in 0..hh {
                let so = (y0 + yy) * pwid + x0;
                let dof = yy * pwid + x0;
                dst[dof..dof + ww].copy_from_slice(&src[so..so + ww]);
            }
        }
        let x4 = rx * ctb4;
        let cw4 = (mi.w4 - x4).min(ctb4);
        let row_h4 = (mi.h4 - row * ctb4).min(ctb4);
        for yy in 0..row_h4 {
            let o = yy * mi.w4 + x4;
            let so = (row * ctb4 + yy) * mi.w4 + x4;
            band.cell[o..o + cw4].copy_from_slice(&buf.st.cell[so..so + cw4]);
            band.motion[o..o + cw4].copy_from_slice(&buf.st.motion[so..so + cw4]);
            band.bs_v[o..o + cw4].copy_from_slice(&buf.st.bs_v[so..so + cw4]);
            band.bs_h[o..o + cw4].copy_from_slice(&buf.st.bs_h[so..so + cw4]);
        }
        band.slice_addr[rx] = buf.st.slice_addr[rs];
        band.ctb_slice[rx] = buf.st.ctb_slice[rs];
        band.ctb_filter[rx] = buf.st.ctb_filter[rs];
        band.ctb_done[rx] = true;
        band.sao[rx] = buf.st.sao[rs];
    }
}

/// Merges all decoded runs into the global picture/state, one CTB row per
/// task across up to `threads` threads. Every CTB row is a disjoint band of
/// the full-width raster planes and maps, so tile and WPP layouts both merge
/// the same way.
#[allow(clippy::too_many_arguments)]
fn merge_parallel(cur: &mut CurrentPicture, bufs: &[Option<&RowBuf>], plan: &Plan, ends: &[usize], tiles: &TileLayout, sps: &Sps, threads: usize) {
    let ctb_h = sps.pic_height_in_ctbs as usize;
    let ctb_w = sps.pic_width_in_ctbs as usize;
    let w4 = cur.state.w4;
    let h4 = cur.state.h4;
    let mi = MergeInput {
        bufs,
        plan,
        ends,
        tiles,
        sps,
        ctb_w,
        w4,
        h4,
    };
    let mut bands = split_rows(cur, sps);
    let nt = threads.max(1).min(ctb_h).min(bands.len());
    if nt <= 1 {
        let mut bufs_mut = bands;
        for b in &mut bufs_mut {
            merge_row(b, &mi);
        }
        return;
    }
    let rows_per = bands.len().div_ceil(nt);
    let (first, rest) = bands.split_at_mut(rows_per);
    let mut rc = rest.chunks_mut(rows_per);
    std::thread::scope(|scope| {
        for ch in rc.by_ref() {
            let mi_ref = &mi;
            scope.spawn(move || {
                for b in ch.iter_mut() {
                    merge_row(b, mi_ref);
                }
            });
        }
        for b in first.iter_mut() {
            merge_row(b, &mi);
        }
    });
}

/// Decodes one run on the current thread.
fn run_unit(idx: usize, ctx: &WorkerCtx<'_>) -> UnitOut {
    let plan = ctx.plan;
    let unit = &plan.units[idx];
    let mut buf = take_buf(ctx.bufs, ctx.sps, ctx.tables);
    buf.pic.poc = ctx.poc;
    buf.st.any_bypass = false;
    let mut local_store = CtxStore::default();
    let mut initial_wpp: Option<Contexts> = None;
    if let Some(prev) = unit.wpp_from {
        match ctx.coord.wait_wpp(prev) {
            Ok(c) => {
                local_store.wpp = Some(c.clone());
                initial_wpp = Some(c);
            }
            Err(e) => {
                ctx.coord.fail();
                put_buf(ctx.bufs, buf);
                return UnitOut::failed(idx, e);
            }
        }
    }
    let res = {
        let inputs = SliceInputs {
            sps: ctx.sps,
            pps: ctx.pps,
            sh: ctx.sh,
            tiles: ctx.tiles,
            pic: &mut buf.pic,
            st: &mut buf.st,
            store: &mut local_store,
            rbsp: ctx.rbsp,
            scaling: ctx.scaling,
            refs: ctx.refs,
            poc: ctx.poc,
            ablate: ctx.ablate,
            slice_addr_rs: ctx.slice_addr_rs,
            slice_idx: ctx.slice_idx,
        };
        let coord = ctx.coord;
        let sps = ctx.sps;
        let tables = ctx.tables;
        let plan = ctx.plan;
        let ctb_w = sps.pic_width_in_ctbs as usize;
        let tiles_enabled = ctx.pps.tiles_enabled;
        let mut last_pulled = usize::MAX;
        let mut on_ctb_start = move |rs: usize, pic: &mut Picture, st: &mut PicState| -> Result<()> {
            let rx = rs % ctb_w;
            let ry = rs / ctb_w;
            let tid = tables.tile_id[rs];
            let mut deps = [(usize::MAX, 0u8); 3];
            let mut nd = 0usize;
            if ry > 0 {
                let above = rs - ctb_w;
                deps[nd] = (above, 0);
                nd += 1;
                if rx + 1 < ctb_w && tables.tile_id[above + 1] == tid {
                    deps[nd] = (above + 1, 0);
                    nd += 1;
                }
            }
            if rx > 0 {
                let left = rs - 1;
                if tables.tile_id[left] != tid {
                    deps[nd] = (left, 1);
                    nd += 1;
                }
            }
            for &(dep, kind) in &deps[..nd] {
                let du = plan.owner[dep];
                if du == usize::MAX {
                    return Err(Error::invalid("CTU dependency outside the scheduled runs"));
                }
                if du == idx {
                    continue;
                }
                if dep == last_pulled {
                    continue;
                }
                let p = coord.wait_ctb(dep)?;
                if kind == 0 {
                    pull_above(pic, st, &p, dep);
                } else {
                    pull_left(st, &p, dep);
                }
                last_pulled = dep;
            }
            let _ = tiles_enabled;
            Ok(())
        };
        // The const generic differs by stream; instantiate the right one.
        if ctx.range {
            match SliceDecoder::<true>::new(inputs) {
                Ok(dec) => {
                    let mut on_ctb = move |rs: usize, pic: &Picture, st: &PicState| -> Result<()> {
                        let p = publish_from(pic, st, rs, sps, tiles_enabled);
                        coord.publish_ctb(rs, Arc::new(p))
                    };
                    let mut on_wpp = move |c: &Contexts| -> Result<()> { coord.publish_wpp(idx, c.clone()) };
                    dec.decode_segment(
                        unit.start_ts,
                        unit.end_ts,
                        plan.slice_start_ts,
                        unit.substream_idx,
                        initial_wpp,
                        &mut on_ctb_start,
                        &mut on_ctb,
                        &mut on_wpp,
                    )
                }
                Err(e) => Err(e),
            }
        } else {
            match SliceDecoder::<false>::new(inputs) {
                Ok(dec) => {
                    let mut on_ctb = move |rs: usize, pic: &Picture, st: &PicState| -> Result<()> {
                        let p = publish_from(pic, st, rs, sps, tiles_enabled);
                        coord.publish_ctb(rs, Arc::new(p))
                    };
                    let mut on_wpp = move |c: &Contexts| -> Result<()> { coord.publish_wpp(idx, c.clone()) };
                    dec.decode_segment(
                        unit.start_ts,
                        unit.end_ts,
                        plan.slice_start_ts,
                        unit.substream_idx,
                        initial_wpp,
                        &mut on_ctb_start,
                        &mut on_ctb,
                        &mut on_wpp,
                    )
                }
                Err(e) => Err(e),
            }
        }
    };
    match res {
        Ok(r) => {
            // A non-last run must stop exactly at the next entry point, not at
            // the slice end; otherwise the advertised entry-point layout was
            // not what the stream contains, and the sequential path decides.
            let is_last = idx + 1 == plan.units.len();
            if !is_last && (r.hit_slice_end || r.end_ts != unit.end_ts) {
                ctx.coord.fail();
                put_buf(ctx.bufs, buf);
                return UnitOut::failed(idx, Error::invalid("substream run ended off the entry-point layout"));
            }
            if is_last && !r.hit_slice_end {
                ctx.coord.fail();
                put_buf(ctx.bufs, buf);
                return UnitOut::failed(idx, Error::invalid("last substream run did not end the slice"));
            }
            UnitOut {
                idx,
                end_ts: r.end_ts,
                hit_slice_end: r.hit_slice_end,
                final_ctx: r.final_ctx,
                final_last_cu_qp: r.final_last_cu_qp,
                last_trigger: r.last_trigger,
                any_bypass: r.any_bypass,
                buf: Some(buf),
                error: None,
            }
        }
        Err(e) => {
            ctx.coord.fail();
            put_buf(ctx.bufs, buf);
            UnitOut::failed(idx, e)
        }
    }
}

fn run_worker(ctx: &WorkerCtx<'_>) {
    loop {
        let idx = ctx.next_unit.fetch_add(1, Ordering::Relaxed);
        if idx >= ctx.plan.units.len() {
            break;
        }
        if ctx.coord.is_failed() {
            // Another run already failed; the caller falls back to the
            // sequential decoder, so do not start more work (nor leave a
            // later run waiting for a publication this one would make).
            break;
        }
        let out = run_unit(idx, ctx);
        if ctx.tx.send(out).is_err() {
            break;
        }
    }
}

/// Attempts the within-picture path for one slice segment.
///
/// Returns `Some(())` when the slice was decoded and merged in parallel, or
/// `None` when the caller must run the ordinary sequential decoder (not
/// eligible, no helper capacity, or a parallel run reported an error and was
/// discarded). In the `None` case the shared picture state is untouched.
#[allow(clippy::too_many_arguments)] // mirrors `decode_slice_work`'s inputs
pub(crate) fn try_decode_parallel(cur: &mut CurrentPicture, sh: &SliceHeader, rbsp: &Rbsp, refs: &RefLists, ablate: Ablate, slice_addr_rs: i32, slice_idx: u16, runtime: &RowRuntime) -> Option<()> {
    if runtime.threads <= 1 || slice_idx != 0 {
        return None;
    }
    if sh.dependent_slice_segment || sh.segment_address != 0 || sh.entry_point_offsets.is_empty() {
        return None;
    }
    if !(cur.pps.tiles_enabled || cur.pps.entropy_coding_sync_enabled) {
        return None;
    }
    // Only the first slice segment of a picture: later segments may read the
    // already-decoded slice's boundary state for cross-slice deblocking, and
    // that state lives in the global maps, not in the recycled worker buffers.
    if cur.store.wpp.is_some() || cur.store.ds.is_some() || cur.store.ds_qp.is_some() {
        return None;
    }
    let sps_arc = Arc::clone(&cur.sps);
    let pps_arc = Arc::clone(&cur.pps);
    let tiles_arc = Arc::clone(&cur.tiles);
    let tables_arc = Arc::clone(&cur.tables);
    let plan = build_plan(&sps_arc, &pps_arc, &tiles_arc, sh)?;
    if plan.units.len() < 2 {
        return None;
    }
    let range = sps_arc.chroma_array_type >= 2
        || sps_arc.rext != crate::ps::SpsRangeExt::default()
        || pps_arc.cross_component_prediction_enabled
        || pps_arc.chroma_qp_offset_list_enabled
        || pps_arc.log2_sao_offset_scale_luma != 0
        || pps_arc.log2_sao_offset_scale_chroma != 0;
    let intra = sh.slice_type.is_intra();
    // Tiles without WPP rows expose little parallel slack for cheap inter
    // frames: each tile column waits on its left neighbour row by row, and
    // for a small grid the scheduling and merge work outweighs the gain.
    // Intra tiles (dense residual) and tiles + WPP rows stay parallel.
    if pps_arc.tiles_enabled && !pps_arc.entropy_coding_sync_enabled && !intra && plan.units.len() <= 4 {
        return None;
    }
    let permit = runtime.gate.reserve(runtime.threads.saturating_sub(1));
    // Cheap inter frames are dominated by scheduling/synchronisation when
    // every requested thread joins, so they use at most three helpers; an
    // intra frame's CTBs are expensive enough to justify all of them.
    let helper_cap = if intra { runtime.threads.saturating_sub(1) } else { runtime.threads.saturating_sub(1).min(3) };
    let helper_threads = permit.count().min(plan.units.len() - 1).min(helper_cap);
    if row_trace() {
        let (units, start) = (plan.units.len(), plan.slice_start_ts);
        eprintln!("row-parallel: units={units} helpers={helper_threads} slice_start_ts={start}");
    }
    if helper_threads == 0 {
        return None;
    }
    let sps: &Sps = &sps_arc;
    let pps: &Pps = &pps_arc;
    let tiles: &TileLayout = &tiles_arc;
    let tables: &SeqTables = &tables_arc;
    let nctb = tiles.ts_to_rs.len();
    let coord = Coord::new(nctb, plan.units.len());
    let next_unit = AtomicUsize::new(0);
    let (tx, rx) = std::sync::mpsc::channel::<UnitOut>();
    let mut outs: Vec<Option<UnitOut>> = (0..plan.units.len()).map(|_| None).collect();
    PARALLEL_SLICES.fetch_add(1, Ordering::Relaxed);
    {
        let worker = WorkerCtx {
            sps,
            pps,
            tiles,
            tables,
            sh,
            rbsp,
            scaling: cur.scaling.as_ref(),
            refs,
            poc: cur.poc,
            ablate,
            slice_addr_rs,
            slice_idx,
            range,
            plan: &plan,
            coord: &coord,
            bufs: &runtime.bufs,
            next_unit: &next_unit,
            tx,
        };
        std::thread::scope(|scope| {
            for _ in 0..helper_threads {
                let w = worker.clone();
                scope.spawn(move || run_worker(&w));
            }
            run_worker(&worker);
        });
    }
    for out in rx {
        let idx = out.idx;
        outs[idx] = Some(out);
    }
    let last = plan.units.len() - 1;
    for (i, slot) in outs.iter().enumerate() {
        let o = slot.as_ref()?;
        let bad =
            o.error.is_some() || (i < last && (o.hit_slice_end || o.end_ts != plan.units[i].end_ts)) || (i == last && (!o.hit_slice_end || o.end_ts <= plan.units[i].start_ts || o.end_ts > nctb));
        if bad {
            for o in outs.iter_mut().flatten() {
                if let Some(b) = o.buf.take() {
                    put_buf(&runtime.bufs, b);
                }
            }
            return None;
        }
    }
    // Merge every decoded CTB into the global picture, one CTB row per task,
    // then return the worker buffers to the reusable pool.
    let ends: Vec<usize> = (0..plan.units.len())
        .map(|i| if i < last { plan.units[i].end_ts } else { outs[i].as_ref().map_or(0, |o| o.end_ts) })
        .collect();
    let bufs: Vec<Option<&RowBuf>> = outs.iter().map(|o| o.as_ref().and_then(|o| o.buf.as_ref())).collect();
    merge_parallel(cur, &bufs, &plan, &ends, tiles, sps, helper_threads + 1);
    drop(bufs);
    if outs.iter().flatten().any(|o| o.any_bypass) {
        cur.state.any_bypass = true;
    }
    for o in outs.iter_mut().flatten() {
        if let Some(b) = o.buf.take() {
            put_buf(&runtime.bufs, b);
        }
    }
    // Slice-level context state (`CtxStore`) for the segments that follow.
    let mut last_trigger: Option<Contexts> = None;
    for o in outs.iter().flatten() {
        if let Some(c) = &o.last_trigger {
            last_trigger = Some(c.clone());
        }
    }
    if let Some(c) = last_trigger {
        cur.store.wpp = Some(c);
    }
    if cur.pps.dependent_slice_segments_enabled {
        if let Some(o) = outs[last].as_ref() {
            cur.store.ds = Some(o.final_ctx.clone());
            cur.store.ds_qp = Some(o.final_last_cu_qp);
        }
    }
    Some(())
}
