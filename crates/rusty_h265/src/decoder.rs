//! The decoder state machine: NAL dispatch, parameter-set activation, picture
//! boundaries, POC (§8.3.1), reference picture set marking (§8.3.2), missing
//! reference generation (§8.3.3), reference list construction (§8.3.4) and
//! the DPB output/bumping process (§C.5.2).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, Weak};

use crate::bits::BitReader;
use crate::ctu::{Ablate, CtxStore, ScalingFactors, SliceDecoder, SliceInputs};
use crate::error::{Error, Result};
use crate::frame::{Frame, Picture};
use crate::nal::{split_annex_b, unescape, NalHeader, NalType, Rbsp};
use crate::parallel::{self, JobHandle, PictureWork, Pool, SliceWork};
use crate::pic::PicState;
use crate::ps::{parse_pps, parse_sps, parse_vps, Pps, Sps, TileLayout, Vps, PROFILE_HIGH_THROUGHPUT, PROFILE_MAIN, PROFILE_MAIN10, PROFILE_MAIN_STILL, PROFILE_REXT};
use crate::sei::{self, PictureHash};
use crate::slice::{parse_slice_header, SliceHeader};

/// Default for [`Decoder::max_luma_samples`]: the level 6.2 `MaxLumaPs` of
/// ITU-T H.265 Table A.8 (8192 x 4352), the largest picture any level permits.
pub const DEFAULT_MAX_LUMA_SAMPLES: u64 = 35_651_584;

/// Reference marking of a DPB picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefMark {
    Unused,
    ShortTerm,
    LongTerm,
}

/// One decoded picture buffer slot.
#[derive(Debug, Clone)]
pub struct DpbEntry {
    pub pic: Arc<Picture>,
    pub poc: i32,
    pub mark: RefMark,
    pub needed_for_output: bool,
    pub pic_latency: u32,
    pub pts: Option<i64>,
    /// `pic_output_flag` after the RASL rule (§8.1.3): false for generated pictures.
    pub output_flag: bool,
}

/// A reference picture list entry.
#[derive(Debug, Clone)]
pub struct RefPic {
    pub pic: Arc<Picture>,
    pub poc: i32,
    pub is_long_term: bool,
}

/// The reference picture set of the current picture, resolved against the DPB.
#[derive(Debug, Clone, Default)]
pub struct RefLists {
    pub l0: Vec<RefPic>,
    pub l1: Vec<RefPic>,
}

/// The picture being decoded.
pub struct CurrentPicture {
    pub pic: Picture,
    pub poc: i32,
    pub sps: Arc<Sps>,
    pub pps: Arc<Pps>,
    pub tiles: Arc<TileLayout>,
    pub nal_type: NalType,
    pub temporal_id: u8,
    pub output_flag: bool,
    pub pts: Option<i64>,
    /// Last independent slice header (for dependent slice segments).
    pub last_indep_header: Option<SliceHeader>,
    /// Per-slice reference lists in decoding order (index = slice number).
    pub ref_lists: Vec<RefLists>,
    /// Number of slice segments decoded so far.
    pub slice_segments: u32,
    /// `StCurrBefore ∪ StCurrAfter ∪ LtCurr` POCs, for sanity.
    pub num_refs: usize,
    /// Set when a slice of this picture failed to decode.
    pub errored: bool,
    /// Per-4x4 syntax/reconstruction state.
    pub state: PicState,
    /// WPP / dependent-slice context storage.
    pub store: CtxStore,
    /// Slice headers in decoding order.
    pub headers: Vec<SliceHeader>,
    /// `SliceAddrRs` of the current slice (dependent segments inherit it).
    pub slice_addr_rs: i32,
    /// Decoded picture hash SEI attached to this picture.
    pub expected_hash: Option<PictureHash>,
    /// Scaling factors when scaling lists are enabled.
    pub scaling: Option<ScalingFactors>,
    /// Sequence-invariant tables (`MinTbAddrZs`, raster tile ids), shared with
    /// the within-picture row workers so they can build geometry state without
    /// rebuilding them.
    pub tables: Arc<crate::pic::SeqTables>,
}

/// Decoder statistics (also printed by the harness binary).
#[derive(Debug, Clone, Copy, Default)]
pub struct Stats {
    pub pictures: u64,
    pub slices: u64,
    pub errors: u64,
    pub skipped_rasl: u64,
    pub generated_refs: u64,
    /// Pictures whose decoded-picture-hash SEI was checked / did not match.
    pub sei_checked: u64,
    pub sei_mismatch: u64,
}

/// A pure-Rust HEVC decoder. Push NAL units (or Annex-B chunks) in, pull
/// [`Frame`]s out in output order.
/// Diagnostic: how often the picture pool actually supplies a buffer.
pub static POOL_HIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static POOL_MISS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Why a buffer did or did not come back: reclaimed, still shared with the
/// output queue, or dropped because the pool was already full.
pub static RECL_OK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static RECL_SHARED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static RECL_FULL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Scratch the in-loop filters reuse across every picture.
#[derive(Default)]
pub struct FilterScratch {
    /// Deblocked samples SAO reads while it writes filtered ones.
    pub sao: Vec<u16>,
}

/// A picture slot in the threaded decoder's DPB: either already decoded
/// (an immutable `Arc<Picture>`) or still in a worker. Metadata — POC, marks,
/// output flags, latency — is always available, so the DPB's ordering and
/// bumping decisions run on the main thread exactly as in the sequential
/// decoder, without waiting for pixels until a reference or output actually
/// needs them.
#[derive(Clone)]
enum SlotPic {
    Ready(Arc<Picture>),
    /// Created at the picture boundary but not dispatched yet. The scheduler
    /// decides later: run it inline when the main thread needs it as a
    /// reference (zero hand-off for a P-only chain), submit it when a second
    /// deferred picture arrives (so independent B pictures overlap), or let
    /// `next_frame`/`flush` dispatch it.
    Deferred(JobHandle),
}

/// The threaded decoder's view of one DPB entry. Mirrors [`DpbEntry`] plus
/// the slot's pending/ready picture and the cropped output geometry (needed
/// to build a `Frame` before a pending picture has finished).
struct DpbSlot {
    pic: SlotPic,
    poc: i32,
    mark: RefMark,
    needed_for_output: bool,
    pic_latency: u32,
    pts: Option<i64>,
    output_flag: bool,
    /// Coded picture dimensions (uncropped) for the SPS-change check.
    pic_w: usize,
    pic_h: usize,
    /// Cropped output dimensions, so a frame can be built before the picture
    /// is realized.
    out_w: usize,
    out_h: usize,
}

/// One picture waiting in the output queue. May still be in flight; the
/// picture is realized when `next_frame` hands it to the caller.
struct OutputSlot {
    pic: SlotPic,
    poc: i32,
    pts: Option<i64>,
    width: usize,
    height: usize,
}

/// State that exists only when [`Decoder::threads`] > 1.
struct Threaded {
    pool: Pool,
    dpb: Vec<DpbSlot>,
    output: VecDeque<OutputSlot>,
    /// Slices of the picture currently being collected on the main thread.
    slices: Vec<SliceWork>,
    /// Per-4x4 maps returned by finished workers, ready for reuse.
    state_free: Arc<Mutex<Vec<PicState>>>,
    /// Weak handles to every job ever submitted but not yet flushed; weak so
    /// finished pictures are not kept alive past their last real owner.
    jobs: Vec<Weak<parallel::Job>>,
    /// SEI hash results waiting to be merged into `Decoder::sei_results` in
    /// submission order.
    sei_pending: Vec<(u64, i32, bool)>,
    /// Decode errors from workers, surfaced through `next_frame`/`take_error`.
    errors: VecDeque<Error>,
    /// Pending pictures that were dropped without ever being output or
    /// referenced; kept only so `flush` can charge their SEI/error stats.
    /// Bounded by non-output pictures that are purged while in flight.
    detached: Vec<JobHandle>,
    /// The most recently finished picture, kept undispatched until either
    /// another picture is deferred behind it or it is needed. At most one.
    deferred: Option<JobHandle>,
    seq: u64,
}

impl Threaded {
    fn new(threads: usize) -> Self {
        Self {
            pool: Pool::new(threads),
            dpb: Vec::new(),
            output: VecDeque::new(),
            slices: Vec::new(),
            state_free: Arc::new(Mutex::new(Vec::new())),
            jobs: Vec::new(),
            sei_pending: Vec::new(),
            errors: VecDeque::new(),
            detached: Vec::new(),
            deferred: None,
            seq: 0,
        }
    }
}

pub struct Decoder {
    vps: Vec<Option<Arc<Vps>>>,
    sps: Vec<Option<Arc<Sps>>>,
    pps: Vec<Option<Arc<Pps>>>,
    active_sps_id: Option<u8>,
    dpb: Vec<DpbEntry>,
    output: VecDeque<Frame>,
    cur: Option<CurrentPicture>,
    /// POC of the previous TemporalId-0 picture that is not RASL/RADL/SLNR.
    prev_tid0_poc: i32,
    /// True before the first picture and after an end-of-sequence NAL.
    first_in_sequence: bool,
    /// `NoRaslOutputFlag` of the most recent IRAP picture.
    no_rasl_output_flag: bool,
    /// Set while the slices of a skipped RASL picture stream by.
    skipping_picture: bool,
    pending_pts: Option<i64>,
    /// A picture hash from a prefix SEI, for the next picture.
    pending_hash: Option<PictureHash>,
    /// The sequence-invariant tables (`MinTbAddrZs`, the tile map), kept across
    /// pictures. Rebuilt only when the SPS or the tile layout actually changes.
    seq_tables: Option<Arc<crate::pic::SeqTables>>,
    /// Reusable within-picture row-worker buffers (WPP/tile parallelism).
    row_bufs: crate::ctu::row_parallel::RowBufPool,
    /// The in-loop filters' working buffers, kept for the life of the decoder.
    ///
    /// These lived on `CurrentPicture`, so every picture allocated them from
    /// nothing: the SAO scratch alone grows to a whole luma plane, 1.84 MB at
    /// 720p, and had to be sized and zeroed again for each of the 600 pictures
    /// in a clip. That also silently cancelled the narrowed SAO copy above it --
    /// there is no point copying 32% of a plane into a buffer that was just
    /// zeroed in full.
    filter_scratch: FilterScratch,
    /// The previous picture's per-4x4 maps, for the next one to reuse.
    ///
    /// Unlike a `Picture` this is never shared -- it belongs to the picture
    /// being decoded and dies with it -- so one slot recycles every time,
    /// where the picture pool can only catch the buffers the output queue has
    /// already released.
    state_pool: Option<PicState>,
    /// Pictures the DPB has let go of but somebody else may still hold.
    /// Swept just before the next picture is allocated -- see `reclaim`.
    pic_parked: Vec<Arc<Picture>>,
    /// Sample-plane buffers reclaimed from the DPB, for the next picture.
    ///
    /// A picture is 2.76 MB at 720p and one is built per picture: 1.66 GB of
    /// allocate-and-zero over a 600-picture clip, measured at 3.2% of decode.
    /// Reference pictures are `Arc`-shared with the output queue, so a buffer
    /// comes back only when the last handle to it goes -- which `Arc::into_inner`
    /// reports exactly. Bounded, because a decoder that leaks buffers into a
    /// pool has just moved the allocation into a place nobody is watching.
    pic_pool: Vec<Picture>,
    /// Verify every picture against its decoded-picture-hash SEI.
    pub verify_sei: bool,
    /// Stage ablation (ceiling probes); off unless the environment asks.
    pub ablate: Ablate,
    /// Per finished picture: (POC, hash matched) when `verify_sei` and a hash was present.
    pub sei_results: Vec<(i32, bool)>,
    pub stats: Stats,
    /// Bring-up: decode nothing past the slice header (Phase 1).
    pub headers_only: bool,
    /// The largest picture, in luma samples, this decoder will allocate for.
    ///
    /// A resource limit for hostile input: an SPS may legally declare up to
    /// 16888 x 16888, and every picture of that size (plus up to 16 DPB
    /// entries and generated missing references) is allocated before a single
    /// CTU is parsed. A larger picture is refused with [`Error::Unsupported`]
    /// at activation. The default, [`DEFAULT_MAX_LUMA_SAMPLES`], is the level
    /// 6.2 `MaxLumaPs` (Table A.8), the largest picture any HEVC level allows;
    /// lower it to bound memory when decoding untrusted streams.
    pub max_luma_samples: u64,
    /// `RH265_TRACE=1`: one line per picture boundary on stderr.
    trace: bool,
    /// Number of worker threads for frame-level parallel decoding.
    ///
    /// `1` (the default) is the original sequential pipeline, bit-for-bit
    /// unchanged. Values above `1` enable frame-level threading: the main
    /// thread owns parameter sets and the DPB, workers decode independent
    /// pictures (a picture waits only for the reference pictures its RPS
    /// names). The decoded output is byte-identical to `threads == 1` for
    /// every stream; only error/callback timing differs (see `take_error`).
    ///
    /// This field is read when the first slice arrives. Set it via
    /// [`Decoder::with_threads`] or directly before pushing any NAL. Each
    /// `Decoder` owns its own pool, so prefer `threads == 1` for many
    /// concurrent decoders over creating many multi-threaded decoders.
    pub threads: usize,
    threaded: Option<Box<Threaded>>,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    pub fn new() -> Self {
        Self {
            vps: vec![None; 16],
            sps: vec![None; 16],
            pps: vec![None; 64],
            active_sps_id: None,
            dpb: Vec::new(),
            output: VecDeque::new(),
            cur: None,
            prev_tid0_poc: 0,
            first_in_sequence: true,
            no_rasl_output_flag: true,
            skipping_picture: false,
            pending_pts: None,
            pending_hash: None,
            seq_tables: None,
            row_bufs: Arc::new(Mutex::new(Vec::new())),
            filter_scratch: FilterScratch::default(),
            state_pool: None,
            pic_parked: Vec::new(),
            pic_pool: Vec::new(),
            verify_sei: false,
            ablate: Ablate::from_env(),
            sei_results: Vec::new(),
            stats: Stats::default(),
            headers_only: false,
            max_luma_samples: DEFAULT_MAX_LUMA_SAMPLES,
            trace: std::env::var_os("RH265_TRACE").is_some(),
            threads: 1,
            threaded: None,
        }
    }

    /// A decoder with `threads` frame-level decode workers.
    ///
    /// `threads == 1` is identical to [`Decoder::new`]; `threads > 1` enables
    /// frame-level parallel decoding (see [`Decoder::threads`]). A value of `0`
    /// is treated as `1`.
    pub fn with_threads(threads: usize) -> Self {
        let mut d = Self::new();
        d.threads = threads.max(1);
        d
    }

    /// Feeds an Annex-B chunk (any number of NAL units, e.g. one access unit).
    pub fn push_annexb(&mut self, data: &[u8], pts: Option<i64>) -> Result<()> {
        let mut first_err = None;
        let mut pts = pts;
        for nal in split_annex_b(data) {
            if let Err(e) = self.push_nal(nal, pts.take()) {
                self.stats.errors += 1;
                first_err.get_or_insert(e);
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Feeds one NAL unit (header + escaped payload, no start code).
    pub fn push_nal(&mut self, nal: &[u8], pts: Option<i64>) -> Result<()> {
        let hdr = NalHeader::parse(nal).ok_or_else(|| Error::invalid("bad NAL header"))?;
        if pts.is_some() {
            self.pending_pts = pts;
        }
        if hdr.layer_id != 0 {
            // Enhancement layers (SHVC/MV-HEVC) are ignored: the base layer decodes alone.
            return Ok(());
        }
        let payload = &nal[2..];
        match hdr.nal_type {
            NalType::Vps => {
                let rbsp = unescape(payload);
                let v = parse_vps(&rbsp.data)?;
                let id = v.id as usize;
                self.vps[id] = Some(Arc::new(v));
            }
            NalType::Sps => {
                let rbsp = unescape(payload);
                let s = parse_sps(&rbsp.data)?;
                let id = s.id as usize;
                self.sps[id] = Some(Arc::new(s));
            }
            NalType::Pps => {
                let rbsp = unescape(payload);
                let p = parse_pps(&rbsp.data)?;
                let id = p.id as usize;
                self.pps[id] = Some(Arc::new(p));
            }
            NalType::Eos | NalType::Eob => {
                // §C.5.2 gives end-of-sequence no output semantics: the DPB
                // keeps its pictures until the next IRAP decides their fate
                // (a CRA after EOS infers NoOutputOfPriorPicsFlag = 1 and
                // discards them — NoOutPrior_A). Only the NoRaslOutputFlag
                // of the next IRAP is affected.
                if self.trace {
                    eprintln!("EOS");
                }
                self.finish_picture();
                self.first_in_sequence = true;
            }
            NalType::PrefixSei | NalType::SuffixSei => {
                if self.verify_sei {
                    let rbsp = unescape(payload);
                    let cf = self.cur.as_ref().map_or(1, |c| c.sps.chroma_format_idc);
                    if let Some(h) = sei::parse_picture_hash(&rbsp.data, cf) {
                        match (&mut self.cur, hdr.nal_type) {
                            (Some(c), NalType::SuffixSei) => c.expected_hash = Some(h),
                            _ => self.pending_hash = Some(h),
                        }
                    }
                }
            }
            NalType::Aud | NalType::Fd => {}
            t if t.is_vcl() => {
                if t.id() >= 22 {
                    // reserved VCL types: ignore
                    return Ok(());
                }
                let rbsp = unescape(payload);
                self.push_slice(&hdr, rbsp)?;
            }
            _ => {}
        }
        Ok(())
    }

    /// Ends the stream: finishes the picture in flight and outputs everything.
    pub fn flush(&mut self) {
        if self.threads > 1 && self.threaded.is_some() {
            self.flush_threaded();
            return;
        }
        self.finish_picture();
        self.flush_dpb_output();
        self.first_in_sequence = true;
    }

    /// Next frame in output order, or [`Error::Again`].
    pub fn next_frame(&mut self) -> Result<Frame> {
        if self.threads > 1 && self.threaded.is_some() {
            return self.next_frame_threaded();
        }
        self.output.pop_front().ok_or(Error::Again)
    }

    /// First decode error a worker reported while `threads > 1`, if any.
    ///
    /// Sequential decoding reports a bad slice synchronously from `push_nal`.
    /// A threaded decoder cannot: the slice is decoded on a worker, possibly
    /// after `push_nal` has already returned. Errors are still counted in
    /// `stats.errors` when the picture is realized, and `next_frame` surfaces
    /// a pending error once all ready output has been drained; this accessor
    /// lets a caller that only drains frames inspect (and clear) one directly.
    pub fn take_error(&mut self) -> Option<Error> {
        self.threaded.as_mut().and_then(|t| t.errors.pop_front())
    }

    fn lookup(&self, pps_id: u8) -> Option<(&Sps, &Pps)> {
        let pps = self.pps.get(pps_id as usize)?.as_ref()?;
        let sps = self.sps.get(pps.sps_id as usize)?.as_ref()?;
        Some((sps, pps))
    }

    #[allow(clippy::needless_pass_by_value)] // the slice owns its RBSP for the whole decode; callers never reuse it
    fn push_slice(&mut self, hdr: &NalHeader, rbsp: Rbsp) -> Result<()> {
        if self.threads > 1 {
            return self.push_slice_threaded(hdr, rbsp);
        }
        let mut r = BitReader::new(&rbsp.data);
        // Peek first_slice_segment_in_pic_flag: a new picture ends the old one.
        let first = r.peek_bits(1) == 1;
        if first {
            self.finish_picture();
            self.skipping_picture = false;
        } else if self.skipping_picture {
            return Ok(());
        }
        // A continuation segment is parsed against the parameter sets the
        // picture ACTIVATED, not whatever now sits in the tables: an SPS or PPS
        // re-sent mid-picture under the same id (legal only with identical
        // content) used to validate `slice_segment_address` against the new
        // picture size while the CTU loop indexed the old picture's tile maps
        // -- an index panic on a hostile stream (`decode_annexb`).
        let lookup = |id: u8| match &self.cur {
            Some(c) if !first && id == c.pps.id => Some((&*c.sps, &*c.pps)),
            _ => self.lookup(id),
        };
        let prev = self.cur.as_ref().and_then(|c| c.last_indep_header.as_ref());
        let sh = parse_slice_header(&mut r, hdr, &lookup, prev)?;
        if first {
            self.start_picture(hdr, &sh)?;
            if self.skipping_picture {
                return Ok(());
            }
        } else if self.cur.is_none() {
            return Err(Error::invalid("slice without a first slice segment"));
        }
        let cur = self.cur.as_mut().ok_or_else(|| Error::invalid("no current picture"))?;
        if sh.pps_id != cur.pps.id {
            return Err(Error::invalid("slice PPS differs within a picture"));
        }
        // Reference lists for this slice (§8.3.4).
        let lists = if sh.slice_type.is_intra() { RefLists::default() } else { build_ref_lists(&self.dpb, &sh, cur)? };
        cur.ref_lists.push(lists);
        if !sh.dependent_slice_segment {
            cur.last_indep_header = Some(sh.clone());
            cur.slice_addr_rs = sh.segment_address as i32;
        }
        cur.slice_segments += 1;
        self.stats.slices += 1;
        if self.trace {
            eprintln!(
                "  slice addr={} dep={} type={:?} qp={} sao={}{} dbk_off={} beta={} tc={} lf_slices={} entry={} tiles={} wpp={} dqp={} tqb={}",
                sh.segment_address,
                sh.dependent_slice_segment as u8,
                sh.slice_type,
                sh.slice_qp,
                sh.sao_luma as u8,
                sh.sao_chroma as u8,
                sh.deblocking_filter_disabled as u8,
                sh.beta_offset_div2,
                sh.tc_offset_div2,
                sh.loop_filter_across_slices_enabled as u8,
                sh.entry_point_offsets.len(),
                cur.pps.tiles_enabled as u8,
                cur.pps.entropy_coding_sync_enabled as u8,
                cur.pps.cu_qp_delta_enabled as u8,
                cur.pps.transquant_bypass_enabled as u8
            );
        }
        if self.headers_only {
            return Ok(());
        }
        let slice_idx = cur.headers.len() as u16;
        cur.headers.push(sh.clone());
        let refs = cur.ref_lists.last().cloned().unwrap_or_default();
        let slice_addr_rs = cur.slice_addr_rs;
        let r = decode_slice_work(cur, &sh, &rbsp, &refs, self.ablate, slice_addr_rs, slice_idx, None);
        if let Err(e) = r {
            cur.errored = true;
            return Err(e);
        }
        Ok(())
    }

    fn start_picture(&mut self, hdr: &NalHeader, sh: &SliceHeader) -> Result<()> {
        let pps = self.pps[sh.pps_id as usize].clone().ok_or_else(|| Error::invalid("PPS"))?;
        let sps = self.sps[pps.sps_id as usize].clone().ok_or_else(|| Error::invalid("SPS"))?;
        let nt = hdr.nal_type;

        // NoRaslOutputFlag (§8.1.3).
        if nt.is_irap() {
            self.no_rasl_output_flag = nt.is_idr() || nt.is_bla() || self.first_in_sequence;
        }
        if nt.is_rasl() && self.no_rasl_output_flag {
            // Associated IRAP started the sequence: RASL pictures are not decodable.
            self.skipping_picture = true;
            self.stats.skipped_rasl += 1;
            return Ok(());
        }
        if !nt.is_irap() && self.first_in_sequence {
            // Stream does not start with an IRAP: skip until one arrives.
            self.skipping_picture = true;
            return Ok(());
        }

        // Activation + scope check.
        check_scope(&sps, &pps)?;
        if u64::from(sps.width) * u64::from(sps.height) > self.max_luma_samples {
            return Err(Error::unsupported(format!("{}x{} picture exceeds max_luma_samples ({})", sps.width, sps.height, self.max_luma_samples)));
        }
        let sps_changed = self.active_sps_id != Some(sps.id) || self.dpb.iter().any(|e| e.pic.width() != sps.width as usize || e.pic.height() != sps.height as usize);
        if nt.is_irap() && self.no_rasl_output_flag {
            self.active_sps_id = Some(sps.id);
        } else if self.active_sps_id != Some(sps.id) {
            return Err(Error::invalid("SPS changed outside an IRAP"));
        }
        let tiles = Arc::new(TileLayout::new(&sps, &pps)?);

        // POC (§8.3.1).
        let max_poc_lsb = 1i32 << sps.log2_max_poc_lsb;
        let poc_msb = if nt.is_irap() && self.no_rasl_output_flag {
            0
        } else {
            let prev_lsb = self.prev_tid0_poc & (max_poc_lsb - 1);
            let prev_msb = self.prev_tid0_poc - prev_lsb;
            let lsb = sh.poc_lsb as i32;
            if lsb < prev_lsb && prev_lsb - lsb >= max_poc_lsb / 2 {
                prev_msb + max_poc_lsb
            } else if lsb > prev_lsb && lsb - prev_lsb > max_poc_lsb / 2 {
                prev_msb - max_poc_lsb
            } else {
                prev_msb
            }
        };
        let poc = poc_msb + sh.poc_lsb as i32;
        if hdr.temporal_id == 0 && !nt.is_rasl() && !nt.is_radl() && !nt.is_sub_layer_non_ref() {
            self.prev_tid0_poc = poc;
        }

        // RPS marking (§8.3.2).
        let (st_before, st_after, st_foll, lt_curr, lt_foll) = derive_rps(&sps, sh, poc);
        if nt.is_idr() {
            for e in &mut self.dpb {
                e.mark = RefMark::Unused;
            }
        } else {
            let mut keep = vec![RefMark::Unused; self.dpb.len()];
            for (p, msb_present) in lt_curr.iter().chain(lt_foll.iter()) {
                if let Some(i) = find_ref(&self.dpb, *p, !*msb_present, max_poc_lsb) {
                    keep[i] = RefMark::LongTerm;
                }
            }
            for p in st_before.iter().chain(st_after.iter()).chain(st_foll.iter()) {
                if let Some(i) = self.dpb.iter().position(|e| e.mark == RefMark::ShortTerm && e.poc == *p) {
                    if keep[i] == RefMark::Unused {
                        keep[i] = RefMark::ShortTerm;
                    }
                }
            }
            for (e, k) in self.dpb.iter_mut().zip(keep) {
                e.mark = k;
            }
            // Missing references (§8.3.3): generate unavailable pictures.
            let mut missing: Vec<(i32, bool)> = Vec::new();
            for p in st_before.iter().chain(st_after.iter()) {
                if !self.dpb.iter().any(|e| e.mark == RefMark::ShortTerm && e.poc == *p) {
                    missing.push((*p, false));
                }
            }
            for (p, msb_present) in &lt_curr {
                if find_ref(&self.dpb, *p, !*msb_present, max_poc_lsb).is_none() {
                    missing.push((*p, true));
                }
            }
            for (p, lt) in missing {
                let pic = generate_picture(&sps, p);
                self.dpb.push(DpbEntry {
                    pic: Arc::new(pic),
                    poc: p,
                    mark: if lt { RefMark::LongTerm } else { RefMark::ShortTerm },
                    needed_for_output: false,
                    pic_latency: 0,
                    pts: None,
                    output_flag: false,
                });
                self.stats.generated_refs += 1;
            }
        }

        // C.5.2.2: output and removal before the current picture.
        let highest_tid = sps.max_sub_layers_minus1 as usize;
        let ord = sps.ordering[highest_tid];
        if nt.is_irap() && self.no_rasl_output_flag && self.stats.pictures > 0 {
            // §C.5.2.2: a CRA infers 1; when the SPS geometry changed the
            // decoder *may* set 1 but "should not" — and the conformance
            // md5s are the should-not reading, so we always output them.
            let _ = sps_changed;
            let no_output_of_prior_pics = nt.is_cra() || sh.no_output_of_prior_pics;
            if no_output_of_prior_pics {
                for e in std::mem::take(&mut self.dpb) {
                    self.reclaim(e);
                }
            } else {
                self.flush_dpb_output();
            }
        } else {
            self.purge_dpb();
            loop {
                let n_out = self.dpb.iter().filter(|e| e.needed_for_output).count();
                let latency_hit = ord.max_latency_increase_plus1 != 0
                    && self
                        .dpb
                        .iter()
                        .any(|e| e.needed_for_output && e.pic_latency >= ord.max_num_reorder_pics + ord.max_latency_increase_plus1 - 1);
                let full = self.dpb.len() > ord.max_dec_pic_buffering_minus1 as usize;
                if n_out > ord.max_num_reorder_pics as usize || latency_hit || (full && n_out > 0) {
                    self.bump();
                } else {
                    break;
                }
            }
            // A full DPB with nothing left to output: drop unreferenced pictures.
            if self.dpb.len() > ord.max_dec_pic_buffering_minus1 as usize {
                self.purge_dpb();
            }
        }

        let output_flag = if nt.is_rasl() && self.no_rasl_output_flag { false } else { sh.pic_output_flag };
        if self.trace {
            eprintln!(
                "pic {:?} tid={} poc={} lsb={} out={} norasl={} noprior={} dpb={} refs={}",
                nt,
                hdr.temporal_id,
                poc,
                sh.poc_lsb,
                output_flag,
                self.no_rasl_output_flag,
                sh.no_output_of_prior_pics,
                self.dpb.len(),
                st_before.len() + st_after.len() + lt_curr.len()
            );
        }
        // Per-picture setup: the frame buffers and every per-4x4 map. Timed
        // because the first profile left ~22% of decode unaccounted for and
        // this is the largest thing outside the CTU loop.
        crate::prof_scope!(crate::prof::Stage::Dpb);
        self.sweep_parked();
        let mut pic = {
            crate::prof_scope!(crate::prof::Stage::PicAlloc);
            let (w, h) = (sps.width as usize, sps.height as usize);
            // A pattern guard cannot take `p` by mutable reference, so the
            // reuse attempt happens before the match.
            // `Option::filter` lends `&p`; `reuse` needs `&mut p`.
            #[allow(clippy::manual_filter)]
            let recycled = self.pic_pool.pop().and_then(|mut p| {
                if p.reuse(w, h, sps.chroma_format_idc, sps.bit_depth_luma, sps.bit_depth_chroma) {
                    Some(p)
                } else {
                    // The geometry changed mid-stream and this buffer is the
                    // wrong shape: drop it rather than keep it, so a resolution
                    // switch does not leave stale sizes in the pool forever.
                    None
                }
            });
            if pool_diag() {
                use std::sync::atomic::Ordering;
                if recycled.is_some() {
                    POOL_HIT.fetch_add(1, Ordering::Relaxed)
                } else {
                    POOL_MISS.fetch_add(1, Ordering::Relaxed)
                };
            }
            match recycled {
                Some(p) => p,
                None => Picture::new(w, h, sps.chroma_format_idc, sps.bit_depth_luma, sps.bit_depth_chroma),
            }
        };
        let (ow, oh) = sps.output_size();
        pic.crop = (
            (sps.sub_width_c as u32 * sps.conf_win[0]) as usize,
            (sps.sub_height_c as u32 * sps.conf_win[2]) as usize,
            ow as usize,
            oh as usize,
        );
        pic.poc = poc;
        // Sequence-invariant tables: reuse unless the SPS or tiles changed.
        if !self.seq_tables.as_ref().is_some_and(|t| t.matches(&sps, &tiles)) {
            self.seq_tables = Some(Arc::new(crate::pic::SeqTables::build(&sps, &tiles)));
        } else if seqcheck() {
            // Diagnostic: rebuild anyway and report any field the key missed.
            let fresh = crate::pic::SeqTables::build(&sps, &tiles);
            // Cannot fail: this branch is the cache HIT, so the tables exist.
            let t = self.seq_tables.as_ref().unwrap();
            if *fresh.zs != *t.zs {
                eprintln!("SEQCHECK: zs differs on a cache HIT");
            }
            if *fresh.tile_id != *t.tile_id {
                eprintln!("SEQCHECK: tile_id differs on a cache HIT");
            }
        }
        // Cannot fail: both arms above leave `seq_tables` populated.
        let tables = Arc::clone(self.seq_tables.as_ref().expect("just built"));
        // As in the picture pool: a pattern guard cannot borrow mutably, so
        // the reuse attempt happens first.
        let state = match self.state_pool.take() {
            Some(mut st) => {
                if st.reuse(&sps, &tables) {
                    st
                } else {
                    PicState::with_tables(&sps, &tables)
                }
            }
            None => PicState::with_tables(&sps, &tables),
        };
        let scaling = if sps.scaling_list_enabled {
            pps.scaling_list.as_ref().or(sps.scaling_list.as_ref()).map(ScalingFactors::new)
        } else {
            None
        };
        self.cur = Some(CurrentPicture {
            pic,
            poc,
            sps,
            pps,
            tiles,
            nal_type: nt,
            temporal_id: hdr.temporal_id,
            output_flag,
            pts: self.pending_pts.take(),
            last_indep_header: None,
            ref_lists: Vec::new(),
            slice_segments: 0,
            num_refs: st_before.len() + st_after.len() + lt_curr.len(),
            errored: false,
            state,
            store: CtxStore::default(),
            headers: Vec::new(),
            slice_addr_rs: sh.segment_address as i32,
            expected_hash: self.pending_hash.take(),
            scaling,
            tables,
        });
        self.first_in_sequence = false;
        Ok(())
    }

    /// C.5.2.3: the current picture is done — store, mark, bump.
    /// Take a dropped entry's buffer back for reuse, if this was the last
    /// handle to it. `Arc::into_inner` returns `None` while the output queue or
    /// another reference still holds the picture, which is exactly the test.
    /// Queue a dropped entry's picture for reuse.
    ///
    /// Taking the buffer here and now recovers **41%** of them: at the moment
    /// the DPB drops a reference the output queue usually still holds one, so
    /// `Arc::into_inner` returns `None` and the buffer is lost -- measured 351
    /// of 600 lost that way, and none to a full pool. The handle is therefore
    /// PARKED instead, and retried once the caller has taken and dropped the
    /// frame. Nothing here waits on the caller: a handle that is still shared
    /// on the next sweep simply stays parked.
    fn reclaim(&mut self, e: DpbEntry) {
        const PARK: usize = 16;
        if self.pic_parked.len() < PARK {
            self.pic_parked.push(e.pic);
        }
    }

    /// Drop every DPB entry that is neither referenced nor awaiting output,
    /// reclaiming its picture buffer.
    ///
    /// In place. This was `dpb.drain(..).partition(..)`, which allocated TWO
    /// fresh `Vec`s and memmoved every entry into one of them -- at both call
    /// sites, every picture -- to remove on average less than one entry.
    /// `memcpy_census.py` attributed six runtime-length `memmove` calls to it.
    ///
    /// `retain` cannot be used: its closure would have to call `reclaim`, which
    /// needs `&mut self` while `retain` holds the vector. So this compacts by
    /// hand -- kept entries keep their ORDER, which output order depends on --
    /// and then pops the discarded tail, whose order does not matter.
    fn purge_dpb(&mut self) {
        let mut w = 0;
        for i in 0..self.dpb.len() {
            if self.dpb[i].needed_for_output || self.dpb[i].mark != RefMark::Unused {
                self.dpb.swap(i, w);
                w += 1;
            }
        }
        while self.dpb.len() > w {
            // Cannot fail: the loop condition is `len > w >= 0`.
            let gone = self.dpb.pop().expect("len > w");
            self.reclaim(gone);
        }
    }

    /// Take back every parked buffer nobody else is holding any more.
    fn sweep_parked(&mut self) {
        const KEEP: usize = 6;
        let diag = pool_diag();
        let mut i = 0;
        while i < self.pic_parked.len() {
            if self.pic_pool.len() >= KEEP {
                if diag {
                    RECL_FULL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                break;
            }
            // `try_unwrap`, not `into_inner`: both consume the handle, but
            // `try_unwrap` hands it back in the `Err` arm, which is what lets a
            // still-shared picture stay parked for the next sweep.
            let a = self.pic_parked.swap_remove(i);
            match std::sync::Arc::try_unwrap(a) {
                Ok(p) => {
                    if diag {
                        RECL_OK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    self.pic_pool.push(p);
                }
                Err(a) => {
                    if diag {
                        RECL_SHARED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    self.pic_parked.push(a);
                    i += 1;
                }
            }
        }
    }

    /// Zero every coding tree block that did not decode.
    ///
    /// `Picture::reuse` hands back a buffer still holding the previous picture,
    /// so a block no slice reconstructed would otherwise show unrelated samples.
    /// Runs before the in-loop filters, which read across block boundaries, so
    /// what they see is byte-for-byte what the old whole-plane clear gave them.
    /// On a complete picture -- every conformant stream -- this is a scan of
    /// `ctb_w * ctb_h` bools and not one store.
    fn clear_uncovered(cur: &mut CurrentPicture) {
        let st = &cur.state;
        if st.ctb_done.iter().all(|&d| d) {
            return;
        }
        let ctb = 1usize << st.log2_ctb;
        let (ctb_w, ctb_h) = (st.ctb_w, st.ctb_h);
        let todo: Vec<usize> = (0..ctb_w * ctb_h).filter(|&i| !st.ctb_done[i]).collect();
        // 4:2:0 halves both axes, 4:2:2 only the horizontal, 4:4:4 neither.
        let (sw, sh) = match cur.pic.chroma_format_idc {
            1 => (2, 2),
            2 => (2, 1),
            _ => (1, 1),
        };
        for rs in todo {
            let (rx, ry) = (rs % ctb_w, rs / ctb_w);
            for (c, plane) in cur.pic.planes.iter_mut().enumerate() {
                if plane.width == 0 {
                    continue;
                }
                let (bw, bh) = if c == 0 { (ctb, ctb) } else { (ctb / sw, ctb / sh) };
                let (x0, y0) = (rx * bw, ry * bh);
                if x0 >= plane.width || y0 >= plane.height {
                    continue;
                }
                let w = (x0 + bw).min(plane.width) - x0;
                for y in y0..(y0 + bh).min(plane.height) {
                    let a = y * plane.stride + x0;
                    plane.data[a..a + w].fill(0);
                }
            }
        }
    }

    fn finish_picture(&mut self) {
        if self.threads > 1 && self.threaded.is_some() {
            self.finish_picture_threaded();
            return;
        }
        let Some(cur) = self.cur.take() else {
            return;
        };
        self.stats.pictures += 1;
        let (poc, output_flag, pts) = (cur.poc, cur.output_flag, cur.pts);
        let ord = cur.sps.ordering[cur.sps.max_sub_layers_minus1 as usize];
        let fin = finish_picture_work(cur, &mut self.filter_scratch, self.headers_only, self.verify_sei, self.trace);
        if let Some(ok) = fin.sei {
            self.stats.sei_checked += 1;
            if !ok {
                self.stats.sei_mismatch += 1;
            }
            self.sei_results.push((poc, ok));
        }
        if output_flag {
            for e in &mut self.dpb {
                if e.needed_for_output {
                    e.pic_latency += 1;
                }
            }
        }
        self.dpb.push(DpbEntry {
            pic: Arc::new(fin.picture),
            poc,
            mark: RefMark::ShortTerm,
            needed_for_output: output_flag,
            pic_latency: 0,
            pts,
            output_flag,
        });
        loop {
            let n_out = self.dpb.iter().filter(|e| e.needed_for_output).count();
            let latency_hit = ord.max_latency_increase_plus1 != 0
                && self
                    .dpb
                    .iter()
                    .any(|e| e.needed_for_output && e.pic_latency >= ord.max_num_reorder_pics + ord.max_latency_increase_plus1 - 1);
            if n_out > ord.max_num_reorder_pics as usize || latency_hit {
                self.bump();
            } else {
                break;
            }
        }
        // The maps are not shared with anything; keep them for the next picture.
        self.state_pool = Some(fin.state);
    }

    /// C.5.2.4 bumping: output the smallest-POC picture waiting for output.
    fn bump(&mut self) {
        let Some(i) = self.dpb.iter().enumerate().filter(|(_, e)| e.needed_for_output).min_by_key(|(_, e)| e.poc).map(|(i, _)| i) else {
            return;
        };
        let e = &mut self.dpb[i];
        e.needed_for_output = false;
        if self.trace {
            eprintln!("  output poc={}", e.poc);
        }
        let (_, _, w, h) = e.pic.crop;
        self.output.push_back(Frame {
            picture: e.pic.clone(),
            poc: e.poc,
            pts: e.pts,
            width: w,
            height: h,
        });
        if e.mark == RefMark::Unused {
            let gone = self.dpb.remove(i);
            self.reclaim(gone);
        }
    }

    /// Outputs every waiting picture in POC order and empties the DPB.
    fn flush_dpb_output(&mut self) {
        while self.dpb.iter().any(|e| e.needed_for_output) {
            self.bump();
        }
        for e in std::mem::take(&mut self.dpb) {
            self.reclaim(e);
        }
    }

    // ------------------------------------------------------------------
    // Frame-level threaded pipeline (`threads > 1`)
    // ------------------------------------------------------------------

    fn ensure_threaded(&mut self) -> &mut Threaded {
        let threads = self.threads.max(1);
        self.threaded.get_or_insert_with(|| Box::new(Threaded::new(threads)))
    }

    /// Charge a finished job's SEI/error to the decoder stats exactly once,
    /// and return its picture. Shared by every consumer: reference waits,
    /// output realization and the flush sweep.
    fn realize_handle(&mut self, h: &JobHandle) -> Arc<Picture> {
        let r = h.wait();
        if r.first {
            if let Some(ok) = r.sei {
                self.stats.sei_checked += 1;
                if !ok {
                    self.stats.sei_mismatch += 1;
                }
                if let Some(td) = self.threaded.as_mut() {
                    td.sei_pending.push((h.seq(), h.poc(), ok));
                }
            }
            if let Some(e) = &r.error {
                self.stats.errors += 1;
                if let Some(td) = self.threaded.as_mut() {
                    td.errors.push_back(e.clone());
                }
            }
        }
        r.picture
    }

    /// Make DPB entry `i` ready, waiting for its worker if necessary.
    fn materialize_dpb_index(&mut self, i: usize) -> Arc<Picture> {
        let cur = self.threaded.as_ref().expect("threaded").dpb[i].pic.clone();
        match cur {
            SlotPic::Ready(p) => p,
            SlotPic::Deferred(h) => {
                let pic = self.realize_handle(&h);
                self.threaded.as_mut().expect("threaded").dpb[i].pic = SlotPic::Ready(Arc::clone(&pic));
                pic
            }
        }
    }

    /// Wait for the reference pictures this slice's RPS names — and only
    /// those. An in-flight B picture that this slice does not reference is
    /// left running; that is what lets independent pictures overlap.
    fn materialize_refs_threaded(&mut self, sps: &Sps, sh: &SliceHeader, poc: i32) {
        let max_poc_lsb = 1i32 << sps.log2_max_poc_lsb;
        let (before, after, _foll, lt_curr, _lt_foll) = derive_rps(sps, sh, poc);
        let mut idxs: Vec<usize> = Vec::new();
        {
            let td = self.threaded.as_ref().expect("threaded");
            for p in before.iter().chain(after.iter()) {
                if let Some(i) = td.dpb.iter().position(|e| e.mark == RefMark::ShortTerm && e.poc == *p) {
                    idxs.push(i);
                }
            }
            for (p, msb_present) in &lt_curr {
                if let Some(i) = find_ref_slots(&td.dpb, *p, !*msb_present, max_poc_lsb) {
                    idxs.push(i);
                }
            }
        }
        idxs.sort_unstable();
        idxs.dedup();
        for i in idxs {
            if matches!(self.threaded.as_ref().expect("threaded").dpb[i].pic, SlotPic::Deferred(_)) {
                self.materialize_dpb_index(i);
            }
        }
    }

    #[allow(clippy::needless_pass_by_value)] // as `push_slice`: it owns its RBSP
    fn push_slice_threaded(&mut self, hdr: &NalHeader, rbsp: Rbsp) -> Result<()> {
        self.ensure_threaded();
        let mut r = BitReader::new(&rbsp.data);
        let first = r.peek_bits(1) == 1;
        if first {
            self.finish_picture();
            self.skipping_picture = false;
        } else if self.skipping_picture {
            return Ok(());
        }
        let lookup = |id: u8| match &self.cur {
            Some(c) if !first && id == c.pps.id => Some((&*c.sps, &*c.pps)),
            _ => self.lookup(id),
        };
        let prev = self.cur.as_ref().and_then(|c| c.last_indep_header.as_ref());
        let sh = parse_slice_header(&mut r, hdr, &lookup, prev)?;
        if first {
            self.start_picture_threaded(hdr, &sh)?;
            if self.skipping_picture {
                return Ok(());
            }
        } else if self.cur.is_none() {
            return Err(Error::invalid("slice without a first slice segment"));
        }
        {
            let cur = self.cur.as_ref().ok_or_else(|| Error::invalid("no current picture"))?;
            if sh.pps_id != cur.pps.id {
                return Err(Error::invalid("slice PPS differs within a picture"));
            }
        }
        // Reference lists for this slice (§8.3.4). Resolve only the pictures
        // this slice actually references, then build the lists against the
        // now-ready DPB slots.
        let (sps, poc) = {
            let cur = self.cur.as_ref().expect("current picture");
            (Arc::clone(&cur.sps), cur.poc)
        };
        let lists = if sh.slice_type.is_intra() {
            RefLists::default()
        } else {
            self.materialize_refs_threaded(&sps, &sh, poc);
            let td = self.threaded.as_ref().expect("threaded");
            build_ref_lists_slots(&td.dpb, &sh, &sps, poc)?
        };
        let cur = self.cur.as_mut().expect("current picture");
        cur.ref_lists.push(lists.clone());
        if !sh.dependent_slice_segment {
            cur.last_indep_header = Some(sh.clone());
            cur.slice_addr_rs = sh.segment_address as i32;
        }
        cur.slice_segments += 1;
        self.stats.slices += 1;
        if self.trace {
            eprintln!(
                "  slice addr={} dep={} type={:?} qp={} sao={}{} dbk_off={} beta={} tc={} lf_slices={} entry={} tiles={} wpp={} dqp={} tqb={}",
                sh.segment_address,
                sh.dependent_slice_segment as u8,
                sh.slice_type,
                sh.slice_qp,
                sh.sao_luma as u8,
                sh.sao_chroma as u8,
                sh.deblocking_filter_disabled as u8,
                sh.beta_offset_div2,
                sh.tc_offset_div2,
                sh.loop_filter_across_slices_enabled as u8,
                sh.entry_point_offsets.len(),
                cur.pps.tiles_enabled as u8,
                cur.pps.entropy_coding_sync_enabled as u8,
                cur.pps.cu_qp_delta_enabled as u8,
                cur.pps.transquant_bypass_enabled as u8
            );
        }
        if self.headers_only {
            return Ok(());
        }
        let slice_idx = cur.headers.len() as u16;
        cur.headers.push(sh.clone());
        let slice_addr_rs = cur.slice_addr_rs;
        let work = SliceWork {
            sh,
            rbsp,
            refs: lists,
            slice_addr_rs,
            slice_idx,
        };
        self.threaded.as_mut().expect("threaded").slices.push(work);
        Ok(())
    }

    /// [`Decoder::start_picture`] for the threaded pipeline. The picture
    /// bookkeeping is identical; the DPB lives in `Threaded` and its entries
    /// may hold an in-flight job. Nothing here waits for pixels: reference
    /// waits happen in `push_slice_threaded` when a slice's RPS names them.
    fn start_picture_threaded(&mut self, hdr: &NalHeader, sh: &SliceHeader) -> Result<()> {
        let pps = self.pps[sh.pps_id as usize].clone().ok_or_else(|| Error::invalid("PPS"))?;
        let sps = self.sps[pps.sps_id as usize].clone().ok_or_else(|| Error::invalid("SPS"))?;
        let nt = hdr.nal_type;

        if nt.is_irap() {
            self.no_rasl_output_flag = nt.is_idr() || nt.is_bla() || self.first_in_sequence;
        }
        if nt.is_rasl() && self.no_rasl_output_flag {
            self.skipping_picture = true;
            self.stats.skipped_rasl += 1;
            return Ok(());
        }
        if !nt.is_irap() && self.first_in_sequence {
            self.skipping_picture = true;
            return Ok(());
        }

        check_scope(&sps, &pps)?;
        if u64::from(sps.width) * u64::from(sps.height) > self.max_luma_samples {
            return Err(Error::unsupported(format!("{}x{} picture exceeds max_luma_samples ({})", sps.width, sps.height, self.max_luma_samples)));
        }
        let sps_changed = self.active_sps_id != Some(sps.id)
            || self
                .threaded
                .as_ref()
                .expect("threaded")
                .dpb
                .iter()
                .any(|e| e.pic_w != sps.width as usize || e.pic_h != sps.height as usize);
        if nt.is_irap() && self.no_rasl_output_flag {
            self.active_sps_id = Some(sps.id);
        } else if self.active_sps_id != Some(sps.id) {
            return Err(Error::invalid("SPS changed outside an IRAP"));
        }
        let tiles = Arc::new(TileLayout::new(&sps, &pps)?);

        // POC (§8.3.1).
        let max_poc_lsb = 1i32 << sps.log2_max_poc_lsb;
        let poc_msb = if nt.is_irap() && self.no_rasl_output_flag {
            0
        } else {
            let prev_lsb = self.prev_tid0_poc & (max_poc_lsb - 1);
            let prev_msb = self.prev_tid0_poc - prev_lsb;
            let lsb = sh.poc_lsb as i32;
            if lsb < prev_lsb && prev_lsb - lsb >= max_poc_lsb / 2 {
                prev_msb + max_poc_lsb
            } else if lsb > prev_lsb && lsb - prev_lsb > max_poc_lsb / 2 {
                prev_msb - max_poc_lsb
            } else {
                prev_msb
            }
        };
        let poc = poc_msb + sh.poc_lsb as i32;
        if hdr.temporal_id == 0 && !nt.is_rasl() && !nt.is_radl() && !nt.is_sub_layer_non_ref() {
            self.prev_tid0_poc = poc;
        }

        // RPS marking (§8.3.2).
        let (st_before, st_after, st_foll, lt_curr, lt_foll) = derive_rps(&sps, sh, poc);
        {
            let td = self.threaded.as_mut().expect("threaded");
            if nt.is_idr() {
                for e in &mut td.dpb {
                    e.mark = RefMark::Unused;
                }
            } else {
                let mut keep = vec![RefMark::Unused; td.dpb.len()];
                for (p, msb_present) in lt_curr.iter().chain(lt_foll.iter()) {
                    if let Some(i) = find_ref_slots(&td.dpb, *p, !*msb_present, max_poc_lsb) {
                        keep[i] = RefMark::LongTerm;
                    }
                }
                for p in st_before.iter().chain(st_after.iter()).chain(st_foll.iter()) {
                    if let Some(i) = td.dpb.iter().position(|e| e.mark == RefMark::ShortTerm && e.poc == *p) {
                        if keep[i] == RefMark::Unused {
                            keep[i] = RefMark::ShortTerm;
                        }
                    }
                }
                for (e, k) in td.dpb.iter_mut().zip(keep) {
                    e.mark = k;
                }
                let mut missing: Vec<(i32, bool)> = Vec::new();
                for p in st_before.iter().chain(st_after.iter()) {
                    if !td.dpb.iter().any(|e| e.mark == RefMark::ShortTerm && e.poc == *p) {
                        missing.push((*p, false));
                    }
                }
                for (p, msb_present) in &lt_curr {
                    if find_ref_slots(&td.dpb, *p, !*msb_present, max_poc_lsb).is_none() {
                        missing.push((*p, true));
                    }
                }
                for (p, lt) in missing {
                    let pic = generate_picture(&sps, p);
                    td.dpb.push(DpbSlot {
                        pic: SlotPic::Ready(Arc::new(pic)),
                        poc: p,
                        mark: if lt { RefMark::LongTerm } else { RefMark::ShortTerm },
                        needed_for_output: false,
                        pic_latency: 0,
                        pts: None,
                        output_flag: false,
                        pic_w: sps.width as usize,
                        pic_h: sps.height as usize,
                        out_w: 0,
                        out_h: 0,
                    });
                    self.stats.generated_refs += 1;
                }
            }
        }

        // C.5.2.2: output and removal before the current picture.
        let highest_tid = sps.max_sub_layers_minus1 as usize;
        let ord = sps.ordering[highest_tid];
        if nt.is_irap() && self.no_rasl_output_flag && self.stats.pictures > 0 {
            let _ = sps_changed;
            let no_output_of_prior_pics = nt.is_cra() || sh.no_output_of_prior_pics;
            if no_output_of_prior_pics {
                let gone = std::mem::take(&mut self.threaded.as_mut().expect("threaded").dpb);
                for e in gone {
                    self.reclaim_slot(e);
                }
            } else {
                self.flush_dpb_output_threaded();
            }
        } else {
            self.purge_dpb_threaded();
            loop {
                let (n_out, latency_hit, full) = {
                    let td = self.threaded.as_ref().expect("threaded");
                    let n_out = td.dpb.iter().filter(|e| e.needed_for_output).count();
                    let latency_hit = ord.max_latency_increase_plus1 != 0
                        && td
                            .dpb
                            .iter()
                            .any(|e| e.needed_for_output && e.pic_latency >= ord.max_num_reorder_pics + ord.max_latency_increase_plus1 - 1);
                    let full = td.dpb.len() > ord.max_dec_pic_buffering_minus1 as usize;
                    (n_out, latency_hit, full)
                };
                if n_out > ord.max_num_reorder_pics as usize || latency_hit || (full && n_out > 0) {
                    self.bump_threaded();
                } else {
                    break;
                }
            }
            // A full DPB with nothing left to output: drop unreferenced pictures.
            if self.threaded.as_ref().expect("threaded").dpb.len() > ord.max_dec_pic_buffering_minus1 as usize {
                self.purge_dpb_threaded();
            }
        }

        let output_flag = if nt.is_rasl() && self.no_rasl_output_flag { false } else { sh.pic_output_flag };
        if self.trace {
            eprintln!(
                "pic {:?} tid={} poc={} lsb={} out={} norasl={} noprior={} dpb={} refs={}",
                nt,
                hdr.temporal_id,
                poc,
                sh.poc_lsb,
                output_flag,
                self.no_rasl_output_flag,
                sh.no_output_of_prior_pics,
                self.threaded.as_ref().expect("threaded").dpb.len(),
                st_before.len() + st_after.len() + lt_curr.len()
            );
        }
        crate::prof_scope!(crate::prof::Stage::Dpb);
        self.sweep_parked();
        let mut pic = {
            crate::prof_scope!(crate::prof::Stage::PicAlloc);
            let (w, h) = (sps.width as usize, sps.height as usize);
            #[allow(clippy::manual_filter)]
            let recycled = self.pic_pool.pop().and_then(|mut p| {
                if p.reuse(w, h, sps.chroma_format_idc, sps.bit_depth_luma, sps.bit_depth_chroma) {
                    Some(p)
                } else {
                    None
                }
            });
            if pool_diag() {
                use std::sync::atomic::Ordering;
                if recycled.is_some() {
                    POOL_HIT.fetch_add(1, Ordering::Relaxed)
                } else {
                    POOL_MISS.fetch_add(1, Ordering::Relaxed)
                };
            }
            match recycled {
                Some(p) => p,
                None => Picture::new(w, h, sps.chroma_format_idc, sps.bit_depth_luma, sps.bit_depth_chroma),
            }
        };
        let (ow, oh) = sps.output_size();
        pic.crop = (
            (sps.sub_width_c as u32 * sps.conf_win[0]) as usize,
            (sps.sub_height_c as u32 * sps.conf_win[2]) as usize,
            ow as usize,
            oh as usize,
        );
        pic.poc = poc;
        if !self.seq_tables.as_ref().is_some_and(|t| t.matches(&sps, &tiles)) {
            self.seq_tables = Some(Arc::new(crate::pic::SeqTables::build(&sps, &tiles)));
        }
        let tables = Arc::clone(self.seq_tables.as_ref().expect("just built"));
        let state = {
            let popped = self.threaded.as_ref().expect("threaded").state_free.lock().unwrap_or_else(std::sync::PoisonError::into_inner).pop();
            match popped {
                Some(mut st) => {
                    if st.reuse(&sps, &tables) {
                        st
                    } else {
                        PicState::with_tables(&sps, &tables)
                    }
                }
                None => PicState::with_tables(&sps, &tables),
            }
        };
        let scaling = if sps.scaling_list_enabled {
            pps.scaling_list.as_ref().or(sps.scaling_list.as_ref()).map(ScalingFactors::new)
        } else {
            None
        };
        self.cur = Some(CurrentPicture {
            pic,
            poc,
            sps,
            pps,
            tiles,
            nal_type: nt,
            temporal_id: hdr.temporal_id,
            output_flag,
            pts: self.pending_pts.take(),
            last_indep_header: None,
            ref_lists: Vec::new(),
            slice_segments: 0,
            num_refs: st_before.len() + st_after.len() + lt_curr.len(),
            errored: false,
            state,
            store: CtxStore::default(),
            headers: Vec::new(),
            slice_addr_rs: sh.segment_address as i32,
            expected_hash: self.pending_hash.take(),
            scaling,
            tables,
        });
        self.threaded.as_mut().expect("threaded").slices.clear();
        self.first_in_sequence = false;
        Ok(())
    }

    /// [`Decoder::finish_picture`] for the threaded pipeline: hand the
    /// collected slices to a worker and do only the DPB half. Output/ref
    /// decisions use slot metadata, so they never wait for pixels.
    fn finish_picture_threaded(&mut self) {
        let Some(cur) = self.cur.take() else {
            return;
        };
        self.stats.pictures += 1;
        let (poc, output_flag, pts) = (cur.poc, cur.output_flag, cur.pts);
        let (pic_w, pic_h) = (cur.pic.width(), cur.pic.height());
        let (_, _, out_w, out_h) = cur.pic.crop;
        let ord = cur.sps.ordering[cur.sps.max_sub_layers_minus1 as usize];
        let slices = std::mem::take(&mut self.threaded.as_mut().expect("threaded").slices);
        let state_free = Arc::clone(&self.threaded.as_ref().expect("threaded").state_free);
        let row = if self.threads > 1 {
            Some(crate::ctu::row_parallel::RowRuntime {
                gate: self.threaded.as_ref().expect("threaded").pool.helpers(),
                bufs: Arc::clone(&self.row_bufs),
                threads: self.threads.max(1),
            })
        } else {
            None
        };
        let work = PictureWork {
            cur,
            slices,
            headers_only: self.headers_only,
            verify_sei: self.verify_sei,
            trace: self.trace,
            ablate: self.ablate,
            row,
            state_free,
        };
        let old_deferred = {
            let td = self.threaded.as_mut().expect("threaded");
            let seq = td.seq;
            td.seq += 1;
            let job = JobHandle::new(work, seq, poc, &mut td.jobs);
            if output_flag {
                for e in &mut td.dpb {
                    if e.needed_for_output {
                        e.pic_latency += 1;
                    }
                }
            }
            td.dpb.push(DpbSlot {
                pic: SlotPic::Deferred(job.clone()),
                poc,
                mark: RefMark::ShortTerm,
                needed_for_output: output_flag,
                pic_latency: 0,
                pts,
                output_flag,
                pic_w,
                pic_h,
                out_w,
                out_h,
            });
            // A second deferred picture means independent work exists: send
            // the older one to the pool so both can overlap.
            td.deferred.replace(job)
        };
        if let Some(old) = old_deferred {
            let td = self.threaded.as_ref().expect("threaded");
            old.submit(&td.pool);
        }
        loop {
            let (n_out, latency_hit) = {
                let td = self.threaded.as_ref().expect("threaded");
                let n_out = td.dpb.iter().filter(|e| e.needed_for_output).count();
                let latency_hit = ord.max_latency_increase_plus1 != 0
                    && td
                        .dpb
                        .iter()
                        .any(|e| e.needed_for_output && e.pic_latency >= ord.max_num_reorder_pics + ord.max_latency_increase_plus1 - 1);
                (n_out, latency_hit)
            };
            if n_out > ord.max_num_reorder_pics as usize || latency_hit {
                self.bump_threaded();
            } else {
                break;
            }
        }
    }

    /// [`Decoder::bump`] over the threaded DPB. Moves the slot's handle into
    /// the output queue without waiting: `next_frame` realizes it.
    fn bump_threaded(&mut self) {
        let Some(i) = self
            .threaded
            .as_ref()
            .expect("threaded")
            .dpb
            .iter()
            .enumerate()
            .filter(|(_, e)| e.needed_for_output)
            .min_by_key(|(_, e)| e.poc)
            .map(|(i, _)| i)
        else {
            return;
        };
        let gone = {
            let td = self.threaded.as_mut().expect("threaded");
            let e = &mut td.dpb[i];
            e.needed_for_output = false;
            if self.trace {
                eprintln!("  output poc={}", e.poc);
            }
            let slot = OutputSlot {
                pic: e.pic.clone(),
                poc: e.poc,
                pts: e.pts,
                width: e.out_w,
                height: e.out_h,
            };
            td.output.push_back(slot);
            if e.mark == RefMark::Unused {
                Some(td.dpb.remove(i))
            } else {
                None
            }
        };
        if let Some(gone) = gone {
            self.reclaim_slot(gone);
        }
    }

    fn reclaim_slot(&mut self, slot: DpbSlot) {
        const PARK: usize = 16;
        match slot.pic {
            SlotPic::Ready(pic) => {
                if self.pic_parked.len() < PARK {
                    self.pic_parked.push(pic);
                }
            }
            SlotPic::Deferred(h) => {
                // Never block here: `bump` may drop an unreferenced picture
                // that is still in flight (the output queue holds its own
                // handle, realized by `next_frame`). Only a picture that is
                // never output needs to be kept for the flush sweep to charge
                // its SEI/error stats; its pixels are dropped when the job ends.
                if !slot.output_flag {
                    if let Some(td) = self.threaded.as_mut() {
                        td.detached.push(h);
                    }
                }
            }
        }
    }

    fn purge_dpb_threaded(&mut self) {
        let mut w = 0;
        {
            let td = self.threaded.as_mut().expect("threaded");
            for i in 0..td.dpb.len() {
                if td.dpb[i].needed_for_output || td.dpb[i].mark != RefMark::Unused {
                    td.dpb.swap(i, w);
                    w += 1;
                }
            }
        }
        let mut gone = Vec::new();
        {
            let td = self.threaded.as_mut().expect("threaded");
            while td.dpb.len() > w {
                if let Some(e) = td.dpb.pop() {
                    gone.push(e);
                }
            }
        }
        for e in gone {
            self.reclaim_slot(e);
        }
    }

    fn flush_dpb_output_threaded(&mut self) {
        loop {
            let any = self.threaded.as_ref().expect("threaded").dpb.iter().any(|e| e.needed_for_output);
            if !any {
                break;
            }
            self.bump_threaded();
        }
        let gone = std::mem::take(&mut self.threaded.as_mut().expect("threaded").dpb);
        for e in gone {
            self.reclaim_slot(e);
        }
    }

    fn next_frame_threaded(&mut self) -> Result<Frame> {
        // Do not block on a picture that is still decoding: `Again` means
        // "feed more input", and a caller that drains after every NAL must
        // keep the main thread free to submit the next frame. `flush` waits
        // for every worker, so the end-of-stream drain is always immediate.
        let (ready, to_submit) = {
            let td = self.threaded.as_ref().expect("threaded");
            let mut submit = None;
            let ready = td.output.front().map(|o| match &o.pic {
                SlotPic::Ready(_) => true,
                SlotPic::Deferred(h) => {
                    if h.is_done() {
                        true
                    } else {
                        if !h.is_started() {
                            submit = Some(h.clone());
                        }
                        false
                    }
                }
            });
            (ready, submit)
        };
        if let Some(h) = to_submit {
            let td = self.threaded.as_ref().expect("threaded");
            h.submit(&td.pool);
        }
        match ready {
            None => {
                if let Some(e) = self.take_error() {
                    return Err(e);
                }
                return Err(Error::Again);
            }
            Some(false) => return Err(Error::Again),
            Some(true) => {}
        }
        let slot = self.threaded.as_mut().expect("threaded").output.pop_front().expect("front exists");
        let picture = match slot.pic {
            SlotPic::Ready(p) => p,
            SlotPic::Deferred(h) => self.realize_handle(&h),
        };
        Ok(Frame {
            picture,
            poc: slot.poc,
            pts: slot.pts,
            width: slot.width,
            height: slot.height,
        })
    }

    fn flush_threaded(&mut self) {
        self.finish_picture_threaded();
        self.flush_dpb_output_threaded();
        // Dispatch the last deferred picture (if any) so it runs alongside the
        // remaining workers rather than serially after them.
        let deferred = self.threaded.as_mut().expect("threaded").deferred.take();
        if let Some(h) = deferred {
            if !h.is_done() && !h.is_started() {
                let td = self.threaded.as_ref().expect("threaded");
                h.submit(&td.pool);
            }
        }
        // Wait for every worker so stats are final and no picture is still
        // being written when the caller reads the output.
        self.threaded.as_ref().expect("threaded").pool.wait_idle();
        let jobs: Vec<Weak<parallel::Job>> = std::mem::take(&mut self.threaded.as_mut().expect("threaded").jobs);
        for w in jobs {
            if let Some(job) = w.upgrade() {
                let h = JobHandle::from_arc(job);
                let _ = self.realize_handle(&h);
            }
        }
        let detached = std::mem::take(&mut self.threaded.as_mut().expect("threaded").detached);
        for h in detached {
            let _ = self.realize_handle(&h);
        }
        // Realize every output slot now so `next_frame` never blocks after a
        // flush and every SEI/error is already charged.
        loop {
            let mut pending: Vec<(usize, JobHandle)> = Vec::new();
            {
                let td = self.threaded.as_ref().expect("threaded");
                for (i, o) in td.output.iter().enumerate() {
                    if let SlotPic::Deferred(h) = &o.pic {
                        pending.push((i, h.clone()));
                    }
                }
            }
            if pending.is_empty() {
                break;
            }
            for (i, h) in pending {
                let pic = self.realize_handle(&h);
                self.threaded.as_mut().expect("threaded").output[i].pic = SlotPic::Ready(pic);
            }
        }
        let td = self.threaded.as_mut().expect("threaded");
        td.sei_pending.sort_by_key(|x| x.0);
        let pending = std::mem::take(&mut td.sei_pending);
        for (_, poc, ok) in pending {
            self.sei_results.push((poc, ok));
        }
        self.first_in_sequence = true;
    }

    /// The DPB contents (for tests and the harness).
    ///
    /// This is the sequential decoder's DPB view. With `threads > 1` the DPB
    /// lives in the threaded scheduler (entries may refer to in-flight
    /// pictures) and this returns an empty slice; the decoded output and
    /// `stats` are the supported surface in that mode.
    pub fn dpb(&self) -> &[DpbEntry] {
        &self.dpb
    }
}

/// The picture-level work of `Decoder::finish_picture` that does not touch
/// the DPB: uncovered-block clearing, the in-loop filters, the 16×16 motion
/// field and the optional SEI hash check.
///
/// Shared by the sequential path and the worker threads so the two can never
/// drift: the threaded decoder runs exactly this function on each worker and
/// only the DPB bookkeeping stays on the main thread.
pub(crate) struct FinishedWork {
    pub picture: Picture,
    /// The per-4x4 maps, handed back so the main thread can recycle them.
    pub state: PicState,
    /// `Some(hash_ok)` when `verify_sei` was set and the picture carried a hash.
    pub sei: Option<bool>,
}

pub(crate) fn finish_picture_work(mut cur: CurrentPicture, scratch: &mut FilterScratch, headers_only: bool, verify_sei: bool, trace: bool) -> FinishedWork {
    let poc = cur.poc;
    Decoder::clear_uncovered(&mut cur);
    if !headers_only {
        crate::filters::apply_in_loop_filters(&mut cur, scratch);
        // Compress the motion field to 16×16 for later TMVP (§8.5.3.2.9).
        let st = &cur.state;
        let w16 = st.width.div_ceil(16);
        let h16 = st.height.div_ceil(16);
        // Straight into the picture's own vector: a pooled picture still
        // has this capacity from last time, so the per-picture
        // `Vec::with_capacity` was an allocation the buffer already had.
        cur.pic.motion16.clear();
        cur.pic.motion16.reserve(w16 * h16);
        for y in 0..h16 {
            for x in 0..w16 {
                cur.pic.motion16.push(st.motion[st.idx4(x * 16, y * 16)]);
            }
        }
        cur.pic.motion16_w = w16;
    }
    let mut sei_result = None;
    if verify_sei {
        if let Some(h) = &cur.expected_hash {
            let bad = sei::mismatched_planes(h, &cur.pic);
            let ok = bad.is_empty();
            if !ok && trace {
                eprintln!("  SEI hash mismatch poc={poc} planes={bad:?}");
            }
            sei_result = Some(ok);
        }
    }
    FinishedWork {
        picture: cur.pic,
        state: cur.state,
        sei: sei_result,
    }
}

/// Decode one slice segment into the current picture. Shared by the
/// sequential `push_slice` and the worker threads (`parallel::run_picture`).
///
/// `slice_addr_rs` and `slice_idx` are captured by the caller after the
/// header-state updates; the slice decoder's `R` instantiation is chosen
/// here from the activated SPS/PPS, exactly as before.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_slice_work(
    cur: &mut CurrentPicture,
    sh: &SliceHeader,
    rbsp: &Rbsp,
    refs: &RefLists,
    ablate: Ablate,
    slice_addr_rs: i32,
    slice_idx: u16,
    row: Option<&crate::ctu::row_parallel::RowRuntime>,
) -> Result<()> {
    if let Some(runtime) = row {
        if crate::ctu::row_parallel::try_decode_parallel(cur, sh, rbsp, refs, ablate, slice_addr_rs, slice_idx, runtime).is_some() {
            return Ok(());
        }
    }
    let poc = cur.poc;
    // The slice decoder's `R` instantiation: any rule beyond version 1
    // (4:2:2 / 4:4:4, or a range-extension tool the slice decoder reads).
    let (sps, pps) = (&cur.sps, &cur.pps);
    let range = sps.chroma_array_type >= 2
        || sps.rext != crate::ps::SpsRangeExt::default()
        || pps.cross_component_prediction_enabled
        || pps.chroma_qp_offset_list_enabled
        || pps.log2_sao_offset_scale_luma != 0
        || pps.log2_sao_offset_scale_chroma != 0;
    let inputs = SliceInputs {
        sps: &cur.sps,
        pps: &cur.pps,
        sh,
        tiles: &cur.tiles,
        pic: &mut cur.pic,
        st: &mut cur.state,
        store: &mut cur.store,
        rbsp,
        scaling: cur.scaling.as_ref(),
        refs,
        poc,
        ablate,
        slice_addr_rs,
        slice_idx,
    };
    if range {
        SliceDecoder::<true>::new(inputs).and_then(super::ctu::SliceDecoder::decode)
    } else {
        SliceDecoder::<false>::new(inputs).and_then(super::ctu::SliceDecoder::decode)
    }
}

/// Scope: Main / Main 10 / Main Still Picture and the format range
/// extensions (`general_profile_idc` 4, and the high-throughput 4:4:4 profile
/// 5) -- 4:0:0, 4:2:0, 4:2:2 and 4:4:4 at 8 to 12 bits.
///
/// Every `RExt` coding tool is switched on by its own flag in
/// `sps_range_extension()` / `pps_range_extension()`, so a stream is decided
/// tool by tool: the ones implemented are admitted and each one that is not
/// is refused BY NAME, never misdecoded. (A range-extensions stream whose SPS
/// and PPS carry no extension decodes by the version-1 process plus the
/// chroma-format rules; HEIF writers label still images "Main Intra" or
/// "Main 4:2:2 10 Intra" this way.)
///
/// 4:0:0 drops every chroma syntax element and stage (`ChromaArrayType` 0).
/// 4:2:2 and 4:4:4 add the chroma-format rules of §6.2, §7.3.8.8/10 (two
/// chroma cbfs and blocks per transform unit in 4:2:2, chroma at 4x4 and a
/// chroma mode per `NxN` partition in 4:4:4), §8.4.3 (Table 8-3), §8.6.1
/// (`QpC` = Min(qPi, 51)), and the chroma deblocking and SAO geometry.
fn check_scope(sps: &Sps, pps: &Pps) -> Result<()> {
    let prof = sps.ptl.profile();
    if !matches!(prof, 0 | PROFILE_MAIN | PROFILE_MAIN10 | PROFILE_MAIN_STILL | PROFILE_REXT | PROFILE_HIGH_THROUGHPUT) {
        return Err(Error::unsupported(format!(
            "general_profile_idc {prof} (only Main / Main 10 / Main Still Picture and the range-extensions profiles)"
        )));
    }
    if sps.separate_colour_plane_flag {
        return Err(Error::unsupported("separate_colour_plane_flag (4:4:4 coded as three colour planes)"));
    }
    // A monochrome stream still codes `bit_depth_chroma_minus8`, but no
    // process reads it, so only a stream with chroma is held to it. Above 12
    // bits the 16-bit intermediates of §8.5.3.3.3 and §8.6.4 no longer hold
    // (that is what `extended_precision_processing_flag` is for).
    if sps.bit_depth_luma > 12 || (sps.chroma_format_idc != 0 && sps.bit_depth_chroma > 12) {
        return Err(Error::unsupported(format!("bit depth {}/{} (max 12)", sps.bit_depth_luma, sps.bit_depth_chroma)));
    }
    if sps.multilayer_extension || sps.ext_3d || sps.scc_extension {
        return Err(Error::unsupported("SPS extensions (SHVC/3D/SCC)"));
    }
    if pps.multilayer_extension || pps.ext_3d || pps.scc_extension {
        return Err(Error::unsupported("PPS extensions (SHVC/3D/SCC)"));
    }
    if let Some(tool) = unsupported_rext_tool(sps, pps) {
        return Err(Error::unsupported(format!("range-extension tool {tool}")));
    }
    let max_sao_scale = |bd: u8| bd.saturating_sub(10);
    if pps.log2_sao_offset_scale_luma > max_sao_scale(sps.bit_depth_luma) || pps.log2_sao_offset_scale_chroma > max_sao_scale(sps.bit_depth_chroma) {
        return Err(Error::invalid("log2_sao_offset_scale_luma/chroma"));
    }
    if pps.sps_id != sps.id {
        return Err(Error::invalid("PPS/SPS id mismatch"));
    }
    // Level 6.2 (Table A.8): MaxLumaPs = 35 651 584, each dimension ≤ sqrt(8·MaxLumaPs).
    if sps.width > 16888 || sps.height > 16888 || sps.width as u64 * sps.height as u64 > 35_651_584 {
        return Err(Error::unsupported("picture larger than level 6.2"));
    }
    Ok(())
}

/// Diagnostic environment switches, read once instead of per picture.
/// `RH265_POOL` was queried in `start_picture`, `sweep_parked` and the
/// threaded allocator; with several decoders or several worker threads a
/// `getenv` per picture is both overhead and a shared lock.
#[inline]
fn pool_diag() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var_os("RH265_POOL").is_some())
}

#[inline]
fn seqcheck() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var_os("RH265_SEQCHECK").is_some())
}

/// The first range-extension tool the stream switches on that this decoder
/// does not implement, by its syntax-element name.
fn unsupported_rext_tool(sps: &Sps, pps: &Pps) -> Option<&'static str> {
    let r = &sps.rext;
    // Implemented: transform_skip_rotation / transform_skip_context,
    // implicit and explicit RDPCM, intra_smoothing_disabled,
    // high_precision_offsets, persistent_rice_adaptation, larger transform
    // skip, cross-component prediction, the chroma QP offset lists and the
    // SAO offset scale. Refused: the two tools for > 12-bit / high-throughput
    // coding, which FFmpeg does not implement either and no HEIF writer uses.
    let _ = pps;
    let refused = [
        (r.extended_precision_processing, "extended_precision_processing_flag"),
        (r.cabac_bypass_alignment, "cabac_bypass_alignment_enabled_flag"),
    ];
    refused.iter().find(|(on, _)| *on).map(|(_, name)| *name)
}

/// §8.3.2 (8-5): the five POC lists. Long-term entries carry their
/// `delta_poc_msb_present_flag` (false = match on LSB only).
#[allow(clippy::type_complexity)]
fn derive_rps(sps: &Sps, sh: &SliceHeader, poc: i32) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<(i32, bool)>, Vec<(i32, bool)>) {
    let mut before = Vec::new();
    let mut after = Vec::new();
    let mut foll = Vec::new();
    for &(d, used) in &sh.st_rps.neg {
        if used {
            before.push(poc + d);
        } else {
            foll.push(poc + d);
        }
    }
    for &(d, used) in &sh.st_rps.pos {
        if used {
            after.push(poc + d);
        } else {
            foll.push(poc + d);
        }
    }
    let max_poc_lsb = 1i32 << sps.log2_max_poc_lsb;
    let mut lt_curr = Vec::new();
    let mut lt_foll = Vec::new();
    for lt in &sh.long_term {
        let mut p = lt.poc_lsb as i32;
        if lt.delta_poc_msb_present {
            p += poc - lt.delta_poc_msb_cycle as i32 * max_poc_lsb - (poc & (max_poc_lsb - 1));
        }
        if lt.used_by_curr_pic {
            lt_curr.push((p, lt.delta_poc_msb_present));
        } else {
            lt_foll.push((p, lt.delta_poc_msb_present));
        }
    }
    (before, after, foll, lt_curr, lt_foll)
}

/// Finds a reference picture by POC (full or LSB-only) among pictures that
/// are marked as used for reference.
fn find_ref(dpb: &[DpbEntry], poc: i32, lsb_only: bool, max_poc_lsb: i32) -> Option<usize> {
    let m = max_poc_lsb - 1;
    // Prefer an exact match; long-term marking may already apply.
    dpb.iter().position(|e| e.mark != RefMark::Unused && if lsb_only { e.poc & m == poc & m } else { e.poc == poc })
}

/// §8.3.3.2: an unavailable reference picture — mid-grey, not for output.
fn generate_picture(sps: &Sps, poc: i32) -> Picture {
    let mut pic = Picture::new(sps.width as usize, sps.height as usize, sps.chroma_format_idc, sps.bit_depth_luma, sps.bit_depth_chroma);
    let vl = 1u16 << (sps.bit_depth_luma - 1);
    let vc = 1u16 << (sps.bit_depth_chroma - 1);
    pic.planes[0].data.fill(vl);
    pic.planes[1].data.fill(vc);
    pic.planes[2].data.fill(vc);
    pic.poc = poc;
    pic
}

/// §8.3.4: RefPicList0/1 for a P/B slice.
fn build_ref_lists(dpb: &[DpbEntry], sh: &SliceHeader, cur: &CurrentPicture) -> Result<RefLists> {
    let sps = &cur.sps;
    let (before, after, _foll, lt_curr, _lt_foll) = derive_rps(sps, sh, cur.poc);
    let max_poc_lsb = 1i32 << sps.log2_max_poc_lsb;
    let st = |p: i32| -> Result<RefPic> {
        dpb.iter()
            .find(|e| e.mark == RefMark::ShortTerm && e.poc == p)
            .map(|e| RefPic {
                pic: e.pic.clone(),
                poc: e.poc,
                is_long_term: false,
            })
            .ok_or_else(|| Error::invalid(format!("missing short-term reference POC {p}")))
    };
    let lt = |(p, msb): (i32, bool)| -> Result<RefPic> {
        find_ref(dpb, p, !msb, max_poc_lsb)
            .map(|i| RefPic {
                pic: dpb[i].pic.clone(),
                poc: dpb[i].poc,
                is_long_term: true,
            })
            .ok_or_else(|| Error::invalid(format!("missing long-term reference POC {p}")))
    };
    let total = sh.num_pic_total_curr as usize;
    if total == 0 {
        return Err(Error::invalid("no reference pictures for a P/B slice"));
    }
    let mut temp0: Vec<RefPic> = Vec::new();
    let n0 = (sh.num_ref_idx_l0_active as usize).max(total);
    while temp0.len() < n0 {
        for &p in &before {
            if temp0.len() < n0 {
                temp0.push(st(p)?);
            }
        }
        for &p in &after {
            if temp0.len() < n0 {
                temp0.push(st(p)?);
            }
        }
        for &p in &lt_curr {
            if temp0.len() < n0 {
                temp0.push(lt(p)?);
            }
        }
    }
    let pick = |temp: &[RefPic], modif: &Option<Vec<u32>>, n: usize| -> Result<Vec<RefPic>> {
        (0..n)
            .map(|i| {
                let idx = match modif {
                    Some(l) => l[i] as usize,
                    None => i,
                };
                temp.get(idx).cloned().ok_or_else(|| Error::invalid("list_entry out of range"))
            })
            .collect()
    };
    let l0 = pick(&temp0, &sh.ref_pic_list_modification_l0, sh.num_ref_idx_l0_active as usize)?;
    let mut l1 = Vec::new();
    if sh.slice_type.is_b() {
        let n1 = (sh.num_ref_idx_l1_active as usize).max(total);
        let mut temp1: Vec<RefPic> = Vec::new();
        while temp1.len() < n1 {
            for &p in &after {
                if temp1.len() < n1 {
                    temp1.push(st(p)?);
                }
            }
            for &p in &before {
                if temp1.len() < n1 {
                    temp1.push(st(p)?);
                }
            }
            for &p in &lt_curr {
                if temp1.len() < n1 {
                    temp1.push(lt(p)?);
                }
            }
        }
        l1 = pick(&temp1, &sh.ref_pic_list_modification_l1, sh.num_ref_idx_l1_active as usize)?;
    }
    Ok(RefLists { l0, l1 })
}

impl DpbSlot {
    /// The picture, for callers that have already materialized this slot.
    fn ready_pic(&self) -> &Arc<Picture> {
        match &self.pic {
            SlotPic::Ready(p) => p,
            SlotPic::Deferred(_) => panic!("reference picture used before its job was materialized"),
        }
    }
}

/// `find_ref` over the threaded DPB's slots.
fn find_ref_slots(dpb: &[DpbSlot], poc: i32, lsb_only: bool, max_poc_lsb: i32) -> Option<usize> {
    let m = max_poc_lsb - 1;
    dpb.iter().position(|e| e.mark != RefMark::Unused && if lsb_only { e.poc & m == poc & m } else { e.poc == poc })
}

/// `build_ref_lists` over the threaded DPB. Every referenced slot must be
/// `Ready`; `materialize_refs_threaded` is the caller that guarantees it.
fn build_ref_lists_slots(dpb: &[DpbSlot], sh: &SliceHeader, sps: &Sps, poc: i32) -> Result<RefLists> {
    let (before, after, _foll, lt_curr, _lt_foll) = derive_rps(sps, sh, poc);
    let max_poc_lsb = 1i32 << sps.log2_max_poc_lsb;
    let st = |p: i32| -> Result<RefPic> {
        dpb.iter()
            .find(|e| e.mark == RefMark::ShortTerm && e.poc == p)
            .map(|e| RefPic {
                pic: Arc::clone(e.ready_pic()),
                poc: e.poc,
                is_long_term: false,
            })
            .ok_or_else(|| Error::invalid(format!("missing short-term reference POC {p}")))
    };
    let lt = |(p, msb): (i32, bool)| -> Result<RefPic> {
        find_ref_slots(dpb, p, !msb, max_poc_lsb)
            .map(|i| RefPic {
                pic: Arc::clone(dpb[i].ready_pic()),
                poc: dpb[i].poc,
                is_long_term: true,
            })
            .ok_or_else(|| Error::invalid(format!("missing long-term reference POC {p}")))
    };
    let total = sh.num_pic_total_curr as usize;
    if total == 0 {
        return Err(Error::invalid("no reference pictures for a P/B slice"));
    }
    let mut temp0: Vec<RefPic> = Vec::new();
    let n0 = (sh.num_ref_idx_l0_active as usize).max(total);
    while temp0.len() < n0 {
        for &p in &before {
            if temp0.len() < n0 {
                temp0.push(st(p)?);
            }
        }
        for &p in &after {
            if temp0.len() < n0 {
                temp0.push(st(p)?);
            }
        }
        for &p in &lt_curr {
            if temp0.len() < n0 {
                temp0.push(lt(p)?);
            }
        }
    }
    let pick = |temp: &[RefPic], modif: &Option<Vec<u32>>, n: usize| -> Result<Vec<RefPic>> {
        (0..n)
            .map(|i| {
                let idx = match modif {
                    Some(l) => l[i] as usize,
                    None => i,
                };
                temp.get(idx).cloned().ok_or_else(|| Error::invalid("list_entry out of range"))
            })
            .collect()
    };
    let l0 = pick(&temp0, &sh.ref_pic_list_modification_l0, sh.num_ref_idx_l0_active as usize)?;
    let mut l1 = Vec::new();
    if sh.slice_type.is_b() {
        let n1 = (sh.num_ref_idx_l1_active as usize).max(total);
        let mut temp1: Vec<RefPic> = Vec::new();
        while temp1.len() < n1 {
            for &p in &after {
                if temp1.len() < n1 {
                    temp1.push(st(p)?);
                }
            }
            for &p in &before {
                if temp1.len() < n1 {
                    temp1.push(st(p)?);
                }
            }
            for &p in &lt_curr {
                if temp1.len() < n1 {
                    temp1.push(lt(p)?);
                }
            }
        }
        l1 = pick(&temp1, &sh.ref_pic_list_modification_l1, sh.num_ref_idx_l1_active as usize)?;
    }
    Ok(RefLists { l0, l1 })
}

#[cfg(test)]
mod rext_scope_tests {
    use super::*;

    /// An SPS with `sps_range_extension_flag` set and the given extension flags,
    /// 4:4:4 8-bit 64x64, wrapped as an Annex-B NAL.
    fn sps_with_rext(flags: [bool; 9]) -> Vec<u8> {
        struct W {
            out: Vec<u8>,
            cur: u8,
            n: u8,
        }
        impl W {
            fn bit(&mut self, b: bool) {
                self.cur = (self.cur << 1) | b as u8;
                self.n += 1;
                if self.n == 8 {
                    self.out.push(self.cur);
                    self.cur = 0;
                    self.n = 0;
                }
            }
            fn bits(&mut self, v: u32, n: u32) {
                for i in (0..n).rev() {
                    self.bit((v >> i) & 1 == 1);
                }
            }
            fn ue(&mut self, v: u32) {
                let x = v + 1;
                let len = 32 - x.leading_zeros();
                self.bits(0, len - 1);
                self.bits(x, len);
            }
        }
        let mut w = W { out: Vec::new(), cur: 0, n: 0 };
        w.bits(0, 4); // sps_video_parameter_set_id
        w.bits(0, 3); // sps_max_sub_layers_minus1
        w.bit(true); // sps_temporal_id_nesting_flag
                     // profile_tier_level: general_profile_idc 4 (RExt), compatibility bit 4.
        w.bits(0, 2);
        w.bit(false);
        w.bits(4, 5);
        w.bits(1 << (31 - 4), 32);
        w.bits(0, 4); // progressive/interlaced/non-packed/frame-only
        w.bits(0, 32); // 43 reserved/constraint bits + inbld/reserved
        w.bits(0, 12);
        w.bits(120, 8); // general_level_idc
        w.ue(0); // sps_seq_parameter_set_id
        w.ue(3); // chroma_format_idc
        w.bit(false); // separate_colour_plane_flag
        w.ue(64); // pic_width_in_luma_samples
        w.ue(64); // pic_height_in_luma_samples
        w.bit(false); // conformance_window_flag
        w.ue(0); // bit_depth_luma_minus8
        w.ue(0); // bit_depth_chroma_minus8
        w.ue(4); // log2_max_pic_order_cnt_lsb_minus4
        w.bit(false); // sps_sub_layer_ordering_info_present_flag
        w.ue(0);
        w.ue(0);
        w.ue(0);
        w.ue(0); // log2_min_luma_coding_block_size_minus3
        w.ue(1); // log2_diff_max_min_luma_coding_block_size
        w.ue(0); // log2_min_luma_transform_block_size_minus2
        w.ue(2); // log2_diff_max_min_luma_transform_block_size
        w.ue(1); // max_transform_hierarchy_depth_inter
        w.ue(1); // max_transform_hierarchy_depth_intra
        w.bit(false); // scaling_list_enabled_flag
        w.bit(false); // amp_enabled_flag
        w.bit(false); // sample_adaptive_offset_enabled_flag
        w.bit(false); // pcm_enabled_flag
        w.ue(0); // num_short_term_ref_pic_sets
        w.bit(false); // long_term_ref_pics_present_flag
        w.bit(false); // sps_temporal_mvp_enabled_flag
        w.bit(false); // strong_intra_smoothing_enabled_flag
        w.bit(false); // vui_parameters_present_flag
        w.bit(true); // sps_extension_present_flag
        w.bit(true); // sps_range_extension_flag
        w.bits(0, 7); // multilayer, 3d, scc, 4bits
        for f in flags {
            w.bit(f);
        }
        w.bit(true); // rbsp_stop_one_bit
        while w.n != 0 {
            w.bit(false);
        }
        let mut nal = vec![0, 0, 0, 1, 33 << 1, 1];
        for (i, &b) in w.out.iter().enumerate() {
            // emulation prevention
            let l = nal.len();
            if i > 0 && b <= 3 && nal[l - 1] == 0 && nal[l - 2] == 0 {
                nal.push(3);
            }
            nal.push(b);
        }
        nal
    }

    /// The two range-extension tools this decoder does not implement are refused
    /// by name when a picture activates the SPS; every other tool is admitted.
    #[test]
    fn unimplemented_rext_tools_are_refused_by_name() {
        for (idx, tool) in [(4usize, "extended_precision_processing_flag"), (8, "cabac_bypass_alignment_enabled_flag")] {
            let mut flags = [false; 9];
            flags[idx] = true;
            let sps = sps_with_rext(flags);
            // Parses (the flags are read) ...
            let nal = crate::nal::split_annex_b(&sps)[0];
            let rbsp = crate::nal::unescape(&nal[2..]);
            let parsed = crate::ps::parse_sps(&rbsp.data).expect("SPS parses");
            assert_eq!(parsed.chroma_format_idc, 3);
            assert!(parsed.range_extension);
            // ... and the activation check names the tool.
            let pps = Pps::default();
            match check_scope(&parsed, &pps) {
                Err(Error::Unsupported(m)) => assert!(m.contains(tool), "{tool}: {m}"),
                other => panic!("{tool}: expected a refusal, got {other:?}"),
            }
        }
        // All the implemented tools at once: admitted.
        let sps = sps_with_rext([true, true, true, true, false, true, true, true, false]);
        let nal = crate::nal::split_annex_b(&sps)[0];
        let parsed = crate::ps::parse_sps(&crate::nal::unescape(&nal[2..]).data).expect("SPS parses");
        assert!(parsed.rext.persistent_rice_adaptation && parsed.rext.transform_skip_rotation);
        assert!(check_scope(&parsed, &Pps::default()).is_ok());
    }
}
