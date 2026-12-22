//! HEVC encoder: a pure-Rust counterpart to the decoder, sharing its tables,
//! intra prediction, transforms and accelerator kernels.
//!
//! Supports all-intra and inter (P/B) coding in 4:0:0, 4:2:0, 4:2:2 and 4:4:4
//! at 8/10/12 bits, constant-QP and feedback ABR rate control, and
//! multi-threaded encoding of all-intra frames and B pictures. The default
//! configuration is the original all-intra, single-threaded, constant-QP path;
//! inter/ABR/threaded configurations buffer frames per GOP (or in small
//! batches) and emit in coding order.
//!
//! Encoding is deterministic: the same input bytes and [`EncoderConfig`]
//! always produce the same bitstream regardless of the worker count.

use crate::error::Result;
use crate::frame::Plane;
use rate_control::{FrameKind, RateControl, RcMode};

mod bitwriter;
mod cabac_enc;
mod filter_enc;
mod headers;
mod mc_enc;
mod picture;
mod rate_control;
mod residual_enc;
mod stream;

pub use stream::StreamEncoder;

/// Rate-control / geometry parameters for one encoding session.
#[derive(Clone, Debug, Copy)]
pub struct EncoderConfig {
    /// Coded luma width in samples.
    pub width: usize,
    /// Coded luma height in samples.
    pub height: usize,
    /// `chroma_format_idc`: 0 = 4:0:0, 1 = 4:2:0, 2 = 4:2:2, 3 = 4:4:4.
    pub chroma_format_idc: u8,
    /// Luma bit depth, 8, 10 or 12.
    pub bit_depth_luma: u8,
    /// Chroma bit depth, equal to `bit_depth_luma` in every supported profile.
    pub bit_depth_chroma: u8,
    /// Quantisation parameter, 0..=51 (0 = lossless-ish, 51 = coarsest).
    pub qp: i32,
    /// Frame rate numerator for the SPS VUI and rate control.
    pub fps_num: u32,
    /// Frame rate denominator for the SPS VUI and rate control.
    pub fps_den: u32,
    /// IDR period in frames: 1 (default) makes every frame an independent
    /// all-intra IDR, exactly as in the first encoder release. Larger values
    /// code one IDR followed by inter pictures (P, and B when `b_frames > 0`).
    pub intra_period: u32,
    /// Number of B pictures between consecutive anchors (0 = P-only). Only
    /// valid when `intra_period >= b_frames + 2` so a future anchor exists,
    /// and when the resulting DPB (`b_frames + 2` pictures) fits both the
    /// 16-picture limit and the signalled level's `MaxDpbSize` for the coded
    /// picture size (e.g. up to 14 on tiny pictures, 10 on 720p, 4 on 1080p).
    pub b_frames: u32,
    /// Average target bitrate in kbit/s for feedback rate control. 0 (the
    /// default) keeps constant-QP encoding at [`EncoderConfig::qp`].
    pub bitrate_kbps: u32,
    /// Encoder worker threads. 0 or 1 encodes sequentially; values above 1
    /// encode independent GOPs in batch mode, all-intra frames, B pictures
    /// between already-coded anchors, and tiles when `tiles > 1`. Output is
    /// bit-identical for every worker count and independent of it.
    pub threads: u32,
    /// Number of references used per list (1..=4; default 1). P pictures use
    /// up to this many preceding anchors in L0; B pictures use up to this many
    /// past anchors in L0 and this many future anchors in L1. Values above 1
    /// require enough DPB capacity for the signalled level.
    pub refs: u32,
    /// Use explicit weighted prediction for P/B slices (default true). Weights
    /// and offsets are estimated per reference and signalled in the slice
    /// header.
    pub weighted_pred: bool,
    /// Enable temporal motion vector prediction (default true): collocated
    /// picture motion contributes to merge and AMVP candidates.
    pub temporal_mvp: bool,
    /// Enable the encoder-side deblocking filter (default true). The
    /// reconstructed/reference picture includes the filtered samples.
    pub loop_filter: bool,
    /// Enable encoder-side SAO (default true). SAO parameters are selected per
    /// CTU and applied to the final reconstruction/reference picture.
    pub sao: bool,
    /// Encoder tile columns: 1 (default) disables tiles; N > 1 splits the
    /// picture into independently CABAC-coded tiles encoded in parallel when
    /// `threads > 1`, and decodable in parallel by the decoder. With
    /// `tile_rows == 0` the grid is N x N; otherwise it is N x `tile_rows`.
    /// The bitstream is identical for every worker count (the tile layout is
    /// explicit).
    pub tiles: u32,
    /// Encoder tile rows; 0 (default) mirrors `tiles` for a square grid.
    pub tile_rows: u32,
    /// Wavefront parallel processing: CTB rows are independent CABAC
    /// substreams with context snapshots, allowing row-parallel encoding
    /// without tile prediction boundaries. Requires `tiles == 1`.
    pub wpp: bool,
    /// Use a two-pass rate-control analysis before the final encode when
    /// `bitrate_kbps > 0` (default false). Frames are buffered until `finish`.
    pub two_pass: bool,
    /// CBR/VBV rate control when `bitrate_kbps > 0` (default false = ABR).
    pub cbr: bool,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            chroma_format_idc: 1,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            qp: 26,
            fps_num: 30,
            fps_den: 1,
            intra_period: 1,
            b_frames: 0,
            bitrate_kbps: 0,
            threads: 1,
            refs: 1,
            weighted_pred: false,
            temporal_mvp: true,
            loop_filter: true,
            sao: true,
            tiles: 1,
            tile_rows: 0,
            wpp: false,
            two_pass: false,
            cbr: false,
        }
    }
}

/// Constant-QP offsets matched to the rate-distortion optimum against x265
/// medium on the benchmark clips: I frames get a finer quantiser, B frames a
/// coarser one (rate-control paths set their own per-picture QP).
const I_QP_OFFSET: i32 = -2;
const B_QP_OFFSET: i32 = 2;

/// Sampled luma gradient above which a sequence selects the thorough
/// high-detail inter profile (four references, full motion search, no intra
/// trials in inter leaves). Must match `picture::HIGH_DETAIL_ACTIVITY`.
const HIGH_DETAIL_ACTIVITY: f64 = 2.0;

/// Internal header description passed to the bitstream writers and the
/// picture encoder. Mirrors the fields `SPS`/`PPS`/slice header actually code.
#[derive(Clone, Debug)]
pub(crate) struct EncoderHeaders {
    /// Output (cropped) luma dimensions requested by the caller.
    pub width: usize,
    pub height: usize,
    /// Coded luma dimensions: multiples of the 8-sample minimum coding block.
    /// Equal to `width`/`height` when those are already multiples of 8;
    /// otherwise the picture is edge-padded and a conformance window crops it
    /// back. (HEVC forbids a coded size that is not a multiple of `MinCbSizeY`.)
    pub coded_width: usize,
    pub coded_height: usize,
    pub chroma_format_idc: u8,
    pub bit_depth_luma: u8,
    pub bit_depth_chroma: u8,
    pub qp: i32,
    pub fps_num: u32,
    pub fps_den: u32,
    /// Whether any inter picture is allowed (false for all-intra streams).
    pub inter_coding: bool,
    /// `sps_max_num_reorder_pics[0]`: the B-frame reorder depth.
    pub max_num_reorder_pics: u32,
    /// `sps_max_dec_pic_buffering_minus1[0]`.
    pub max_dec_pic_buffering_minus1: u32,
    /// `sps_sao_enabled_flag` (and slice SAO flags when `sao` is on).
    pub sao: bool,
    /// `sps_temporal_mvp_enabled_flag` (and slice flag when on).
    pub temporal_mvp: bool,
    /// Explicit weighted prediction (`pps_weighted_pred_flag`/`_bipred_`).
    pub weighted_pred: bool,
    /// In-loop deblocking enabled in the slice header.
    pub loop_filter: bool,
    /// Tile columns: 1 = disabled, N > 1 = N x `tile_rows_eff()` uniform tiles.
    pub tiles: u32,
    /// Tile rows; 0 mirrors `tiles` for a square grid.
    pub tile_rows: u32,
    /// Wavefront parallel processing row substreams.
    pub wpp: bool,
    /// References per list signalled as PPS defaults.
    pub refs: u32,
    /// Encoder worker budget (used for tile parallelism inside a picture).
    pub threads: u32,
    /// Row-worker buffers recycled between pictures; clones share one pool.
    pub scratch: std::sync::Arc<picture::ScratchPool>,
}

impl EncoderHeaders {
    /// Effective tile-row count: `tile_rows == 0` mirrors the column count.
    pub(crate) fn tile_rows_eff(&self) -> u32 {
        if self.tile_rows == 0 {
            self.tiles.max(1)
        } else {
            self.tile_rows
        }
    }
}

impl EncoderConfig {
    pub(crate) fn dpb_size(&self) -> u32 {
        let reorder = if self.intra_period > 1 || self.b_frames > 0 { self.b_frames } else { 0 };
        let refs = if self.intra_period > 1 || self.b_frames > 0 { self.refs.max(1) } else { 0 };
        if reorder == 0 {
            1 + refs
        } else {
            // L0 references + L1 references + the B reorder run.
            refs * 2 + reorder
        }
    }

    pub(crate) fn headers(&self) -> EncoderHeaders {
        let reorder = if self.intra_period > 1 || self.b_frames > 0 { self.b_frames } else { 0 };
        // With multi-reference B anchors the encoder emits `refs` lookahead
        // anchors before the first B run. The decoder's DPB holds all of them
        // as output-pending, so MaxNumReorderPics must cover the lookahead as
        // well as the B run or anchors are emitted before the B pictures that
        // precede them in output order.
        let reorder = if self.b_frames > 0 { reorder.max(self.refs.max(1)) } else { reorder };
        let inter = self.intra_period > 1 || self.b_frames > 0;
        EncoderHeaders {
            width: self.width,
            height: self.height,
            coded_width: self.width.div_ceil(8) * 8,
            coded_height: self.height.div_ceil(8) * 8,
            chroma_format_idc: self.chroma_format_idc,
            bit_depth_luma: self.bit_depth_luma,
            bit_depth_chroma: self.bit_depth_chroma,
            qp: self.qp.clamp(0, 51),
            fps_num: self.fps_num.max(1),
            fps_den: self.fps_den.max(1),
            inter_coding: inter,
            max_num_reorder_pics: reorder,
            max_dec_pic_buffering_minus1: self.dpb_size() - 1,
            sao: self.sao,
            temporal_mvp: inter && self.temporal_mvp,
            weighted_pred: inter && self.weighted_pred,
            loop_filter: self.loop_filter,
            tiles: self.tiles.max(1),
            tile_rows: self.tile_rows,
            wpp: self.wpp,
            refs: if inter { self.refs.max(1) } else { 1 },
            threads: self.threads.max(1),
            scratch: std::sync::Arc::default(),
        }
    }

    /// Check that the geometry, chroma format, bit depth and QP are values the
    /// encoder can actually code.
    pub fn validate(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 {
            return Err(crate::Error::invalid("encoder: width and height must be non-zero"));
        }
        if !matches!(self.chroma_format_idc, 0..=3) {
            return Err(crate::Error::unsupported("encoder: chroma format (only 4:0:0, 4:2:0, 4:2:2 and 4:4:4)"));
        }
        if !matches!(self.bit_depth_luma, 8 | 10 | 12) || self.bit_depth_chroma != self.bit_depth_luma {
            return Err(crate::Error::unsupported("encoder: bit depth (only matching 8/10/12-bit luma/chroma)"));
        }
        if !(0..=51).contains(&self.qp) {
            return Err(crate::Error::invalid("encoder: qp must be in 0..=51"));
        }
        if self.fps_num == 0 || self.fps_den == 0 {
            return Err(crate::Error::invalid("encoder: fps_num and fps_den must be non-zero"));
        }
        // A conformance window is signalled in chroma samples, so 4:2:0 needs
        // even width and height and 4:2:2 needs even width; 4:4:4 and 4:0:0
        // can crop to any size in one-sample steps.
        if self.chroma_format_idc == 1 && (self.width % 2 != 0 || self.height % 2 != 0) {
            return Err(crate::Error::unsupported("encoder: 4:2:0 needs even width and height (use 4:4:4 for odd sizes)"));
        }
        if self.chroma_format_idc == 2 && self.width % 2 != 0 {
            return Err(crate::Error::unsupported("encoder: 4:2:2 needs an even width"));
        }
        if self.intra_period == 0 {
            return Err(crate::Error::invalid("encoder: intra_period must be at least 1"));
        }
        if !(1..=4).contains(&self.refs) {
            return Err(crate::Error::invalid("encoder: refs must be in 1..=4"));
        }
        if !(1..=8).contains(&self.tiles) {
            return Err(crate::Error::invalid("encoder: tile columns must be in 1..=8 (tiles=1 disables tiles)"));
        }
        if !(0..=8).contains(&self.tile_rows) {
            return Err(crate::Error::invalid("encoder: tile rows must be in 0..=8 (0 mirrors --tiles)"));
        }
        if self.wpp && (self.tiles > 1 || self.tile_rows > 0) {
            return Err(crate::Error::invalid("encoder: wpp currently requires tiles == 1 and tile_rows == 0"));
        }
        let ctb_w = (self.width.div_ceil(8) * 8).div_ceil(32);
        let ctb_h = (self.height.div_ceil(8) * 8).div_ceil(32);
        let rows = if self.tile_rows == 0 { self.tiles } else { self.tile_rows };
        if (self.tiles as usize > ctb_w || rows as usize > ctb_h) && (self.tiles > 1 || rows > 1) {
            return Err(crate::Error::unsupported(format!(
                "encoder: a {}x{} tile grid needs at least {}x{} CTBs, but the coded picture has {ctb_w}x{ctb_h}",
                self.tiles, rows, self.tiles, rows
            )));
        }
        if self.b_frames > 0 && self.intra_period < self.b_frames + 2 {
            return Err(crate::Error::invalid("encoder: b_frames requires intra_period >= b_frames + 2 so a future anchor exists"));
        }
        if self.intra_period > 1 || self.b_frames > 0 {
            // L0 references + L1 references + B reorder run (or current +
            // references for a P-only chain). Must stay within both the
            // 16-picture hard limit and the level's MaxDpbSize.
            let dpb = self.dpb_size();
            let coded_w = self.width.div_ceil(8) * 8;
            let coded_h = self.height.div_ceil(8) * 8;
            let max_dpb = headers::max_dpb_size(coded_w, coded_h).min(16);
            if dpb > max_dpb {
                return Err(crate::Error::unsupported(format!(
                    "encoder: refs={} b_frames={} need a DPB of {dpb} pictures, but level limits allow at most {max_dpb} for {}x{}",
                    self.refs, self.b_frames, self.width, self.height
                )));
            }
        }
        if (self.two_pass || self.cbr) && self.bitrate_kbps == 0 {
            return Err(crate::Error::invalid("encoder: two_pass/cbr require bitrate_kbps > 0"));
        }
        if self.threads > 64 {
            return Err(crate::Error::invalid("encoder: threads must be in 0..=64"));
        }
        Ok(())
    }
}

impl residual_enc::BinSink for cabac_enc::CabacEncoder {
    fn bin(&mut self, ctx_idx: usize, bin: u8) {
        Self::bin(self, ctx_idx, bin);
    }
    fn bypass(&mut self, bin: u8) {
        Self::bypass(self, bin);
    }
    fn bypass_bits(&mut self, n: u32, value: u32) {
        Self::bypass_bits(self, n, value);
    }
}

/// Encode a sequence of planar frames into one Annex-B HEVC stream.
///
/// `frames` are whole pictures in the same layout [`crate::Frame::write_yuv`]
/// produces: for 8-bit content one byte per sample; for 10/12-bit content
/// little-endian `u16`; planar Y, then Cb, then Cr (none for 4:0:0), with the
/// cropped dimensions from `config`. With the default all-intra configuration
/// every frame is an independent IDR picture; inter configurations emit an
/// IDR per GOP plus P/B `TRAIL_R` pictures in coding order.
pub fn encode_all(config: &EncoderConfig, frames: &[Vec<u8>]) -> Result<Vec<u8>> {
    let borrowed: Vec<_> = frames.iter().map(Vec::as_slice).collect();
    encode_slices(config, &borrowed)
}

/// Encode borrowed planar frames in the same format and order as [`encode_all`].
/// This lets a caller pass slices of a contiguous YUV buffer without first
/// allocating a separate owned buffer for every input frame.
pub fn encode_slices(config: &EncoderConfig, frames: &[&[u8]]) -> Result<Vec<u8>> {
    let mut enc = Encoder::new(*config)?;
    let mut out = Vec::new();
    // The batch API already owns complete, independent IDR groups. Borrow
    // them directly instead of copying every plane into Encoder::pending.
    // Rate control and the incremental API keep their original flush order.
    if config.intra_period > 1 && config.bitrate_kbps == 0 && !frames.is_empty() {
        let expected = enc.frame_bytes_len();
        for frame in frames {
            if frame.len() != expected {
                return Err(crate::Error::invalid(if frame.len() < expected {
                    "encoder: short input frame"
                } else {
                    "encoder: trailing bytes after last plane"
                }));
            }
        }
        Encoder::write_headers(&enc.headers, &mut out);
        enc.encode_groups(frames, &mut out)?;
        return Ok(out);
    }
    for (i, f) in frames.iter().enumerate() {
        enc.encode_frame(f, Some(i as i64), &mut out)?;
    }
    enc.finish(&mut out)?;
    Ok(out)
}

/// Streaming HEVC encoder. Feed one complete planar picture per
/// [`encode_frame`](Self::encode_frame); the compressed Annex-B bytes are
/// appended to `out`.
/// One scheduled picture in coding order. `display` is also the GOP-local
/// POC; `l0`/`l1` are display indices of active references in list order
/// (nearest POC first).
#[derive(Clone, Debug)]
struct FramePlan {
    display: usize,
    kind: headers::SliceKind,
    l0: Vec<usize>,
    l1: Vec<usize>,
}

/// Scheduling plan for one GOP chunk. `bframes == 0`: I0, P1, P2, ... with
/// each P referencing up to `refs` preceding pictures. With B pictures the
/// anchor stride is `s = bframes + 1`; anchors at multiples of `s` are coded
/// with `refs_p` lookahead anchors, then each B run between anchors k and k+1
/// uses up to `refs_b` past anchors in L0 and up to `refs_b` future anchors in
/// L1. P anchors use up to `refs_p` previous anchors.
/// Trailing frames after the last anchor are coded as a P chain.
fn plan_gop(len: usize, bframes: usize, refs_p: u32, refs_b: u32) -> Vec<FramePlan> {
    let refs = refs_p.max(1) as usize;
    let brefs = refs_b.max(1).min(refs as u32) as usize;
    let mut jobs = Vec::with_capacity(len);
    if len == 0 {
        return jobs;
    }
    jobs.push(FramePlan {
        display: 0,
        kind: headers::SliceKind::I,
        l0: Vec::new(),
        l1: Vec::new(),
    });
    if bframes == 0 {
        for i in 1..len {
            let l0: Vec<usize> = (1..=refs).filter_map(|k| i.checked_sub(k)).collect();
            jobs.push(FramePlan {
                display: i,
                kind: headers::SliceKind::P,
                l0,
                l1: Vec::new(),
            });
        }
        return jobs;
    }
    let stride = bframes + 1;
    let num_anchors = (len - 1) / stride + 1;
    let anchors: Vec<usize> = (0..num_anchors).map(|k| k * stride).collect();
    // Initial anchor lookahead: I0 plus `refs` future anchors.
    let init_end = refs.min(num_anchors - 1);
    for j in 1..=init_end {
        let l0: Vec<usize> = (0..j).rev().take(refs).map(|k| anchors[k]).collect();
        jobs.push(FramePlan {
            display: anchors[j],
            kind: headers::SliceKind::P,
            l0,
            l1: Vec::new(),
        });
    }
    let mut next_anchor = init_end + 1;
    for k in 0..num_anchors - 1 {
        let past: Vec<usize> = (0..=k).rev().take(brefs).map(|j| anchors[j]).collect();
        let future: Vec<usize> = (k + 1..num_anchors).take(brefs).map(|j| anchors[j]).collect();
        for off in 1..stride {
            let display = anchors[k] + off;
            if display < len {
                jobs.push(FramePlan {
                    display,
                    kind: headers::SliceKind::B,
                    l0: past.clone(),
                    l1: future.clone(),
                });
            }
        }
        if next_anchor < num_anchors {
            let j = next_anchor;
            let l0: Vec<usize> = (0..j).rev().take(refs).map(|k| anchors[k]).collect();
            jobs.push(FramePlan {
                display: anchors[j],
                kind: headers::SliceKind::P,
                l0,
                l1: Vec::new(),
            });
            next_anchor += 1;
        }
    }
    // P chain for trailing frames after the last full anchor.
    let last_anchor = *anchors.last().unwrap();
    let mut p_chain: Vec<usize> = anchors;
    for i in last_anchor + 1..len {
        let l0: Vec<usize> = p_chain.iter().rev().take(refs).copied().collect();
        jobs.push(FramePlan {
            display: i,
            kind: headers::SliceKind::P,
            l0,
            l1: Vec::new(),
        });
        p_chain.push(i);
    }
    jobs
}

/// Display indices of every picture referenced by jobs at or after `pos`.
/// Each such already-coded picture must appear in the current slice's RPS so
/// the decoder keeps it marked for later pictures.
fn live_displays(jobs: &[FramePlan], pos: usize) -> Vec<usize> {
    let mut set = Vec::new();
    for j in jobs.iter().skip(pos) {
        for &d in j.l0.iter().chain(j.l1.iter()) {
            if !set.contains(&d) {
                set.push(d);
            }
        }
    }
    set.sort_unstable();
    set
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RcPhase {
    Single,
    Pass1,
    Pass2,
}

fn rc_mode(config: &EncoderConfig) -> RcMode {
    match (config.two_pass, config.cbr) {
        (false, false) => RcMode::Abr,
        (true, false) => RcMode::TwoPassAbr,
        (false, true) => RcMode::Cbr,
        (true, true) => RcMode::TwoPassCbr,
    }
}

fn frame_kind(kind: headers::SliceKind) -> FrameKind {
    match kind {
        headers::SliceKind::I => FrameKind::I,
        headers::SliceKind::P => FrameKind::P,
        headers::SliceKind::B => FrameKind::B,
    }
}

#[derive(Clone, Debug)]
pub struct Encoder {
    config: EncoderConfig,
    headers: EncoderHeaders,
    emitted_headers: bool,
    pending: Vec<Vec<u8>>,
    rc: RateControl,
    /// Set by a [`StreamEncoder`] that is being dropped: stop at the next picture.
    abandon: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

impl Encoder {
    pub fn new(config: EncoderConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            headers: config.headers(),
            emitted_headers: false,
            pending: Vec::new(),
            rc: RateControl::new(rc_mode(&config), config.bitrate_kbps, config.fps_num, config.fps_den, config.qp, 0),
            abandon: None,
        })
    }

    pub fn config(&self) -> EncoderConfig {
        self.config
    }

    /// Size in bytes of one raw planar input frame for this configuration:
    /// `width * height` luma samples plus the two chroma planes, one byte per
    /// sample at 8 bits and two little-endian bytes at 10/12 bits. A 4:2:2
    /// frame has chroma planes of `width/2` x `height`. Callers reading raw
    /// YUV split the file into frames of this length.
    pub fn frame_bytes_len(&self) -> usize {
        let h = &self.headers;
        let samples = match h.chroma_format_idc {
            0 => h.width * h.height,
            1 => h.width * h.height + 2 * (h.width / 2) * (h.height / 2),
            2 => h.width * h.height + 2 * (h.width / 2) * h.height,
            _ => 3 * h.width * h.height,
        };
        samples * if h.bit_depth_luma > 8 { 2 } else { 1 }
    }

    fn check_frame_len(&self, yuv: &[u8]) -> Result<()> {
        let expect = self.frame_bytes_len();
        if yuv.len() != expect {
            return Err(crate::Error::invalid(if yuv.len() < expect {
                "encoder: short input frame"
            } else {
                "encoder: trailing bytes after last plane"
            }));
        }
        Ok(())
    }

    fn emit_headers_once(&mut self, out: &mut Vec<u8>) {
        if !self.emitted_headers {
            Self::write_headers(&self.headers, out);
            self.emitted_headers = true;
        }
    }

    fn check_abandoned(&self) -> Result<()> {
        match &self.abandon {
            Some(flag) if flag.load(std::sync::atomic::Ordering::Relaxed) => Err(crate::Error::invalid("encoder: abandoned")),
            _ => Ok(()),
        }
    }

    /// Encode one planar picture. In the default all-intra single-threaded
    /// constant-QP configuration the picture is encoded and appended to `out`
    /// immediately (parameter sets on the first call). With inter coding or
    /// buffered threading, frames are queued and `out` receives the NAL units
    /// in coding order as GOPs complete (or at [`finish`](Self::finish)).
    /// `pts` is accepted for API symmetry and is not stored in the bitstream;
    /// the decoder assigns output PTS in presentation order.
    pub fn encode_frame(&mut self, yuv: &[u8], pts: Option<i64>, out: &mut Vec<u8>) -> Result<()> {
        let _ = pts;
        let immediate = self.config.intra_period == 1 && self.config.b_frames == 0 && self.config.bitrate_kbps == 0 && self.config.threads <= 1;
        if immediate {
            let src = build_planes(&self.headers, yuv)?;
            let mut recon = alloc_recon(&self.headers);
            let nal = picture::encode_idr_picture(&self.headers, &src, &mut recon)?;
            if !self.emitted_headers {
                Self::write_headers(&self.headers, out);
                self.emitted_headers = true;
            }
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(&nal);
            return Ok(());
        }
        self.check_frame_len(yuv)?;
        self.pending.push(yuv.to_vec());
        // Bound the buffer: inter chunks are one GOP; sequential ABR flushes
        // per picture; threaded all-intra batches two pictures per worker.
        let batch = if self.config.two_pass && self.config.bitrate_kbps > 0 {
            usize::MAX
        } else if self.config.intra_period > 1 {
            self.config.intra_period as usize
        } else if self.config.bitrate_kbps > 0 {
            1
        } else {
            (self.config.threads.max(1) as usize).saturating_mul(2).max(2)
        };
        if self.pending.len() >= batch {
            self.flush_pending(out)?;
        }
        Ok(())
    }

    /// Finish the stream: flush buffered pictures and make sure the parameter
    /// sets have been written.
    pub fn finish(&mut self, out: &mut Vec<u8>) -> Result<()> {
        self.flush_pending(out)?;
        self.emit_headers_once(out);
        Ok(())
    }

    fn flush_pending(&mut self, out: &mut Vec<u8>) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let frames = std::mem::take(&mut self.pending);
        self.emit_headers_once(out);
        let intra = self.config.intra_period == 1;
        let inter_frames: Vec<_> = if intra { Vec::new() } else { frames.iter().map(Vec::as_slice).collect() };
        if self.config.bitrate_kbps > 0 && self.config.two_pass {
            // Pass 1: encode the buffered sequence at adaptive QPs to measure
            // per-picture complexity, throwing away the bitstream. Pass 2
            // uses the controller's per-picture QP plan and emits the stream.
            self.rc = RateControl::new(rc_mode(&self.config), self.config.bitrate_kbps, self.config.fps_num, self.config.fps_den, self.config.qp, frames.len());
            let mut scratch = Vec::new();
            if intra {
                self.encode_all_intra_chunk(&frames, &mut scratch, RcPhase::Pass1)?;
            } else {
                self.encode_inter_chunk(&inter_frames, &mut scratch, RcPhase::Pass1)?;
            }
            let _plan = self.rc.plan_two_pass();
            if intra {
                self.encode_all_intra_chunk(&frames, out, RcPhase::Pass2)?;
            } else {
                self.encode_inter_chunk(&inter_frames, out, RcPhase::Pass2)?;
            }
        } else if intra {
            self.encode_all_intra_chunk(&frames, out, RcPhase::Single)?;
        } else {
            self.encode_inter_chunk(&inter_frames, out, RcPhase::Single)?;
        }
        Ok(())
    }

    fn write_headers(h: &EncoderHeaders, out: &mut Vec<u8>) {
        for nal in [headers::vps_nal(h), headers::sps_nal(h), headers::pps_nal(h)] {
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(&nal);
        }
    }

    fn append_nal(out: &mut Vec<u8>, nal: &[u8]) {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
    }

    /// All-intra chunk: every picture is an independent IDR. With multiple
    /// threads (and constant QP) frames are encoded in parallel contiguous
    /// chunks, which keeps the output order and bytes independent of the
    /// worker count.
    fn encode_all_intra_chunk(&mut self, frames: &[Vec<u8>], out: &mut Vec<u8>, phase: RcPhase) -> Result<()> {
        let threads = self.config.threads.max(1) as usize;
        if threads > 1 && frames.len() > 1 && self.config.bitrate_kbps == 0 {
            let workers = threads.min(frames.len());
            // The worker count already divides the budget across pictures.
            // Handing every worker the full thread count as well would
            // multiply into frame-workers x row-workers threads; give the
            // pictures only the share left over when there are fewer frames
            // than workers.
            let per_picture = (threads / workers).max(1) as u32;
            let base = &self.headers;
            let chunk = frames.len().div_ceil(workers);
            let results: Vec<Result<Vec<Vec<u8>>>> = std::thread::scope(|scope| {
                // Collect every handle before joining any: the spawn iterator
                // is lazy, so joining inside `map` would run pictures one
                // worker at a time. (This is the whole point of the scope.)
                #[allow(clippy::needless_collect)]
                let handles: Vec<_> = frames
                    .chunks(chunk)
                    .map(|part| {
                        scope.spawn(move || -> Result<Vec<Vec<u8>>> {
                            let h = EncoderHeaders { threads: per_picture, ..base.clone() };
                            let mut nals = Vec::with_capacity(part.len());
                            for yuv in part {
                                let src = build_planes(&h, yuv)?;
                                let mut recon = alloc_recon(&h);
                                nals.push(picture::encode_idr_picture(&h, &src, &mut recon)?);
                            }
                            Ok(nals)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|_| Err(crate::Error::invalid("encoder worker panicked"))))
                    .collect()
            });
            for r in results {
                for nal in r? {
                    Self::append_nal(out, &nal);
                }
            }
            return Ok(());
        }
        for (idx, yuv) in frames.iter().enumerate() {
            let qp = if self.config.bitrate_kbps > 0 {
                match phase {
                    RcPhase::Pass2 => self.rc.qp_for_pass2(idx),
                    RcPhase::Single | RcPhase::Pass1 => self.rc.current_qp(),
                }
            } else {
                self.headers.qp
            };
            let h = EncoderHeaders { qp, ..self.headers.clone() };
            let src = build_planes(&h, yuv)?;
            let mut recon = alloc_recon(&h);
            let nal = picture::encode_idr_picture(&h, &src, &mut recon)?;
            if self.config.bitrate_kbps > 0 {
                let used = (nal.len() + 4) as f64 * 8.0;
                match phase {
                    RcPhase::Pass1 => self.rc.observe_pass1(used, qp, FrameKind::I),
                    RcPhase::Single | RcPhase::Pass2 => {
                        let _ = self.rc.update(idx, used, FrameKind::I);
                    }
                }
            }
            Self::append_nal(out, &nal);
        }
        Ok(())
    }

    /// Fixed-QP batch encoding. Each group begins with an IDR and takes
    /// no references from its neighbours. Emit the parameter sets once
    /// and join in coding order, even if a short final group finishes first.
    fn encode_groups(&mut self, frames: &[&[u8]], out: &mut Vec<u8>) -> Result<()> {
        let config = self.config;
        let budget = config.threads.max(1) as usize;
        // Each active GOP has its own reference pool. Bound their combined
        // picture area to eight 720p pictures (at least one GOP always runs).
        let pixels = self.headers.coded_width * self.headers.coded_height;
        let max_groups = if config.chroma_format_idc == 1 && !config.wpp && config.tiles == 1 && self.headers.tile_rows_eff() == 1 {
            // Bound concurrent picture area to eight 720p pictures. Do not
            // grow this allowance with the worker budget: at 64 workers on a
            // long clip, spreading the budget over more (thinner) GOPs
            // measured 6-13% slower (total CPU work +13%, RSS +17%) because
            // the machine is already saturated at eight groups; the shorter
            // 300-frame clips only gained 5-13% when their 10 GOPs fit in one
            // wave instead of eight plus a tail. P batches use one worker per
            // GOP; B batches use two, since a B GOP already has picture-level
            // parallelism (its B pictures run together and overlap the next
            // anchor); two workers or fewer still run one GOP at a time.
            let area_cap = (8 * 1280 * 720 / pixels).clamp(1, 8);
            if config.b_frames == 0 {
                budget.min(area_cap)
            } else {
                (budget / 2).clamp(1, area_cap)
            }
        } else {
            1
        };
        let mut groups = frames.chunks(config.intra_period as usize);
        while groups.len() != 0 {
            let count = max_groups.min(groups.len());
            if count == 1 {
                for group in groups {
                    self.encode_inter_chunk(group, out, RcPhase::Single)?;
                }
                break;
            }
            // Prefer whole pictures over nested B / row parallelism.
            // Reassign spare workers to the last wave of fewer GOPs.
            std::thread::scope(|scope| -> Result<()> {
                let mut handles = Vec::with_capacity(count);
                for (i, group) in groups.by_ref().take(count).enumerate() {
                    let threads = (budget / count + usize::from(i < budget % count)) as u32;
                    let scratch = std::sync::Arc::clone(&self.headers.scratch);
                    handles.push(scope.spawn(move || -> Result<Vec<u8>> {
                        let mut worker = Self::new(EncoderConfig { threads, ..config })?;
                        worker.headers.scratch = scratch;
                        let mut bytes = Vec::new();
                        worker.encode_inter_chunk(group, &mut bytes, RcPhase::Single)?;
                        Ok(bytes)
                    }));
                }
                for handle in handles {
                    let bytes = handle.join().map_err(|_| crate::Error::invalid("encoder GOP worker panicked"))??;
                    out.extend_from_slice(&bytes);
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn encode_p_pipeline(&self, frames: &[&[u8]], jobs: &[FramePlan], out: &mut Vec<u8>) -> Result<()> {
        use std::sync::Arc;
        let mut refs: Vec<Arc<picture::RefPic>> = Vec::new();
        // The scope also drains an outstanding replay on an early error.
        std::thread::scope(|scope| {
            let mut pending: Option<std::thread::ScopedJoinHandle<'_, Result<Vec<u8>>>> = None;
            for (pos, job) in jobs.iter().enumerate() {
                self.check_abandoned()?;
                let qp = if job.kind == headers::SliceKind::I {
                    (self.headers.qp + I_QP_OFFSET).clamp(0, 51)
                } else {
                    self.headers.qp
                };
                let h = EncoderHeaders {
                    qp,
                    threads: self.headers.threads.saturating_sub(1).max(2),
                    ..self.headers.clone()
                };
                let src = build_planes(&h, frames[job.display])?;
                let mut recon = alloc_recon(&h);
                let mut field = picture::MotionField::default();
                let mut deferred = None;
                let find = |d: &usize| refs.iter().find(|r| r.poc == *d as i32).cloned().ok_or_else(|| crate::Error::invalid("encoder: missing L0 reference"));
                let l0: Vec<_> = job.l0.iter().map(find).collect::<Result<_>>()?;
                let live: Vec<_> = live_displays(jobs, pos).iter().filter_map(|d| refs.iter().find(|r| r.poc == *d as i32).cloned()).collect();

                let display = job.display;
                let kind = job.kind;
                let l: Vec<_> = l0.iter().map(Arc::as_ref).collect();
                let v: Vec<_> = live.iter().map(Arc::as_ref).collect();
                let spec = picture::SliceSpec {
                    kind,
                    poc: display as i32,
                    l0: &l,
                    l1: &[],
                    live: &v,
                    collocated_from_l0: true,
                    collocated_ref_idx: 0,
                    weights: None,
                };
                picture::encode_tracked_inner(&h, &src, &mut recon, spec, &mut field, Some(&mut deferred), true)?;
                if let Some(worker) = pending.take() {
                    Self::append_nal(out, &worker.join().map_err(|_| crate::Error::invalid("encoder: replay worker panicked"))??);
                }
                pending = Some(scope.spawn(move || {
                    let l: Vec<_> = l0.iter().map(Arc::as_ref).collect();
                    let v: Vec<_> = live.iter().map(Arc::as_ref).collect();
                    let spec = picture::SliceSpec {
                        kind,
                        poc: display as i32,
                        l0: &l,
                        l1: &[],
                        live: &v,
                        collocated_from_l0: true,
                        collocated_ref_idx: 0,
                        weights: None,
                    };
                    deferred.ok_or_else(|| crate::Error::invalid("encoder: replay missing"))?.replay(&h, &src, spec)
                }));
                let after = live_displays(jobs, pos + 1);
                refs.retain(|r| after.contains(&(r.poc as usize)));
                if after.contains(&display) {
                    refs.push(Arc::new(picture::RefPic::new(recon, display as i32, field)));
                }
            }
            if let Some(worker) = pending {
                Self::append_nal(out, &worker.join().map_err(|_| crate::Error::invalid("encoder: replay worker panicked"))??);
            }
            Ok(())
        })
    }

    /// Inter GOP chunk. Anchors (IDR/P) are encoded sequentially because each
    /// depends on the previous anchor; B pictures between two already-coded
    /// anchors are independent of each other and can be encoded in parallel
    /// when threading is on and rate control is off.
    fn encode_inter_chunk(&mut self, frames: &[&[u8]], out: &mut Vec<u8>, phase: RcPhase) -> Result<()> {
        let high_detail = self.config.bit_depth_luma == 8 && self.config.chroma_format_idc == 1 && !frames.is_empty() && {
            let w = self.config.width;
            let h = self.config.height;
            let f = frames[0];
            let mut sum = 0u64;
            let mut n = 0u64;
            let mut y = 0usize;
            while y + 4 < h {
                let row = y * w;
                let mut x = 0usize;
                while x + 6 < w {
                    let a = i32::from(f[row + x]);
                    let b = i32::from(f[row + x + 4]);
                    let c = i32::from(f[row + x + 1]);
                    let d = i32::from(f[row + x + 2]);
                    sum += (a - b).unsigned_abs() as u64 + (c - d).unsigned_abs() as u64;
                    n += 2;
                    x += 4;
                }
                y += 4;
            }
            n > 0 && (sum as f64 / n as f64) > HIGH_DETAIL_ACTIVITY
        };
        let (refs_p, refs_b) = if high_detail {
            (self.config.refs.max(1), self.config.refs.max(1))
        } else if self.config.b_frames > 0 {
            (1, 1)
        } else {
            (self.config.refs.max(1), 1)
        };
        let jobs = plan_gop(frames.len(), self.config.b_frames as usize, refs_p, refs_b);
        type EncodedAnchor = (Vec<u8>, [Plane; 3], picture::MotionField, usize);
        type AnchorOverlap = (Vec<Result<Vec<Vec<u8>>>>, Option<Result<EncodedAnchor>>);
        let threads = self.config.threads.max(1) as usize;
        let parallel_b = threads > 1 && self.config.bitrate_kbps == 0;
        // Reserve one worker for ordered replay. Only fixed-QP, single-slice
        // 8-bit 4:2:0 P runs can opt in here. All other jobs use the
        // synchronous path or the existing parallel B scheduler.
        if self.config.chroma_format_idc == 1
            && self.config.bit_depth_luma == 8
            && !self.config.weighted_pred
            && self.config.b_frames == 0
            && self.config.bitrate_kbps == 0
            && threads > 2
            && self.headers.sao
            && !self.headers.wpp
            && self.headers.tiles == 1
            && self.headers.tile_rows_eff() == 1
        {
            return self.encode_p_pipeline(frames, &jobs, out);
        }
        let mut dpb: Vec<picture::RefPic> = Vec::new();
        let mut pos = 0usize;
        while pos < jobs.len() {
            self.check_abandoned()?;
            let job = &jobs[pos];
            if job.kind == headers::SliceKind::B && parallel_b {
                // A run of B pictures: all references are in the DPB already.
                let mut end = pos;
                while end < jobs.len() && jobs[end].kind == headers::SliceKind::B {
                    end += 1;
                }
                let run = &jobs[pos..end];
                // Parallel B pictures use the same constant-QP B offset as
                // the sequential path (rate control disables this path).
                let bqp = (self.headers.qp + B_QP_OFFSET).clamp(0, 51);
                let bh = EncoderHeaders { qp: bqp, ..self.headers.clone() };
                let h = &bh;
                let workers = threads.min(run.len()).max(1);
                let chunk = run.len().div_ceil(workers);
                let lives: Vec<Vec<usize>> = (pos..end).map(|i| live_displays(&jobs, i)).collect();
                // Eight-thread streams have spare workers here: a run of
                // B pictures is only two frames, while the next anchor only
                // depends on already-decoded references. Encode that anchor
                // on the calling thread while the B workers run, then emit
                // it after the B run (the same decoding order as the
                // sequential path, so the bitstream is unchanged).
                let overlap = end < jobs.len() && jobs[end].kind != headers::SliceKind::B && threads > 1 && threads >= workers;
                let (results, anchor_result): AnchorOverlap = std::thread::scope(|scope| {
                    // Spawn all B-picture workers before joining any (see
                    // encode_all_intra_chunk).
                    #[allow(clippy::needless_collect)]
                    let handles: Vec<_> = run
                        .chunks(chunk)
                        .enumerate()
                        .map(|(ci, part)| {
                            let part_lives = lives[ci * chunk..ci * chunk + part.len()].to_vec();
                            let dpb_ref = &dpb;
                            scope.spawn(move || -> Result<Vec<Vec<u8>>> {
                                let mut nals = Vec::with_capacity(part.len());
                                for (k, j) in part.iter().enumerate() {
                                    let l0: Vec<&picture::RefPic> =
                                        j.l0.iter()
                                            .map(|d| dpb_ref.iter().find(|r| r.poc == *d as i32).ok_or_else(|| crate::Error::invalid("encoder: missing L0 reference")))
                                            .collect::<Result<_>>()?;
                                    let l1: Vec<&picture::RefPic> =
                                        j.l1.iter()
                                            .map(|d| dpb_ref.iter().find(|r| r.poc == *d as i32).ok_or_else(|| crate::Error::invalid("encoder: missing L1 reference")))
                                            .collect::<Result<_>>()?;
                                    let live: Vec<&picture::RefPic> = part_lives[k].iter().filter_map(|d| dpb_ref.iter().find(|r| r.poc == *d as i32)).collect();
                                    let src = build_planes(h, frames[j.display])?;
                                    let mut recon = alloc_recon(h);
                                    let mut field = picture::MotionField::default();
                                    let spec = picture::SliceSpec {
                                        kind: headers::SliceKind::B,
                                        poc: j.display as i32,
                                        l0: &l0,
                                        l1: &l1,
                                        live: &live,
                                        collocated_from_l0: true,
                                        collocated_ref_idx: 0,
                                        weights: None,
                                    };
                                    nals.push(picture::encode_tracked_inner(h, &src, &mut recon, spec, &mut field, None, false)?);
                                }
                                Ok(nals)
                            })
                        })
                        .collect();
                    let anchor_result = if overlap {
                        let j = &jobs[end];
                        let qp = match j.kind {
                            headers::SliceKind::I => (self.headers.qp + I_QP_OFFSET).clamp(0, 51),
                            headers::SliceKind::B => unreachable!("overlap waits for a non-B anchor"),
                            headers::SliceKind::P => self.headers.qp,
                        };
                        let ah = EncoderHeaders { qp, ..self.headers.clone() };
                        Some((|| -> Result<EncodedAnchor> {
                            let src = build_planes(&ah, frames[j.display])?;
                            let mut recon = alloc_recon(&ah);
                            let l0: Vec<&picture::RefPic> =
                                j.l0.iter()
                                    .map(|d| dpb.iter().find(|r| r.poc == *d as i32).ok_or_else(|| crate::Error::invalid("encoder: missing L0 reference")))
                                    .collect::<Result<_>>()?;
                            let l1: Vec<&picture::RefPic> =
                                j.l1.iter()
                                    .map(|d| dpb.iter().find(|r| r.poc == *d as i32).ok_or_else(|| crate::Error::invalid("encoder: missing L1 reference")))
                                    .collect::<Result<_>>()?;
                            let live_disp = live_displays(&jobs, end);
                            let live: Vec<&picture::RefPic> = live_disp.iter().filter_map(|d| dpb.iter().find(|r| r.poc == *d as i32)).collect();
                            let spec = picture::SliceSpec {
                                kind: j.kind,
                                poc: j.display as i32,
                                l0: &l0,
                                l1: &l1,
                                live: &live,
                                collocated_from_l0: true,
                                collocated_ref_idx: 0,
                                weights: None,
                            };
                            let mut field = picture::MotionField::default();
                            let nal = picture::encode_picture_tracked(&ah, &src, &mut recon, spec, &mut field)?;
                            Ok((nal, recon, field, j.display))
                        })())
                    } else {
                        None
                    };
                    let results = handles
                        .into_iter()
                        .map(|h| h.join().unwrap_or_else(|_| Err(crate::Error::invalid("encoder worker panicked"))))
                        .collect();
                    (results, anchor_result)
                });
                for r in results {
                    for nal in r? {
                        Self::append_nal(out, &nal);
                    }
                }
                if let Some(ares) = anchor_result {
                    let (nal, recon, field, display) = ares?;
                    Self::append_nal(out, &nal);
                    let next_pos = end + 1;
                    let after = live_displays(&jobs, next_pos);
                    if after.contains(&display) {
                        dpb.push(picture::RefPic::new(recon, display as i32, field));
                    }
                    dpb.retain(|r| after.contains(&(r.poc as usize)));
                    pos = next_pos;
                } else {
                    let after = live_displays(&jobs, end);
                    dpb.retain(|r| after.contains(&(r.poc as usize)));
                    pos = end;
                }
                continue;
            }
            // Anchor or sequential B (rate control / single-threaded).
            let qp = if self.config.bitrate_kbps > 0 {
                match phase {
                    RcPhase::Pass2 => self.rc.qp_for_pass2(pos),
                    RcPhase::Single | RcPhase::Pass1 => self.rc.current_qp(),
                }
            } else {
                match job.kind {
                    headers::SliceKind::I => (self.headers.qp + I_QP_OFFSET).clamp(0, 51),
                    headers::SliceKind::B => (self.headers.qp + B_QP_OFFSET).clamp(0, 51),
                    headers::SliceKind::P => self.headers.qp,
                }
            };
            let h = EncoderHeaders { qp, ..self.headers.clone() };
            let src = build_planes(&h, frames[job.display])?;
            let mut recon = alloc_recon(&h);
            let l0: Vec<&picture::RefPic> = job
                .l0
                .iter()
                .map(|d| dpb.iter().find(|r| r.poc == *d as i32).ok_or_else(|| crate::Error::invalid("encoder: missing L0 reference")))
                .collect::<Result<_>>()?;
            let l1: Vec<&picture::RefPic> = job
                .l1
                .iter()
                .map(|d| dpb.iter().find(|r| r.poc == *d as i32).ok_or_else(|| crate::Error::invalid("encoder: missing L1 reference")))
                .collect::<Result<_>>()?;
            let live_disp = live_displays(&jobs, pos);
            let live: Vec<&picture::RefPic> = live_disp.iter().filter_map(|d| dpb.iter().find(|r| r.poc == *d as i32)).collect();
            let spec = picture::SliceSpec {
                kind: job.kind,
                poc: job.display as i32,
                l0: &l0,
                l1: &l1,
                live: &live,
                collocated_from_l0: true,
                collocated_ref_idx: 0,
                weights: None,
            };
            let mut field = picture::MotionField::default();
            // plan_gop only references anchors. A B picture's filtered pixels
            // and motion field are never used after its syntax is emitted.
            let nal = picture::encode_tracked_inner(&h, &src, &mut recon, spec, &mut field, None, job.kind != headers::SliceKind::B)?;
            if self.config.bitrate_kbps > 0 {
                let used = (nal.len() + 4) as f64 * 8.0;
                let kind = frame_kind(job.kind);
                match phase {
                    RcPhase::Pass1 => self.rc.observe_pass1(used, qp, kind),
                    RcPhase::Single | RcPhase::Pass2 => {
                        let _ = self.rc.update(pos, used, kind);
                    }
                }
            }
            Self::append_nal(out, &nal);
            // Pictures that later jobs reference stay in the DPB; every RPS
            // carries them (used or held) so the decoder keeps them marked.
            let after = live_displays(&jobs, pos + 1);
            if after.contains(&job.display) {
                dpb.push(picture::RefPic::new(recon, job.display as i32, field));
            }
            dpb.retain(|r| after.contains(&(r.poc as usize)));
            pos += 1;
        }
        Ok(())
    }
}

fn alloc_recon(h: &EncoderHeaders) -> [Plane; 3] {
    let (coded_w, coded_h) = (h.coded_width, h.coded_height);
    let (ccw, cch) = match h.chroma_format_idc {
        0 => (0, 0),
        1 => (coded_w / 2, coded_h / 2),
        2 => (coded_w / 2, coded_h),
        _ => (coded_w, coded_h),
    };
    [Plane::new(coded_w, coded_h), Plane::new(ccw, cch), Plane::new(ccw, cch)]
}

/// Parse one raw planar YUV frame into coded-size planes, edge-replicating
/// the region outside the requested cropped size (the SPS conformance window
/// crops it back on decode).
fn build_planes(h: &EncoderHeaders, yuv: &[u8]) -> Result<[Plane; 3]> {
    let (w, hgt) = (h.width, h.height);
    let (cw, ch) = match h.chroma_format_idc {
        0 => (0, 0),
        1 => (w / 2, hgt / 2),
        2 => (w / 2, hgt),
        _ => (w, hgt),
    };
    let bytes_per = if h.bit_depth_luma > 8 { 2 } else { 1 };
    let mut src = alloc_recon(h);
    let mut pos = 0usize;
    let dims = [(w, hgt), (cw, ch), (cw, ch)];
    for (c, pl) in src.iter_mut().enumerate() {
        let (pw, ph) = dims[c];
        let count = pw * ph;
        if count == 0 {
            continue;
        }
        if bytes_per == 1 {
            if pos + count > yuv.len() {
                return Err(crate::Error::invalid("encoder: short input frame"));
            }
            for y in 0..ph {
                let src_row = &yuv[pos + y * pw..pos + y * pw + pw];
                let dst_row = &mut pl.data[y * pl.stride..y * pl.stride + pw];
                for (dst, &s) in dst_row.iter_mut().zip(src_row) {
                    *dst = u16::from(s);
                }
            }
            pos += count;
        } else {
            if pos + count * 2 > yuv.len() {
                return Err(crate::Error::invalid("encoder: short input frame"));
            }
            for y in 0..ph {
                let src_row = &yuv[pos + y * pw * 2..pos + y * pw * 2 + pw * 2];
                let dst_row = &mut pl.data[y * pl.stride..y * pl.stride + pw];
                for (dst, chunk) in dst_row.iter_mut().zip(src_row.chunks_exact(2)) {
                    *dst = u16::from_le_bytes([chunk[0], chunk[1]]);
                }
            }
            pos += count * 2;
        }
        // Edge-replicate into the padded coded area: each row repeats its
        // rightmost real sample, then rows below the picture repeat the last
        // real (already right-padded) row.
        for y in 0..pl.height {
            let sy = y.min(ph - 1);
            let row = sy * pl.stride;
            let edge = pl.data[row + pw - 1];
            for x in pw..pl.width {
                pl.data[y * pl.stride + x] = edge;
            }
        }
        for y in ph..pl.height {
            let sy = ph - 1;
            for x in 0..pl.width {
                pl.data[y * pl.stride + x] = pl.data[sy * pl.stride + x];
            }
        }
    }
    if pos != yuv.len() {
        return Err(crate::Error::invalid("encoder: trailing bytes after last plane"));
    }
    Ok(src)
}
