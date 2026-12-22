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
mod lookahead;
mod mc_enc;
mod picture;
mod rate_control;
mod rdoq;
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
    /// Number of B pictures between consecutive anchors (0 = P-only). They
    /// form a pyramid: the middle one is coded first and the others refer to
    /// it, so 3, 7 or 15 are the natural values and 7 compresses best on most
    /// content. Only valid when `intra_period >= b_frames + 2` so a future
    /// anchor exists, and when the pictures the pyramid keeps for reference
    /// fit the signalled level's `MaxDpbSize` for the coded picture size.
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
    /// past pictures in L0 and future pictures in L1. Values above 1 require
    /// enough DPB capacity for the signalled level: with `b_frames` 7, 1080p
    /// allows 2.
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
    /// Vary the quantiser inside each picture (default true): blocks that
    /// later pictures are predicted from get more bits. Applies to inter GOPs
    /// at constant QP.
    pub adaptive_qp: bool,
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
            adaptive_qp: true,
        }
    }
}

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
    /// `cu_qp_delta_enabled_flag`: blocks carry their own QP.
    pub adaptive_qp: bool,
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
    /// Pictures the decoder must hold, and how many it must reorder.
    fn dpb_needs(&self) -> (u32, u32) {
        if self.intra_period <= 1 && self.b_frames == 0 {
            return (1, 0);
        }
        // The plan repeats after a few mini-GOPs.
        let len = (self.intra_period as usize).min((self.b_frames as usize + 1) * 8 + 1);
        dpb_needs(&plan_gop(len, self.b_frames as usize, self.refs))
    }

    pub(crate) fn headers(&self) -> EncoderHeaders {
        let (dpb, reorder) = self.dpb_needs();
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
            max_dec_pic_buffering_minus1: dpb - 1,
            sao: self.sao,
            temporal_mvp: inter && self.temporal_mvp,
            weighted_pred: inter && self.weighted_pred,
            loop_filter: self.loop_filter,
            tiles: self.tiles.max(1),
            tile_rows: self.tile_rows,
            wpp: self.wpp,
            refs: if inter { self.refs.max(1) } else { 1 },
            adaptive_qp: self.adaptive_qp && inter && self.bitrate_kbps == 0,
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
            let (dpb, _) = self.dpb_needs();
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

/// One planned picture: its display index inside the GOP, how it is coded and
/// which already-coded pictures it uses.
#[derive(Clone, Debug)]
struct FramePlan {
    display: usize,
    kind: headers::SliceKind,
    /// Display indices of the L0 references, nearest first.
    l0: Vec<usize>,
    /// Display indices of the L1 references, nearest first.
    l1: Vec<usize>,
    /// Pyramid level: 0 for anchors, 1 for the first B split, and so on.
    layer: u32,
    /// Whether any later picture refers to this one.
    reference: bool,
}

/// Plan one GOP in coding order. Frame 0 is the IDR. Anchors follow every
/// `bframes + 1` frames (the last frame is always an anchor); the B pictures
/// between two anchors form a pyramid: the middle one is coded first and then
/// serves as a reference for both halves.
///
/// Every picture predicts from up to `refs` past and (for B) future pictures.
fn plan_gop(len: usize, bframes: usize, refs: u32) -> Vec<FramePlan> {
    use headers::SliceKind;
    fn pyramid(lo: usize, hi: usize, layer: u32, refs: usize, anchors: &[usize], chain: &mut Vec<usize>, jobs: &mut Vec<FramePlan>) {
        if hi - lo < 2 {
            return;
        }
        let mid = lo.midpoint(hi);
        let near = |past: bool| {
            let mut v: Vec<usize> = anchors.iter().chain(chain.iter()).copied().filter(|&d| if past { d < mid } else { d > mid }).collect();
            v.sort_unstable_by_key(|&d| d.abs_diff(mid));
            v.truncate(refs);
            v
        };
        jobs.push(FramePlan {
            display: mid,
            kind: SliceKind::B,
            l0: near(true),
            l1: near(false),
            layer,
            reference: hi - lo > 2,
        });
        chain.push(mid);
        pyramid(lo, mid, layer + 1, refs, anchors, chain, jobs);
        pyramid(mid, hi, layer + 1, refs, anchors, chain, jobs);
        chain.pop();
    }
    let refs = refs.max(1) as usize;
    let mut jobs = Vec::with_capacity(len);
    if len == 0 {
        return jobs;
    }
    jobs.push(FramePlan {
        display: 0,
        kind: SliceKind::I,
        l0: Vec::new(),
        l1: Vec::new(),
        layer: 0,
        reference: len > 1,
    });
    let mut anchors = vec![0usize];
    while let Some(&last) = anchors.last().filter(|&&l| l + 1 < len) {
        let next = (last + bframes + 1).min(len - 1);
        jobs.push(FramePlan {
            display: next,
            kind: SliceKind::P,
            l0: anchors.iter().rev().take(refs).copied().collect(),
            l1: Vec::new(),
            layer: 0,
            reference: next + 1 < len || next - last > 1,
        });
        anchors.push(next);
        // Pictures this pyramid may use: the new anchor and the `refs` before it.
        let from = anchors.len().saturating_sub(refs + 1);
        let recent = anchors[from..].to_vec();
        pyramid(last, next, 1, refs, &recent, &mut Vec::new(), &mut jobs);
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

/// Pictures the decoder must hold (current one included) and the reorder depth
/// for a coding order, by running the output process of Annex C.5.2.
fn dpb_needs(jobs: &[FramePlan]) -> (u32, u32) {
    let reorder = (0..jobs.len()).map(|i| jobs[..i].iter().filter(|j| j.display > jobs[i].display).count()).max().unwrap_or(0);
    let mut waiting: Vec<usize> = Vec::new();
    let mut held = 1;
    for (i, job) in jobs.iter().enumerate() {
        let live = live_displays(jobs, i);
        let stored = jobs[..i].iter().filter(|j| live.contains(&j.display) || waiting.contains(&j.display)).count();
        held = held.max(stored + 1);
        waiting.push(job.display);
        waiting.sort_unstable();
        while waiting.len() > reorder {
            waiting.remove(0);
        }
    }
    (held as u32, reorder as u32)
}

/// QP offset of a planned picture on top of its per-block offsets, which are
/// zero or negative on average and already favour referenced pictures. The
/// common part keeps a given `qp` at about the quality it has without them.
fn adaptive_offset(job: &FramePlan) -> i32 {
    match job.kind {
        headers::SliceKind::I => -4,
        headers::SliceKind::P => -2,
        headers::SliceKind::B => i32::from(!job.reference),
    }
}

/// QP offset of a planned picture without per-block offsets: the more
/// pictures build on it, the finer.
fn qp_offset(job: &FramePlan) -> i32 {
    match job.kind {
        headers::SliceKind::I => -3,
        headers::SliceKind::P => 0,
        headers::SliceKind::B if job.reference => 1 + job.layer.min(2) as i32,
        headers::SliceKind::B => 4,
    }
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

    /// Encode one GOP. With rate control pictures are coded strictly in order,
    /// because each QP depends on the size of the previous picture. Otherwise
    /// every picture whose references are finished may run.
    fn encode_inter_chunk(&mut self, frames: &[&[u8]], out: &mut Vec<u8>, phase: RcPhase) -> Result<()> {
        let jobs = plan_gop(frames.len(), self.config.b_frames as usize, self.config.refs);
        if self.config.bitrate_kbps == 0 {
            return self.encode_planned(frames, &jobs, out);
        }
        let mut dpb: Vec<picture::RefPic> = Vec::new();
        for (pos, job) in jobs.iter().enumerate() {
            self.check_abandoned()?;
            let qp = match phase {
                RcPhase::Pass2 => self.rc.qp_for_pass2(pos),
                RcPhase::Single | RcPhase::Pass1 => self.rc.current_qp(),
            };
            let h = EncoderHeaders { qp, ..self.headers.clone() };
            let src = build_planes(&h, frames[job.display])?;
            let mut recon = alloc_recon(&h);
            let mut field = picture::MotionField::default();
            let find = |d: &usize| dpb.iter().find(|r| r.poc == *d as i32).ok_or_else(|| crate::Error::invalid("encoder: missing reference"));
            let l0: Vec<_> = job.l0.iter().map(find).collect::<Result<_>>()?;
            let l1: Vec<_> = job.l1.iter().map(find).collect::<Result<_>>()?;
            let live: Vec<i32> = already_coded(&jobs, pos);
            let nal = picture::encode_tracked_inner(&h, &src, &mut recon, job.spec(&l0, &l1, &live), &mut field, None, job.reference)?;
            let used = (nal.len() + 4) as f64 * 8.0;
            let kind = frame_kind(job.kind);
            match phase {
                RcPhase::Pass1 => self.rc.observe_pass1(used, qp, kind),
                RcPhase::Single | RcPhase::Pass2 => {
                    let _ = self.rc.update(pos, used, kind);
                }
            }
            Self::append_nal(out, &nal);
            if job.reference {
                dpb.push(picture::RefPic::new(recon, job.display as i32, field));
            }
            let after = live_displays(&jobs, pos + 1);
            dpb.retain(|r| after.contains(&(r.poc as usize)));
        }
        Ok(())
    }

    /// Constant-QP GOP: workers take pictures in coding order as soon as their
    /// references are ready. A picture is published to its dependants once it
    /// is reconstructed; its bits are written afterwards.
    fn encode_planned(&self, frames: &[&[u8]], jobs: &[FramePlan], out: &mut Vec<u8>) -> Result<()> {
        struct State {
            started: Vec<bool>,
            refs: Vec<Option<std::sync::Arc<picture::RefPic>>>,
            /// Pictures that still need the reference at each display index.
            users: Vec<usize>,
            nals: Vec<Option<Vec<u8>>>,
            written: usize,
            error: Option<crate::Error>,
        }
        let threads = self.config.threads.max(1) as usize;
        let offsets = if self.headers.adaptive_qp {
            lookahead::qp_offsets(&self.headers, frames, jobs)
        } else {
            Vec::new()
        };
        let workers = threads.min(6);
        let mut users = vec![0usize; frames.len()];
        for d in jobs.iter().flat_map(|j| j.l0.iter().chain(&j.l1)) {
            users[*d] += 1;
        }
        let state = std::sync::Mutex::new(State {
            started: vec![false; jobs.len()],
            refs: vec![None; frames.len()],
            users,
            nals: vec![None; jobs.len()],
            written: 0,
            error: None,
        });
        let changed = std::sync::Condvar::new();
        let lock = || state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // Deferring the bits needs decision rows of a single slice, and a
        // reference that does not depend on the replayed picture.
        let h = &self.headers;
        let can_defer = h.sao && !h.wpp && h.tiles == 1 && h.tile_rows_eff() == 1 && h.chroma_format_idc != 3;
        let run = |pos: usize, l0: &[std::sync::Arc<picture::RefPic>], l1: &[std::sync::Arc<picture::RefPic>]| -> Result<Vec<u8>> {
            self.check_abandoned()?;
            let job = &jobs[pos];
            let share = if job.layer == 0 { 2 } else { 4 };
            let base = self.headers.qp + if offsets.is_empty() { qp_offset(job) } else { adaptive_offset(job) };
            let qps: Option<Vec<u8>> = offsets.get(job.display).map(|o| o.iter().map(|v| (base + v.round() as i32).clamp(0, 51) as u8).collect());
            let mean = qps.as_ref().map_or(base, |q| {
                let sum: usize = q.iter().map(|&v| usize::from(v)).sum();
                ((sum + q.len() / 2) / q.len()) as i32
            });
            let h = EncoderHeaders {
                qp: mean.clamp(0, 51),
                threads: threads.div_ceil(share) as u32,
                ..self.headers.clone()
            };
            let src = build_planes(&h, frames[job.display])?;
            let mut recon = alloc_recon(&h);
            let mut field = picture::MotionField::default();
            let l0: Vec<_> = l0.iter().map(std::sync::Arc::as_ref).collect();
            let l1: Vec<_> = l1.iter().map(std::sync::Arc::as_ref).collect();
            let live = already_coded(jobs, pos);
            let spec = picture::SliceSpec {
                qps: qps.as_deref(),
                ..job.spec(&l0, &l1, &live)
            };
            let mut deferred = None;
            let slot = (job.reference && can_defer).then_some(&mut deferred);
            let nal = picture::encode_tracked_inner(&h, &src, &mut recon, spec, &mut field, slot, job.reference)?;
            if job.reference {
                lock().refs[job.display] = Some(std::sync::Arc::new(picture::RefPic::new(recon, job.display as i32, field)));
                changed.notify_all();
            }
            match deferred {
                Some(d) => d.replay(&h, &src, spec),
                None => Ok(nal),
            }
        };
        let work = || loop {
            let (pos, l0, l1) = {
                let mut st = lock();
                loop {
                    if st.error.is_some() || st.started.iter().all(|&s| s) {
                        return;
                    }
                    let ready = (0..jobs.len()).find(|&i| !st.started[i] && jobs[i].l0.iter().chain(&jobs[i].l1).all(|&d| st.refs[d].is_some()));
                    if let Some(i) = ready.filter(|&i| i < st.written + 4 * workers.max(4)) {
                        st.started[i] = true;
                        let take = |list: &[usize]| list.iter().filter_map(|&d| st.refs[d].clone()).collect::<Vec<_>>();
                        break (i, take(&jobs[i].l0), take(&jobs[i].l1));
                    }
                    st = changed.wait(st).unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(pos, &l0, &l1))).unwrap_or_else(|_| Err(crate::Error::invalid("encoder worker panicked")));
            drop((l0, l1));
            let mut st = lock();
            match result {
                Ok(nal) => st.nals[pos] = Some(nal),
                Err(e) => st.error = st.error.take().or(Some(e)),
            }
            while st.written < jobs.len() && st.nals[st.written].is_some() {
                st.written += 1;
            }
            for &d in jobs[pos].l0.iter().chain(&jobs[pos].l1) {
                st.users[d] -= 1;
                if st.users[d] == 0 {
                    st.refs[d] = None;
                }
            }
            drop(st);
            changed.notify_all();
        };
        std::thread::scope(|scope| {
            for _ in 1..workers {
                scope.spawn(work);
            }
            work();
        });
        let state = state.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(e) = state.error {
            return Err(e);
        }
        for nal in state.nals.iter().flatten() {
            Self::append_nal(out, nal);
        }
        Ok(())
    }
}

/// POCs of the pictures coded before `pos` that it or a later one refers to.
fn already_coded(jobs: &[FramePlan], pos: usize) -> Vec<i32> {
    let live = live_displays(jobs, pos);
    jobs[..pos].iter().map(|j| j.display).filter(|d| live.contains(d)).map(|d| d as i32).collect()
}

impl FramePlan {
    fn spec<'a>(&self, l0: &'a [&'a picture::RefPic], l1: &'a [&'a picture::RefPic], live: &'a [i32]) -> picture::SliceSpec<'a> {
        picture::SliceSpec {
            kind: self.kind,
            poc: self.display as i32,
            l0,
            l1,
            live,
            collocated_from_l0: true,
            collocated_ref_idx: 0,
            weights: None,
            qps: None,
            disposable: !self.reference,
        }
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

#[cfg(test)]
mod gop_tests {
    use super::*;

    /// The SPS promises one DPB size and reorder depth for the whole stream.
    /// They must cover GOPs of every length, and every picture must be coded
    /// once, after its references.
    #[test]
    fn declared_dpb_covers_every_gop() {
        for b_frames in 0..=16u32 {
            for refs in 1..=4 {
                let config = EncoderConfig {
                    intra_period: 200,
                    b_frames,
                    refs,
                    ..Default::default()
                };
                let (dpb, reorder) = config.dpb_needs();
                for len in (1..=40).chain([97, 199, 200]) {
                    let jobs = plan_gop(len, b_frames as usize, refs);
                    let (need, depth) = dpb_needs(&jobs);
                    assert!(need <= dpb && depth <= reorder, "b={b_frames} refs={refs} len={len}: {need}/{depth} exceed {dpb}/{reorder}");
                    let mut shown: Vec<_> = jobs.iter().map(|j| j.display).collect();
                    for (i, job) in jobs.iter().enumerate() {
                        assert!(job.l0.iter().chain(&job.l1).all(|d| shown[..i].contains(d)));
                        assert!(job.l0.iter().all(|&d| d < job.display) && job.l1.iter().all(|&d| d > job.display));
                        let used = jobs[i + 1..].iter().any(|j| j.l0.iter().chain(&j.l1).any(|&d| d == job.display));
                        assert_eq!(job.reference, used, "b={b_frames} refs={refs} len={len} picture {}", job.display);
                    }
                    shown.sort_unstable();
                    assert!(shown.into_iter().eq(0..len));
                }
            }
        }
    }
}
