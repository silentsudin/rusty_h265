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

mod bitwriter;
mod cabac_enc;
mod headers;
mod picture;
mod residual_enc;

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
    /// encode independent pictures in parallel (all-intra frames, and B
    /// pictures between already-coded anchors). Output is bit-identical for
    /// every worker count and independent of it.
    pub threads: u32,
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
}

impl EncoderConfig {
    pub(crate) fn headers(&self) -> EncoderHeaders {
        let reorder = if self.intra_period > 1 || self.b_frames > 0 { self.b_frames } else { 0 };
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
            inter_coding: self.intra_period > 1 || self.b_frames > 0,
            max_num_reorder_pics: reorder,
            max_dec_pic_buffering_minus1: if reorder == 0 { 1 } else { reorder + 1 },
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
        if self.b_frames > 0 {
            if self.intra_period < self.b_frames + 2 {
                return Err(crate::Error::invalid("encoder: b_frames requires intra_period >= b_frames + 2 so a future anchor exists"));
            }
            // Signalled DPB is `b_frames + 2` pictures (minus1 = b_frames + 1):
            // the two anchors, the B reorder slots, and room for the current
            // picture. It must stay within both the 16-picture hard limit and
            // the level's MaxDpbSize for the coded picture size.
            let dpb = self.b_frames + 2;
            let coded_w = self.width.div_ceil(8) * 8;
            let coded_h = self.height.div_ceil(8) * 8;
            let max_dpb = headers::max_dpb_size(coded_w, coded_h).min(16);
            if dpb > max_dpb {
                return Err(crate::Error::unsupported(format!(
                    "encoder: b_frames={} needs a DPB of {dpb} pictures, but level limits allow at most {max_dpb} for {}x{}",
                    self.b_frames, self.width, self.height
                )));
            }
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
    config.validate()?;
    let mut enc = Encoder::new(*config)?;
    let mut out = Vec::new();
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
/// POC (0-based within the GOP); `past`/`future` index other display positions
/// in the same GOP.
#[derive(Clone, Debug)]
struct FramePlan {
    display: usize,
    kind: headers::SliceKind,
    past: Option<usize>,
    future: Option<usize>,
}

/// Scheduling plan for one GOP chunk (or the whole all-intra sequence).
/// `bframes == 0`: I0, P1, P2, ... (each P references the previous picture).
/// With B pictures the anchor stride is `s = bframes + 1`; coding order is
/// IDR, anchor P at `s`, the B pictures at offsets 1..s, anchor P at `2s`,
/// those B pictures, and so on. Any trailing frames after the last anchor are
/// coded as a P chain. Every B picture references the past anchor and the
/// future anchor; anchors reference the previous anchor.
fn plan_gop(len: usize, bframes: usize) -> Vec<FramePlan> {
    let mut jobs = Vec::with_capacity(len);
    if len == 0 {
        return jobs;
    }
    jobs.push(FramePlan {
        display: 0,
        kind: headers::SliceKind::I,
        past: None,
        future: None,
    });
    if bframes == 0 {
        for i in 1..len {
            jobs.push(FramePlan {
                display: i,
                kind: headers::SliceKind::P,
                past: Some(i - 1),
                future: None,
            });
        }
        return jobs;
    }
    let stride = bframes + 1;
    let mut anchor = 0usize;
    while anchor + stride < len {
        let next = anchor + stride;
        jobs.push(FramePlan {
            display: next,
            kind: headers::SliceKind::P,
            past: Some(anchor),
            future: None,
        });
        for k in 1..stride {
            jobs.push(FramePlan {
                display: anchor + k,
                kind: headers::SliceKind::B,
                past: Some(anchor),
                future: Some(next),
            });
        }
        anchor = next;
    }
    let mut prev = anchor;
    for i in anchor + 1..len {
        jobs.push(FramePlan {
            display: i,
            kind: headers::SliceKind::P,
            past: Some(prev),
            future: None,
        });
        prev = i;
    }
    jobs
}

#[derive(Clone, Debug)]
/// Feedback ABR controller. QP follows the log ratio of actual to target bits
/// for the last picture (weighted by frame type) plus the accumulated error,
/// clamped to a legal QP. Deterministic and single-threaded by construction.
struct RateControl {
    target_bits_per_frame: f64,
    qp: f64,
    total_used: f64,
    total_target: f64,
}

impl RateControl {
    fn new(config: &EncoderConfig) -> Self {
        let fps = f64::from(config.fps_num.max(1)) / f64::from(config.fps_den.max(1));
        Self {
            target_bits_per_frame: f64::from(config.bitrate_kbps) * 1000.0 / fps,
            qp: f64::from(config.qp),
            total_used: 0.0,
            total_target: 0.0,
        }
    }

    fn current_qp(&self) -> i32 {
        self.qp.round().clamp(0.0, 51.0) as i32
    }

    /// One picture is done: fold its bits into the cumulative error and move
    /// the QP. The cumulative term is what makes the average hit the target
    /// even when I/P/B pictures cost very different numbers of bits; the
    /// instantaneous term reacts quickly to a single over/under-shooting
    /// picture but has the smaller weight so it cannot drive the loop alone.
    fn update(&mut self, used_bits: f64) {
        let target = self.target_bits_per_frame.max(1.0);
        self.total_used += used_bits;
        self.total_target += target;
        let inst = ((used_bits + 1.0) / target).log2();
        let total = ((self.total_used + 1.0) / (self.total_target + 1.0)).log2();
        let raw = 0.90f64.mul_add(total, 0.30 * inst);
        // Hysteresis: while the running average is over target only raise (or
        // hold) QP, and while it is under only lower it. Otherwise a single
        // cheap skip picture can undo several expensive ones and the loop
        // oscillates instead of converging.
        let step = if total > 0.03 {
            raw.max(0.05)
        } else if total < -0.03 {
            raw.min(-0.05)
        } else {
            raw
        };
        self.qp = (self.qp + step.clamp(-3.0, 3.0)).clamp(0.0, 51.0);
    }
}

/// Streaming HEVC encoder. Feed one complete planar picture per
/// [`encode_frame`](Self::encode_frame); the compressed Annex-B bytes are
/// appended to `out`.
///
/// Defaults (`intra_period = 1`, `b_frames = 0`, `bitrate_kbps = 0`,
/// `threads = 1`) encode every frame immediately as an independent IDR. With
/// an inter configuration frames are buffered into GOP chunks of
/// `intra_period` pictures and emitted in coding order; a B-frame chunk needs
/// the lookahead, so the first bytes of a GOP appear when its frames have been
/// supplied (or at `finish`). Buffered all-intra output is flushed every
/// `2 * threads` pictures (or per picture under ABR), so long streams do not
/// accumulate in memory. Output is deterministic: the same input and
/// configuration produce the same bytes for any thread count.
#[derive(Clone, Debug)]
pub struct Encoder {
    config: EncoderConfig,
    headers: EncoderHeaders,
    emitted_headers: bool,
    pending: Vec<Vec<u8>>,
    rc: RateControl,
}

impl Encoder {
    pub fn new(config: EncoderConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            headers: config.headers(),
            emitted_headers: false,
            pending: Vec::new(),
            rc: RateControl::new(&config),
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
        let expect = self.frame_bytes_len();
        if yuv.len() != expect {
            return Err(crate::Error::invalid(if yuv.len() < expect {
                "encoder: short input frame"
            } else {
                "encoder: trailing bytes after last plane"
            }));
        }
        self.pending.push(yuv.to_vec());
        // Bound the buffer: inter chunks are one GOP; sequential ABR flushes
        // per picture; threaded all-intra batches two pictures per worker.
        let batch = if self.config.intra_period > 1 {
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
        if !self.emitted_headers {
            Self::write_headers(&self.headers, out);
            self.emitted_headers = true;
        }
        Ok(())
    }

    fn flush_pending(&mut self, out: &mut Vec<u8>) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let frames = std::mem::take(&mut self.pending);
        if !self.emitted_headers {
            Self::write_headers(&self.headers, out);
            self.emitted_headers = true;
        }
        if self.config.intra_period == 1 {
            self.encode_all_intra_chunk(&frames, out)?;
        } else {
            self.encode_inter_chunk(&frames, out)?;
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
    fn encode_all_intra_chunk(&mut self, frames: &[Vec<u8>], out: &mut Vec<u8>) -> Result<()> {
        let threads = self.config.threads.max(1) as usize;
        if threads > 1 && frames.len() > 1 && self.config.bitrate_kbps == 0 {
            let workers = threads.min(frames.len());
            let h = &self.headers;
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
                            let mut nals = Vec::with_capacity(part.len());
                            for yuv in part {
                                let src = build_planes(h, yuv)?;
                                let mut recon = alloc_recon(h);
                                nals.push(picture::encode_idr_picture(h, &src, &mut recon)?);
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
        for yuv in frames {
            let qp = if self.config.bitrate_kbps > 0 {
                let qp = self.rc.current_qp();
                let h = EncoderHeaders { qp, ..self.headers.clone() };
                let src = build_planes(&h, yuv)?;
                let mut recon = alloc_recon(&h);
                let nal = picture::encode_idr_picture(&h, &src, &mut recon)?;
                let used = (nal.len() + 4) as f64 * 8.0;
                self.rc.update(used);
                nal
            } else {
                let src = build_planes(&self.headers, yuv)?;
                let mut recon = alloc_recon(&self.headers);
                picture::encode_idr_picture(&self.headers, &src, &mut recon)?
            };
            Self::append_nal(out, &qp);
        }
        Ok(())
    }

    /// Inter GOP chunk. Anchors (IDR/P) are encoded sequentially because each
    /// depends on the previous anchor; B pictures between two already-coded
    /// anchors are independent of each other and can be encoded in parallel
    /// when threading is on and rate control is off.
    fn encode_inter_chunk(&mut self, frames: &[Vec<u8>], out: &mut Vec<u8>) -> Result<()> {
        let jobs = plan_gop(frames.len(), self.config.b_frames as usize);
        let threads = self.config.threads.max(1) as usize;
        let parallel_b = threads > 1 && self.config.bitrate_kbps == 0;
        let mut dpb: Vec<(i32, [Plane; 3])> = Vec::with_capacity(4);
        let mut pos = 0usize;
        while pos < jobs.len() {
            let job = &jobs[pos];
            if job.kind == headers::SliceKind::B && parallel_b {
                // A run of B pictures: all references are in the DPB already.
                let mut end = pos;
                while end < jobs.len() && jobs[end].kind == headers::SliceKind::B {
                    end += 1;
                }
                let run = &jobs[pos..end];
                let h = &self.headers;
                // Never spawn more workers than configured: split the run into
                // contiguous chunks, one per worker (as all-intra does).
                let workers = threads.min(run.len()).max(1);
                let chunk = run.len().div_ceil(workers);
                let results: Vec<Result<Vec<Vec<u8>>>> = std::thread::scope(|scope| {
                    // Spawn all B-picture workers before joining any (see
                    // encode_all_intra_chunk).
                    #[allow(clippy::needless_collect)]
                    let handles: Vec<_> = run
                        .chunks(chunk)
                        .map(|part| {
                            let refs: Vec<_> = part
                                .iter()
                                .map(|j| {
                                    let past_idx = j.past.expect("B past");
                                    let future_idx = j.future.expect("B future");
                                    (
                                        j.display,
                                        dpb.iter().find(|(p, _)| *p == past_idx as i32).map(|(_, pl)| pl),
                                        past_idx,
                                        dpb.iter().find(|(p, _)| *p == future_idx as i32).map(|(_, pl)| pl),
                                        future_idx,
                                    )
                                })
                                .collect();
                            scope.spawn(move || -> Result<Vec<Vec<u8>>> {
                                let mut nals = Vec::with_capacity(refs.len());
                                for (display, past, past_idx, future, future_idx) in refs {
                                    let past = past.ok_or_else(|| crate::Error::invalid("encoder: missing past reference"))?;
                                    let future = future.ok_or_else(|| crate::Error::invalid("encoder: missing future reference"))?;
                                    let src = build_planes(h, &frames[display])?;
                                    let mut recon = alloc_recon(h);
                                    nals.push(picture::encode_picture(
                                        h,
                                        &src,
                                        &mut recon,
                                        picture::SliceSpec {
                                            kind: headers::SliceKind::B,
                                            poc: display as i32,
                                            past: Some((past, past_idx as i32)),
                                            future: Some((future, future_idx as i32)),
                                        },
                                    )?);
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
                prune_dpb(&mut dpb, &jobs[end..]);
                pos = end;
                continue;
            }
            // Anchor or sequential B.
            let qp = if self.config.bitrate_kbps > 0 { self.rc.current_qp() } else { self.headers.qp };
            let h = EncoderHeaders { qp, ..self.headers.clone() };
            let src = build_planes(&h, &frames[job.display])?;
            let mut recon = alloc_recon(&h);
            let past = job.past.map(|p| wpoc(&dpb, p).expect("past reference in DPB"));
            let future = job.future.map(|p| wpoc(&dpb, p).expect("future reference in DPB"));
            let spec = picture::SliceSpec {
                kind: job.kind,
                poc: job.display as i32,
                past: past.map(|pl| (pl, job.past.unwrap() as i32)),
                future: future.map(|pl| (pl, job.future.unwrap() as i32)),
            };
            let nal = picture::encode_picture(&h, &src, &mut recon, spec)?;
            if self.config.bitrate_kbps > 0 {
                let used = (nal.len() + 4) as f64 * 8.0;
                self.rc.update(used);
            }
            Self::append_nal(out, &nal);
            // Pictures that later jobs reference as anchors stay in the DPB.
            let is_needed_later = jobs[pos + 1..].iter().any(|j| j.past == Some(job.display) || j.future == Some(job.display));
            if is_needed_later {
                dpb.push((job.display as i32, recon));
            }
            prune_dpb(&mut dpb, &jobs[pos + 1..]);
            pos += 1;
        }
        Ok(())
    }
}

/// Drop reference pictures that no remaining job in the chunk refers to.
/// This keeps the encoder DPB at the two anchors a B run needs (plus the
/// previous anchor for a P anchor) regardless of GOP length.
fn prune_dpb(dpb: &mut Vec<(i32, [Plane; 3])>, remaining: &[FramePlan]) {
    dpb.retain(|(poc, _)| {
        let p = *poc as usize;
        remaining.iter().any(|j| j.past == Some(p) || j.future == Some(p))
    });
}

fn wpoc(dpb: &[(i32, [Plane; 3])], poc: usize) -> Option<&[Plane; 3]> {
    dpb.iter().find(|(p, _)| *p == poc as i32).map(|(_, pl)| pl)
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
                for x in 0..pw {
                    pl.data[y * pl.stride + x] = u16::from(yuv[pos + y * pw + x]);
                }
            }
            pos += count;
        } else {
            if pos + count * 2 > yuv.len() {
                return Err(crate::Error::invalid("encoder: short input frame"));
            }
            for y in 0..ph {
                for x in 0..pw {
                    let k = pos + 2 * (y * pw + x);
                    pl.data[y * pl.stride + x] = u16::from_le_bytes([yuv[k], yuv[k + 1]]);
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
