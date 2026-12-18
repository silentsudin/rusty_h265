//! HEVC encoder: a pure-Rust counterpart to the decoder, sharing its tables,
//! intra prediction, transforms and accelerator kernels.
//!
//! The first shipping profile is **all-intra**: every frame is a closed IDR
//! picture, so the encoder needs no motion search, no rate control and no
//! reconstructed-picture DPB. That is a complete, standards-compliant HEVC
//! Main / Main 10 stream that any decoder (including [`crate::Decoder`] and
//! `ffmpeg`) can play, and the natural starting point for inter coding.
//!
//! Encoding is deterministic: the same input bytes and [`EncoderConfig`]
//! always produce the same bitstream on every machine.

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
    /// `chroma_format_idc`: 0 = 4:0:0, 1 = 4:2:0, 3 = 4:4:4. 4:2:2 is not
    /// implemented by the encoder yet.
    pub chroma_format_idc: u8,
    /// Luma bit depth, 8, 10 or 12.
    pub bit_depth_luma: u8,
    /// Chroma bit depth, equal to `bit_depth_luma` in every supported profile.
    pub bit_depth_chroma: u8,
    /// Quantisation parameter, 0..=51 (0 = lossless-ish, 51 = coarsest).
    pub qp: i32,
    /// Frame rate numerator for the SPS VUI (informational).
    pub fps_num: u32,
    /// Frame rate denominator for the SPS VUI (informational).
    pub fps_den: u32,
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
}

impl EncoderConfig {
    pub(crate) fn headers(&self) -> EncoderHeaders {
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
        }
    }

    /// Check that the geometry, chroma format, bit depth and QP are values the
    /// encoder can actually code.
    pub fn validate(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 {
            return Err(crate::Error::invalid("encoder: width and height must be non-zero"));
        }
        if !matches!(self.chroma_format_idc, 0 | 1 | 3) {
            return Err(crate::Error::unsupported("encoder: chroma format (only 4:0:0, 4:2:0 and 4:4:4)"));
        }
        if !matches!(self.bit_depth_luma, 8 | 10 | 12) || self.bit_depth_chroma != self.bit_depth_luma {
            return Err(crate::Error::unsupported("encoder: bit depth (only matching 8/10/12-bit luma/chroma)"));
        }
        if !(0..=51).contains(&self.qp) {
            return Err(crate::Error::invalid("encoder: qp must be in 0..=51"));
        }
        // A 4:2:0 conformance window is signalled in chroma samples, so the
        // cropped luma dimensions must be even; 4:4:4 and 4:0:0 can crop to
        // any size in one-sample steps.
        if self.chroma_format_idc == 1 && (self.width % 2 != 0 || self.height % 2 != 0) {
            return Err(crate::Error::unsupported("encoder: 4:2:0 needs even width and height (use 4:4:4 for odd sizes)"));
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
/// cropped dimensions from `config`. Every frame is an IDR picture.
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
#[derive(Clone, Debug)]
pub struct Encoder {
    headers: EncoderHeaders,
    frame_index: u64,
    emitted_headers: bool,
}

impl Encoder {
    pub fn new(config: EncoderConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            headers: config.headers(),
            frame_index: 0,
            emitted_headers: false,
        })
    }

    pub fn config(&self) -> EncoderConfig {
        let h = &self.headers;
        EncoderConfig {
            width: h.width,
            height: h.height,
            chroma_format_idc: h.chroma_format_idc,
            bit_depth_luma: h.bit_depth_luma,
            bit_depth_chroma: h.bit_depth_chroma,
            qp: h.qp,
            fps_num: h.fps_num,
            fps_den: h.fps_den,
        }
    }

    /// Size in bytes of one raw planar input frame for this configuration:
    /// `width * height` luma samples plus the two chroma planes, one byte per
    /// sample at 8 bits and two little-endian bytes at 10/12 bits. Callers
    /// reading raw YUV split the file into frames of this length.
    pub fn frame_bytes_len(&self) -> usize {
        let h = &self.headers;
        let samples = match h.chroma_format_idc {
            0 => h.width * h.height,
            1 => h.width * h.height + 2 * (h.width / 2) * (h.height / 2),
            _ => 3 * h.width * h.height,
        };
        samples * if h.bit_depth_luma > 8 { 2 } else { 1 }
    }

    /// Encode one planar picture and append its Annex-B NAL units (parameter
    /// sets on the first call, then one IDR slice) to `out`. Every picture is
    /// an independent IDR; `pts` is accepted for API symmetry with streaming
    /// decoders and is not stored in the bitstream (the decoder assigns output
    /// PTS in presentation order, which for all-intra equals input order).
    pub fn encode_frame(&mut self, yuv: &[u8], pts: Option<i64>, out: &mut Vec<u8>) -> Result<()> {
        let _ = pts;
        self.write_frame(yuv, out)
    }

    /// Finish the stream. All-intra has no delayed pictures, so this only
    /// ensures the parameter sets have been written.
    pub fn finish(&mut self, out: &mut Vec<u8>) -> Result<()> {
        if !self.emitted_headers {
            Self::write_headers(&self.headers, out);
            self.emitted_headers = true;
        }
        Ok(())
    }

    fn write_headers(h: &EncoderHeaders, out: &mut Vec<u8>) {
        for nal in [headers::vps_nal(h), headers::sps_nal(h), headers::pps_nal(h)] {
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(&nal);
        }
    }

    fn write_frame(&mut self, yuv: &[u8], out: &mut Vec<u8>) -> Result<()> {
        if !self.emitted_headers {
            Self::write_headers(&self.headers, out);
            self.emitted_headers = true;
        }
        let h = self.headers.clone();
        let (w, hgt) = (h.width, h.height);
        let (cw, ch) = match h.chroma_format_idc {
            0 => (0, 0),
            1 => (w / 2, hgt / 2),
            _ => (w, hgt),
        };
        let (coded_w, coded_h) = (h.coded_width, h.coded_height);
        let (ccw, cch) = match h.chroma_format_idc {
            0 => (0, 0),
            1 => (coded_w / 2, coded_h / 2),
            _ => (coded_w, coded_h),
        };
        let bytes_per = if h.bit_depth_luma > 8 { 2 } else { 1 };
        // Coded planes (multiples of 8). Pixels outside the requested w x h
        // are edge-replicated before encoding; the SPS conformance window
        // crops the decoded output back to w x h.
        let mut src = [Plane::new(coded_w, coded_h), Plane::new(ccw, cch), Plane::new(ccw, cch)];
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
            // Edge-replicate into the padded coded area.
            for y in 0..pl.height {
                let sy = y.min(ph - 1);
                let row = sy * pl.stride;
                let edge = pl.data[row + pw - 1];
                for x in pw..pl.width {
                    pl.data[y * pl.stride + x] = if y < ph { pl.data[row + x] } else { edge };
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
        let mut recon = [Plane::new(coded_w, coded_h), Plane::new(ccw, cch), Plane::new(ccw, cch)];
        let nal = picture::encode_idr_picture(&h, &src, &mut recon)?;
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&nal);
        self.frame_index += 1;
        Ok(())
    }
}
