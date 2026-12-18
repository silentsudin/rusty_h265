//! End-to-end tests for the HEVC all-intra encoder: encode raw YUV with the
//! public API (or the CLI), decode the resulting Annex-B stream with this
//! crate's own decoder (and, when available, ffmpeg), and check geometry,
//! frame count, determinism and reconstruction quality.

use rusty_h265::encoder::{encode_all, Encoder, EncoderConfig};
use rusty_h265::Decoder;
use std::path::PathBuf;
use std::process::Command;

/// Deterministic synthetic planar content. `chroma_format_idc`: 0 (4:0:0),
/// 1 (4:2:0) or 3 (4:4:4); samples are stored as u8 (8-bit) or little-endian
/// u16 (10/12-bit), exactly the encoder's raw input layout.
fn synth_frame(w: usize, h: usize, chroma: u8, bit_depth: u8, frame: usize) -> Vec<u8> {
    let max = (1u32 << bit_depth) - 1;
    let wide = bit_depth > 8;
    let (cw, ch) = match chroma {
        0 => (0, 0),
        1 => (w / 2, h / 2),
        _ => (w, h),
    };
    let mut out = Vec::new();
    let mut push_plane = |pw: usize, ph: usize, c: usize| {
        for y in 0..ph {
            for x in 0..pw {
                // Smooth gradient plus a few moving blocks and a ripple so the
                // encoder sees flat regions, edges and texture in one frame.
                let base = (3 * x + 2 * y + 13 * frame) as i64;
                let block = if ((x / 9) + (y / 7) + frame) % 4 == 0 { 31 } else { 0 };
                let ripple = (((x * 5 + y * 3 + c * 11) % 19) as i64) - 9;
                let v = (64 + base + block + ripple + 41 * c as i64) % (i64::from(max) + 1);
                let v = v.clamp(0, i64::from(max)) as u32;
                if wide {
                    out.extend_from_slice(&(v as u16).to_le_bytes());
                } else {
                    out.push(v as u8);
                }
            }
        }
    };
    push_plane(w, h, 0);
    if chroma != 0 {
        push_plane(cw, ch, 1);
        push_plane(cw, ch, 2);
    }
    out
}

fn cfg(w: usize, h: usize, chroma: u8, bit_depth: u8, qp: i32) -> EncoderConfig {
    EncoderConfig {
        width: w,
        height: h,
        chroma_format_idc: chroma,
        bit_depth_luma: bit_depth,
        bit_depth_chroma: bit_depth,
        qp,
        fps_num: 30,
        fps_den: 1,
    }
}

struct Decoded {
    frames: Vec<Vec<u8>>,
    widths: Vec<usize>,
    heights: Vec<usize>,
    bit_depths: Vec<u8>,
    errors: u64,
    taken_error: Option<rusty_h265::Error>,
}

fn decode_stream(stream: &[u8]) -> Decoded {
    let mut dec = Decoder::new();
    dec.verify_sei = false;
    dec.push_annexb(stream, None).expect("push_annexb");
    dec.flush();
    let mut d = Decoded {
        frames: Vec::new(),
        widths: Vec::new(),
        heights: Vec::new(),
        bit_depths: Vec::new(),
        errors: 0,
        taken_error: None,
    };
    while let Ok(f) = dec.next_frame() {
        let mut yuv = Vec::new();
        f.write_yuv(&mut yuv);
        d.frames.push(yuv);
        d.widths.push(f.width);
        d.heights.push(f.height);
        d.bit_depths.push(f.bit_depth());
    }
    d.errors = dec.stats.errors;
    d.taken_error = dec.take_error();
    d
}

/// Per-sample PSNR (dB) between two raw planar frames of the same layout.
fn psnr(a: &[u8], b: &[u8], wide: bool, peak: f64) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut sse = 0f64;
    let n = if wide { a.len() / 2 } else { a.len() };
    for i in 0..n {
        let (x, y) = if wide {
            (f64::from(u16::from_le_bytes([a[2 * i], a[2 * i + 1]])), f64::from(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])))
        } else {
            (f64::from(a[i]), f64::from(b[i]))
        };
        sse = (x - y).mul_add(x - y, sse);
    }
    let mse = sse / n as f64;
    10.0 * ((peak * peak) / mse.max(1e-12)).log10()
}

fn roundtrip(w: usize, h: usize, chroma: u8, bit_depth: u8, qp: i32, nframes: usize, min_psnr: f64) {
    let frames: Vec<Vec<u8>> = (0..nframes).map(|f| synth_frame(w, h, chroma, bit_depth, f)).collect();
    let c = cfg(w, h, chroma, bit_depth, qp);
    let stream = encode_all(&c, &frames).expect("encode");
    assert!(stream.len() > 8, "stream should contain VPS/SPS/PPS/slices");
    // Annex-B start code before VPS.
    assert_eq!(&stream[..4], &[0, 0, 0, 1]);
    let d = decode_stream(&stream);
    assert_eq!(d.taken_error, None, "decoder error on encoded stream: {:?}", d.taken_error);
    assert_eq!(d.errors, 0);
    assert_eq!(d.frames.len(), nframes, "frame count");
    let peak = f64::from((1u32 << bit_depth) - 1);
    for (i, got) in d.frames.iter().enumerate() {
        assert_eq!((d.widths[i], d.heights[i]), (w, h), "cropped dimensions");
        assert_eq!(d.bit_depths[i], bit_depth);
        assert_eq!(got.len(), frames[i].len(), "output frame byte size");
        let p = psnr(&frames[i], got, bit_depth > 8, peak);
        assert!(p >= min_psnr, "frame {i}: PSNR {p:.2} dB < {min_psnr} dB");
    }
}

#[test]
fn roundtrip_420_8bit_multiframe() {
    roundtrip(64, 48, 1, 8, 26, 3, 35.0);
}

#[test]
fn roundtrip_420_even_non_multiple_of_8() {
    // Coded as 104x64 with a conformance window cropping to 100x60.
    roundtrip(100, 60, 1, 8, 26, 2, 32.0);
}

#[test]
fn roundtrip_444_odd_dimensions() {
    // 33x17 is only representable as a conformed window in 4:4:4 / 4:0:0.
    roundtrip(33, 17, 3, 8, 24, 2, 30.0);
}

#[test]
fn roundtrip_400_odd_dimensions() {
    roundtrip(33, 17, 0, 8, 24, 2, 30.0);
}

#[test]
fn roundtrip_high_bit_depth() {
    roundtrip(64, 48, 1, 10, 26, 2, 36.0);
    roundtrip(48, 32, 3, 12, 26, 2, 36.0);
    roundtrip(41, 23, 0, 10, 26, 1, 34.0);
}

#[test]
fn qp_changes_rate_and_distortion() {
    let (w, h) = (80, 48);
    let frames = vec![synth_frame(w, h, 1, 8, 0), synth_frame(w, h, 1, 8, 1)];
    let low = encode_all(&cfg(w, h, 1, 8, 20), &frames).unwrap();
    let high = encode_all(&cfg(w, h, 1, 8, 40), &frames).unwrap();
    assert!(high.len() < low.len(), "qp40 stream {} should be smaller than qp20 {}", high.len(), low.len());
    let dl = decode_stream(&low);
    let dh = decode_stream(&high);
    let pl = psnr(&frames[0], &dl.frames[0], false, 255.0);
    let ph = psnr(&frames[0], &dh.frames[0], false, 255.0);
    assert!(pl > ph + 2.0, "qp20 PSNR {pl:.2} should exceed qp40 {ph:.2}");
}

#[test]
fn encoding_is_deterministic_and_headers_are_emitted_once() {
    let (w, h) = (48, 32);
    let frames: Vec<Vec<u8>> = (0..4).map(|f| synth_frame(w, h, 1, 8, f)).collect();
    let c = cfg(w, h, 1, 8, 27);
    let a = encode_all(&c, &frames).unwrap();
    let b = encode_all(&c, &frames).unwrap();
    assert_eq!(a, b, "encoder must be deterministic");
    // Four IDR slices = four VCL NALs; VPS/SPS/PPS appear once each at the start.
    let starts: Vec<usize> = (0..a.len().saturating_sub(4)).filter(|&i| a[i..i + 4] == [0, 0, 0, 1]).map(|i| i + 4).collect();
    assert_eq!(starts.len(), 7, "expected 3 parameter sets + 4 slices");
    let types: Vec<u8> = starts.iter().map(|&p| (a[p] >> 1) & 0x3f).collect();
    assert_eq!(types, vec![32, 33, 34, 19, 19, 19, 19]);
}

#[test]
fn incremental_encoder_matches_encode_all() {
    let (w, h) = (48, 32);
    let frames: Vec<Vec<u8>> = (0..3).map(|f| synth_frame(w, h, 1, 8, f)).collect();
    let c = cfg(w, h, 1, 10, 25);
    let frames10: Vec<Vec<u8>> = (0..3).map(|f| synth_frame(w, h, 1, 10, f)).collect();
    let mut enc = Encoder::new(c).unwrap();
    assert_eq!(enc.config().width, w);
    let mut out = Vec::new();
    for (i, f) in frames10.iter().enumerate() {
        assert_eq!(enc.frame_bytes_len(), f.len());
        enc.encode_frame(f, Some(100 + i as i64), &mut out).unwrap();
    }
    enc.finish(&mut out).unwrap();
    let all = encode_all(&c, &frames10).unwrap();
    assert_eq!(out, all, "Encoder::encode_frame/finish must match encode_all");
    let d = decode_stream(&out);
    assert_eq!(d.frames.len(), 3);
    let _ = frames;
}

#[test]
fn encoder_rejects_bad_configs_and_inputs() {
    // 4:2:0 cannot represent an odd cropped dimension via chroma-unit offsets.
    assert!(cfg(33, 16, 1, 8, 26).validate().is_err());
    assert!(cfg(32, 17, 1, 8, 26).validate().is_err());
    // 4:2:2 is not supported by the encoder.
    assert!(cfg(32, 32, 2, 8, 26).validate().is_err());
    // Mismatched bit depths / out-of-range QP.
    let mut bad = cfg(32, 32, 1, 8, 26);
    bad.bit_depth_chroma = 10;
    assert!(bad.validate().is_err());
    assert!(cfg(32, 32, 1, 8, 52).validate().is_err());
    assert!(cfg(0, 32, 1, 8, 26).validate().is_err());
    assert!(cfg(32, 32, 1, 9, 26).validate().is_err());
    // Short and long frame buffers are rejected without panicking.
    let c = cfg(32, 32, 1, 8, 26);
    let mut enc = Encoder::new(c).unwrap();
    let mut out = Vec::new();
    assert!(enc.encode_frame(&[0u8; 10], None, &mut out).is_err());
    assert!(enc.encode_frame(&vec![0u8; 32 * 32 * 3 / 2 + 1], None, &mut out).is_err());
}

#[test]
fn cli_encode_modes_agree_and_decode() {
    let (w, h) = (64, 48);
    let frames: Vec<Vec<u8>> = (0..2).map(|f| synth_frame(w, h, 1, 8, f)).collect();
    let yuv: Vec<u8> = frames.concat();
    let mut dir = std::env::temp_dir();
    dir.push(format!("rusty_h265_enc_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let in_path: PathBuf = dir.join("in.yuv");
    let out1: PathBuf = dir.join("a.hevc");
    let out2: PathBuf = dir.join("b.hevc");
    let dec_path: PathBuf = dir.join("out.yuv");
    std::fs::write(&in_path, &yuv).unwrap();

    let bin = env!("CARGO_BIN_EXE_rusty_h265");
    let enc_bin = env!("CARGO_BIN_EXE_rusty_h265_enc");
    let s1 = Command::new(enc_bin)
        .args([in_path.to_str().unwrap(), out1.to_str().unwrap(), "--width", "64", "--height", "48", "--qp", "26"])
        .output()
        .expect("run rusty_h265_enc");
    assert!(s1.status.success(), "rusty_h265_enc failed: {}", String::from_utf8_lossy(&s1.stderr));
    let stdout = String::from_utf8_lossy(&s1.stdout);
    assert!(stdout.contains("frames=2"), "stats: {stdout}");
    let s2 = Command::new(bin)
        .args(["encode", in_path.to_str().unwrap(), out2.to_str().unwrap(), "--width=64", "--height=48", "--qp=26"])
        .output()
        .expect("run rusty_h265 encode");
    assert!(s2.status.success(), "rusty_h265 encode failed: {}", String::from_utf8_lossy(&s2.stderr));
    let a = std::fs::read(&out1).unwrap();
    let b = std::fs::read(&out2).unwrap();
    assert_eq!(a, b, "the two encode CLI spellings must agree");
    assert!(a.len() >= 8);

    let s3 = Command::new(bin)
        .args([out1.to_str().unwrap(), dec_path.to_str().unwrap(), "--threads", "2"])
        .output()
        .expect("run decoder");
    assert!(s3.status.success(), "decode CLI failed: {}", String::from_utf8_lossy(&s3.stderr));
    let decoded = std::fs::read(&dec_path).unwrap();
    let d = decode_stream(&a);
    assert_eq!(d.frames.len(), 2);
    assert_eq!(decoded, d.frames.concat(), "CLI decode output equals library decode");
    let p = psnr(&frames[0], &d.frames[0], false, 255.0);
    assert!(p > 33.0, "PSNR {p:.2}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffmpeg_accepts_the_encoded_stream_when_available() {
    let (w, h) = (64, 48);
    let frames: Vec<Vec<u8>> = (0..2).map(|f| synth_frame(w, h, 1, 8, f)).collect();
    let stream = encode_all(&cfg(w, h, 1, 8, 26), &frames).unwrap();
    let mut dir = std::env::temp_dir();
    dir.push(format!("rusty_h265_enc_ff_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let hevc = dir.join("t.hevc");
    let out_yuv = dir.join("t.yuv");
    std::fs::write(&hevc, &stream).unwrap();
    let probe = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-i", hevc.to_str().unwrap(), "-f", "rawvideo", "-pix_fmt", "yuv420p", out_yuv.to_str().unwrap()])
        .output();
    match probe {
        Ok(o) => {
            assert!(o.status.success(), "ffmpeg decode failed: {}", String::from_utf8_lossy(&o.stderr));
            let ff = std::fs::read(&out_yuv).unwrap();
            let d = decode_stream(&stream);
            assert_eq!(d.frames.len(), 2);
            assert_eq!(ff.len(), d.frames.concat().len());
            let p = psnr(&frames[0], &ff[..frames[0].len()], false, 255.0);
            assert!(p > 33.0, "ffmpeg-decoded PSNR {p:.2}");
        }
        Err(e) => eprintln!("ffmpeg not available, skipping third-party decode check: {e}"),
    }
    let _ = std::fs::remove_dir_all(&dir);
}
