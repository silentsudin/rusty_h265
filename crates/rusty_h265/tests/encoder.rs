//! End-to-end tests for the HEVC all-intra encoder: encode raw YUV with the
//! public API (or the CLI), decode the resulting Annex-B stream with this
//! crate's own decoder (and, when available, ffmpeg), and check geometry,
//! frame count, determinism and reconstruction quality.

use rusty_h265::encoder::{encode_all, encode_slices, Encoder, EncoderConfig, StreamEncoder};
use rusty_h265::Decoder;
use std::path::PathBuf;
use std::process::Command;

/// Deterministic synthetic planar content. `chroma_format_idc`: 0 (4:0:0),
/// 1 (4:2:0), 2 (4:2:2) or 3 (4:4:4); samples are stored as u8 (8-bit) or
/// little-endian u16 (10/12-bit), exactly the encoder's raw input layout.
fn synth_frame(w: usize, h: usize, chroma: u8, bit_depth: u8, frame: usize) -> Vec<u8> {
    let max = (1u32 << bit_depth) - 1;
    let wide = bit_depth > 8;
    let (cw, ch) = match chroma {
        0 => (0, 0),
        1 => (w / 2, h / 2),
        2 => (w / 2, h),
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
        intra_period: 1,
        b_frames: 0,
        bitrate_kbps: 0,
        threads: 1,
        refs: 1,
        weighted_pred: false,
        temporal_mvp: false,
        loop_filter: false,
        sao: false,
        tiles: 1,
        tile_rows: 0,
        wpp: false,
        two_pass: false,
        cbr: false,
    }
}

fn cfg_inter(w: usize, h: usize, chroma: u8, bit_depth: u8, qp: i32, intra_period: u32, b_frames: u32) -> EncoderConfig {
    EncoderConfig {
        intra_period,
        b_frames,
        ..cfg(w, h, chroma, bit_depth, qp)
    }
}

/// Moving synthetic clip for inter tests: each frame's pattern advances with
/// `frame` (see `synth_frame`), so P/B references beat intra at equal QP.
fn clip(w: usize, h: usize, chroma: u8, bit_depth: u8, n: usize) -> Vec<Vec<u8>> {
    (0..n).map(|f| synth_frame(w, h, chroma, bit_depth, f)).collect()
}

/// High-detail pseudo-random 4:2:0 clip. Its sampled luma gradient exceeds
/// the encoder's high-detail threshold, so the B-picture reference lists use
/// the full configured multi-reference depth.
fn detail_clip(w: usize, h: usize, n: usize) -> Vec<Vec<u8>> {
    let mut frames = Vec::with_capacity(n);
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..n {
        let mut yuv = Vec::with_capacity(w * h * 3 / 2);
        for _ in 0..w * h {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            yuv.push((state >> 24) as u8);
        }
        yuv.extend(std::iter::repeat_n(128u8, w * h / 2));
        frames.push(yuv);
    }
    frames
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

/// Encode a synthetic moving clip with an inter configuration, decode it
/// with this crate's decoder and check every output frame (presentation order)
/// against its source frame, including the frame count and crop geometry.
fn roundtrip_inter(w: usize, h: usize, chroma: u8, bit_depth: u8, qp: i32, intra_period: u32, b_frames: u32, nframes: usize, min_psnr: f64) -> Vec<u8> {
    let frames = clip(w, h, chroma, bit_depth, nframes);
    let c = cfg_inter(w, h, chroma, bit_depth, qp, intra_period, b_frames);
    let stream = encode_all(&c, &frames).expect("encode inter");
    let d = decode_stream(&stream);
    assert_eq!(d.taken_error, None, "decoder error on inter stream: {:?}", d.taken_error);
    assert_eq!(d.errors, 0);
    assert_eq!(d.frames.len(), nframes, "decoded frame count");
    let peak = f64::from((1u32 << bit_depth) - 1);
    for (i, got) in d.frames.iter().enumerate() {
        assert_eq!((d.widths[i], d.heights[i]), (w, h));
        assert_eq!(d.bit_depths[i], bit_depth);
        assert_eq!(got.len(), frames[i].len());
        let p = psnr(&frames[i], got, bit_depth > 8, peak);
        assert!(p >= min_psnr, "inter frame {i}: PSNR {p:.2} dB < {min_psnr} dB");
    }
    stream
}

#[test]
fn roundtrip_422_all_formats_and_depths() {
    roundtrip(64, 48, 2, 8, 26, 2, 35.0);
    roundtrip(64, 48, 2, 10, 26, 2, 35.0);
    roundtrip(48, 34, 2, 12, 26, 1, 35.0);
    // 4:2:2 allows odd heights and crops them with a luma-unit conformance window.
    roundtrip(34, 17, 2, 8, 26, 1, 30.0);
}

#[test]
fn roundtrip_inter_p_and_b() {
    // 4:2:0 8/10-bit with P-only and with B pictures (reordered output).
    let p = roundtrip_inter(64, 48, 1, 8, 26, 10, 0, 8, 33.0);
    let b = roundtrip_inter(64, 48, 1, 10, 26, 10, 2, 10, 33.0);
    // Constant-QP inter encodes the IDR anchor at QP-2 (24 here), so compare
    // the P stream against all-intra at that anchor quality. The P pictures
    // themselves use QP 26; matching references still beat intra at QP 24.
    let intra_anchor = encode_all(&cfg(64, 48, 1, 8, 24), &clip(64, 48, 1, 8, 8)).unwrap();
    assert!(
        p.len() < intra_anchor.len(),
        "P-only stream {} should be smaller than all-intra at the QP24 anchor {}",
        p.len(),
        intra_anchor.len()
    );
    assert!(b.len() > 100);
    // 4:2:2 and 4:4:4 and monochrome inter paths.
    roundtrip_inter(64, 48, 2, 8, 26, 10, 2, 8, 32.0);
    roundtrip_inter(48, 32, 3, 12, 24, 8, 1, 7, 32.0);
    roundtrip_inter(48, 32, 0, 8, 24, 8, 1, 7, 32.0);
}

#[test]
fn multiref_b_presentation_order_and_quality() {
    // With four lookahead anchors and a B run of two, the encoder codes
    // I0,P3,P6,P9,P12 before B1/B2. MaxNumReorderPics must cover the
    // lookahead (not just b_frames), otherwise decoders emit P anchors before
    // the B pictures that precede them in output order.
    let (w, h, n) = (80, 64, 14);
    let frames = detail_clip(w, h, n);
    let mut c = cfg_inter(w, h, 1, 8, 26, 30, 2);
    c.refs = 4;
    let stream = encode_all(&c, &frames).expect("encode multi-ref B");
    let d = decode_stream(&stream);
    assert_eq!(d.taken_error, None, "decoder error: {:?}", d.taken_error);
    assert_eq!(d.errors, 0);
    assert_eq!(d.frames.len(), n, "decoded frame count");
    for (i, got) in d.frames.iter().enumerate() {
        let p = psnr(&frames[i], got, false, 255.0);
        assert!(p > 25.0, "frame {i}: PSNR {p:.2} dB against its own source (wrong output order?)");
    }
}

#[test]
fn inter_coding_order_and_reordering() {
    // intra_period 10, b=2, 10 frames: I0, P3, B1, B2, P6, B4, B5, P9, B7, B8?
    // plan_gop: anchors at 0, 3, 6, 9; after the anchor at 9 no next anchor
    // fits, so displays 7/8 are coded after P9? No: B1/B2 and B4/B5 follow
    // their future anchor, and frame 7/8 are B7/B8 between P9? There is no
    // anchor after 9, so the tail after the last anchor (9) is empty; frames
    // 7,8 are the B pictures between anchor 6 and anchor 9.
    let frames = clip(48, 32, 1, 8, 10);
    let c = cfg_inter(48, 32, 1, 8, 26, 10, 2);
    let stream = encode_all(&c, &frames).unwrap();
    // Collect VCL NAL types by scanning start codes (no emulation inside headers).
    let mut types = Vec::new();
    let mut i = 0;
    while i + 4 <= stream.len() {
        if stream[i..i + 4] == [0, 0, 0, 1] {
            let p = i + 4;
            types.push((stream[p] >> 1) & 0x3f);
            i = p + 1;
        } else {
            i += 1;
        }
    }
    let idr_count = types.iter().fold(0usize, |n, &t| n + usize::from(t == 19));
    let trail_count = types.iter().fold(0usize, |n, &t| n + usize::from(t == 1));
    assert_eq!(idr_count, 1, "one IDR per GOP: {types:?}");
    assert_eq!(trail_count, 9, "nine TRAIL_R pictures: {types:?}");
    assert_eq!(&types[..4], &[32, 33, 34, 19], "parameter sets precede the first IDR");
    // Decoder reorders the B pictures into presentation order.
    let d = decode_stream(&stream);
    assert_eq!(d.frames.len(), 10);
    for (i, got) in d.frames.iter().enumerate() {
        let p = psnr(&frames[i], got, false, 255.0);
        assert!(p > 30.0, "presentation frame {i} PSNR {p:.2}");
    }
}

#[test]
fn threads_produce_identical_output() {
    let frames = clip(64, 48, 1, 8, 12);
    // All-intra frames are encoded in parallel.
    let mut one = cfg(64, 48, 1, 8, 26);
    let mut four = one;
    four.threads = 4;
    assert_eq!(encode_all(&one, &frames).unwrap(), encode_all(&four, &frames).unwrap());
    // B pictures between anchors are encoded in parallel; output must be identical.
    one = cfg_inter(64, 48, 1, 8, 26, 12, 2);
    four = one;
    four.threads = 4;
    let a = encode_all(&one, &frames).unwrap();
    let b = encode_all(&four, &frames).unwrap();
    assert_eq!(a, b, "threaded B encoding must be bit-identical");
    let d = decode_stream(&a);
    assert_eq!(d.errors, 0);
    assert_eq!(d.frames.len(), 12);
    // Auto/zero and one are sequential.
    let mut zero = one;
    zero.threads = 0;
    assert_eq!(encode_all(&zero, &frames).unwrap(), a);
    // Incremental streaming with a GOP buffer matches encode_all.
    let mut enc = Encoder::new(four).unwrap();
    let mut out = Vec::new();
    for (i, f) in frames.iter().enumerate() {
        enc.encode_frame(f, Some(i as i64), &mut out).unwrap();
    }
    enc.finish(&mut out).unwrap();
    assert_eq!(out, b, "streaming inter encoder must match encode_all");
}

#[test]
fn parallel_groups_match_streaming_with_partial_tail() {
    // Four full groups followed by one short group. The batch path
    // changes the worker split for the tail, while streaming never does.
    let frames = detail_clip(96, 64, 28);
    for b_frames in [0, 2] {
        let mut config = EncoderConfig {
            refs: 2,
            temporal_mvp: true,
            loop_filter: true,
            sao: true,
            ..cfg_inter(96, 64, 1, 8, 26, 6, b_frames)
        };
        let expected = encode_all(&config, &frames).unwrap();
        for threads in [3, 4] {
            config.threads = threads;
            let batch = encode_all(&config, &frames).unwrap();
            assert_eq!(batch, expected, "batch, b={b_frames} threads={threads}");
            let mut encoder = Encoder::new(config).unwrap();
            let mut streamed = Vec::new();
            for frame in &frames {
                encoder.encode_frame(frame, None, &mut streamed).unwrap();
            }
            encoder.finish(&mut streamed).unwrap();
            assert_eq!(streamed, expected, "streaming, b={b_frames} threads={threads}");
        }
    }
}

#[test]
fn wavefront_sao_and_replay_match_serial() {
    // 8 x 4 CTBs exercises the single-slice row merge path, including
    // a worker processing multiple rows and a cropped bottom edge.
    let frames = clip(256, 122, 1, 8, 6);
    let mut config = EncoderConfig {
        refs: 2,
        temporal_mvp: true,
        loop_filter: true,
        sao: true,
        ..cfg_inter(256, 122, 1, 8, 26, 6, 0)
    };
    let serial = encode_all(&config, &frames).unwrap();
    config.threads = 4;
    assert_eq!(encode_all(&config, &frames).unwrap(), serial);
}

#[test]
fn batch_validates_every_frame_before_scheduling() {
    let mut config = cfg_inter(64, 48, 1, 8, 26, 3, 0);
    config.threads = 4;
    let mut frames = clip(64, 48, 1, 8, 7);
    let raw = frames.concat();
    let slices: Vec<_> = raw.chunks_exact(frames[0].len()).collect();
    assert_eq!(encode_slices(&config, &slices).unwrap(), encode_all(&config, &frames).unwrap());
    frames[6].pop();
    assert!(encode_all(&config, &frames).is_err());
    frames[6].extend_from_slice(&[0, 0]);
    assert!(encode_all(&config, &frames).is_err());
}

#[test]
fn high_b_frames_capped_worker_count_and_bit_exact() {
    // b=14 is the largest legal B run (DPB = 16). threads=2 must chunk the
    // run, not spawn one OS thread per B picture, and must stay bit-identical.
    let frames = clip(32, 24, 1, 8, 20);
    let mut one = cfg_inter(32, 24, 1, 8, 26, 18, 14);
    let mut two = one;
    one.threads = 1;
    two.threads = 2;
    let a = encode_all(&one, &frames).unwrap();
    let b = encode_all(&two, &frames).unwrap();
    assert_eq!(a, b, "chunked B workers must be bit-identical to sequential");
    let d = decode_stream(&a);
    assert_eq!(d.errors, 0);
    assert_eq!(d.frames.len(), 20);
    for (i, got) in d.frames.iter().enumerate() {
        assert!(psnr(&frames[i], got, false, 255.0) > 25.0, "frame {i}");
    }
}

#[test]
fn rate_control_tracks_target() {
    // 45 frames at 30 fps = 1.5 s. Start QP 38 is in the range where this
    // high-entropy synthetic clip can actually reach the 2500 kbit/s target
    // (QP is clamped to 0..=51, so a target below what QP 51 produces cannot
    // be met by any encoder).
    let (w, h) = (320, 240);
    let frames = clip(w, h, 1, 8, 45);
    let mut c = cfg_inter(w, h, 1, 8, 38, 30, 2);
    c.bitrate_kbps = 2500;
    let a = encode_all(&c, &frames).unwrap();
    let d = decode_stream(&a);
    assert_eq!(d.errors, 0);
    assert_eq!(d.frames.len(), 45);
    let seconds = 45.0 / 30.0;
    let kbps = a.len() as f64 * 8.0 / seconds / 1000.0;
    assert!((kbps - 2500.0).abs() < 300.0, "ABR actual {kbps:.1} kbit/s should be near 2500");
    // Constant QP ignores the target and produces a different size.
    let mut c2 = c;
    c2.bitrate_kbps = 0;
    let fixed = encode_all(&c2, &frames).unwrap();
    assert_ne!(fixed.len(), a.len());
    // All-intra ABR and P-only ABR both track their targets too.
    let mut ci = cfg(w, h, 1, 8, 38);
    ci.bitrate_kbps = 2500;
    let ai = encode_all(&ci, &frames).unwrap();
    let kbps_i = ai.len() as f64 * 8.0 / seconds / 1000.0;
    assert!((kbps_i - 2500.0).abs() < 300.0, "all-intra ABR actual {kbps_i:.1} kbit/s near 2500");
    let mut cp = cfg_inter(w, h, 1, 8, 38, 30, 0);
    cp.bitrate_kbps = 2500;
    let ap = encode_all(&cp, &frames).unwrap();
    let kbps_p = ap.len() as f64 * 8.0 / seconds / 1000.0;
    assert!((kbps_p - 2500.0).abs() < 300.0, "P-only ABR actual {kbps_p:.1} kbit/s near 2500");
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
fn stream_encoder_matches_encode_all() {
    let (w, h) = (64, 48);
    for (depth, b_frames, threads, period, count) in [
        (10u8, 2u32, 64u32, 6u32, 27u32),
        (10, 2, 16, 6, 24),
        (8, 0, 64, 5, 23),
        (8, 2, 1, 6, 13),
        (10, 0, 64, 1, 5),
        (10, 2, 64, 6, 0),
    ] {
        let frames: Vec<Vec<u8>> = (0..count).map(|f| synth_frame(w, h, 1, depth, f as usize)).collect();
        let mut c = cfg_inter(w, h, 1, depth, 27, period, b_frames);
        c.threads = threads;
        let mut enc = StreamEncoder::new(c).unwrap();
        let mut out = Vec::new();
        for (i, f) in frames.iter().enumerate() {
            assert_eq!(enc.frame_bytes_len(), f.len());
            enc.encode_frame(f, Some(i as i64), &mut out).unwrap();
        }
        enc.finish(&mut out).unwrap();
        c.threads = 1;
        let mut plain = Encoder::new(c).unwrap();
        let mut expected = Vec::new();
        for f in &frames {
            plain.encode_frame(f, None, &mut expected).unwrap();
        }
        plain.finish(&mut expected).unwrap();
        assert_eq!(out, expected, "depth {depth} b {b_frames} threads {threads} period {period}");
    }
}

#[test]
fn dropping_a_busy_stream_encoder_stops_it() {
    let mut c = cfg_inter(64, 48, 1, 10, 27, 6, 2);
    c.threads = 64;
    let mut enc = StreamEncoder::new(c).unwrap();
    let mut out = Vec::new();
    for f in 0..20 {
        enc.encode_frame(&synth_frame(64, 48, 1, 10, f), None, &mut out).unwrap();
    }
    assert!(enc.encode_frame(&[0u8; 10], None, &mut out).is_err());
    drop(enc);
}

#[test]
fn encoder_rejects_bad_configs_and_inputs() {
    // 4:2:0 cannot represent an odd cropped dimension via chroma-unit offsets.
    assert!(cfg(33, 16, 1, 8, 26).validate().is_err());
    assert!(cfg(32, 17, 1, 8, 26).validate().is_err());
    // 4:2:2 is supported, but requires an even width (4:2:0 needs both dimensions even).
    assert!(cfg(32, 32, 2, 8, 26).validate().is_ok());
    assert!(cfg(33, 32, 2, 8, 26).validate().is_err());
    assert!(cfg(32, 33, 2, 8, 26).validate().is_ok());
    // Inter/rate-control/thread configuration validation.
    assert!(cfg_inter(32, 32, 1, 8, 26, 0, 0).validate().is_err());
    assert!(cfg_inter(32, 32, 1, 8, 26, 3, 2).validate().is_err(), "b_frames requires intra_period >= b+2");
    assert!(cfg_inter(32, 32, 1, 8, 26, 4, 2).validate().is_ok());
    let mut bad_threads = cfg(32, 32, 1, 8, 26);
    bad_threads.threads = 65;
    assert!(bad_threads.validate().is_err());
    let mut bad_fps = cfg(32, 32, 1, 8, 26);
    bad_fps.fps_den = 0;
    assert!(bad_fps.validate().is_err());
    // DPB limit: `b_frames + 2` pictures must fit MaxDpbSize (<= 16) for the
    // coded size and signalled level.
    assert!(cfg_inter(32, 32, 1, 8, 26, 18, 14).validate().is_ok(), "tiny picture: 16-picture DPB allowed");
    assert!(cfg_inter(32, 32, 1, 8, 26, 18, 15).validate().is_err(), "17-picture DPB exceeds the 16-picture cap");
    assert!(cfg_inter(32, 32, 1, 8, 26, 18, 16).validate().is_err());
    assert!(cfg_inter(1280, 720, 1, 8, 26, 15, 10).validate().is_ok(), "720p level 4.1 allows MaxDpbSize 12");
    assert!(cfg_inter(1280, 720, 1, 8, 26, 15, 11).validate().is_err());
    assert!(cfg_inter(1920, 1080, 1, 8, 26, 10, 4).validate().is_ok(), "1080p level 4.1 allows MaxDpbSize 6");
    assert!(cfg_inter(1920, 1080, 1, 8, 26, 10, 5).validate().is_err());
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
fn cli_inter_options_and_bitrate() {
    let (w, h) = (64, 48);
    let frames = clip(w, h, 1, 8, 8);
    let yuv: Vec<u8> = frames.concat();
    let mut dir = std::env::temp_dir();
    dir.push(format!("rusty_h265_enc_inter_cli_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let in_path = dir.join("in.yuv");
    let out_path = dir.join("out.hevc");
    let rc_path = dir.join("rc.hevc");
    std::fs::write(&in_path, &yuv).unwrap();
    let enc_bin = env!("CARGO_BIN_EXE_rusty_h265_enc");
    // Inter + B frames + auto threads; output must match the library encoder.
    let s = Command::new(enc_bin)
        .args([
            in_path.to_str().unwrap(),
            out_path.to_str().unwrap(),
            "--width",
            "64",
            "--height",
            "48",
            "--qp",
            "26",
            "--intra-period",
            "8",
            "--b-frames",
            "2",
            "--threads",
            "auto",
        ])
        .output()
        .expect("run rusty_h265_enc inter");
    assert!(s.status.success(), "CLI inter failed: {}", String::from_utf8_lossy(&s.stderr));
    let stdout = String::from_utf8_lossy(&s.stdout);
    assert!(stdout.contains("frames=8") && stdout.contains("intra_period=8") && stdout.contains("b_frames=2"), "stats: {stdout}");
    let cli_bytes = std::fs::read(&out_path).unwrap();
    // The CLI enables the on-by-default tools unless --no-* is passed.
    let mut lib_cfg = cfg_inter(w, h, 1, 8, 26, 8, 2);
    lib_cfg.weighted_pred = false;
    lib_cfg.temporal_mvp = true;
    lib_cfg.loop_filter = true;
    lib_cfg.sao = true;
    let lib_bytes = encode_all(&lib_cfg, &frames).unwrap();
    assert_eq!(cli_bytes, lib_bytes, "CLI inter stream must match encode_all");
    let d = decode_stream(&cli_bytes);
    assert_eq!(d.errors, 0);
    assert_eq!(d.frames.len(), 8);
    // Rate control option via the CLI.
    let s2 = Command::new(enc_bin)
        .args([
            in_path.to_str().unwrap(),
            rc_path.to_str().unwrap(),
            "--width",
            "64",
            "--height",
            "48",
            "--qp",
            "38",
            "--intra-period",
            "8",
            "--b-frames",
            "2",
            "--bitrate",
            "1000",
            "--threads",
            "1",
        ])
        .output()
        .expect("run rusty_h265_enc ABR");
    assert!(s2.status.success(), "CLI ABR failed: {}", String::from_utf8_lossy(&s2.stderr));
    let rc_bytes = std::fs::read(&rc_path).unwrap();
    let d2 = decode_stream(&rc_bytes);
    assert_eq!(d2.errors, 0);
    assert_eq!(d2.frames.len(), 8);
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
            // Inter B-frame 4:2:0 and all-intra 4:2:2 streams are accepted too.
            let f422 = clip(64, 48, 2, 8, 2);
            let s422 = encode_all(&cfg(64, 48, 2, 8, 26), &f422).unwrap();
            let hevc2 = dir.join("t422.hevc");
            let yuv2 = dir.join("t422.yuv");
            std::fs::write(&hevc2, &s422).unwrap();
            let o2 = Command::new("ffmpeg")
                .args(["-v", "error", "-y", "-i", hevc2.to_str().unwrap(), "-f", "rawvideo", "-pix_fmt", "yuv422p", yuv2.to_str().unwrap()])
                .output()
                .expect("run ffmpeg 422");
            assert!(o2.status.success(), "ffmpeg 422 decode failed: {}", String::from_utf8_lossy(&o2.stderr));
            assert_eq!(std::fs::read(&yuv2).unwrap(), decode_stream(&s422).frames.concat());
            let fb = clip(64, 48, 1, 8, 8);
            let sb = encode_all(&cfg_inter(64, 48, 1, 8, 26, 8, 2), &fb).unwrap();
            let hevc3 = dir.join("tb.hevc");
            let yuv3 = dir.join("tb.yuv");
            std::fs::write(&hevc3, &sb).unwrap();
            let o3 = Command::new("ffmpeg")
                .args(["-v", "error", "-y", "-i", hevc3.to_str().unwrap(), "-f", "rawvideo", "-pix_fmt", "yuv420p", yuv3.to_str().unwrap()])
                .output()
                .expect("run ffmpeg B");
            assert!(o3.status.success(), "ffmpeg B decode failed: {}", String::from_utf8_lossy(&o3.stderr));
            assert_eq!(std::fs::read(&yuv3).unwrap(), decode_stream(&sb).frames.concat());
        }
        Err(e) => eprintln!("ffmpeg not available, skipping third-party decode check: {e}"),
    }
    let _ = std::fs::remove_dir_all(&dir);
}
