//! Frame-level threaded decoding (`Decoder::threads > 1`) must be
//! byte-identical to the sequential pipeline on every stream, and the
//! scheduling must not depend on how the caller chunks its input or drains
//! frames.

use rusty_h265::Decoder;

fn fixtures() -> Vec<(String, Vec<u8>)> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures");
    let mut v: Vec<_> = std::fs::read_dir(dir)
        .expect("fixtures")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "hevc"))
        .collect();
    v.sort();
    v.into_iter().map(|p| (p.file_name().unwrap().to_string_lossy().into_owned(), std::fs::read(p).unwrap())).collect()
}

#[derive(Debug, PartialEq, Eq)]
struct Decoded {
    frames: Vec<(i32, Option<i64>, Vec<u8>)>,
    pictures: u64,
    slices: u64,
    errors: u64,
    skipped_rasl: u64,
    generated_refs: u64,
    sei_checked: u64,
    sei_mismatch: u64,
    sei_results: Vec<(i32, bool)>,
}

/// Feed every NAL then drain; the standard push/pull pattern.
fn decode(stream: &[u8], threads: usize, verify_sei: bool) -> Decoded {
    let mut dec = Decoder::with_threads(threads);
    dec.verify_sei = verify_sei;
    let mut errors = 0u64;
    let mut frames = Vec::new();
    for nal in rusty_h265::nal::split_annex_b(stream) {
        if dec.push_nal(nal, None).is_err() {
            errors += 1;
        }
        while let Ok(f) = dec.next_frame() {
            let mut yuv = Vec::new();
            f.write_yuv(&mut yuv);
            frames.push((f.poc, f.pts, yuv));
        }
    }
    dec.flush();
    while let Ok(f) = dec.next_frame() {
        let mut yuv = Vec::new();
        f.write_yuv(&mut yuv);
        frames.push((f.poc, f.pts, yuv));
    }
    let s = dec.stats;
    Decoded {
        frames,
        pictures: s.pictures,
        slices: s.slices,
        errors: s.errors.max(errors),
        skipped_rasl: s.skipped_rasl,
        generated_refs: s.generated_refs,
        sei_checked: s.sei_checked,
        sei_mismatch: s.sei_mismatch,
        sei_results: dec.sei_results,
    }
}

/// Same, but draining after every NAL and assigning per-picture PTS from the
/// access-unit position: exercises the streaming path where `next_frame`
/// blocks on a still-running picture.
fn decode_streaming(stream: &[u8], threads: usize) -> Decoded {
    let mut dec = Decoder::with_threads(threads);
    let mut errors = 0u64;
    let mut frames = Vec::new();
    let mut pts = 0i64;
    for nal in rusty_h265::nal::split_annex_b(stream) {
        let hdr = rusty_h265::nal::NalHeader::parse(nal);
        let is_vcl = hdr.is_some_and(|h| h.nal_type.is_vcl());
        let this_pts = if is_vcl {
            let p = pts;
            pts += 1;
            Some(p)
        } else {
            None
        };
        if dec.push_nal(nal, this_pts).is_err() {
            errors += 1;
        }
        while let Ok(f) = dec.next_frame() {
            let mut yuv = Vec::new();
            f.write_yuv(&mut yuv);
            frames.push((f.poc, f.pts, yuv));
        }
    }
    dec.flush();
    while let Ok(f) = dec.next_frame() {
        let mut yuv = Vec::new();
        f.write_yuv(&mut yuv);
        frames.push((f.poc, f.pts, yuv));
    }
    let s = dec.stats;
    Decoded {
        frames,
        pictures: s.pictures,
        slices: s.slices,
        errors: s.errors.max(errors),
        skipped_rasl: s.skipped_rasl,
        generated_refs: s.generated_refs,
        sei_checked: s.sei_checked,
        sei_mismatch: s.sei_mismatch,
        sei_results: dec.sei_results,
    }
}

fn assert_same(what: &str, got: &Decoded, base: &Decoded) {
    assert_eq!(got.frames.len(), base.frames.len(), "{what}: frame count");
    for (i, (a, b)) in got.frames.iter().zip(&base.frames).enumerate() {
        assert_eq!(a.0, b.0, "{what}: frame {i} poc");
        assert_eq!(a.1, b.1, "{what}: frame {i} pts");
        assert!(a.2 == b.2, "{what}: frame {i} (poc {}) pixels differ (len {} vs {})", a.0, a.2.len(), b.2.len());
    }
    assert_eq!(got.pictures, base.pictures, "{what}: pictures");
    assert_eq!(got.slices, base.slices, "{what}: slices");
    assert_eq!(got.errors, base.errors, "{what}: errors");
    assert_eq!(got.skipped_rasl, base.skipped_rasl, "{what}: skipped_rasl");
    assert_eq!(got.generated_refs, base.generated_refs, "{what}: generated_refs");
    assert_eq!(got.sei_checked, base.sei_checked, "{what}: sei_checked");
    assert_eq!(got.sei_mismatch, base.sei_mismatch, "{what}: sei_mismatch");
    assert_eq!(got.sei_results, base.sei_results, "{what}: sei_results");
}

#[test]
fn threaded_decode_is_bit_exact_on_every_fixture() {
    let fx = fixtures();
    assert!(fx.len() >= 5, "fixtures went missing");
    for (name, stream) in &fx {
        for verify_sei in [false, true] {
            let base = decode(stream, 1, verify_sei);
            assert!(!base.frames.is_empty(), "{name}: sequential decoded nothing");
            for threads in [2usize, 3, 4, 8, 16] {
                let got = decode(stream, threads, verify_sei);
                assert_same(&format!("{name}: threads={threads} verify_sei={verify_sei}"), &got, &base);
            }
        }
    }
}

#[test]
fn threaded_streaming_matches_sequential() {
    let fx = fixtures();
    for (name, stream) in &fx {
        let base = decode_streaming(stream, 1);
        for threads in [2usize, 4, 8] {
            let got = decode_streaming(stream, threads);
            assert_same(&format!("{name}: streaming threads={threads}"), &got, &base);
        }
    }
}

#[test]
fn threads_field_can_be_set_after_new() {
    let (name, stream) = &fixtures()[0];
    let base = decode(stream, 1, false);
    let mut dec = Decoder::new();
    assert_eq!(dec.threads, 1);
    dec.threads = 4;
    dec.push_annexb(stream, Some(7)).unwrap();
    dec.flush();
    let mut frames = Vec::new();
    while let Ok(f) = dec.next_frame() {
        let mut yuv = Vec::new();
        f.write_yuv(&mut yuv);
        frames.push((f.poc, f.pts, yuv));
    }
    assert_eq!(frames.len(), base.frames.len(), "{name}: frame count");
    for (a, b) in frames.iter().zip(&base.frames) {
        assert_eq!((a.0, a.2.as_slice()), (b.0, b.2.as_slice()));
    }
    assert_eq!(dec.stats.errors, 0);
    assert_eq!(dec.take_error(), None);
}

#[test]
fn repeated_decode_with_same_decoder_matches() {
    // A decoder that ran threaded and was flushed must be reusable for a
    // second stream (the pool and all threaded state reset cleanly).
    let fx = fixtures();
    let (name, stream) = &fx[0];
    let base = decode(stream, 1, true);
    let mut dec = Decoder::with_threads(4);
    dec.verify_sei = true;
    for round in 0..3 {
        dec.push_annexb(stream, None).unwrap();
        dec.flush();
        let mut frames = Vec::new();
        while let Ok(f) = dec.next_frame() {
            let mut yuv = Vec::new();
            f.write_yuv(&mut yuv);
            frames.push((f.poc, None::<i64>, yuv));
        }
        assert_eq!(frames.len(), base.frames.len(), "{name}: round {round} frame count");
        for (a, b) in frames.iter().zip(&base.frames) {
            assert!(a.0 == b.0 && a.2 == b.2, "{name}: round {round} frame poc {} differs", a.0);
        }
    }
}

#[test]
fn headers_only_matches_sequential() {
    for (name, stream) in &fixtures() {
        let mut base = Decoder::new();
        base.headers_only = true;
        base.push_annexb(stream, None).unwrap();
        base.flush();
        let mut base_frames = Vec::new();
        while let Ok(f) = base.next_frame() {
            let mut yuv = Vec::new();
            f.write_yuv(&mut yuv);
            base_frames.push((f.poc, yuv));
        }
        let mut got = Decoder::with_threads(4);
        got.headers_only = true;
        got.push_annexb(stream, None).unwrap();
        got.flush();
        let mut got_frames = Vec::new();
        while let Ok(f) = got.next_frame() {
            let mut yuv = Vec::new();
            f.write_yuv(&mut yuv);
            got_frames.push((f.poc, yuv));
        }
        assert_eq!(got_frames.len(), base_frames.len(), "{name}: headers-only frame count");
        for (a, b) in got_frames.iter().zip(&base_frames) {
            assert!(a.0 == b.0 && a.1 == b.1, "{name}: headers-only frame {} differs", a.0);
        }
        assert_eq!(got.stats.pictures, base.stats.pictures, "{name}: pictures");
        assert_eq!(got.stats.errors, base.stats.errors, "{name}: errors");
    }
}

#[test]
fn multi_slice_and_tiles_fixtures_are_bit_exact() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures");
    for file in ["yuv420_x265_multislice_8b.hevc", "yuv420_x265_tiles_8b.hevc"] {
        let stream = std::fs::read(dir.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        let base = decode(&stream, 1, true);
        assert_ne!(base.frames.len(), 0);
        assert!(base.sei_checked > 0, "{file}: fixture should carry hash SEI");
        assert_eq!(base.sei_mismatch, 0, "{file}: SEI mismatch");
        for threads in [2usize, 3, 4, 8] {
            let got = decode(&stream, threads, true);
            assert_same(&format!("{file} threads={threads}"), &got, &base);
        }
    }
}

#[test]
fn corrupted_streams_do_not_hang_or_panic_threaded() {
    // Same mutation families as the sequential property test P1, at a smaller
    // count: the point here is that a worker failure/panic is contained and
    // reported, never a main-thread deadlock on a job's condition variable.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n.max(1) as u64) as usize
        }
    }
    let fx = fixtures();
    let mut rng = Rng(0x7EAD_2026_1234_ABCD);
    for i in 0..120 {
        let mut s = fx[i % fx.len()].1.clone();
        match i % 5 {
            0 => {
                for _ in 0..=rng.below(12) {
                    let k = rng.below(s.len());
                    s[k] ^= 1 << rng.below(8);
                }
            }
            1 => {
                for _ in 0..=rng.below(6) {
                    let k = rng.below(s.len());
                    s[k] = rng.next() as u8;
                }
            }
            2 => s.truncate(rng.below(s.len())),
            3 => {
                let other = &fx[rng.below(fx.len())].1;
                let cut = rng.below(s.len());
                let from = rng.below(other.len());
                s.truncate(cut);
                s.extend_from_slice(&other[from..]);
            }
            _ => {
                s = (0..rng.below(2048)).map(|_| rng.next() as u8).collect();
            }
        }
        // Only structural properties matter here: it must return.
        let mut dec = Decoder::with_threads(4);
        let _ = dec.push_annexb(&s, None);
        dec.flush();
        let mut n = 0usize;
        while dec.next_frame().is_ok() {
            n += 1;
            assert!(n < 100_000, "runaway frame output on case {i}");
        }
    }
}

#[test]
fn cli_threads_flag_is_bit_identical() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures");
    let input = dir.join("mono400_x265_inter_qp47_10b.hevc");
    let exe = env!("CARGO_BIN_EXE_rusty_h265");
    let tmp = std::env::temp_dir().join(format!("rh265_threads_cli_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let out1 = tmp.join("one.yuv");
    let out4 = tmp.join("four.yuv");
    for (threads, out) in [("1", &out1), ("4", &out4)] {
        let status = std::process::Command::new(exe)
            .args([input.to_str().unwrap(), out.to_str().unwrap(), "--threads", threads])
            .status()
            .expect("run decoder binary");
        assert!(status.success(), "decoder binary failed with --threads {threads}");
    }
    let a = std::fs::read(&out1).unwrap();
    let b = std::fs::read(&out4).unwrap();
    assert_ne!(a.len(), 0);
    assert_eq!(a, b, "CLI --threads 1 vs --threads 4 output differs");
    let _ = std::fs::remove_dir_all(&tmp);
}
