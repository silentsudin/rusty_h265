//! Within-picture parallelism (WPP rows and tiles) must be byte-identical to
//! the sequential decoder, and a damaged stream must fall back to the
//! sequential decoder without hanging.
//!
//! Fixtures used here (all Annex-B HEVC):
//! * `yuv420_x265_wpp_8b.hevc` — x265, 320x192, 4 P-frames, `--wpp`
//!   (3 CTB rows, 2 entry points);
//! * `yuv420_kvazaar_tiles2x2_8b.hevc` — kvazaar, 320x192, 1 intra frame,
//!   `--tiles 2x2`;
//! * `yuv420_kvazaar_tiles2x2_wpp_8b.hevc` — kvazaar, 320x192, 1 intra frame,
//!   `--tiles 2x2 --wpp` (6 entry points: two tile columns x three WPP rows);
//! * `yuv420_kvazaar_tiles2x2_p_8b.hevc` — kvazaar, 320x192, 4 P-frames,
//!   `--tiles 2x2` (cross-tile deblocking/motion dependencies);
//! * plus existing WPP fixtures with odd dimensions, 10-bit/12-bit and 4:2:2
//!   or 4:4:4 chroma (`mono400_x265_tiny_inter_8b.hevc`,
//!   `mono400_x265_inter_qp47_10b.hevc`, `yuv422_x265_odd34x18_10b.hevc`,
//!   `yuv420_x265_tiles_8b.hevc`).

use std::sync::mpsc;
use std::sync::Mutex;
use std::time::Duration;

use rusty_h265::{row_parallel_slices, Decoder};

/// The within-picture counter is process-global, so the tests that inspect it
/// run one at a time.
static ROW_TEST_LOCK: Mutex<()> = Mutex::new(());

const ROW_FIXTURES: &[&str] = &[
    "yuv420_x265_wpp_8b.hevc",
    "yuv420_kvazaar_tiles2x2_8b.hevc",
    "yuv420_kvazaar_tiles2x2_wpp_8b.hevc",
    "yuv420_kvazaar_tiles2x2_p_8b.hevc",
    "mono400_x265_tiny_inter_8b.hevc",
    "mono400_x265_inter_qp47_10b.hevc",
    "yuv420_x265_tiles_8b.hevc",
    "yuv422_x265_odd34x18_10b.hevc",
];

fn fixture(name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

type FrameBytes = (i32, Option<i64>, Vec<u8>);

#[derive(Debug, PartialEq, Eq)]
struct Decoded {
    frames: Vec<FrameBytes>,
    pictures: u64,
    slices: u64,
    errors: u64,
    skipped_rasl: u64,
    generated_refs: u64,
    sei_checked: u64,
    sei_mismatch: u64,
}

/// Feeds the stream either all-then-drain or one NAL at a time with a drain
/// after each, collecting frames and stats.
fn decode(stream: &[u8], threads: usize, streaming: bool) -> Decoded {
    let mut dec = Decoder::with_threads(threads);
    let mut errors = 0u64;
    let mut frames = Vec::new();
    let mut pts = 0i64;
    let push = |dec: &mut Decoder, nal: &[u8]| -> (u64, Vec<FrameBytes>) {
        let mut e = 0u64;
        let mut f = Vec::new();
        if dec.push_nal(nal, None).is_err() {
            e += 1;
        }
        while let Ok(fr) = dec.next_frame() {
            let mut yuv = Vec::new();
            fr.write_yuv(&mut yuv);
            f.push((fr.poc, fr.pts, yuv));
        }
        (e, f)
    };
    if streaming {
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
            let mut e = 0u64;
            if dec.push_nal(nal, this_pts).is_err() {
                e += 1;
            }
            errors += e;
            while let Ok(fr) = dec.next_frame() {
                let mut yuv = Vec::new();
                fr.write_yuv(&mut yuv);
                frames.push((fr.poc, fr.pts, yuv));
            }
        }
    } else {
        for nal in rusty_h265::nal::split_annex_b(stream) {
            let (e, f) = push(&mut dec, nal);
            errors += e;
            frames.extend(f);
        }
    }
    dec.flush();
    while let Ok(fr) = dec.next_frame() {
        let mut yuv = Vec::new();
        fr.write_yuv(&mut yuv);
        frames.push((fr.poc, fr.pts, yuv));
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
    }
}

fn assert_same(what: &str, got: &Decoded, base: &Decoded) {
    assert_eq!(got.frames.len(), base.frames.len(), "{what}: frame count");
    for (i, (a, b)) in got.frames.iter().zip(&base.frames).enumerate() {
        assert_eq!(a.0, b.0, "{what}: frame {i} poc");
        assert_eq!(a.1, b.1, "{what}: frame {i} pts");
        assert_eq!(a.2.len(), b.2.len(), "{what}: frame {i} yuv length");
        if a.2 != b.2 {
            let k = a.2.iter().zip(&b.2).position(|(x, y)| x != y).unwrap();
            panic!("{what}: frame {i} differs at byte {k} ({} vs {})", a.2[k], b.2[k]);
        }
    }
    assert_eq!(got.pictures, base.pictures, "{what}: pictures");
    assert_eq!(got.slices, base.slices, "{what}: slices");
    assert_eq!(got.errors, base.errors, "{what}: errors");
    assert_eq!(got.skipped_rasl, base.skipped_rasl, "{what}: skipped_rasl");
    assert_eq!(got.generated_refs, base.generated_refs, "{what}: generated_refs");
    assert_eq!(got.sei_checked, base.sei_checked, "{what}: sei_checked");
    assert_eq!(got.sei_mismatch, base.sei_mismatch, "{what}: sei_mismatch");
}

#[test]
fn wpp_and_tile_parallel_decode_is_bit_exact() {
    let _guard = ROW_TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    for name in ROW_FIXTURES {
        let stream = fixture(name);
        let base = decode(&stream, 1, false);
        assert!(base.errors == 0, "{name}: fixture has errors");
        assert!(!base.frames.is_empty(), "{name}: fixture decoded no frames");
        for threads in [2usize, 3, 4, 8] {
            let got = decode(&stream, threads, false);
            assert_same(&format!("{name} threads={threads}"), &got, &base);
            // The streaming pattern (drain after every NAL) must agree too.
            let got = decode(&stream, threads, true);
            let base_streaming = decode(&stream, 1, true);
            assert_same(&format!("{name} threads={threads} streaming"), &got, &base_streaming);
        }
    }
}

/// Runs a decode on its own thread and fails if it does not finish in time, so
/// a lost wakeup in the row scheduler shows up as a test failure rather than a
/// hung test binary.
fn decode_bounded(stream: &[u8], threads: usize, what: &str) -> Decoded {
    let (tx, rx) = mpsc::channel();
    let bytes = stream.to_vec();
    let child = std::thread::spawn(move || {
        let d = decode(&bytes, threads, false);
        let _ = tx.send(d);
    });
    match rx.recv_timeout(Duration::from_secs(30)) {
        Ok(d) => {
            child.join().expect("decode thread panicked");
            d
        }
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("{what}: parallel decode did not finish within 30 s (possible deadlock)"),
        Err(mpsc::RecvTimeoutError::Disconnected) => panic!("{what}: decode thread ended without a result"),
    }
}

/// These fixtures have entry points (WPP rows, tiles, or tiles + WPP rows) and
/// enough runnable substreams that the within-picture path — not just
/// frame-level threading — is taken, and it produces the sequential output.
#[test]
fn entry_point_fixtures_take_within_picture_path() {
    let _guard = ROW_TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    for name in [
        "yuv420_x265_wpp_8b.hevc",
        "yuv420_kvazaar_tiles2x2_8b.hevc",
        "yuv420_kvazaar_tiles2x2_wpp_8b.hevc",
        "yuv420_kvazaar_tiles2x2_p_8b.hevc",
    ] {
        let stream = fixture(name);
        let base = decode(&stream, 1, false);
        for threads in [2usize, 4, 8] {
            let before = row_parallel_slices();
            let got = decode(&stream, threads, false);
            let ran = row_parallel_slices() - before;
            assert!(ran > 0, "{name} threads={threads}: within-picture path was not taken");
            assert_same(&format!("{name} threads={threads} (path taken {ran}x)"), &got, &base);
        }
    }
}

#[test]
fn damaged_entry_point_streams_fall_back_without_deadlock() {
    let _guard = ROW_TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut cases: Vec<(String, Vec<u8>)> = Vec::new();
    for name in ["yuv420_x265_wpp_8b.hevc", "yuv420_kvazaar_tiles2x2_p_8b.hevc", "yuv420_kvazaar_tiles2x2_wpp_8b.hevc"] {
        let stream = fixture(name);
        for (i, frac) in [1usize, 2, 4, 8].into_iter().enumerate() {
            let cut = stream.len() * frac / 10;
            if cut > 0 && cut < stream.len() {
                cases.push((format!("{name}: truncate at {cut}"), stream[..cut].to_vec()));
            }
            // Flip a byte inside the slice payload near the start of a
            // substream; entry points live at the front of the slice, so the
            // middle of the file hits substream data.
            let mut bad = stream.clone();
            let pos = (stream.len() * (frac * 9 + i) / 100).min(stream.len() - 1);
            bad[pos] ^= 0x5a;
            cases.push((format!("{name}: flip byte {pos}"), bad));
        }
        // Drop the final NAL's last bytes (missing end_of_slice / rbsp trailing).
        cases.push((format!("{name}: drop last 3 bytes"), stream[..stream.len() - 3].to_vec()));
    }
    for (what, bytes) in cases {
        let seq = decode_bounded(&bytes, 1, &what);
        let par = decode_bounded(&bytes, 4, &what);
        assert_same(&what, &par, &seq);
        let par8 = decode_bounded(&bytes, 8, &what);
        assert_same(&what, &par8, &seq);
    }
}
