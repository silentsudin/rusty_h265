# Sustained encoder throughput after adopting the pipeline

The encoder source now includes the [earlier pipeline](encoder-pipeline-results.md) with the 4:4:4 fallback. The patch files in this directory are historical baselines against `0f19a94`. Do not apply them on top of the current source.

## Measurements

| Input | Mode | Pipeline | Current | Time saved | Matched x265 | Ratio |
|---|---|---:|---:|---:|---:|---:|
| mandelbrot | P | 3.915 | 1.935 | 50.6% | 2.899 | 0.667 |
| mandelbrot | B | 2.803 | 1.707 | 39.1% | 1.926 | 0.886 |
| testsrc2 | P | 3.309 | 1.444 | 56.4% | 3.228 | 0.447 |
| testsrc2 | B | 2.449 | 1.327 | 45.8% | 1.767 | 0.751 |

These are median wall times in seconds, including CLI input and output. “Pipeline” is the guarded experimental build before the new batch scheduler. “Current” is the release build with the scheduler and borrowed input. Rust used fixed QP26, four references, one tile and GOP30. B mode uses two B frames. All runs used the eight-thread settings from the benchmark helper on Apple arm64 macOS. The thread settings describe requested concurrency. They do not enforce identical CPU quotas.

The P rows are unchanged from the first measurement. The B rows were measured
again after the B-mode scheduling follow-up described below, which only reaches
B batches. Another same-session four-round pair of runs measured 1.783 s on
mandelbrot B against 1.921 s matched x265 (ratio 0.928) and 1.325 s on
testsrc2 B against 1.761 s matched x265 (ratio 0.752); host timings vary by
several percent between runs. Raw B-mode lists are in
`encoder-b-schedule.json`.

Each case used four rotating rounds of the two Rust executables and stock x265 4.1+1 medium at QP22 and QP24. The x265 column interpolates median time at the Rust output's FFmpeg average PSNR. The ratio divides current time by matched x265 time, so lower is better. See [individual times, PSNR and sizes](encoder-throughput.json). The Mandelbrot sequence repeats the same 30 frames ten times. The testsrc2 sequence is generated as 300 continuous frames. These synthetic inputs test scheduling and reproducibility. They do not establish parity for natural footage, rate control, streaming, other CPUs or other thread counts.

## B-mode scheduling follow-up

Two changes in `encode_groups` and `encode_inter_chunk` closed the remaining
speed gap. Both are scheduling only: every tested output stayed byte-identical.

* A B-mode batch now starts half the worker budget worth of groups, two workers
  per GOP (one group with two workers or fewer). A B GOP already has
  picture-level parallelism — its two B pictures run together — so two workers
  per GOP and four groups in flight balanced the ten-GOP Mandelbrot workload:
  the old 8×1T wave plus a 2×4T tail took 1.61 s + 0.37 s; the new 4×2T, 4×2T,
  2×4T waves take about 0.56 s + 0.56 s + 0.37 s. P-only batches keep the
  previous up-to-eight-groups schedule; the reserved replay worker only pays
  off above two workers per GOP.
* The anchor-overlap path now also applies to a two-worker GOP; it previously
  required `threads > workers`, which excluded the two-worker case. With two
  workers the calling worker encodes the next anchor while the two B pictures
  run on the other two. A single-GOP 30-frame mandelbrot B encode drops from
  625 ms to 467 ms at two threads. As `DESIGN.md` notes, the thread setting is
  not an OS thread cap: row and tile workers already nest inside picture
  workers.

Single-GOP (30-frame mandelbrot, B, QP26) median encode times, before → after,
in ms: 1T 1424 → 1424 (path unchanged), 2T 625 → 467, 3T 366 → 346,
4T 300 → 283, 6T 281 → 267, 8T 274 → 255. End-to-end 300-frame mandelbrot B
(`encode_ms`, one session): 2T 7690 → 4581, 4T 3746 → 2485, 8T ≈2000 → ≈1700;
1T stayed at 14.2 s. The 4T and 2T fixes are speed only; the earlier
measurement's 2.2% mandelbrot-B deficit at 8T is now a lead at all budgets.

## Compression

Byte identity with the original Rust encoder preserves its compression exactly. At the QP26 operating point the Rust files differed from interpolated x265 sizes as follows.

| Input | Mode | Average PSNR (dB) | Rust bytes | Estimated x265 bytes | Difference |
|---|---|---:|---:|---:|---:|
| Mandelbrot | P | 46.935 | 7,165,003 | 7,171,542 | −0.09% |
| Mandelbrot | B | 46.303 | 6,344,956 | 6,440,615 | −1.49% |
| testsrc2 | P | 49.803 | 6,406,452 | 6,350,208 | +0.89% |
| testsrc2 | B | 49.095 | 6,217,638 | 5,965,110 | +4.23% |

The larger testsrc2 B result persists across the curve. A seven-point QP20–32 sweep in steps of two on the same continuous 300 frames measured **+6.74% BD-rate** relative to x265 over 43.84–51.89 dB. I used the repository's piecewise log-rate interpolation on overlapping average PSNR and the same one-tile settings. All seven Rust streams matched the original revision byte for byte. The raw points are in `continuous_b_sweep` in the JSON. The older 30-frame testsrc2 B sweep measured +0.94%. The short acceptance set therefore misses a compression problem on longer input.

The timing work leaves encoder decisions intact. Closing that compression gap would require a separate decision-changing experiment. Start by logging per-GOP activity classification, active L0/L1 reference counts and bytes by frame type on the continuous clip. Compare the current low-detail B reference cap with higher counts while holding the scheduler fixed. Keep the byte-preserving path available for compatibility.

## What changed

* `encode_all` and the new `encode_slices` batch entry point borrow fixed-QP inter frames. The CLI keeps the original YUV buffer and passes slices into it. A separate 300-frame Mandelbrot B trial measured peak child RSS of 1,384,431,616 bytes before removing the copies and 947,273,728 bytes after (macOS `getrusage`). This is a single memory comparison with the new scheduler in both arms. The elapsed time effect was small.
* Independent GOPs start at an IDR and have their own references. For 8-bit 4:2:0, one tile, output WPP off, the scheduler can encode up to eight at once. The limit scales down with coded picture area. With ten complete 720p groups and eight requested workers, a P-only batch runs the first eight one per worker and the remaining two with four workers each; a B batch instead uses two workers per GOP (see the follow-up section). The caller emits results in the original order. The incremental API still flushes one inter GOP at a time. Rate control retains its feedback order.
* Whole-GOP concurrency reduces the time spent waiting on each B run. Inside a group, the B/anchor overlap applies whenever there are at least two workers, including the two-worker case where the calling worker encodes the next anchor. A trial restricting each B picture to a single row worker slowed the four-group configuration from 2.00 to 2.46 seconds, so I left that policy out. The encoder still selects and signals SAO for B frames. It skips the final filtering of discarded B pixels because the current GOP planner references only anchors. Revisit this condition if adding reference B pictures.
* The scoped P replay worker cannot outlive the encoding call on early return. The caller holds at most one pending replay. The full-picture coding pass transfers ownership of the decision maps instead of cloning them.
* The B-mode scheduling follow-up (two workers per GOP, anchor overlap at two workers) is scheduling only and kept every output byte-identical.

## Verification

* The release workspace passed 209 tests, with one timing test ignored. Formatting, release Clippy with warnings denied, and a release check without default features passed.
* All four 300-frame outputs matched the original Rust revision byte for byte. The Rust decoder reported zero errors for all four streams and produced exactly the same YUV bytes as FFmpeg. Each timed Rust stream also matched the guarded patch for its clip and mode.
* Short regression tests preserved all 16 QP26 outputs across both clips, P and B and 1/2/4/8 threads. They also preserved all 28 saved sweep files at QP20–32 with automatic tiles. Rust and FFmpeg agreed on all four short 8T decodes.
* All 60 extra format/configuration comparisons against the original binary passed. New integration tests cover a partial last GOP, batch vs incremental output, borrowed input, invalid final frames, and SAO row scheduling with ordered replay. The guarded 4:4:4 path still uses the original replay reconstruction.
* Re-verified after the B-mode scheduling follow-up: formatting, release Clippy
  with warnings denied, and the 209 release tests passed again; all four
  QP26 8T baseline MD5s (and the 1/2/4/8-thread B sweeps on both short clips)
  were unchanged; all four 300-frame outputs matched the original `0f19a94`
  binary byte for byte; the Rust decoder reported zero errors on the new
  300-frame Mandelbrot B stream and its YUV matched FFmpeg's decode; all 60
  extra format/configuration comparisons passed.

## Reproduce

From the repository root, create the experimental baseline in an isolated directory. The checked-out source supplies the current binary. Use a fresh output directory per run.

```sh
set -e
mkdir -p target
lab=$(mktemp -d "$PWD/target/throughput.XXXXXX")
git archive 0f19a94 | tar -x -C "$lab"
patchfile="$PWD/docs/experiments/encoder-pipeline.patch"
(
  cd "$lab"
  patch -p1 < "$patchfile"
  cargo build --release --bin rusty_h265_enc
)
cargo build --release --bins
old="$lab/target/release/rusty_h265_enc"
new="$PWD/target/release/rusty_h265_enc"
python3 docs/experiments/benchmark-pipeline.py "$old" "$new" "$lab/repeated" \
  --repeat 10 --threads 8 --cycles 1 --clips mandelbrot
python3 docs/experiments/benchmark-pipeline.py "$old" "$new" "$lab/continuous" \
  --frames 300 --threads 8 --cycles 1 --clips testsrc2
```
