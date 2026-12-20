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

## Many-core scaling follow-up

On a 32-core/64-thread Linux server the encoder did not use the whole machine
with its default/`auto` invocation:

* The encoder CLI defaulted to **one** worker. `--threads N` was the only way
  to use more, and `--threads auto` capped at 16.
* All-intra gave every frame worker the full thread count *again* as row
  workers. `--threads 16` ran up to 16x16 threads and `--threads 64` could ask
  for 4096, which is slower than a correct split, not faster.

Changes kept (`enc_cli.rs`, `mod.rs`, `picture.rs`):

* `--threads` now defaults to `auto`: every available CPU, capped at the
  encoder's 64-worker limit. `--threads 1` still selects the sequential path
  and the library default stays 1. The same `auto_threads()` is used for an
  explicit `--threads auto`.
* All-intra batches split the worker budget across frames: one worker per
  picture up to the frame count, and a picture gets only the share left over
  when there are fewer frames than workers. A 64-worker run now uses about 64
  threads instead of multiplying.

### SAO merge pass runs in the calling thread

After the revert, a 250-frame 720p B-GOP profile (`--qp 27 --intra-period 250
--b-frames 2 --refs 3 --threads 64`, instrumented build, 3600 frames) showed
`select_sao` taking 111 s of wall-sum across the 3600 pictures, and 85 s of
that was the merge post-pass. The merge is a raster-order chain (each CTB
needs its left and upper neighbour's final parameters); it was parallelised
with a row pipeline that handed one `SaoParams` per CTB through an mbps
channel. With eight GOPs x three pictures in flight at `--threads 64` (24
concurrent calls, 5 workers each) a thread woke 45 times per picture and the
merge took ~24 ms per call, against ~1 ms when run in the calling thread.

The parallel merge is gone; the scalar raster loop that was already the
non-parallel/tile fallback (and the reference for bit-exactness) is now the
only merge path. No output byte changes (3600f T64 and 7200f T64 MD5s match).
Measured effect:

| phase | before | after |
|---|---:|---:|
| `select_sao` wall-sum, 3600f T64 | 111.0 s | 41.7 s |
| of which merge (`phase2`) | 85.3 s | ~13.8 s |
| merge per 720p picture | 23.7 ms | 11.6 ms |
| threads spawned for the merge | 5 per picture | 0 |

Wall-clock on this contended 16-core host was unchanged within noise
(paired 3600f/7200f runs, load average 17-89 from other tenants); user CPU
is unchanged because the merge was mostly *waiting* on the channel handoffs
rather than burning CPU. What the change removes is a 45-step wake chain and
five threads per picture while the local search phase (the actual SAO work,
~7 ms per picture) still uses the picture's row-parallel workers. A banded
variant (one boundary transfer per band) was tried and was slower than the
scalar loop under the same load, and a row-worker buffer pool showed no
measurable gain; neither is kept.

### Reverted: growing the GOP allowance above 16 workers

The first version of this change also multiplied the batch area allowance by
the worker budget (`8 x 720p` groups at 16 workers, double at 32, four times
at 64), so a 64-worker `--intra-period 250 --b-frames 2` run spread over up to
32 GOPs. On the short 300-frame clip (10 GOPs) that let all ten run in one
wave and measured 5-13% faster at T32/T64. On long clips it made the
conversion slower, which is what the server reported. With the reported
long-GOP command (`--qp 27 --intra-period 250 --b-frames 2 --refs 3 --threads
64`) on this 16-core host, one run per cell:

| input | groups | encode ms | user s | peak RSS |
|---|---:|---:|---:|---:|
| 7200f (29 GOPs) | 8 (fixed cap) | 34,080 | 471 | 11.4 GB |
| | 10 | 36,254 | 505 | 11.7 GB |
| | 12 | 37,120 | 517 | 11.9 GB |
| | 16 | 37,137 | 523 | 12.3 GB |
| | 20 | 37,055 | 519 | 12.4 GB |
| | 24 | 37,336 | 520 | 13.3 GB |
| | 29 (the scaled schedule) | 37,194 | 526 | 13.2 GB |

P-only batches show the same pattern (3600f at T64: 8 groups 14.3 s,
16 groups 15.8 s, 32 groups 16.8 s, 64 groups 17.5 s). The reason is that a B
group already runs about `3 x threads` OS threads (two B pictures plus the
overlapped anchor, each with its row workers), so at 64 workers the machine is
saturated with either 8 or 29 groups. Extra groups only buy thinner per-GOP
thread counts (2-3 workers), which raises total CPU work (+13% user) and the
working set (+17% RSS) and so makes wall time worse. The short-clip gain came
only from avoiding the 8+2 tail wave.

The area allowance therefore stays the original fixed bound (eight 720p
pictures, fewer above 720p); scaling it with the budget is a measured loss on
long clips and has been reverted.

Measured final state on the 16-core M3 Max (12 performance + 4 efficiency
cores), `encode_ms`, one run per cell; raw lists in `encoder-scaling.json`.
P/B at explicit thread counts use the pre-existing schedule and are unchanged
from before at T8-T64 (a few percent of run noise, both directions):

| clip | mode | no flags: before → after | T8 | T16 | T32 | T64 |
|---|---|---:|---:|---:|---:|---:|
| mandelbrot | P | 13,067 → 1,394 | 1,958 | 1,361 | 1,346 | 1,397 |
| mandelbrot | B | 14,145 → 1,478 | 1,618 | 1,435 | 1,516 | 1,543 |
| testsrc2 | P | 8,791 → 1,118 | 1,497 | 1,133 | 1,092 | 1,137 |
| testsrc2 | B | 10,142 → 1,227 | 1,255 | 1,191 | 1,240 | 1,273 |

The default column is the largest change: on a 64-thread server that is 64
workers out of the box instead of one (or 16 with `auto`). Both short clips
were also measured at 1/2/4/8 threads before and after: outputs stayed
byte-identical.

All-intra behaves differently because its old numbers came from the
oversubscription: `--threads 8` actually ran about 13 threads on this 16-core
host. With the budget split, small thread counts are slower than that old
behaviour, while T16 is unchanged and T32/T64 improve (mandelbrot 300f,
`encode_ms`): 2T 6,269 → 10,860; 4T 2,445 → 5,613; 8T 2,018 → 3,008;
16T 2,072 → 2,011; 32T 2,193 → 1,988; 64T 2,513 → 1,987. The default
all-intra (no flags) goes from 20.4 s at one thread to 2.03 s at auto/16.
The bound is what makes the 64-worker case safe on a 64-thread server.

Re-running the format checks after the all-intra split exposed a pre-existing
4:4:4 bug. The WPP row assembler copied chroma rows at `w >> 1` (half width)
while row extraction used the format's shift (`w >> sx`; full width in 4:4:4).
Threaded 4:4:4 output therefore differed from sequential and was worse: on the
256x160 12-frame check clip, all-intra 4:4:4 at 4T was 42.43 dB vs 45.18 dB
sequential, and P/B inter 4:4:4 at 4T was 42.48 dB vs 46.06 dB at 1T. The
assembler now uses `w >> sx`; 4:4:4 threaded output is byte-identical to
sequential at 1/4/8 threads and matches the 1T quality. The format-check
script compares threaded 4:4:4 against the patched encoder's own sequential
output (the old threaded base is the buggy reference); the other five formats
still match the original binary byte for byte (50 comparisons).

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
* Re-verified after the many-core scaling follow-up and the 4:4:4 WPP
  assembler fix: formatting, release Clippy with warnings denied and the 209
  release tests passed; the four QP26 8T baseline MD5s and the 1/2/4/8-thread
  P/B sweeps were unchanged; the four 300-frame outputs stayed byte-identical
  to the original; all-intra `yuv444p` at 1/4/8 threads is now byte-identical
  too; the 50 comparison formats match the base binary and the 10 4:4:4 cases
  match the patched encoder's sequential output; the Rust decoder reported
  zero errors on the new default-thread Mandelbrot B stream and its YUV
  matched FFmpeg's decode.
* After reverting the budget-scaled GOP allowance, the reported long-GOP
  command (`7200f`, 720p, `--qp 27 --intra-period 250 --b-frames 2 --refs 3
  --threads 64`) matched the previous binary within noise again (alternating
  runs: 41.4 vs 40.1 s medians, user CPU 536 vs 540 s, peak RSS 11.7 GB), with
  bit-identical output.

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
