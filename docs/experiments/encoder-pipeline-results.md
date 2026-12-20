# Encoder experiments on 0f19a94

> **Update** — The guarded pipeline has since been integrated into the encoder. [Current results](encoder-throughput.md) cover the production changes and the multi-GOP scheduler. The patch instructions below are for reproducing the older experiment on `0f19a94` only.

The [combined patch](encoder-pipeline.patch) applies directly to `perf_fixes` at `0f19a94` and includes the earlier exact-reuse patch. Apply only the combined patch. The production tree has not been edited. All builds used release overflow checks. Tests ran on the same Apple arm64 Mac as the [initial investigation](../../HANDOFF_encoder_parity.md).

## Results

The main timing comparison used the combined 4:2:0 build before adding a 4:4:4 fallback. The [follow-up timings](#guarded-build) below cover the supplied patch.

| Clip | Mode | Threads | Baseline | Candidate | Time saved | Matched x265 | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| mandelbrot | P | 8 | 605.0 | 396.0 | 34.5% | 394.2 | 1.005 |
| mandelbrot | B | 8 | 369.2 | 304.5 | 17.5% | 243.8 | 1.249 |
| testsrc2 | P | 8 | 509.7 | 343.6 | 32.6% | 443.5 | 0.775 |
| testsrc2 | B | 8 | 290.1 | 264.0 | 9.0% | 235.9 | 1.119 |
| mandelbrot | P | 1 | 1566.2 | 1231.3 | 21.4% | 1216.2 | 1.012 |
| mandelbrot | B | 1 | 1893.8 | 1410.1 | 25.5% | 1280.9 | 1.101 |
| testsrc2 | P | 1 | 929.3 | 844.4 | 9.1% | 1023.8 | 0.825 |
| testsrc2 | B | 1 | 1059.5 | 1010.6 | 4.6% | 1096.5 | 0.922 |

All times in milliseconds. **Lower is better.** The final column divides candidate time by interpolated x265 time. Rust QP26, 30 frames of 1280×720 8-bit 4:2:0, one tile, four references, GOP30, B count 0 or 2. Each row compares fresh Rust baseline and candidate builds with stock x265 4.1+1 medium at QP22 and 24. I rotated the four CLI commands, took medians of eight runs for 8T and four for 1T and interpolated time at the candidate's FFmpeg average PSNR. All candidate files matched the baseline. [Raw measurements](encoder-pipeline-results.json) include individual wall times and FFmpeg quality metrics.

This measures the repo's thread presets, not a controlled CPU quota. Both encoders can create more OS threads than the nominal count. The final P pipeline reserves one of the requested workers for replay. The B path retains the existing nested scheduling. I kept one tile for all timing comparisons, including testsrc2 P, so the same streams can be compared across thread counts. The usual benchmark helper selects 4×2 tiles for testsrc2 P at 8T and will give different numbers.

**The longer test changes the conclusion.** At 8T, P on 30 Mandelbrot frames was close to equal (396.0 vs 394.2 ms). On 300 frames the candidate took **3.856 s vs 2.903 s** at matched PSNR, a 1.33× ratio. The candidate used 7,165,003 bytes vs an interpolated 7,171,542 bytes at 46.935 dB. It matched the original Rust stream byte for byte across all three runs. The baseline took 5.881 s in one run. The input was ten byte-identical copies of the 30-frame sequence, encoded in a single invocation with the same period of 30. The candidate and both x265 QPs ran three times each in rotating order. This tests sustained throughput and startup effects on repetitive content. It does not represent a natural sequence or isolate any one cause of the difference.

## Which changes paid off

The following are exploratory trials. Unless indicated they compare against the **previous handover patch**, not the original encoder. Do not add these gains. CPU scheduling and code layout can move smaller differences.

| Experiment | Observation | Decision |
|---|---|---|
| Overlap P replay with next analysis | Five-run medians at 8T fell from 562 to 462 ms on Mandelbrot and 482 to 380 ms on testsrc2. The first prototype used an extra replay worker. | Keep with a worker reserved. On Mandelbrot, reserving a worker moved the intermediate combined build from 422 to 432 ms. |
| Parallel SAO merge | At 8T the instrumented P run spent 47 ms choosing local offsets and 46 ms merging. Row dependencies can be satisfied by passing completed CTB parameters down in order. Five-run medians with the uncapped pipeline, quant shortcut and fused kernel fell from 422 to 390 ms P and 321 to 306 ms B on Mandelbrot. | Keep the row pipeline for large enough single-tile, single-slice pictures. |
| Fused NEON uni interpolation and SAD | Three-run Mandelbrot 1T medians fell from 1,443 to 1,349 ms P and 1,685 to 1,519 ms B. The final version also matches the existing saturating narrow on extreme inputs. | Keep for 8-bit interior 8/16/32 blocks. Load eight columns at a time, reuse seven rows, test the partial sum every four rows. Full-pel, borders and unsupported paths keep the existing code. |
| Exact zero test before DCT division | Three runs, Mandelbrot 1T P 1,438 to 1,359 ms, B 1,689 to 1,608 ms. Small changes either way on testsrc2 8T. | Keep the strict inequality. Equality must still divide. |
| Delay chroma prediction | At QP26 the bound rejected about 5% of 8×8 P trials and below 0.4% of larger trials on Mandelbrot. Splitting prediction moved P 1T from 1,438 to 1,454 ms, B from 1,689 to 1,676 ms. | Exclude. |
| Three-slot SAO array and reuse of off-component SSE | Mandelbrot 8T P 556 to 560 ms and B 341 to 337 ms. | Exclude. |
| Lazy half-pel cache | Mandelbrot 1T P 1,438 to 1,411 ms, B 1,689 to 1,623 ms. testsrc2 8T P regressed from 480 to 504 ms. | Exclude the extra reference memory. |

## Verification

* The isolated release workspace passed Clippy with warnings denied and 206 tests. One timing test is ignored. The added NEON comparison exercises every phase pair, three sizes, varying strides, extreme and random data, short buffers and SAD limits around the reference. It compares the fused path with the existing interpolator and SAD. Full-pel explicitly falls back.
* 16/16 one-tile QP26 comparisons were byte-identical across 1/2/4/8 threads on both clips and both modes. All 28 additional 8T files matched the existing automatic-tile QP20–32 sweep by direct comparison. This preserves its compression figures exactly. The original seven-point BD-rates vs x265 were +0.58% P and −0.81% B on Mandelbrot, +0.54% P and +0.94% B on testsrc2. A +1% tolerance passes those cases. A strict zero-regression requirement against x265 does not.
* Rust decoded the four 8T QP26 single-tile files with zero errors. Each 30-frame output matched FFmpeg's 41,472,000 raw bytes. This is stream identity with the baseline and decoder agreement for lossy encodes.
* In a separate diagnostic build I ran synchronous replay in addition to parallel analysis on all 120 frames of the four 8T 4:2:0 cases. The 16×16 motion field, its dimensions, and all three planes after deblocking matched on every frame, including the last.
* **4:4:4 regression found and guarded.** The first build differed in seven 4:4:4 tests. In the existing WPP assembler, row extraction uses `w >> sx` but reassembly uses `w >> 1`. Reusing that reconstruction for a full-width chroma reference is unsafe for byte identity. The supplied patch retains the baseline's second reconstruction and filtering for 4:4:4. It does not change the baseline's SAO selection or fix its existing width assumption.
* With the guard, 60/60 small testsrc2 encodes matched fresh baseline files (256×160, 12 frames, 4T, four refs, default period 6). Each of yuv420p, yuv420p10le, yuv420p12le, yuv422p, yuv444p and gray was tested at QP20, QP34 with two B frames, QP0, QP51, explicit WPP, weights, SAO disabled, two tile columns, 500 kbps and all-intra. These are byte comparisons against Rust for those specific cases, not independent conformance tests.

### Guarded build

I repeated each 4:2:0 case three times per build after adding the 4:4:4 fallback. The two columns are median milliseconds in this second run. Both versions matched the baseline bytes. The JSON records these as `timed` and `fast`, respectively, with case keys starting with m for Mandelbrot or t for testsrc2.

| Case | Before guard | Supplied patch |
|---|---:|---:|
| Mandelbrot P 8T | 400 | 398 |
| testsrc2 P 8T | 341 | 342 |
| Mandelbrot B 8T | 302 | 312 |
| testsrc2 B 8T | 267 | 270 |
| Mandelbrot P 1T | 1231 | 1241 |
| Mandelbrot B 1T | 1410 | 1420 |
| testsrc2 P 1T | 849 | 849 |
| testsrc2 B 1T | 1012 | 1008 |

The supplied patch took 3.918 s on the 300-frame P test (three runs, 8T). Every stream matched the baseline. The x265 measurements above were not repeated in this follow-up.

## Repeat the comparison

Run from the repo root with Cargo, Python 3, FFmpeg, x265 and patch available. The driver creates an output directory and uses the repo's clip generator if necessary.

```sh
set -e
mkdir -p target
lab=$(mktemp -d "$PWD/target/pipeline.XXXXXX")
git archive 0f19a94 | tar -x -C "$lab"
patchfile="$PWD/docs/experiments/encoder-pipeline.patch"
(
  cd "$lab"
  cargo build --release --bin rusty_h265_enc
  cp target/release/rusty_h265_enc base
  patch -p1 < "$patchfile"
  cargo fmt --all -- --check
  cargo clippy --workspace --all-targets --release -- -D warnings
  cargo test --workspace --release
  cargo build --release --bins
  cp target/release/rusty_h265_enc fast
)
python3 docs/experiments/check-pipeline-formats.py "$lab/base" "$lab/fast"
python3 docs/experiments/benchmark-pipeline.py "$lab/base" "$lab/fast" "$lab/paired"
```

## Remaining work

The main gap is B encoding. The new replay pipeline is gated to fixed-QP P-only, unweighted 8-bit 4:2:0 with SAO, one tile, no output WPP and at least three threads. B pictures already run concurrently with an anchor. Measure live workers, row waits, bandwidth and per-picture stage durations on B before adding more concurrency. Avoid changing mode decisions or reference counts for a speed win if the current bitstream is mandatory.

Before merging, review failure propagation in the channel-based SAO merge and replay worker lifetime on early error, measure peak memory, test longer natural sequences, and repeat on other architectures. The experiment does not establish parity for all content, all thread counts or rate-control modes.
