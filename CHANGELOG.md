# Changelog

All notable changes to `rusty_h265` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses
[semantic versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Encoder compression: 23-29% smaller than stock x265 medium** at equal PSNR,
  SSIM or VMAF on ten natural 10-bit clips (files used to be 3.4-3.9 times the size).
  Rate-distortion quadtree and mode decisions with real CABAC bit counts,
  rate-distortion optimised quantisation, SATD motion search with vector cost,
  a B pyramid, and a per-block QP from a GOP lookahead
  (`EncoderConfig::adaptive_qp`, CLI `--no-adaptive-qp`). Encoder bitstreams
  change; a given QP keeps about its former quality. `b_frames` 7 is
  recommended for storage. See `docs/experiments/encoder-compression.md`.
- **Rectangular tiles and faster low-detail split decisions.**
  - `EncoderConfig::tile_rows` (CLI `--tile-rows N`) adds a rectangular
    `tiles` x `tile_rows` uniform grid; the default `0` mirrors `tiles`, so
    existing N x N streams are unchanged. Column/row counts are validated
    against the coded CTB grid and the bitstream is deterministic across
    worker counts.
  - Inter CUs now take an early temporal-skip split exit: when a 16x16-or-
    larger block's best merge candidate is already near zero-residual, it is
    coded as one skip CU instead of recursively splitting into small CUs.
    The threshold is `0.2` mean luma SAD per sample on single-slice P-only
    streams and `0.1` everywhere else, and it is disabled for the thorough
    high-detail profile. On the 720p testsrc2 QP22..30 sweep this improves
    BD-rate: P-only 1T +0.29% -> -0.11%, B(2) 1T +0.94% -> +0.66%.
  - At QP >= 30 every inter stream evaluates one more full RD candidate
    (capped at five) to close the gap to x265's exhaustive search at the
    high-quality end. The gate is a no-op below QP 30, so the QP26 operating
    point and all existing streams are bit-identical; adding a candidate is
    RD-monotonic. On the QP20..32 sweep: P-only 1T +0.56% -> +0.04%,
    B(2) 1T +1.13% -> +1.00%, P-only 8T +1.24% -> +1.17%, B(2) 8T
    +1.17% -> +1.04%.
  - The benchmark's low-detail P-only 8T policy moves from 3x3 to a 4x2
    grid (one tile per worker); with the early skip and the QP>=30 trial it
    measures +1.17% BD-rate over QP20..32 and a lower 8T encode time than
    the old grid.
  - **Bit-exact speed:** the discarded SAO analysis pass now runs the
    arithmetic coder in a no-op mode (leaf decisions and reconstruction are
    still collected), avoiding useless CABAC byte generation. Encoder
    streams are unchanged; typical gain is a few percent on SAO-enabled
    pictures.
- **Encoder extensions: sub-pel/multi-ref/weighted/TMVP inter, in-loop
  deblocking + SAO, tiled within-picture encoding and two-pass/CBR rate
  control.** The pure-Rust encoder (`rusty_h265::encoder`) now supports:
  - **Sub-pel motion compensation** with the decoder's exact luma/chroma
    interpolation filters (`encoder/mc_enc.rs`); motion vectors are no longer
    restricted to integer positions.
  - **Multiple references per list (`refs` 1..=4), explicit weighted
    prediction (`weighted_pred`) and temporal MVP (`temporal_mvp`)**;
    **uni-predictive B CUs** in addition to merge/AMVP bi-prediction.
  - **In-loop deblocking and SAO (`loop_filter`, `sao`)** using the decoder's
    filter kernels and exact boundary-strength state (`encoder/filter_enc.rs`).
    SAO parameters are selected per CTU against the source in a first coding
    pass and written into the CABAC stream of a second, deterministic pass.
    Loop filtering across tile/slice boundaries is signalled through the PPS
    and slice headers. Encoder reconstruction remains bit-identical to decoder
    output for I/P/B, every format/bit depth, tile grids and filter settings.
  - **Encoded tiles (`tiles` 1..=8, optional `tile_rows` 1..=8)**: a
    rectangular uniform grid (N x N when `tile_rows = 0`), one independent
    slice segment (NAL) per tile with `slice_segment_address`; tiles are
    encoded in parallel worker threads and work on non-multiple-of-32 coded
    sizes including partial edge CTBs. Intra/MV prediction treats tile
    boundaries as unavailable while inter MC samples the full reference
    picture (global tile-origin offsets).
  - **Two-pass ABR and CBR/VBV rate control (`two_pass`, `cbr`)** alongside
    feedback ABR (`rate_control.rs`); CLI flags `--refs`, `--[no-]weights`,
    `--[no-]tmvp`, `--[no-]loop-filter`, `--[no-]sao`, `--tiles`,
    `--two-pass`, `--cbr`.
  - **Defaults now enable** `weighted_pred`, `temporal_mvp`, `loop_filter` and
    `sao` (CLI matches its documented defaults); `refs=1`, `tiles=1`.
  - Tests: `mc_enc`, `rate_control` and `filter_enc` unit suites; recon tests
    extended for P/B with weighted/TMVP/multi-ref, tiles + partial CTB sizes,
    and deblock/SAO across formats and bit depths (all bit-exact vs the
    decoder); CLI round trips for filters, tiles and two-pass/CBR. Streams
    validated against this crate's decoder and ffmpeg.
- **Inter (P/B), 4:2:2, rate control and multi-threaded encoding.** The
  `rusty_h265::encoder` now supports:
  - **4:2:2 (chroma_format_idc 2)** at 8/10/12 bits, with two stacked square
    chroma transform blocks per CU, upper-to-lower reconstruction dependency,
    Table 8-3 chroma mode mapping and two CBF flags per component. 4:4:4 chroma
    prediction now uses the decoder's smoothing filter, so its reconstruction
    matches exactly. Raw input `yuv422p`, `yuv422p10le`, `yuv422p12le` added to
    the CLI; odd heights are accepted with a luma-unit conformance window.
  - **P and B pictures** (`EncoderConfig::intra_period`, `b_frames`; CLI
    `--intra-period`/`--gop`/`--keyint`, `--b-frames`): IDR followed by P
    anchors and B pictures (GOP scheduling in coding order with future-anchor
    lookahead; short-term RPS in each slice header; SPS/VPS buffering and
    reorder counts match). Spatial merge candidates (five, combined
    bi-prediction for B), AMVP with MVD/MVP syntax and skip mode; integer-pel
    multi-scale motion search; RD-proxy comparison of intra, merge and AMVP
    candidates. Output presentation order is reordered by the decoder.
  - **Feedback ABR rate control** (`EncoderConfig::bitrate_kbps`, CLI
    `--bitrate K`): cumulative-error QP controller with hysteresis, targeting
    the configured average bitrate for all-intra, P-only and B streams.
  - **Multi-threaded encoding** (`EncoderConfig::threads`, CLI
    `--threads N|auto`): independent all-intra frames and B pictures between
    already-coded anchors are encoded in parallel; output is bit-identical for
    every thread count. P-only chains and ABR remain sequential.
  - **Encoder reconstruction is bit-identical to decoder output** for I/P/B
    sequences across 4:0:0/4:2:0/4:2:2/4:4:4 and 8/10/12 bits (`recon_tests`
    in `picture.rs`). Inter residual blocks use diagonal scan and inter CUs
    initialise CABAC contexts with the P/B init type, matching the decoder.
  - New tests in `tests/encoder.rs`: 4:2:2 formats and odd height, P/B
    round trips across formats/depths, coding-order/presentation-order checks,
    bit-identical threading, streaming vs `encode_all`, ABR target tracking,
    CLI inter/bitrate flags, and ffmpeg decode of 4:2:2 and B streams.
    `encoder/DESIGN.md` rewritten for the extended design.
- **Pure-Rust HEVC encoder (initial all-intra release).** `rusty_h265::encoder` exposes
  `encode_all(&EncoderConfig, &[Vec<u8>]) -> Result<Vec<u8>>`, plus the
  streaming `Encoder::{new, encode_frame, finish}` and
  `EncoderConfig::validate`/`frame_bytes_len`. Every picture is an independent
  IDR (Annex-B: VPS, SPS with timing, PPS, IDR_W_RADL), 32x32 CTUs with an
  activity-adaptive 8/16/32 CU quadtree (with the 8x8 minimum-CU part-mode and
  full 35 luma / 5 chroma intra mode search), forward DCT + uniform
  reconstruction, CABAC residual coding and reconstruction through the
  decoder's own prediction, dequantisation and inverse-transform kernels.
  (The initial release covered 4:0:0/4:2:0/4:4:4 all-intra; 4:2:2, inter P/B,
  rate control and threaded encoding were added in the follow-up above.)
  Deterministic; verified bit-for-bit between this decoder and ffmpeg.
- **Encoder CLI.** `rusty_h265 encode <in.yuv> <out.hevc> --width W --height H
  [--qp Q] [--fps N[/D]] [--input-format F]` (also `--encode`/`-e`), and the
  `rusty_h265_enc` binary alias. Raw input formats: `yuv420p`,
  `yuv420p10le`, `yuv420p12le`, `yuv444p`, `yuv444p10le`, `yuv444p12le`,
  `gray`, `gray10le`, `gray12le`.
- **Within-picture parallel decoding for WPP and tiles.** With
  `Decoder::threads > 1`, the first slice segment of a WPP and/or tiled picture
  is split into its independent CABAC substreams and decoded on helper threads
  borrowed from the frame pool (fair-share `HelperGate`). Each worker has its
  own picture/state buffer and publishes per-CTB bottom-row pixels and syntax/
  motion (plus the cross-tile left column for deblocking) to the next row/tile;
  WPP rows start after the row above finishes its second CTB. Workers are
  merged in raster order and in-loop filters run on the global picture. Any
  worker error/layout mismatch falls back to the sequential decoder for that
  slice without partial output or deadlock. Output is bit-exact with sequential
  across WPP, tiles, tiles+WPP, inter, odd-size and 10-bit fixtures at
  2/3/4/8 threads, including streaming input and corrupted/truncated streams.
  New `tests/wpp_parallel.rs` (with `#[doc(hidden)] row_parallel_slices()`
  counter to prove the path is taken) and four fixtures
  (`yuv420_x265_wpp_8b.hevc`, `yuv420_kvazaar_tiles2x2_8b.hevc`,
  `yuv420_kvazaar_tiles2x2_wpp_8b.hevc`, `yuv420_kvazaar_tiles2x2_p_8b.hevc`).
  Measured on 1280x720 testsrc2 clips: WPP intra 60 f 239→61 ms at 4 threads,
  49 ms at 8; tiles 2x2/4x4 intra and tiles+WPP 60 f ~234–252→36–40 ms at 8
  threads; WPP P-only 90 f 1.3x, mixed I/P/B 1.9x. Remaining sequential
  within-picture cases: 4:2:2/4:4:4 and range-extension tool streams, later
  slice segments, dependent slices, and inter slices beyond four participants.
- **Frame-level threaded decoder.** `Decoder::with_threads(n)` / `threads`
  field, CLI `--threads N|auto`, environment `RH265_THREADS`. A fixed worker
  pool decodes pictures in parallel subject to reference dependencies; an
  older deferred picture is submitted when a second deferred picture appears,
  and a picture that is immediately needed as a reference runs inline without
  a hand-off. Worker panics are caught and reported as errors. Threaded output
  is bit-exact with sequential across all fixtures, tiles, multi-slice and
  corrupted streams.
- **aarch64 NEON kernels** for the inverse transform (4/8/16/32 DCT and 4x4
  DST, scalar fallback kept as the differential oracle and `RH265_SCALAR_ITX`
  path) and deblocking (luma and chroma edges); motion compensation NEON
  fused-output, symmetric-tap fold and zero-end-tap elision; all bit-exact
  against their scalar twins.
- New fixtures and tests: multi-slice and tiled x265 streams plus
  `tests/threading.rs` (bit-exactness across 1/2/3/4/8/16 threads, streaming,
  error handling, CLI flag) and `tests/encoder.rs` (all supported formats,
  odd/non-multiple-of-8 sizes, high bit depth, QP rate/distortion, CLI and
  ffmpeg validation).

### Changed

- **CABAC / syntax parsing tightened** on the hot path: branchless
  significant-coefficient append in residual parsing, early exit in deblocking
  edge bookkeeping, a single availability/index derivation for merge/AMVP
  candidates, and `OnceLock` caching of per-run environment flags (`RH265_NO_LF`,
  `RH265_NO_SAO`, `RH265_SAOBYTES`, `RH265_DBG_CU`, `RH265_DBG_SUB`,
  `RH265_CABAC_TRACE`). Whole-clip 720p single-thread time improved ~5% with
  output MD5 unchanged.
- **Encoder rate-distortion parity with x265 medium:** content-adaptive inter
  profiles (low-detail pruning vs thorough high-detail search), constant-QP
  I/B QP offsets (`-2`/`+2`), tuned quantiser rounding offset and intra lambda,
  and multi-reference B support with correct `MaxNumReorderPics` signalling
  (regression-tested). BD-rate against x265 4.1 medium is now within ±1% on
  both benchmark clips across all-intra, P-only and B(2), at 1 and 8 threads;
  the benchmark harness selects compression-preserving tile grids and reuses
  x265 measurements on `--resume`.
- **Encoder kernel and RD-path speedups (bit-exact):** unrolled 4x4/8x8
  Walsh-Hadamard SATD kernels, 32-bit forward DCT/DST scratch arithmetic,
  NEON `planar` and transposed-angular intra prediction on aarch64, span-based
  reference substitution in the per-mode encoder gather, reused RD scratch
  buffers (no per-trial `levels`/`recon` allocations), and SAO edge scoring
  with an interior-CTB fast path and shared base SSE. Low-detail B-free
  streams use one full luma RD candidate / two SAO edge classes (all-intra)
  and two inter candidates / an earlier merge-skip exit / two SAO edge classes
  (P-only); B streams and high-detail content keep the thorough policy.
- **Second encoder speed pass (bit-exact):** fixed-size forward DCT
  specialisations for 4/8/16/32, NEON SAD for full-pel motion search and
  sub-pel SAD scratch sized to the actual block, reused gathered reference
  snapshots across intra mode trials, and interior-CTB fast paths for SAO
  merge re-evaluation. testsrc2 1T times drop to 2.75/1.72/1.83 s
  (AI/P/B) and 8T to 0.334/1.222/1.398 s; all-intra is 2.37x faster than
  x265 at 8T and 1.90x at 1T. Rate-control times improve to 1.82/3.51/3.52 s.
- **Round-5 bit-exact encoder tuning:** NEON 8x8 transpose for the transposed
  angular intra kernel, linear-time top-k selection for luma/4x4 intra
  candidate ranking, and cached per-size DCT row norms. testsrc2 all-intra
  1T drops to 2.595 s (2.01x faster than x265 at equal PSNR); 8T remains
  2.37x faster. P/B outputs are unchanged. A 3x3-tile P-only 8T option was
  measured at +1.17% BD-rate and rejected to keep the 1% compression budget.
- **Round-6 single-slice P speed policy:** low-detail single-slice (`tiles=1`)
  P streams use one full inter candidate, merge/skip exit `2.0` and an
  intra-skip threshold of `1.0` level/pixel; tiled 8T P keeps two candidates /
  `1.0` / `0.15`. testsrc2 P-only 1T BD-rate moves from -3.62% to -0.23%
  (still within 1% of x265) and QP26 time drops to 1.590 s; tiled 8T P, B and
  all-intra bitstreams are unchanged.
- **Round-7 allocation-free inter ranking and NEON bi-prediction (bit-exact):**
  merge candidates, ranked/approx/best candidate lists are fixed stack arrays
  (no per-leaf `Vec` allocation); bi-predicted merge candidates use an
  allocation-free luma-only SAD (no chroma prediction or `McBlock` vectors);
  full-pel bi-prediction uses a NEON `avg_block` kernel on aarch64.
  testsrc2 QP26 times are 2.508/1.464/1.718 s at 1T and
  0.321/1.153/1.224 s at 8T (AI/P/B); all outputs are bit-identical.
- **Round-8 8-bit SAO fast path (bit-exact):** best-band statistics accumulate
  per-band sums/sums-of-squares in i32 for 8-bit input (bounded by 1024
  samples × 255² per CTB), removing 64-bit multiply/add from the per-sample
  pass while keeping the i64 result and every stream byte-identical.
- **Round-9 fused inter prediction SSE and stack reference lists (bit-exact):**
  the prediction SSE used when residuals quantise to zero is accumulated in
  the residual-extraction loops for luma and both chroma components instead
  of walking source/prediction twice per RD trial; motion prediction uses
  fixed stack reference slices instead of two heap `Vec`s per trial.
  testsrc2 QP26 times are 2.472/1.428/1.640 s at 1T and
  0.316/1.152/1.213 s at 8T (AI/P/B); all outputs are bit-identical.
- **Round-10 3x3-tile P-only 8T policy:** low-detail P-only 8T streams now
  default to a 3x3 tile grid and three full inter trials per leaf (one more
  than 2x2 tiled P). testsrc2 P-only 8T BD-rate is +0.88% (inside the 1%
  budget; two trials measured +1.17%) and QP26 time drops from 1.15 s to
  0.83 s, so equal-PSNR x265 is 1.90x faster than our encoder instead of
  2.63x. The benchmark harness selects this grid automatically; all-intra
  keeps 2x2 tiles and B keeps `tiles=1` parallel pictures.
- **Round-11 8-bit SAO edge/merge fast path (bit-exact):** edge-candidate
  classification sums and the merge re-evaluation SSE now accumulate in
  32-bit integers for 8-bit input (same bounds as round 8), avoiding 64-bit
  multiply/add in the per-sample SAO loops; 10/12-bit streams keep the i64
  path. All outputs are byte-identical; `target/bench/r11_pb1` confirms
  unchanged P/B BD-rates (-0.23% / +0.94% at 1T).
- **Round-12 B 8T anchor overlap:** while the two B pictures of a run are
  encoded on worker threads, the calling thread now encodes the next P anchor
  (which depends only on already-decoded references) and emits it after the
  B run, preserving decoding order and the exact bitstream. testsrc2 B(2) 8T
  QP26 time drops from 1.196 s to 0.761 s (equal-PSNR x265 3.28x slower
  instead of 5.16x), BD-rate unchanged at +0.96%; single-thread streams are
  untouched.
- **Round-15 zero-residual transform skip (bit-exact):** `quant_recon` now
  detects exactly all-zero residuals before the forward transform, writes
  zero levels and returns the prediction as reconstruction. testsrc2 QP26
  1T encode times fall from 2.47/1.43/1.64 s to 2.21/1.28/1.49 s
  (AI/P/B), and 8T B falls to 0.694 s; all streams stay byte-identical
  (`target/bench/r15_ts1`, `r15_ts8`).
- **Round-16 residual-domain reconstruction SSE (bit-exact):** `quant_recon`
  now derives `src - recon` as `residual + pred - recon` in both the
  all-zero-quant and inverse-transform paths, avoiding a per-sample reload of
  the source plane; streams are byte-identical and testsrc2 QP26 times move
  only within run-to-run noise (P1/B1 ~1.46 s, AI1 ~2.18 s).
- **Round-17 slice-based input frame conversion (bit-exact):** `build_planes`
  now converts each input row with slice iterators (`zip` / `chunks_exact`)
  instead of nested indexed loops, letting the compiler vectorise the
  8-bit-to-u16 widening and 10/12-bit little-endian loads. A/B runs against
  round 16 show 1T P-only QP26 1.26-1.27 s -> 1.23 s and B(2) 1.46-1.47 s ->
  1.43-1.44 s with byte-identical streams.
- **Round-18 per-thread sequence-table reuse (bit-exact):** `build_state` no
  longer rebuilds the 4x4 z-scan and tile-id tables for every filter pass and
  picture; each worker thread caches its last `SeqTables`, validates it with
  `SeqTables::matches` against the current SPS/tile layout, and rebuilds only
  on geometry changes. A/B QP26 1T P-only moves from 1.23 to 1.22 s and
  B(2) from 1.43-1.44 to 1.42 s, with byte-identical streams.
- **Round-19 benchmark refresh:** clean five-QP testsrc2 sweeps for the
  cumulative round-16–18 bit-exact changes are recorded in
  `target/bench/r19_ts1` and `r19_ts8`. BD-rates are unchanged (-0.62/-0.23/
  +0.94% at 1T, -0.23/+0.88/+0.96% at 8T); QP26 times are 2.135/1.222/1.429 s
  at 1T (AI/P/B) and 0.279/0.772/0.675 s at 8T. All-intra is 2.36x (1T) and
  2.80x (8T) faster than equal-PSNR x265; P/B remain 1.23x/1.35x slower at
  1T and 1.77x/2.91x slower at 8T.
- **Round-22 single-slice P one-edge-class SAO:** low-detail single-slice
  P-only streams now search only the horizontal SAO edge class instead of
  horizontal+vertical, spending part of the P-only RD margin for speed.
  testsrc2 P-only 1T BD-rate moves from -0.23% to **+0.42%** (still inside
  the 1% budget) and QP26 time falls from 1.222 s to 1.174 s
  (`target/bench/r22_p1edge`); tiled P, B streams and all-intra are unchanged.
  Adding intra-skip 1.2 to the mix measured +0.82% BD with only ~1% more
  speed, so it was not adopted.
- **Round-28 8-bit quadtree split-activity scan (bit-exact):** `want_split`
  now uses a row-slice u32 accumulator with the per-pixel horizontal/vertical
  branches hoisted out of the inner loop when the source is 8-bit (10/12-bit
  keeps the i64 path). Split decisions and all streams are byte-identical;
  A/B 1T QP26 times fall from 1.17 to 1.15 s (P) and 1.41 to 1.39 s (B),
  with all-intra unchanged within noise.
- **Round-29 SAO row-slice access (bit-exact):** the 8-bit and high-bit-depth
  loops of `best_band`, `region_sse`, `edge_candidate` and
  `component_params_sse` now address rows through contiguous slices so the
  compiler can drop per-sample bounds checks and repeated stride arithmetic.
  All streams remain byte-identical; A/B versus round 28 takes QP26 1T P-only
  from 1.15 to 1.13 s and B(2) from 1.39 to 1.35-1.36 s.
- **Round-30 dequant i32 path and chroma row slices (bit-exact):** when the
  encoder's flat-weight (16) dequantization product provably fits in i32
  (all 8-bit QPs in the benchmark sweep and lower), `itx::dequant` uses an
  i32 multiply/shift fast path; otherwise it keeps the i64 path. The chroma
  mode-search SAD and residual loops in `choose_chroma` now use row slices.
  Streams remain byte-identical; all-intra 1T A/B improves from about 2.07 to
  2.04 s while P/B stay within run-to-run noise (1.13-1.14 s / 1.34-1.36 s).
- **Round-31 DCT step constants and early split-edge exit (bit-exact):**
  each fixed-size forward DCT now receives its DCT32 row stride as a literal
  (32/N) instead of a runtime `step`, so row addressing and inner products
  constant-fold and unroll. `want_split`'s 8-bit scan returns true as soon as
  its monotonic `max_diff` crosses the edge threshold at the end of a row.
  Streams are byte-identical; A/B QP26 1T moves P-only 1.13 -> 1.10 s, B(2)
  1.35 -> 1.32-1.34 s and all-intra 2.04 -> 2.02 s.
- **Round-32 luma-search and reconstruction row slices (bit-exact):** the
  intra mode-ranking SAD/SATD loops and the RD residual extraction in
  `choose_luma`, plus the luma reconstruction commit loops in `emit_intra`
  and `emit_inter`, now use contiguous row slices instead of per-pixel
  stride/bounds arithmetic. Streams are byte-identical; A/B QP26 1T takes
  P-only 1.10 -> 1.05 s, B(2) 1.33 -> 1.27 s and all-intra 2.02 -> 1.83 s.
- **Round-33 quantized-bounds tracking and intra NxN row slices (bit-exact):**
  `forward_quant` now returns the last non-zero row/column as it quantises,
  removing the separate N x N scan in `quant_recon`. The 4x4 luma residual
  loops in `choose_intra_nxn` and the top-reference copies in `gather_refs`
  use row slices. Streams are byte-identical; A/B QP26 1T is B(2)
  1.28 -> 1.26 s and all-intra 1.82 -> 1.80 s (P-only unchanged at 1.05 s).
- **Round-34 benchmark refresh:** clean five-QP testsrc2 1T/8T sweeps after
  the round-20–33 exact speed work are recorded in `target/bench/r34_ts1` and
  `r34_ts8`. BD-rates are unchanged; QP26 times are 1811/1054/1267 ms at 1T
  (AI/P/B) and 267/732/612 ms at 8T (was 2135/1174/1429 and 279/772/675 in
  round 19). All-intra is 2.78x (1T) and 2.90x (8T) faster than equal-PSNR
  x265; P/B are now 1.06x/1.19x slower at 1T and 1.68x/2.62x slower at 8T.
- **Round-35 gather and coarse-SAD loop cleanup (bit-exact):** `gather_refs`
  now walks the strided left reference column with an incrementing row
  offset, and `luma_sad_single_coarse` takes row slices before stepping by the
  subsample factor. Streams are byte-identical; A/B QP26 1T is P-only
  1.05 -> 1.04 s, B(2) 1.27 -> 1.26 s and all-intra 1.80 -> 1.79 s.
- **Round-36 inter residual-extraction row slices (bit-exact):** the luma and
  chroma residual/SAD accumulation loops in `eval_inter` now use contiguous
  row slices instead of per-pixel stride arithmetic. Streams are
  byte-identical; A/B QP26 1T moves P-only 1.04 -> 1.01 s and B(2)
  1.26 -> 1.22 s (all-intra unchanged at 1.79 s).
- **Round-37 branchless row-slice i32 dequant (bit-exact):** the i32 dequant
  fast path now iterates rows as mutable slices and drops the zero-skip
  branch: for a zero coefficient `(0 + add) >> shift` is zero because
  `add = 1 << (shift-1)` and `shift >= 1`, so branchless evaluation leaves
  zeros unchanged. Streams are byte-identical; A/B QP26 1T moves P-only
  1.01 -> 0.98-0.99 s, B(2) 1.22 -> 1.18-1.19 s and all-intra
  1.80 -> 1.77 s.
- **Round-38 const-specialized forward quantiser (bit-exact):**
  `forward_quant` is now generic over the transform size `N`, so its DCT
  loops, norm indices, shift counts and quantisation bounds are compile-time
  constants for each of 4/8/16/32 instead of runtime parameters. Streams are
  byte-identical; A/B QP26 1T moves P-only 0.98 -> 0.95-0.96 s, B(2)
  1.18 -> 1.15-1.17 s and all-intra 1.77 -> 1.74-1.75 s.
- **Round-39 branchless SAO edge sign comparison (bit-exact):** the four
  `signum` calls in the edge-candidate/parameter loops are replaced by
  comparison terms `(v > a) as i32 - (v < a) as i32`, keeping the exact
  category index range `0..=4` without sign-extension branches. Streams are
  byte-identical; A/B QP26 1T gives small gains on P/B (about 0.95-0.96 s and
  1.14-1.15 s). Const-specialised dequant and a table-driven band-offset
  lookup were also measured this round and were timing-neutral, so they were
  reverted.
- **Round-40 benchmark refresh:** clean five-QP testsrc2 1T/8T sweeps after
  the round-20–39 exact speed work are recorded in `target/bench/r40_ts1`
  and `r40_ts8`. BD-rates are unchanged; QP26 times are 1765/969/1151 ms at
  1T (AI/P/B) and 239/674/558 ms at 8T (was 1811/1054/1267 and 267/732/612
  in round 34). All-intra is 2.85x (1T) and 3.23x (8T) faster than
  equal-PSNR x265; P-only 1T is 1.02x faster, B(2) 1T is 1.08x slower, and
  at 8T P-only/B are 1.54x/2.40x slower.
- **Round-41 P-only skip threshold tuning:** low-detail single-slice P-only
  raises the merge-SAD search-skip threshold from 2.0 to 2.2 per pixel. The
  P-only 1T QP22..30 sweep (`target/bench/r41_pskip22`) improves BD-rate
  from +0.42% to **+0.29%**; QP26 is 624,494 B / 49.96 dB at 966 ms (was
  625,679 B / 49.94 dB / 969 ms), a slightly smaller and higher-PSNR stream
  at the same speed. Tiled P, B and all-intra streams are unchanged.
- **Round-42 tile-parallel SAO selection (bit-exact):** `select_sao` now runs
  its per-CTB selection in raster order independently for each tile on the
  worker pool; merge candidates never cross a tile boundary, so each tile's
  output is identical to the serial pass. Streams are byte-identical
  (P8 `c74d49e3…`, AI8 `6505f8bd…`); A/B QP26 8T moves P-only 0.67 -> 0.55 s
  (~18% faster) and all-intra 0.24 -> 0.22-0.23 s, while 1T and B streams
  are unchanged (B runs tile-free so this path is not used).
- **Round-43 fix: keep scoped SAO workers concurrent (bit-exact):** the
  round-42 clippy cleanup turned the collected spawn handles into a lazy
  iterator, so `handles.map(join)` spawned one worker, joined it, then spawned
  the next — silently serialising the per-tile SAO selection and giving back
  the P8 gain (0.67 s again). The handles are again collected before any join
  (with a documented `#[allow(clippy::needless_collect)]`), restoring
  P-only 8T to about 0.55 s and all-intra 8T to about 0.22 s with identical
  streams.
- **Round-44 two-phase parallel SAO selection (bit-exact):** `select_sao` is
  split into a per-CTB local-choice phase (band histograms plus edge-class
  search) that depends only on the CTB and now runs in parallel for every
  picture, including tile-free B streams, followed by the neighbour merge
  post-pass (per-tile parallel for tiled pictures, raster serial for
  tile-free). Streams are byte-identical; A/B QP26 8T moves B(2)
  0.56 -> 0.52 s (~7% faster) while P-only 8T (~0.55 s), all-intra 8T
  (~0.22 s) and all 1T modes are unchanged.
- **Round-45 benchmark refresh:** clean five-QP testsrc2 1T/8T sweeps after
  the round-20–44 exact speed work are recorded in `target/bench/r45_ts1`
  and `r45_ts8`. BD-rates are unchanged; QP26 times are 1749/969/1164 ms at
  1T (AI/P/B) and 227/563/518 ms at 8T (was 1765/969/1151 and 239/674/558 in
  round 40, before the parallel SAO work and remaining scalar cleanups).
  All-intra is 2.88x (1T) and 3.43x (8T) faster than equal-PSNR x265; P-only
  1T is 1.03x faster, B(2) 1T is 1.10x slower, and at 8T P-only/B are
  1.29x/2.22x slower.
- **Round-46 SAO edge-index bounds mask (bit-exact):** the edge-category
  accumulation index is masked to `0..=3` (`(k as usize - 1) & 3`), letting
  the compiler prove all three histogram updates in bounds. Streams are
  byte-identical; A/B QP26 1T gives a small P/B improvement (P about
  0.96 s, B about 1.14-1.15 s) and all-intra is unchanged. An 8-bit
  `luma_activity` fast path was also measured and reverted as neutral.
- **Round-49 NEON gradient scan for the quadtree split test (bit-exact):** a
  new `accel::pixel::split_grad_8bit` computes the horizontal+vertical
  neighbour absolute-difference sum, count and maximum for an 8-bit block
  using NEON row chunks on aarch64 (scalar fallback elsewhere), preserving
  the per-row edge early exit; `want_split` calls it for its 8-bit path.
  Streams are byte-identical; A/B QP26 1T moves P-only 0.96 -> 0.92 s,
  B(2) 1.15 -> 1.10-1.11 s and all-intra 1.75 -> 1.72-1.74 s.
- **Round-50 benchmark refresh:** clean five-QP testsrc2 1T/8T sweeps after
  round 49 are recorded in `target/bench/r50_ts1` and `r50_ts8`. BD-rates are
  unchanged. QP26 times are 1717/925/1107 ms at 1T (AI/P/B) and 233/555/507 ms
  at 8T. All-intra is 2.93x (1T) and 3.32x (8T) faster than equal-PSNR x265;
  P-only 1T is 1.07x faster, B(2) 1T is 1.04x slower, and at 8T P-only/B are
  1.27x/2.16x slower.
- **Round-51 NEON horizontal-tail scan for the split test (bit-exact):** the
  `split_grad_8bit` NEON path now also handles the final 7 horizontal
  differences of each row (the previous scalar tail) by loading the last 8
  samples once, shifting lanes with `vextq_u16` and zeroing the don't-care
  lane 7. This removes the scalar tail for every block size including 8x8 and
  avoids over-reading the row. Streams are byte-identical; A/B QP26 1T gives
  another consistent ~0.5-1% (P about 0.92 s, B about 1.10-1.11 s,
  all-intra about 1.70-1.71 s).
- **Round-57 NEON 8x8 forward DCT (bit-exact):** new `accel::fdct::fdct8`
  evaluates the encoder's 8x8 forward DCT with NEON: the same 8-point
  butterfly (sym/anti, four-lane even recursion and the four odd cosine
  contractions) runs on four columns at a time, with a transpose between the
  two passes; `forward_quant::<8>` dispatches to it for DCT blocks and keeps
  the exact integer quantiser. Streams are byte-identical; A/B QP26 1T is
  slightly faster on P (about 0.92 s) and B (about 1.10-1.11 s), all-intra
  unchanged.
- **Round-58 NEON transpose for the 8x8 forward DCT (bit-exact):** the
  `accel::fdct::fdct8` kernel now transposes its 8x8 matrix with eight NEON
  4x4 transposes (`vtrn1q/vtrn2q` on 32-bit then 64-bit lanes) instead of two
  scalar-tiled transposes between the vertical and horizontal butterfly
  passes. Streams are byte-identical; A/B QP26 1T is slightly faster than
  round 57 on P (about 0.91-0.93 s) and B (about 1.10-1.11 s), all-intra
  unchanged.
- **Round-59 NEON 16x16 forward DCT (bit-exact):** new
  `accel::fdct::fdct16` evaluates the encoder's 16x16 forward transform with
  NEON using the same recursive butterfly (generated four-lane vector
  expressions for the even half and table-driven odd contractions), with a
  transpose between the vertical and horizontal passes; `forward_quant::<16>`
  dispatches to it. Streams are byte-identical; A/B QP26 1T is slightly faster
  on all modes (all-intra about 1.70 s, P about 0.91-0.92 s, B about
  1.09-1.10 s).
- **Round-60 NEON transpose for the 16x16 forward DCT (bit-exact):** the
  shared NEON 4x4 transpose helper is reused to replace both scalar-tiled
  16x16 transposes in `fdct16` with NEON block transposes. Streams are
  byte-identical; A/B QP26 1T is slightly faster on P (about 0.91 s) and B
  (about 1.10 s), all-intra unchanged within noise. The shared NEON
  `transpose4` helper is gated behind `feature = "simd"` + aarch64 so
  no-default-features builds keep compiling (verified by the scalar test
  suite).
- **Round-69 kernel regression tests:** added accel unit tests pinning the
  NEON forward DCT kernels against an independent two-pass direct-matrix
  reference (`fdct8_matches_reference`, `fdct16_matches_reference`,
  `fdct_zero_is_zero`) and the NEON split-gradient scan against a scalar
  reference across sizes 8/16/32, interior/edge positions and early-exit
  thresholds (`split_grad_matches_scalar`). No encoder output changes.
- README and encoder design notes updated for the encoder, multithreading and
  Apple Silicon performance.

## [0.6.1] - 2026-10-16

Debug builds only; release output is unchanged (still **147/147** JCT-VC
`HEVC_v1` bit-exact). `cargo test` in debug now passes end to end.

### Fixed

- **Deblocking:** the SIMD bounds gate required `x >= 4` for horizontal edges
  too, so every horizontal edge in a picture's left column tripped a
  `debug_assert!` (and, in release, took the scalar path unnecessarily).
- **QP wrap:** `wrap_qp`'s assertion bounded the dividend by `2m`; valid
  streams reach up to `128 + 5*off/2` (< `3m`). Bound and comment corrected.
- **RExt fallbacks:** `angular`/`angular_t` and `sao_band`/`sao_edge` asserted
  the conditions under which they deliberately fall back to the scalar twin
  (i16 headroom past 12-bit, SAO offsets past the i8 LUT). The bounds checks
  stay asserted; the designed fallback no longer panics.

## [0.6.0] - 2026-09-07

Conformance unchanged: **147/147** JCT-VC `HEVC_v1` bit-exact, SEI 100/100, on
both the AVX2 and SSE4.1 rungs. A memory-copy release: **1.078x** mainstream
inter, **1.086x** 10-bit, **1.158x** deblocking-heavy, **1.075x** weighted
prediction and **1.024x** all-intra over 0.5.0, measured against the 0.5.0 binary
in the same session with 21 pairs each -- every row a verdict. Weighted
prediction is now **1.05x FASTER than ffmpeg** (21/21, z = 4.58), the first
stream we win outright.

### Added

- **`tools/hevc/memcpy_census.py`** -- every `memcpy`/`memset`/`memmove`/
  `__rust_alloc` call the shipping build actually emits, attributed to its symbol
  and source line, with the length resolved when it is an immediate. Source grep
  finds only the copies you wrote; this finds the ones the optimiser made, and
  the ones whose RUNTIME length turned them into calls. It runs a self-test on
  every invocation, because a probe whose good news is a zero is indistinguishable
  from a broken one -- which happened: a `` collapsed into a literal backspace
  byte and the census cheerfully reported zero copies across four crates.

### Changed

- **The picture pool no longer clears the buffer it recycles.** At a 99% hit rate
  the per-picture stage still cost 3.4% of decode, all of it the 2.76 MB `memset`.
  Coverage is now tracked per coding tree block (set AFTER the block decodes, so a
  slice that dies mid-block leaves it uncovered) and only uncovered blocks are
  zeroed, before the in-loop filters read across block boundaries. Byte-identical
  on every path, not just conformant ones.
- **Three short-runtime-length copies dispatched to constant widths** -- the
  per-4x4 map writer (rows of 2 to 16 entries, 8-10 maps per coding unit, nine
  memsets inlined into `coding_quadtree`), the intra reference gather (a
  four-sample availability run at a time, now coalesced into spans), and the
  full-pel motion copy (rows of 8-128 bytes, 71,413 blocks a clip).
- **The intra reference filter runs in place.** §8.4.4.2.3 "cannot filter in
  place" only holds if you discard the one sample the 3-tap destroys; keeping it
  in a register retires two copies per filtered block, a whole write pass, and two
  128-byte buffers.
- **Four per-4x4 maps are no longer pre-filled** (230,400 bytes per picture of
  pure overwrite). Proven by poisoning each with a value that would change the
  output if read -- 147/147 -- against a control, `nz`, which is genuinely not
  covered and gives 19/147.
- **`ScalingFactors` is one flat block** instead of `Vec<Vec<Vec<u8>>>`, which
  allocated 29 times per picture for 8,160 bytes of sequence-invariant table.
- **The DPB purge is in place**, replacing a `drain(..).partition(..)` that
  allocated two vectors and moved every entry, twice per picture, to remove on
  average less than one.
- **Output serialisation narrows a row at a time.** It was converting 1,382,400
  samples per frame one by one; appending through a `Vec` puts a capacity check on
  every sample and blocks the vectorisation. Worth 5.4% of whole decode on a path
  no decoder benchmark covers, because they all decode to `-`.

### Fixed

- **The benchmark harness could be aborted by its own allocator guard.** Probing a
  foreign reference arm (ffmpeg) invokes it with our CLI's argument shape; on
  Windows PowerShell `2>&1` against a native command wraps stderr in error records,
  which under `Stop` killed the run before a single measurement. The guard's teeth
  are unchanged -- any arm that prints `alloc=` must print `rusty`.

## [0.5.0] - 2026-09-07

Conformance unchanged: 147/147 JCT-VC `HEVC_v1` bit-exact, SEI 100/100, on both
the AVX2 and SSE4.1 rungs. No measurable performance change -- this release is
about being able to trust the measurements.

### Fixed

- **The command line ignored flags that came before the paths.** The two
  positional arguments were read as `argv[1]` and `argv[2]` outright, so
  `rusty_h265 --isa sse41 in.bit out.yuv` tried to open `--isa` as a bitstream.
  Flags are now skipped wherever they appear. This is how it surfaced: a
  conformance run invoked as `--decoder "rusty_h265 --isa sse41"` reported
  **0/147**, which looks exactly like a decoder that has broken, on a change
  that touched no decoding.
- **`RH265_ISA=scalar` did not select the scalar kernels.** Level 0 is the SSE2
  rung and `scalar` was accepted as a synonym for `baseline`, so every "scalar"
  arm ever run executed vector kernels while announcing that it did not.
  Measured that way the whole vector path looked worth **3%**; with the `simd`
  feature genuinely off it is worth **2.81x** (7,554 ms against 2,685 ms on a
  20-second 720p clip). The variable now rejects `scalar` with a message
  pointing at `--no-default-features`. An arm that silently does not do what its
  name says is worse than no arm: every conclusion drawn from it is wrong, and
  confidently so.

### Added

- **`--isa avx2|sse41|baseline`** on the CLI, and `rusty_h265_accel::force_isa`
  behind it. `RH265_ISA` cannot do this job: both arms of a paired A/B run in
  the same environment, so setting it turns the comparison into a null arm
  without saying so -- the first attempt at measuring AVX2 against SSE4.1 did
  exactly that and read 1.017x, z = 0.30. With the flag: **AVX2 is 1.045x over
  SSE4.1** (14/15 z = 3.36, 15/15 z = 3.87).

### Notes

Two findings from this round, recorded here because they change what is worth
doing next rather than what the code does:

- **The kernels are worth 2.81x, and they are not width-limited.** Scalar ->
  SSE4.1 is ~2.7x; SSE4.1 -> AVX2 is 1.045x. The earlier reading that AVX2 and
  SSE4.1 are nearly equal was correct; the conclusion drawn from it -- "the
  vector loops are not where the time is" -- was not. The correct reading is
  that width above 128 bits buys almost nothing.
- **`unsafe` would not help.** The decoder core is `#![forbid(unsafe_code)]`, so
  the question is fair, and both probes are null: `panic = "abort"` measures
  0.990x/1.006x, and converting the hottest per-4x4 map reads to `get_unchecked`
  measures 0.994x/0.992x at 10/21, z = -0.22. The per-sample loops are already
  unsafe inside `rusty_h265-accel`; what the guarantee still covers is per-block
  glue entered ~1.2 M times a clip against the kernels' ~700 M samples. The
  safety boundary is already drawn where the cost is not.

## [0.4.0] - 2026-09-07

Conformance unchanged: 147/147 JCT-VC `HEVC_v1` bit-exact, SEI 100/100, on both
the AVX2 and SSE4.1 rungs.

### Added

- **A stage profiler** (`prof` feature, `RH265_PROF=1`). Roughly ninety wins had
  been landed using static instruction and guard-branch counts from the emitted
  assembly. Those count *work removed*; they are not a map of *where the time
  is*, and nothing had looked since the kernels landed. The report prints each
  stage's call count and the profiler's own measured per-scope tax beside its
  time, and flags any stage whose tax dominates it, because a profiler at
  millions of calls is part of the system under test.
- **An `x86-64-v3` build** (`tools/build-v3.{sh,ps1}`), measured 1.066x and
  bit-exact, CI-gated. See 0.3.0's notes and the README.

### Performance

Measured against the 0.4.0 binary's 0.3.0 predecessor, both under the shipping
allocator, both serialising, 15 pairs, ABBA-interleaved:

| stream | 0.3.0 | 0.4.0 | ratio | verdict |
|---|---:|---:|---:|---|
| x265-encoded 20 s 720p30 | 3,554 ms | 3,136 ms | 1.155x | 15/15, z = 3.87 |
| deblocking-heavy | 972 ms | 777 ms | 1.307x | 15/15, z = 3.87 |
| JCT-VC conformance | 392 ms | 344 ms | 1.111x | 15/15, z = 3.87 |

The profiler found both wins on its first run:

- **The sequence-invariant tables were rebuilt for every picture.**
  `MinTbAddrZs` and the raster-order tile map are functions of the SPS and the
  tile layout alone, so they are identical for every picture of a coded video
  sequence -- and building `MinTbAddrZs` walks every 4x4 block in the frame,
  57,600 of them at 720p, 600 times over for a 600-picture clip. They are now
  built once and shared. Per-picture setup fell from **13.7% of decode to 4.7%**.
- **The CLI serialised every frame into a buffer it then discarded.** With `-`
  as the output, `drain` still called `write_yuv` -- 1.38 MB of memcpy per
  frame, 830 MB over a 600-frame clip -- and wrote it to `io::sink()`. That is
  not decoding, `ffmpeg -f null -` does not do it either, and it was on the path
  every published timing measures. The untimed residue fell from **8.5% to 1.8%**.

Where the time goes now, on the 20-second clip: motion compensation 32%, entropy
and syntax 17%, inverse transform 14%, deblocking 12%, SAO 9%, per-picture setup
5%. The next structural item is the intermediate `pred` buffer in MC -- the
interpolation writes `i16`, then `put_uni`/`put_bi` reads it back to write the
picture, a whole pass that could be fused into the vertical filter.

### Fixed -- the harness, again

- **`-RefMsScale` had been reverted by a bad copy-back**, so the harness shipped
  in 0.3.0 could not reproduce the ffmpeg table in its own README (ffmpeg's
  `-benchmark` prints `rtime=0.198s`, which needs scaling to ms).
- **The allocator guard checked only one arm.** Our binaries run under
  `rusty_alloc` in production and a system-allocator build is not comparable;
  the harness enforced that for `-Ours` and never for `-Reference`. A release
  gate's `cargo test --release` had relinked the 0.3.0 reference without
  `bench-alloc`, and the resulting mismatch manufactured **1.61x-2.20x at 15/15,
  z = 3.87** -- verdict-strength, and entirely an artefact. It was caught only
  because the profiler predicted 1.13x and the arithmetic did not agree. Both
  arms are now checked. This is the second time this exact trap has fired.

## [0.3.0] - 2026-09-07

A performance release, and a **correction to how we measure**. Conformance is
unchanged and still exact: 147/147 JCT-VC `HEVC_v1` streams bit-exact, SEI
100/100, on both the AVX2 and SSE4.1 rungs.

### Fixed -- the benchmark harness, and the numbers it produced

- **`tools/bench/codec-bench.ps1` timed with `Process.TotalProcessorTime`, which
  on Windows is kernel TICK ACCOUNTING quantised to 15.625 ms.** Every reading in
  the 0.2.0 performance table was an exact multiple of that tick, so the
  differences it reported were two ticks; anything smaller was invisible, and the
  harness's tie-exclusion then discarded exactly the closest pairs. On one stream
  the paired-ratio and per-arm-median estimators disagreed in SIGN because both
  were reading a 15.6 ms lattice. Timing is now the arms' own internal decode time
  (1 ms resolution) or a `QueryPerformanceCounter` wall clock, and the harness
  measures its own quantum and refuses to report a difference under three of them.
- **It charged process startup to each arm.** `ffmpeg.exe` is 242 MB against our
  696 KB, so ffmpeg was paying ~170 ms of image loading on a ~280 ms decode. Both
  arms now report decode time from inside the process.
- **CPU time is still collected, for the job it is actually good at**: `cpu/wall`
  per sample, which detects a descheduled (< 1) or multi-threaded (> 1) run. That
  was the real content of the rule that made it the timing quantity.
- **Consequently the published ffmpeg ratio moves from 1.3x-1.8x to 1.4x-2.0x.**
  That is a measurement fix, not a regression -- the decoder got faster this
  release, on every stream where the result is a verdict. The corrected method is
  less flattering to us, which is why it is the one we publish.

### Performance

Measured directly against the 0.2.0 binary on the same box, corrected harness,
21 pairs, ABBA-interleaved:

| stream | 0.2.0 | 0.3.0 | ratio | verdict |
|---|---:|---:|---:|---|
| 720p 8-bit, mainstream inter | 574 ms | 541 ms | 1.059x | 19/21, z = 3.71 |
| deblocking-heavy | 1,428 ms | 1,380 ms | 1.031x | 20/21, z = 4.15 |
| weighted prediction | 1,084 ms | 978 ms | 1.034x | 20/21, z = 4.15 |
| all-intra | 6,848 ms | 6,777 ms | 1.018x | 14/21, z = 1.53 -- not a verdict |

- **The motion-compensation entry path**: `interp_luma` went 500 -> 346 emitted
  instructions and `interp_chroma` 423 -> 254, with the vector kernels untouched.
  Fixed-size filter tables with masked indices retire the bounds checks (guard
  branches 20 -> 5 and 13 -> 2); one dispatcher read per call is threaded down
  instead of three `OnceLock` probes; the never-taken scalar fallbacks moved off
  the hot path.
- **The loop filter**: `apply_in_loop_filters` went 2,943 -> 2,420 instructions.
  `filter_chroma_edge` takes the segment's whole footprint as one window per
  direction rather than re-proving twelve indexed accesses; the boundary-strength
  scan reads a row slice of each per-4x4 map instead of indexing five `Vec`s per
  block; the q block's CTB and filter parameters are derived once for both
  directions.
- **The residual parser and scan tables**: five masked indices, and two more
  per-block table dispatches folded into the single `ScanSet` lookup.
- **Six pixel-kernel scalar fallbacks** marked cold as one set -- `weighted_uni`
  205 -> 112 instructions, `put_bi_fp` 297 -> 226, `avg_block` 209 -> 149.

### Rejected

Thirteen candidate optimisations were built, measured and reverted, and the
reasoning is in `docs/plans/` upstream. Three worth naming: fusing `slice_addr`
and `tile_id` into one per-CTB key cost +164 instructions as an extra array and
+259 as a replacement (the fusion itself is what does not pay); row-slicing a
per-block map won on a dense scan and LOST on a strided one in the same function;
and marking `copy_block_scalar` cold took its caller to one instruction, which is
a bare jump rather than a win -- `copy_block` has no vector path, so the
"fallback" is its only path.

## [0.2.0] - 2026-09-07

A performance release. Conformance is unchanged and still exact; the decoder is
roughly a third of the way closer to ffmpeg than 0.1.0 was.

### Performance

- **1.3x-1.8x of ffmpeg 8.1.2**, from 1.5x-2.3x in 0.1.0, on the same harness
  and the same box. The 720p 8-bit mainstream row went 781 ms -> 563 ms.
- **The entropy coder and the syntax layer around it**: 53 measured,
  individually gated changes. The largest were structural rather than clever --
  the residual parser cleared a whole transform block when the
  last-significant-coefficient position said a fraction of it was live (178.8 M
  `i32` stores down to 67.3 M on intra-heavy content); two linear searches of
  the scan tables became lookups; five per-block scan-table dispatches became
  one; §6.4.1 availability was split so a block's own half is computed once
  instead of once per neighbour; and `wrap_qp` stopped issuing a hardware
  signed division on every coding unit.
- **The inverse transform** gained a SIMD kernel and `i32` accumulators (the
  `i64` ones were never needed -- the bound is 61,014,016 against `i32`'s 2.1 G).
- **Deblocking** gained a kernel; the stage halved from 13.3% of decode to 6.5%.
- Six candidate optimisations were measured and **rejected**, four of them the
  same shape: masking away a bounds check trades a never-taken branch for a
  bigger loop body.

### Changed

- `Contexts` now holds `[u8; CTX_PAD]` (256) rather than `[u8; NUM_CTX]` (157).
  The padding makes `decode`'s index guard a single mask instead of a compare
  and a conditional move, on a path that runs about four million times per 720p
  frame-set. **This is the breaking change that makes this 0.2.0.**
- `PicState` gains `avail_at` / `avail_n` / `avail_n_idx`, the split form of
  `available`; `available` itself is unchanged and still present.
- New `cabac-trace` feature (default off) carries the per-bin CABAC trace that
  used to be a runtime flag, so no shipping decode pays for the branch.

### Added

- `rusty_h265-accel` gains `itx`, the inverse-transform kernel, which 0.1.0
  shipped without.

## [0.1.0] - 2026-09-06

First public release: a complete, conformance-verified HEVC decoder.

### Conformance

- **147/147** JCT-VC `HEVC_v1` streams decode byte-for-byte identical to the
  reference, compared by MD5.
- **6,183/6,183** decoded-picture-hash SEI messages verified, so every picture
  carrying the encoder's own MD5 is checked against it.
- `HEVC_REQUIRE_VECTORS=1` turns the "corpus absent, skip" path into a hard
  failure, so the gate cannot pass having verified nothing. A `HEVC_ONLY` typo
  once selected zero streams and went green in 0.01 s; the guard exists because
  of that.

### Decoder

Main, Main 10 and Main Still Picture, 8- and 10-bit, 4:2:0. Full CTU quadtree,
all 35 intra modes, merge/AMVP inter prediction, weighted prediction, DCT/DST
inverse transforms with transform-skip, deblocking, SAO, PCM, tiles, wavefronts,
long-term references and the RPS/DPB machinery. CABAC with the LPS-range and
state-transition tables fused into one branchless step.

Range Extensions, SHVC, 3D-HEVC and screen content are **rejected at the SPS**
rather than silently mis-decoded.

### Acceleration

`rusty_h265-accel` holds every kernel and is the only crate permitted `unsafe`;
the decoder core is `#![forbid(unsafe_code)]`. Kernels cover motion compensation
(FIR, full-pel copy, bi-prediction, weighted prediction), intra (angular,
planar, DC, transposed), the inverse transform, SAO (band and edge) and
deblocking. Each has a scalar twin kept permanently as its differential-test
oracle and its fallback.

Notable optimisations in this release:

- **Partial butterfly** for the inverse DCT: 1,024 multiplies become 352 at
  32-point, by exploiting the matrix's even/odd symmetry.
- **DC-only collapse**: a block with one non-zero coefficient degenerates to a
  scalar and a fill, because row 0 of the DCT matrix is constant.
- **Deblocking vectorised** end to end -- the stage went from 13.3% of decode to
  6.5%.
- **Symmetric-filter fold** in the vertical MC kernel, and a sign flip in the
  angular kernel that lets a load fold into an operand.

### Correctness guards

- Every SIMD kernel is gated on **bit-identity** with its scalar twin, not a
  tolerance.
- A **census** (`RH265_CENSUS=1`) counts which arm each call takes, with a test
  asserting every declared counter is actually incremented -- a counter reading
  zero forever is indistinguishable from a cold path, and that ambiguity once
  caused a real kernel to be pruned as unreachable while it served 100% of
  motion compensation on one stream.
- The `i16` kernels that are sound only because the SPS rejects bit depths above
  10 now **enforce that bound themselves** and fall back to the scalar twin,
  so enabling Range Extensions would cost speed rather than correctness.

[0.1.0]: https://github.com/Remade-With-Rust/rusty_h265/releases/tag/v0.1.0
