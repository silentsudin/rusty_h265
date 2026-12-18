# Encoder module — implementation notes

`rusty_h265::encoder` is a pure-Rust, `#![forbid(unsafe_code)]` HEVC encoder
with no dependencies outside this crate. Public entry points live in `mod.rs`
(`EncoderConfig`, `Encoder`, `encode_all`); this file records how the pieces
fit together.

## Configuration and stream layout

`EncoderConfig` (`mod.rs`):

| field | default | meaning |
|---|---|---|
| `width`, `height` | — | cropped output size in luma samples |
| `chroma_format_idc` | 1 | 0=4:0:0, 1=4:2:0, 2=4:2:2, 3=4:4:4 |
| `bit_depth_luma`, `bit_depth_chroma` | 8 | 8, 10 or 12; must be equal |
| `qp` | 26 | constant QP 0..=51, or the starting QP when ABR is enabled |
| `fps_num`, `fps_den` | 30/1 | VUI timing and rate-control frame duration |
| `intra_period` | 1 | GOP length / IDR interval; 1 = all-intra |
| `b_frames` | 0 | B pictures per anchor (requires `intra_period >= b_frames + 2`) |
| `bitrate_kbps` | 0 | 0 = constant QP; >0 enables feedback ABR |
| `threads` | 1 | 0/1 sequential; >1 parallel all-intra frames and B pictures |

`EncoderConfig::headers()` produces `EncoderHeaders`, the same shared config
plus `coded_width/coded_height` (rounded up to multiples of 8), `inter_coding`,
`max_num_reorder_pics = b_frames` and
`max_dec_pic_buffering_minus1 = reorder ? b_frames + 1 : 1`.

Raw input is planar YUV: 8-bit frames use `u8`; 10/12-bit frames use
little-endian `u16`. `frame_bytes_len()` reports the size. The coded picture is
edge-replicated from the cropped input to the next multiple of 8 on both axes;
an SPS conformance window crops it back (for 4:2:0 the units are 2x2 so both
dimensions must be even; for 4:2:2 the units are 2x1 so only width must be
even; 4:4:4/4:0:0 accept any size).

Parameter sets are written once at the start of a stream: VPS, SPS (timing
VUI, buffering/reorder values from the config, `inter_coding` reflected in the
constraint flags), PPS (single slice, tiles/WPP off, deblocking override
enabled, deblocking disabled on every slice, AMP/PCM/transform-skip/weighted
pred/temporal MVP/long-term refs off). Each picture is one slice and one NAL:
IDR_W_RADL (type 19) for I, TRAIL_R (type 1) for P/B. `slice_qp_delta =
frame_qp - 26`.

## GOP scheduling (`mod.rs`)

`plan_gop(len, b_frames)` returns pictures in coding order with their
reference display positions:

- all-intra: I, I, I, ...
- `b_frames == 0`: I0, P1 (ref 0), P2 (ref 1), ...
- `b_frames > 0`, anchor stride `s = b_frames + 1`: I0, P_s (ref 0),
  B_1..B_(s-1) (each refs past anchor 0 and future anchor s), P_2s (ref s),
  the next B run, ... Any tail after the last anchor is coded as a P chain.

Local POC equals the display offset inside the GOP. P/B slice headers code an
in-slice short-term RPS: P has one negative delta to its reference; B has one
negative delta to the past anchor and one positive delta to the future anchor.
L0 is the past picture, L1 the future picture, one active reference per list.
The SPS reorder/buffering fields match `b_frames`.

The `Encoder` buffers frames into GOP chunks of `intra_period`; buffered
all-intra output flushes every `max(2, 2*threads)` pictures (per picture under
ABR) and `finish` flushes the remainder, so memory is bounded for long
streams. The default configuration (`intra_period=1`, `b_frames=0`,
`bitrate_kbps=0`, `threads<=1`) keeps the original immediate path:
`encode_frame` encodes and appends each IDR at once. The DPB is pruned after
every job/run to only the reconstructed pictures a later job in the chunk
still references (at most the two anchors of a B run and the previous anchor).
`validate()` checks that `b_frames + 2` (the signalled DPB size) fits both the
16-picture hard limit and the level's `MaxDpbSize` for the coded size, so
invalid B counts are rejected before encoding rather than writing an SPS the
decoder's range checks reject.

## Picture syntax and coding (`picture.rs`)

Shared types: `Plane` from `crate::frame`; `RefSamples` and `pred`/
`predict_filtered` from `crate::intra`; `itx::dequant` and
`itx::inverse_transform`; `cabac::Contexts::init(init_type, qp_slice)` with
`init_type` 0/1/2 for I/P/B; residual syntax from `residual_enc`.

Fixed tools: CTU 32, min CU 8, max CU 32, 2Nx2N partitions only, one TU per CU
(depth 0, `max_transform_hierarchy_depth_intra/inter = 0`), DCT, no SAO/PCM/
transform-skip/weighted prediction/temporal MVP/long-term refs. Quadtree split
is an activity/edge heuristic (`want_split`) for full nodes; nodes crossing the
coded edge split by inference. Syntax follows the decoder's
`coding_quadtree`/`coding_unit` paths, including `split_cu_flag` and
`CTX_CU_SKIP` neighbour contexts derived from per-4x4 `depth4`/`skip4` maps.

### Intra

- 35 luma modes: SAD preselection then full residual RDO on the best four.
- Chroma tries the five signalled choices (DM, planar, DC, horizontal,
  vertical mapped with mode 34 when equal to luma). 4:2:2 maps the derived mode
  through `tables::INTRA_MODE_422` before prediction and residual scan.
- 4:2:2 chroma is two stacked square blocks per CU (upper at `y`, lower at
  `y + n/2`); the lower block predicts from the reconstructed upper one. The
  trial stages the upper reconstruction and restores it between candidates.
- Chroma prediction uses `intra::predict_filtered`: `PredFilters::CHROMA` for
  4:2:0/4:2:2 and `{smooth:true, strong:false, edge:false}` for 4:4:4 (the
  decoder's range-extension chroma filter set).
- Reconstruction always goes through the decoder's dequant/inverse-transform
  and clips to the bit depth, so the encoder's DPB matches a decoder's output
  exactly (checked by the `recon_tests` unit tests in `picture.rs`).

### Inter (P/B)

- Motion vectors are quarter-luma units restricted to multiples of 8 (2 luma
  samples), so luma and every chroma component are integer-pel; motion
  compensation is a clamped integer-pixel copy (bi = `(a+b+1)>>1`). This keeps
  the encoder's reconstruction identical to the decoder's without an
  interpolation filter.
- Per-4x4 maps store inter motion, intra mode, depth and skip flag. Spatial
  merge candidates mirror the decoder's A1, B1, B0, A0, B2 order, pruning,
  combined bi-prediction pairs for B, then zero candidates to five. AMVP
  predictors mirror the decoder's A0/A1 and B0/B1/B2 search and its no-A
  fallback rule; every inter CU in a slice uses the same reference per list,
  so no MV scaling is needed. MVD uses the decoder's `mvd_coding` contexts and
  EG1 bypass suffix; `merged_idx` uses one context bin plus truncated unary
  bypass suffix.
- Every CU is first tried as intra, then up to two merge candidates (ranked by
  luma SAD) and one AMVP motion found by a coarse-to-fine integer search
  (8-luma-pixel then 2-pixel coordinate descent, ±128 luma pixels; P searches
  L0, B searches L0 and L1 independently and codes bi-predictive). The RD proxy
  is `sse + lambda * (4 + sum|levels| + motion_bits)`, with the same lambda as
  intra. All-zero residual uses merge skip (when the motion came from merge) or
  `rqt_root_cbf = 0` (AMVP). A chroma-only residual (luma levels all zero,
  chroma nonzero) is supported: `cbf_luma` is coded as 0 and the luma residual
  is omitted.
- Inter transform tree: chroma CBF flags at depth 0 (one per component, or two
  per component for 4:2:2 upper/lower), `cbf_luma` coded only when chroma is
  nonzero, otherwise inferred 1 (and the all-zero case already returned as
  skip / `rqt_root_cbf = 0`). Inter residual blocks always use diagonal scan
  (scanIdx 0), matching the decoder's `if cu_intra && ...` scan selection; the
  luma residual mode is the decoder's default cell intra mode 1 and chroma scan
  uses 0. The decoder's CABAC context init uses `init_type` 1 for P and 2 for B;
  the encoder initialises its `Contexts` identically.

## Residual coding (`residual_enc.rs`, `cabac_enc.rs`, `bitwriter.rs`, `headers.rs`)

`BitWriter` is MSB-first with `ue`/`se`/fixed bits, byte alignment and trailing
bits. `headers.rs` writes VPS/SPS/PPS and slice headers and escapes RBSPs with
`crate::nal::escape_into`; unit tests parse them back with the decoder's own
parameter-set and slice-header parsers.

`CabacEncoder` implements the HEVC arithmetic encoder (9-bit range, 32-bit
`low`, deferred carry byte stuffing) over the decoder's `RANGE_LPS`,
`STATE_TRANS` and `Contexts`, with `bin`, `bypass`, `bypass_bits`,
`terminate_zero`, `terminate` and `finish`. Unit tests decode random bin
sequences with `crate::cabac::Cabac`.

`residual_enc::encode_residual_block(sink, levels, log2, c_idx, mode, fmt)`
mirrors the decoder's main-profile residual syntax: last significant prefix/
suffix, scan selection (`scan_index`; 8x8 chroma only mode-scanned in 4:4:4),
csbf, significance contexts, greater1/greater2, sign bypass and Rice-coded
`coeff_abs_level_remaining` with the same state updates. Inter callers pass
mode 0 so scanIdx is diagonal; intra callers pass the predictor mode.

## Rate control (`mod.rs`)

`bitrate_kbps > 0` selects feedback ABR. Each picture starts at the current
float QP; the feedback signal is the actual coded size (start code + NAL) of
the picture, not an estimate. `RateControl::update` adds the picture's bits to
a running total against a constant per-frame target
(`bitrate_kbps * 1000 / (fps_num/fps_den)` bits). The QP step combines a 0.30
weighted instantaneous log ratio and a 0.90 weighted cumulative log ratio,
clamped to ±3 QP per picture and to 0..=51. While the cumulative average is
more than ~3% over target the step is forced non-negative (and vice versa
under target) to prevent cheap skip pictures from oscillating the loop. The
target is approximate by design: an unreachable target (below what QP 51
produces, or much lower than the initial QP's first pictures) stops at the QP
clamp. ABR is sequential; `threads` parallelism is disabled while
`bitrate_kbps > 0` so feedback stays deterministic.

## Threading (`mod.rs`)

Constant-QP all-intra frames are independent and encoded in parallel
contiguous chunks (one `std::thread::scope`, all workers spawned before any
join); NAL bytes are concatenated in input order, so the result is identical
for every worker count. In an inter chunk anchors (IDR/P) run sequentially
because each depends on the previous anchor; a run of B pictures between two
already-coded anchors is split into at most `threads` contiguous chunks and
encoded in parallel, then appended in coding order. P-only chains stay
sequential, and ABR disables parallel encoding so feedback is deterministic. With `threads > 1` or ABR, `encode_frame`
buffers frames (all of them for all-intra) and `finish` flushes; the default
single-threaded constant-QP all-intra config keeps the immediate streaming
path. Output is bit-identical for every thread count.

## Tests and performance

- `cargo test -p rusty_h265 --lib encoder --release`: bitwriter, CABAC engine,
  residual round trips, header round trips through the decoder parsers, and
  `picture::recon_tests` checking encoder reconstruction equals the decoded
  picture for I/P/B sequences across 4:0:0/4:2:0/4:2:2/4:4:4 and 8/10/12-bit.
- `cargo test -p rusty_h265 --test encoder --release`: end-to-end library and
  CLI round trips (4:2:2, P/B with reordering and output order, threaded
  bit-identity, streaming vs `encode_all`, ABR target tracking), plus ffmpeg
  decode checks of 4:2:0, 4:2:2 and B-frame streams.
- On an M3 Max, a 1280x720 30-frame `testsrc2` clip at QP 26 encodes all-intra
  in ~8.8–9.0 s single-threaded (~0.29 s/frame), ~1.3 s with 8 threads in a
  quiet run (6.8x; shared host load can inflate this); P-only (GOP 30) takes
  ~15.9 s and 29% fewer bytes; B (GOP 30, 2 B) takes ~16.7 s single-threaded,
  ~11.8 s on 8 threads (B pictures parallel) and 22% fewer bytes than
  all-intra, at similar PSNR (~48.6 all-intra, ~49.1 P, ~49.0 B dB on that
  synthetic clip).
