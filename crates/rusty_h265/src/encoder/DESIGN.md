# Encoder module — implementation notes

`rusty_h265::encoder` is a pure-Rust, `#![forbid(unsafe_code)]` HEVC encoder
with no dependencies outside this crate. Public entry points live in `mod.rs`
(`EncoderConfig`, `Encoder`, `encode_all`, `encode_slices`); this file records how the pieces
fit together.

## Configuration and stream layout

`EncoderConfig` (`mod.rs`):

| field | default | meaning |
|---|---|---|
| `width`, `height` | — | cropped output size in luma samples |
| `chroma_format_idc` | 1 | 0=4:0:0, 1=4:2:0, 2=4:2:2, 3=4:4:4 |
| `bit_depth_luma`, `bit_depth_chroma` | 8 | 8, 10 or 12; must be equal |
| `qp` | 26 | constant QP 0..=51, or the starting QP when rate control is enabled |
| `fps_num`, `fps_den` | 30/1 | VUI timing and rate-control frame duration |
| `intra_period` | 1 | GOP length / IDR interval; 1 = all-intra |
| `b_frames` | 0 | B pictures per anchor (requires `intra_period >= b_frames + 2`) |
| `bitrate_kbps` | 0 | 0 = constant QP; >0 enables rate control |
| `threads` | 1 | 0/1 sequential, >1 parallel groups, pictures, tiles and rows |
| `refs` | 1 | references per list, 1..=4 |
| `weighted_pred` | false | explicit weighted prediction (PPS + slice tables); experimental |
| `temporal_mvp` | true | temporal motion vector prediction |
| `loop_filter` | true | in-loop deblocking enabled in slice header |
| `sao` | true | in-loop sample-adaptive offset (two coding passes) |
| `tiles` | 1 | 1 = off; N=2..=4 = uniform N x N tile grid (one slice per tile) |
| `two_pass` | false | two-pass rate-control analysis (needs `bitrate_kbps > 0`) |
| `cbr` | false | CBR/VBV leaky-bucket rate control (needs `bitrate_kbps > 0`) |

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
VUI, buffering/reorder values, `sao` and `temporal_mvp` flags), PPS (weighted
prediction, tile grid, deblocking control enabled and overridable,
`loop_filter_across_tiles_enabled = 1`, `loop_filter_across_slices_enabled =
1`). Slice headers carry the RPS, reference-list counts, weighted-prediction
table, TMVP collocation, deblocking override, loop-filter-across-slices flag
and SAO flags. Each picture is one slice (one NAL); with `tiles > 1` each tile
is an independent slice segment NAL with `first_slice_segment_in_pic_flag` /
`slice_segment_address` and `num_entry_point_offsets = 0`. NAL types are
IDR_W_RADL (19) for I and TRAIL_R (1) for P/B; `slice_qp_delta = frame_qp - 26`.

## GOP scheduling and streaming (`mod.rs`)

`plan_gop(len, b_frames)` returns pictures in coding order with their
reference display positions: all-intra `I, I, ...`; `b_frames == 0` an I/P
chain; `b_frames > 0` anchors with B runs and a trailing P chain. Local POC is
the display offset inside the GOP. P/B slice headers code an in-slice
short-term RPS; L0/L1 are the active past/future references and `refs`
pictures per list are kept live through the RPS. `live_displays` lists every
already-coded picture a later job in the chunk references so it stays marked
in the DPB; the DPB is pruned after each job/run.

`Encoder` buffers frames into GOP chunks of `intra_period`. All-intra output
flushes in batches for threading (per picture under rate control); `finish`
flushes the remainder. The single-threaded constant-QP all-intra path still
emits each IDR immediately. `validate()` rejects impossible `b_frames`,
`refs`, `tiles` grids (N x N must fit the CTB grid), DPB sizes beyond the
level's `MaxDpbSize`, and unsupported formats/depths.

## Picture syntax and coding (`picture.rs`, `mc_enc.rs`)

Shared types: `Plane` from `crate::frame`; intra prediction from `crate::intra`;
`itx::dequant` / `inverse_transform`; `cabac::Contexts::init(init_type, qp)`
with 0/1/2 for I/P/B; residual syntax from `residual_enc`.

Fixed tools: CTU 32, min CU 8, max CU 32, 2Nx2N partitions, one TU per CU,
DCT up to 32x32. Quadtree split is an activity/edge heuristic; nodes crossing
the coded edge split by inference. Syntax follows the decoder's
`coding_quadtree`/`coding_unit` paths, including `split_cu_flag` and
`CTX_CU_SKIP` neighbour contexts from per-4x4 maps.

### Intra

- 35 luma modes (SAD preselection, residual RDO on the best four); five
  chroma choices (DM, planar, DC, H, V with 4:2:2 mode mapping and filtered
  chroma prediction for 4:4:4).
- 4:2:2 chroma is two stacked square blocks per CU; reconstruction and
  quantisation mirror the decoder's upper/lower dependency.
- Reconstruction goes through the decoder's dequant/inverse-transform code and
  clips to bit depth.

### Inter (P/B)

- Quarter-luma motion vectors with the decoder's exact 8-tap luma / 4-tap
  chroma interpolation (`mc_enc::predict_block`), clamped reference sampling
  covering the full picture. For tiles the source/residual coordinates are
  tile-local while MC samples the reference at global `gx0 + x`, `gy0 + y`.
- Up to four references per list; up to two merge candidates (luma SAD
  ranked), AMVP candidates from the decoder's neighbour rules, per-list MV
  search starting from AMVP predictors, and uni-L0 / uni-L1 / bi-predictive B
  evaluation. Merge list mirrors the decoder (A1, B1, B0, A0, B2, temporal,
  combined bipred, zeros to five).
- Explicit weighted prediction: per-slice table estimated by least squares
  against source/reference (luma and chroma weights/offsets, P and B), written
  via `write_pred_weight_table`, applied by `mc_enc` with the decoder's
  formulas.
- Temporal MVP uses the collocated picture's exported 16x16 motion field
  (`RefPic::motion16`), colocated MV scaling and the decoder's no-backward-pred
  rule.
- All-zero residual uses merge skip or `rqt_root_cbf = 0`; a chroma-only
  residual is supported. Inter residual blocks use diagonal scan, inter CABAC
  init types 1/2.

### Tiles

`tiles = N` builds an N x N uniform grid over the CTB grid (`col_bd`/`row_bd`);
the last row/column uses the actual coded extent so partial edge CTBs work.
Each tile is encoded by `encode_tile_payload` as a local picture (tile origin
`gx0/gy0`, tile size `tw/th`, global reference picture `gw/gh`) with its own
CABAC stream. Tiles run sequentially or on a scoped worker pool; results are
sorted by tile index so bytes are independent of thread count. Tile-local
reconstructions and per-4x4 maps are merged into the global picture; the merged
CU ids are made unique across tiles so filter edge rules see real CU
boundaries. Slice headers for each tile use its CTB raster address; no entry
points are needed because each tile is its own page-aligned NAL boundary.

### Loop filters (`filter_enc.rs`)

The encoder reuses the decoder's exact deblock/SAO kernels (`filters.rs`):
`build_state` turns merged per-4x4 decisions (`FilterCell`: pred mode, nz, QP,
CU id, motion/ref info) into the decoder `PicState` (boundary strengths on the
8x8 grid, tile/slice rules, per-CTB filter params).

When SAO is enabled, analysis records leaf decisions and reconstructs the
picture. The encoder deblocks those pixels and scores local SAO choices
against the source. A merge pass tries the final left and upper neighbours
in a fixed order. For large enough single-tile, single-slice pictures each
row can send completed CTB parameters down to the next row.

CABAC replay emits the chosen SAO syntax and cached leaf decisions. The
encoder keeps the first deblocked reconstruction and applies SAO once for
the reference picture. The 4:4:4 path retains the original final deblock and
SAO from replay. Parallel row reassembly rebuilds chroma at the format's
width (full width in 4:4:4), so threaded 4:4:4 matches the sequential path.
B pictures in the current GOP plan never become references, so after syntax
selection their final filtered pixels can be discarded. The reconstruction
test entry point still produces the complete filtered picture for comparison
with decoder output.

### Rate control (`rate_control.rs`)

`bitrate_kbps > 0` selects a `RateControl` with modes `Abr`, `TwoPassAbr`,
`Cbr`, `TwoPassCbr` (`RcMode`). Feedback ABR uses actual coded picture sizes
(start code + NAL bytes) against `bitrate * 1000 / fps` with a hybrid
instantaneous/cumulative-error QP step, per-picture clamp and hysteresis.
Two-pass runs a first analysis pass over the sequence and derives target QPs /
frame weights for the second pass (`two_pass`). CBR mode adds a leaky-bucket /
VBV-style controller (`cbr`) around the feedback loop so short-term bitrate
stays near the target; it is a model-based encoder-side controller, not a
strict decoder-conformance VBV guarantee. Rate control runs sequentially and
disables B-picture parallelism for determinism.

### Threading (`mod.rs`)

- The encoder CLI defaults `--threads` to the machine's available CPUs
  (capped at the encoder's 64-worker limit); the library default stays 1
  (sequential), and `--threads N` / `threads` sets the worker budget.
- `encode_all` and `encode_slices` borrow the input for constant-QP inter
  batches. `encode_slices` accepts slices of a single planar buffer, which
  the CLI uses to avoid cloning the raw input. Streaming keeps its GOP
  buffering and flush order.
- Every fixed-QP GOP starts with an IDR and has an independent reference
  pool. For single-tile 8-bit 4:2:0 without output WPP, batch mode runs
  several GOPs at once. It divides the configured worker count across the
  active groups and reassigns spare workers to the last batch. The maximum
  group count is eight for P-only batches and half the worker budget for
  B batches, scaled down for coded areas above 720p to limit simultaneous
  reference pools. Do not scale this allowance with the worker budget: on
  long 250-frame GOP clips, spreading 64 workers over 10-32 groups measured
  6-13% slower than eight groups, because the machine is already saturated
  at eight groups and the thinner groups raise total CPU work and memory.
  A B-mode GOP already has picture-level parallelism (its
  B pictures run together and overlap the next anchor), so two workers per
  GOP balance better than one worker per GOP; two workers or fewer still
  run one GOP at a time. The caller joins groups in input order, with one
  parameter-set prefix for the entire stream.
- All-intra batches split the worker budget across frames: one worker per
  picture up to the frame count, and a picture gets only the share left
  over when there are fewer frames than workers. Frame workers do not
  inherit the full thread count again, so the budget does not multiply
  into frames x rows threads.
- Within a GOP, B pictures can run alongside each other and the next
  anchor when their references are ready; that overlap also applies to a
  two-worker group, where the calling worker encodes the next anchor while
  the B pictures run. Row and tile workers can nest inside picture workers,
  so the thread setting is not an OS thread cap.
- With at least three workers, unweighted single-tile 8-bit 4:2:0 P-only
  constant-QP streams using SAO and no output WPP reserve a worker for
  replay. The next picture can use the filtered reference and motion field
  immediately. A scoped worker retains the references needed by the prior
  picture until replay completes. Only one NAL is pending.
- Rate control keeps the original feedback order. All-intra frames and
  independent tiles retain their existing parallel paths.

## Tests

- `cargo test -p rusty_h265 --lib encoder --release`: bitwriter, CABAC engine,
  residual round trips, header round trips through decoder parsers,
  `mc_enc` interpolation, `rate_control` (ABR/two-pass/CBR), `filter_enc` SAO
  selection/syntax, and `picture::recon_tests` checking encoder reconstruction
  equals decoded output for I/P/B across formats/depths, tiles (including odd
  sizes) and deblock/SAO settings.
- `cargo test -p rusty_h265 --test encoder --release`: end-to-end library/CLI
  round trips (4:2:2, P/B reordering, threading bit-identity, streaming vs
  `encode_all`, ABR target tracking, CLI inter/bitrate flags, ffmpeg decode).
- On an M3 Max, a 1280x720 30-frame `testsrc2` clip at QP 26 with the current
  defaults: all-intra 1 thread 5.23 s / 883,614 B / 50.18 dB, 4x4 tiles +
  8 threads 0.57 s / 911,966 B; P-only 2.44 s / 636,706 B / 50.33 dB (8T tiles
  1.19 s); B(2) 2.61 s / 648,585 B / 50.28 dB (8T tiles 0.96 s). See the root
  README for the QP-sweep BD-rate comparison against stock x265 4.1 medium
  (testsrc2 1T: -1.22% all-intra, -0.59% P, +1.71% B; 8T: +1.90/+3.84/+9.66%;
  mandelbrot 1T inter remains +21-25% and is the main open compression gap).
