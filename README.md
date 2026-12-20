### In The Wild with 35,520 Active Installs

FREE RAG Converter Online -- <a href="https://RAGconverter.com">RAGconverter.com</a>

# rusty_h265

[![crates.io](https://img.shields.io/crates/v/rusty_h265?logo=rust)](https://crates.io/crates/rusty_h265)
[![docs.rs](https://img.shields.io/docsrs/rusty_h265?logo=docsdotrs)](https://docs.rs/rusty_h265)
[![CI](https://github.com/remade-with-rust/rusty_h265/actions/workflows/ci.yml/badge.svg)](https://github.com/remade-with-rust/rusty_h265/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Remade With Rust](https://img.shields.io/badge/Remade%20With-Rust-000?logo=rust&logoColor=fff)](https://github.com/remade-with-rust)
[![By Mata Network](https://img.shields.io/badge/by-Mata%20Network-5b2be0)](https://www.mata.network)

> **rusty_h265** is a ground-up, pure-**Rust** HEVC / H.265 **codec**: a
> `#![forbid(unsafe_code)]` decoder core **and an encoder** covering all-intra
> and inter (P/B) coding, permissively licensed, with no C and no FFI. It was
> written from the ITU-T H.265 specification, not ported from libde265 or
> ffmpeg, and it decodes **all 147 streams of the JCT-VC `HEVC_v1` conformance
> suite byte-for-byte identical** to the reference. The encoder is a native Rust
> HEVC encoder (4:0:0 / 4:2:0 / 4:2:2 / 4:4:4 at 8, 10 and 12 bits; all-intra or
> P/B GOPs, constant-QP or feedback ABR, multi-threaded all-intra and B-frame
> encoding) that produces standard Annex-B streams any HEVC decoder accepts.

Part of **[Remade With Rust](https://github.com/Remade-With-Rust)** by
**[Mata Network](https://www.mata.network/)** -- the HEVC decoder inside
**[remade_ffmpeg_rs](https://github.com/Remade-With-Rust/remade_ffmpeg_rs)**, our
memory-safe FFmpeg alternative, alongside
**[rusty_h264](https://github.com/Remade-With-Rust/rusty_h264)**.

## The headline

- **147/147 conformance streams bit-exact.** The full JCT-VC `HEVC_v1` suite,
  compared by MD5 against the reference decoder -- not "visually identical", not
  PSNR. Byte for byte.
- **6,183/6,183 decoded-picture-hash SEI messages verified.** Where a stream
  carries the encoder's own per-picture MD5, we check it -- the codec grading its
  homework against the encoder's, on every picture.
- **Faster than ffmpeg on weighted prediction, level on deblocking-heavy and
  10-bit.** Against ffmpeg 8.1.2's hand-written assembly, single thread, weighted
  prediction runs **1.37x faster** (20/21 pairs, z = +4.15); deblocking-heavy and
  10-bit content are at parity; mainstream 8-bit inter is **0.80x**. This release
  is **1.23x-1.50x faster than 0.6**, every row a paired verdict, output unchanged.
- **The decoder core is `#![forbid(unsafe_code)]`.** Every raw pointer and
  `target_feature` lives in one small crate, `rusty_h265-accel`, behind a
  runtime-dispatched seam. `--no-default-features` compiles a decoder with zero
  `unsafe` in the entire dependency tree.
- **Every kernel has a scalar twin**, kept forever, differential-tested for
  **bit-identity** rather than a tolerance. HEVC is exact; anything less is a bug.

| | libde265 / ffmpeg (C) | **rusty_h265 (Rust)** |
|---|---|---|
| C/C++ in the dependency tree | all of it | **none** |
| `unsafe` in the decoder core | extensive | **0** -- `#![forbid(unsafe_code)]` |
| Dependencies | several | **zero** (one optional, benchmark-only) |
| `HEVC_v1` conformance | -- | **147/147 byte-exact** |
| Picture-hash SEI verified | -- | **6,183/6,183** |

### Performance

Measured against **ffmpeg 8.1.2's native `hevc` decoder** -- hand-written
assembly, the fastest widely-available software HEVC decoder, and a deliberately
tougher bar than libde265.

| stream | ffmpeg 8.1.2 | **this release** | ratio | paired verdict |
|---|---:|---:|---:|---|
| 720p 8-bit, mainstream inter | 175 ms | **226 ms** | 0.80x | 3/21, z = -3.27 |
| 720p 10-bit, same content | 203 ms | **222 ms** | 0.94x | 7/21, z = -1.53 -- parity, not a verdict |
| deblocking-heavy | 470 ms | **505 ms** | 1.02x | 13/21, z = +1.09 -- parity, not a verdict |
| weighted prediction | 600 ms | **432 ms** | **1.37x** | **20/21, z = +4.15** |

<sub>**Between 1.37x FASTER and 1.25x slower than ffmpeg, and at parity on two of
four streams.** Measured 2026-11-07 with
[`tools/bench/codec-bench.ps1`](tools/bench/codec-bench.ps1): pinned to one core
at High priority, arms ABBA-alternated, 21 pairs, paired win-rate with a z-score.
The ratio column is the median of the paired ratios, which is what the verdict
rests on; the millisecond columns are per-arm medians and drift with the box.
Both arms discard their output and report their own internal decode time
(`decode_ms` here, `-benchmark rtime` for ffmpeg), which excludes process launch
on both sides; frame counts are checked per arm before any timing is reported.
The resolution floor -- ffmpeg measured against itself, same session -- is
**1.023x**. The same comparison, run once earlier the same day under background
load, gave 0.80x / 0.99x / 1.02x / 1.37x: the ratios replicate even when the
milliseconds do not. On longer content the gap is similar: an x265-encoded 20 s
720p30 clip reads **0.82x** and all-intra 720p **0.82x** (15/15 pairs each).</sub>

<sub>**This release is an instruction-count campaign.** Callgrind instruction
counts, deterministic to ~20 K on 5 G, were the verdict for every step: **-34.0%**
instructions on the x265 clip, **-36.7%** all-intra, **-26.3%** deblocking-heavy,
every step bit-exact on all 147 conformance streams and all 6,183 picture hashes.
Against the 0.6 binary on the wall clock, same session, 21 pairs each: **1.296x**
mainstream inter (20/21, z = 4.15), **1.358x** 10-bit (21/21, z = 4.58),
**1.233x** deblocking-heavy (20/21, z = 4.15), **1.291x** weighted prediction
(20/21, z = 4.15); and on longer content (11/11 pairs each) **1.37x** on the x265
clip and **1.50x** all-intra. What moved: SAO runs one whole-CTB kernel when all
eight neighbours are usable; the inverse transform runs one block kernel per size
with both passes inside the SIMD boundary; deblocking strength is written at parse
time by the block that owns each edge, removing two frame-wide scans; intra
reference gathering works in spans; motion compensation folds the uni/bi output
stage into the last filter pass; and six per-4x4 maps became one packed record.</sub>

<sub>**Release over release**, measured directly against the previous binary on the
same box in the same session, both arms under the shipping allocator, 21 pairs each:
**0.6.0 over 0.5.0** is **1.078x** mainstream inter (21/21, z = 4.58), **1.086x**
10-bit (19/21, z = 3.71), **1.158x** deblocking-heavy (21/21, z = 4.58), **1.075x**
weighted prediction (18/21, z = 3.27) and **1.024x** all-intra (16/21, z = 2.40) --
every row a verdict. Earlier: **0.4.0** was **1.155x** / **1.307x** / **1.111x**
over 0.3.0, and 0.3.0 was 1.059x / 1.031x / 1.034x over 0.2.0. This decoder started
at 3,750 ms on the first row.</sub>

<sub>**0.6.0 is a memory-copy release, and the instrument that found it is in the
tree** (`tools/hevc/memcpy_census.py`). Grepping the source finds the copies you
WROTE; it cannot find a stack temporary the optimiser zeroes with a `memset`
call, a copy it introduced, or -- the expensive one here -- a `slice::fill` or
`copy_from_slice` whose RUNTIME length turns it into an opaque call. So the
census reads the emitted assembly instead, attributes every
`memcpy`/`memset`/`memmove`/`__rust_alloc` to its symbol and source line, and
resolves the length when it is an immediate. Ten sites came out of it, all
bit-exact.</sub>

<sub>**The short-runtime-length copy turned out to be a pattern, not an
accident.** Three independent sites, each written deliberately, each with a
comment explaining why it beat the element-at-a-time loop it replaced -- and all
three were right about that, while missing that a runtime length also buys a
CALL. The per-4x4 map writer filled rows of `cu_size / 4` = **2 to 16 entries**,
eight to ten maps deep, per coding unit (nine of those memsets were inlined into
`coding_quadtree`, the hottest recursive function in the decoder); the intra
reference gather copied one four-sample availability run at a time; the full-pel
motion copy did one row of 8-128 bytes, 71,413 blocks a clip. One of the comments
described its `memset` as the achievement. Dispatching the width to a CONSTANT
(`first_chunk_mut::<K>()` over the handful of block widths HEVC can produce)
inlines them to stores.</sub>

<sub>**A picture-buffer pool makes allocation free and leaves the CLEAR as the
entire cost.** With the pool at a 99% hit rate the per-picture stage still priced
3.4% of decode, and all of it was the 2.76 MB `memset` that re-armed the recycled
buffer -- 8.3 GB/s, i.e. exactly memory bandwidth, which is the tell that nothing
else is left. It is gone: decode writes every sample of every coding tree block it
decodes, so only blocks no slice covered can expose stale samples, and those are
zeroed before the in-loop filters run. That makes the output byte-identical on
every path, including a stream whose slices do not cover the picture and one whose
slice dies mid-block -- not merely identical on conformant input.</sub>

<sub>**Four per-4x4 maps stopped being cleared at all, and the argument was
tested rather than asserted.** Removing a clear rests on "nothing reads this
before it is written", which is exactly the kind of claim reading the code gets
wrong. So each map was filled with POISON chosen to change the output if read
(`ct_depth` 3 desynchronises the arithmetic decoder's split_cu_flag context,
`filter_bypass` 1 disables the loop filters, `intra_mode` 34 rotates the angular
direction, `qp_y` -26 breaks dequantisation and deblock strength): 147/147, SEI
100/100. That number means nothing without a control, so `nz` -- a fill in the
same function, but written only where a transform block has non-zero coefficients
-- was poisoned too: **19/147, SEI 12/100**. The probe has teeth, and 230,400
bytes per picture of pure overwrite came out.</sub>

<sub>**And the last place we looked was the output path, because every decoder
benchmark here decodes to `-` and none of them execute the serialiser.** It was
narrowing 1,382,400 u16 samples a frame one at a time; appending through a `Vec`
puts a capacity check on every sample, which is what stopped the narrowing from
vectorising. Serialisation costs **5.4% of whole decode** (15/15, z = 3.87) and is
now a scratch row plus one `extend_from_slice`. The framework adapter had a
byte-for-byte copy of the same defect, on the path real users take.</sub>

<sub>0.4.0's two wins both came from the first run of the new stage profiler
(`--features prof`, `RH265_PROF=1`), after roughly ninety wins had been landed on
static instruction counts alone: the sequence-invariant scan tables were being
rebuilt for every picture (a walk over all 57,600 4x4 blocks, 600 times), and the
CLI was serialising every frame into a buffer it then discarded. Per-picture setup
fell 13.7% -> 4.7% of decode; the untimed residue 8.5% -> 1.8%. The profile now
reads: motion compensation 32%, entropy and syntax 17%, inverse transform 14%,
deblocking 12%, SAO 9%.</sub>

### A faster build for modern CPUs

The SIMD kernels already run AVX2 wherever the CPU allows -- they carry
`#[target_feature]` and are selected at runtime. Everything **else**, which is
roughly 87% of decode time (entropy coding, syntax, per-block bookkeeping),
compiles for the portable x86-64 baseline, i.e. SSE2, because the binary has to
run anywhere.

Building the whole decoder for `x86-64-v3` lets that majority use VEX encoding,
three-operand forms and sixteen `ymm` registers as well:

```sh
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release
# or: tools/build-v3.sh   (toolsuild-v3.ps1 on Windows)
```

| stream | portable build | `x86-64-v3` | paired verdict |
|---|---:|---:|---|
| x265-encoded, 20 s 720p30 | 3,442 ms | **3,008 ms** | 1.066x, 12/15, z = 2.32 |
| JCT-VC conformance | 367 ms | **344 ms** | 1.066x, 14/15, z = 3.36 |

<sub>Same harness and method as the table above. Output is **bit-identical** to
the portable build, and CI gates that on every push. `x86-64-v3` requires AVX2 +
BMI1/2 + FMA -- Haswell (2013) and later, Excavator (2015) and later -- and will
`SIGILL` on anything older, so it is a second artifact rather than a change to
the default one. `-C target-cpu=native` is faster still on a newer machine, and
is not distributable.</sub>

### Apple Silicon and parallel decoding

The aarch64 path has hand-written NEON kernels for the inverse transform and
deblocking (every one paired with its scalar twin and differential-tested), the
motion-compensation NEON path gained fused-output, symmetric-tap and zero-tap
elision, and the CABAC residual parser had its hot loops tightened. On this
machine the x265-encoded 720p clip moved from about 780 ms on the baseline tree
to **~553–581 ms single-threaded**, before any threading, with output unchanged
(MD5 identical). Frame-level threading then takes the same clip to **~309 ms on
4 threads**, while all-intra content scales near-linearly (**~68 ms on 8
threads**, about 7.2x); see [Multithreading](#multithreading).

Parallelisation now also works **inside a picture** for streams encoded with
wavefronts (WPP) and/or tiles, which previously decoded sequentially even when
frame-level threading had nothing else to do. On generated 1280x720 60–90
frame `testsrc2` clips (M3 Max, 4 decode runs each; shared host load 8–25, so
ratios are more reliable than absolute times):

| stream | 1 thread | 2 threads | 4 threads | 8 threads | 4x / 8x |
|---|---:|---:|---:|---:|---:|
| WPP intra, 60 f | 239 ms | 118 ms | 61 ms | 49 ms | 3.9x / 4.9x |
| WPP intra, 90 f | 383 ms | 174 ms | 90 ms | 52 ms | 4.3x / 7.4x |
| WPP P-only, 90 f | 208 ms | 186 ms | 176 ms | 161 ms | 1.2x / 1.3x |
| WPP mixed I/P/B, 90 f | 217 ms | 140 ms | 117 ms | 116 ms | 1.9x / 1.9x |
| tiles 2x2 intra, 60 f | 234 ms | 114 ms | 87 ms | 36 ms | 2.7x / 6.5x |
| tiles 4x4 intra, 60 f | 252 ms | 123 ms | 65 ms | 40 ms | 3.9x / 6.3x |
| tiles 2x2 + WPP, 60 f | 245 ms | 119 ms | 66 ms | 38 ms | 3.7x / 6.5x |
| tiles 2x2 mixed, 60 f | 121 ms | 84 ms | 84 ms | 83 ms | 1.4x / 1.5x |
| tiles 2x2 P-only, 60 f | 141 ms | 153 ms | 147 ms | 141 ms | ~1.0x (inter fallback) |

All threaded outputs are bit-identical to sequential (MD5 and per-frame YUV)
on every WPP, tile, tile+WPP, odd-size, 10-bit and mixed fixture, including
streaming input and corrupted/truncated streams. See
[Multithreading](#multithreading) for how the within-picture scheduler works
and when it falls back to sequential.

## What is this?

A complete HEVC **decoder**, written from the specification:

- **Profiles:** Main, Main 10, Main Still Picture, and the format range
  extensions: 4:0:0, 4:2:0, 4:2:2 and 4:4:4 at 8, 10 and 12 bits (Main 4:2:2
  10, Main 4:4:4, Main 12, the Intra and Still Picture variants, and the
  high-throughput 4:4:4 profile within those bit depths). 4:0:0 is the format
  HEIF uses for alpha planes; 4:2:2 is what cameras such as the Sony A7 IV write
  into `.HIF` files.
- **Range-extension tools:** transform-skip rotation and context, implicit and
  explicit RDPCM, cross-component prediction, persistent Rice adaptation,
  transform skip up to 32x32, chroma QP offset lists, high-precision weighted
  prediction offsets, intra smoothing disabled, and the SAO offset scale.
- **Coding tools:** the full CTU quadtree, all 35 intra modes including the
  strong-smoothing filter, inter prediction with merge/AMVP, weighted
  prediction, the DCT/DST inverse transforms with transform-skip, in-loop
  deblocking and SAO, PCM, tiles, wavefronts, long-term references, and the
  RPS/DPB machinery.
- **Entropy:** CABAC, with the LPS-range and state-transition tables fused into
  a single branchless step.
- **Not supported**, and rejected explicitly by name rather than silently
  mis-decoded: bit depths above 12 and the two range-extension tools that only
  serve them (`extended_precision_processing_flag`,
  `cabac_bypass_alignment_enabled_flag`, which FFmpeg does not implement
  either), `separate_colour_plane_flag`, SHVC, 3D-HEVC, and screen-content
  coding.

On the encoding side (see [Encoding](#encoding)):

- **Formats:** 4:0:0, 4:2:0, 4:2:2 and 4:4:4 at 8, 10 and 12 bits. 4:2:2 chroma
  uses two stacked square transform blocks per CU, with the lower block
  predicted from the reconstructed upper one and Table 8-3 mode mapping; 4:4:4
  chroma uses the decoder's smoothing filter.
- **Intra tools:** 32x32 CTUs with an activity-adaptive 8/16/32 quadtree,
  2Nx2N prediction with all 35 luma modes and 5 chroma choices including DM,
  DCT transform up to 32x32, uniform-reconstruction quantisation, CABAC
  residual coding, SPS conformance window for non-multiple-of-8 sizes.
- **Inter tools:** P and B pictures with short-term RPS signalling, spatial
  merge (five candidates, combined bi-prediction for B, temporal candidate
  with TMVP), AMVP, skip mode, quarter-luma sub-pel motion compensation with
  the decoder's exact interpolation filters, up to four references per list,
  explicit weighted prediction, uni- and bi-predictive B candidates, and a
  mode decision comparing intra against merge/AMVP candidates. A content
  probe (sampled luma gradient) selects an aggressive-pruning low-detail
  profile or a thorough high-detail profile (five full RD candidates, full
  motion search, no intra trials in inter leaves, four references). Constant
  QP also uses an I-frame `-2` / B-frame `+2` QP offset, a 400-permille
  quantiser rounding offset, and a steeper intra lambda (`1.5x`). B reference
  lists are capped to one reference on low-detail 8-bit 4:2:0 streams.
- **Loop filters:** in-loop deblocking and sample-adaptive offset (SAO), using
  the decoder's exact kernels and boundary-strength state; SAO is selected per
  CTU against the source in a deterministic two-pass picture encode.
- **Tiles, WPP and threading:** uniform tile grids (`tiles` columns 1..=8,
  optional `tile_rows` rows 1..=8; `tile_rows = 0` gives the traditional N x N
  grid), encoded as independent slice segments in parallel worker threads.
  `wpp` enables wavefront row substreams instead (requires `tiles = 1`), and
  multi-threaded tile-free encodes use a parallel decision pass followed by a
  full-picture CABAC replay, so thread count never changes the bitstream.
  Frame-level threading also parallelises independent all-intra frames and B
  pictures. For fixed-QP, single-tile 8-bit 4:2:0 without output WPP,
  `encode_all` and `encode_slices` can process independent GOPs concurrently.
  The CLI passes borrowed frame slices to `encode_slices` and defaults
  `--threads` to the machine's available CPUs (up to the 64-worker limit);
  the library default stays 1 (sequential). Above sixteen workers the batch
  scheduler keeps more than eight GOPs in flight, and all-intra batches
  divide the budget across frames instead of multiplying workers per
  picture, so every core has work on large machines. See the
  [encoder scheduling notes](crates/rusty_h265/src/encoder/DESIGN.md#threading-modrs).
- **Rate control:** constant QP, feedback ABR, two-pass ABR and CBR/VBV rate
  control. Rate-control feedback and P-picture references stay in coding order.
- **Output:** Annex-B VPS/SPS/PPS, one slice NAL per picture (or one per tile
  when tiled) — IDR_W_RADL for I, TRAIL_R for P/B. Still out of scope in the
  encoder: full RDO mode/partition search, transform skip/PCM, strict VBV
  conformance and encoder-side long-term references.

## Install

```toml
[dependencies]
rusty_h265 = "0.6"
```

```bash
# SIMD kernels on by default (runtime-dispatched; no nasm, no FFI, no build script)
cargo add rusty_h265

# ...or 100% safe, portable Rust with zero `unsafe` compiled in:
cargo add rusty_h265 --no-default-features
```

## Quick start

```rust
use rusty_h265::Decoder;

let mut dec = Decoder::new();
for nal in annex_b_nal_units(&bitstream) {
    if let Some(pic) = dec.decode_nal(nal)? {
        // pic.planes[0] is luma, [1]/[2] chroma, each `&[u16]` with a stride.
        println!("{}x{} {}-bit", pic.width, pic.height, pic.bit_depth);
    }
}
```

The bundled CLI decodes a raw Annex-B stream to planar YUV, or to `-` to discard
(which is what the benchmark harness times):

```bash
cargo run --release --bin rusty_h265 -- input.hevc output.yuv
```

## Multithreading

Decoding scales across frames as soon as the reference dependencies allow.
Frame-level threading is built into the decoder and the CLI:

```bash
# auto = min(available CPU cores, 8); explicit values 1, 2, 4, 8 ... are accepted
cargo run --release --bin rusty_h265 -- input.hevc output.yuv --threads auto
RH265_THREADS=4 cargo run --release --bin rusty_h265 -- input.hevc output.yuv
```

```rust
use rusty_h265::Decoder;

let mut dec = Decoder::with_threads(4); // or set `dec.threads = 4` before feeding data
```

The calling thread keeps parsing NALs and hands each picture's slices to a
fixed worker pool. A picture is scheduled as soon as its reference pictures are
ready; when the next picture needs the previous one immediately (a P-only chain)
the work runs inline without a hand-off, so serial dependencies do not pay
scheduling overhead. Independent pictures — every all-intra IDR frame — overlap
almost linearly.

**Within a picture (WPP and tiles).** When the first slice segment of a picture
has entry points and the PPS enables tiles and/or
`entropy_coding_sync_enabled_flag`, the decoder splits the slice into its
independent CABAC substreams (WPP row starts and/or tile starts) and hands them
to helper threads borrowed from the idle frame-pool capacity. Each worker
decodes into its own full-size picture/state buffer and publishes a small
per-CTB boundary record (bottom pixel row of each plane, bottom 4x4 row of
syntax/motion, plus the cross-tile left column for deblocking boundary
strength). A WPP row starts once the row above has finished its second CTB
(the wavefront guarantee); tiles run concurrently from the start, synchronising
only on cross-tile deblocking edges. After every substream of the slice
succeeds, the worker states are merged into the picture in CTB raster order and
the in-loop filters run on the global state exactly as before. If any worker
reports an error or the entry-point layout is malformed, partial work is
discarded and the slice is decoded by the ordinary sequential path, so damaged
streams behave identically and cannot deadlock.

The within-picture path requires `threads > 1`, a non-dependent first slice
segment starting at CTB 0 with at least two entry-point runs, a helper permit,
and a plain Main/Main 10 configuration: range-extension chroma/4:2:2/4:4:4
streams, cross-component prediction, chroma-QP offset lists and non-default
SAO offset scales fall back to sequential, as do later slice segments and
dependent slices. Inter slices use at most four participants (three helpers),
so tiles-only inter streams with at most four units stay sequential.

`--threads 1` (the library default) uses the original sequential path and is
bit-exact with every threaded configuration; the same holds on all fixtures,
tiles, multi-slice and corrupted streams. Worker errors are reported through
`next_frame()`/`take_error()` instead of being lost. The encoder is also
multi-threaded (independent all-intra frames and B pictures; see
[Encoding](#encoding)), deterministic, and bit-identical for every thread
count.

Measured on an Apple M3 Max (16 cores), 1280x720 300-frame x265 clip with
B-pyramids, and its all-intra and P-only siblings:

| decode | 1 thread | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| 720p 300-frame x265 clip (B-pyramid) | ~553–581 ms | ~357–389 ms | ~309–319 ms | ~319–339 ms |
| 720p 150-frame all-intra | ~495 ms | ~253 ms | ~129 ms | ~68 ms (**~7.2x**) |
| 720p 150-frame P-only (serial chain) | ~262 ms | — | — | no regression |

The all-intra row is the useful ceiling: near-linear scaling with picture-level
parallelism. The B-pyramid row is bounded by the picture dependency graph (its
critical path is about half the frames), and a P-only chain is inherently
serial. Running independent `Decoder` instances in parallel reaches ~2,920 fps
on 16 cores versus ~490 fps for one decoder on the same content.

## Encoding

`rusty_h265` also contains a pure-Rust HEVC **encoder** (`rusty_h265::encoder`).
Each picture is one slice (or, with `tiles > 1`, one independent slice segment
per tile) with 32x32 CTUs and an adaptive 32/16/8 CU quadtree, 2Nx2N
prediction, DCT up to 32x32, 4x4 `NxN` intra partitions with DST-VII, and
CABAC-coded residuals. Intra pictures try all 35 luma / 5 chroma intra modes
(SATD-ranked, RD-tried; 4x4 `NxN` trials per PU); P/B slices add merge and AMVP candidates,
quarter-luma sub-pel motion compensation, up to four references per list,
explicit weighted prediction, temporal MVP, uni- and bi-predictive B CUs, and
skip mode. Motion search prunes AMVP work when merge is already good and skips
intra trials on low-residual inter leaves; a sampled luma-gradient probe
switches high-detail frames to the thorough profile (full search, all inter
candidates, four references, no intra trials in inter leaves). Constant-QP
inter encoding uses I-frame QP `-2` and B-frame QP `+2`, a 400-permille
quantiser rounding offset and a `1.5x` intra lambda, all tuned against x265
medium on the benchmark clips. In-loop deblocking and sample-adaptive offset
(SAO) are applied to the reconstructed picture; SAO parameters are selected
per CTU against the source in a first encoding pass and signalled in a second;
the first pass's leaf decisions and reconstruction are cached and replayed for
the SAO pass, and SAO parameters are RD-selected with left/up merge reuse. On
multi-threaded tile-free encodes the first pass runs as a wavefront of row
workers and the final CABAC syntax pass replays those decisions in raster
order, preserving the exact single-threaded bitstream. `wpp` instead emits
actual wavefront row substreams for decoder-side parallelism. Rate control
offers constant QP, feedback ABR, two-pass ABR and CBR/VBV. `tiles` splits a
picture into a `tiles` x `tile_rows` grid (or N x N when `tile_rows = 0`) of
independently CABAC-coded slices encoded in parallel; frame-level threading
additionally parallelises independent all-intra frames and B pictures
(constant-QP paths). On low-detail P-only 8-thread encodes the benchmark uses
a 4x2 grid, which gives each worker one tile. Supported input formats are 4:0:0, 4:2:0,
4:2:2 and 4:4:4 at 8, 10 and 12 bits. Dimensions that are not multiples of 8
are edge-padded and cropped back with the SPS conformance window (4:2:0
requires even width and height, 4:2:2 an even width; 4:4:4/4:0:0 accept any
size).

```bash
# all-intra (the default), constant QP; deblocking, SAO and temporal MVP are on
# by default (weighted prediction is off by default; --weights enables it)
cargo run --release --bin rusty_h265_enc -- input.yuv output.hevc \
    --width 1280 --height 720 --qp 26

# P/B GOP with 30-frame IDR period and two B pictures, 4x4 tiles + 8 threads
cargo run --release --bin rusty_h265_enc -- input.yuv output.hevc \
    --width 1280 --height 720 --qp 26 \
    --intra-period 30 --b-frames 2 --tiles 4 --threads 8

# wavefront row substreams for decoder-side parallelism (tile-free only)
cargo run --release --bin rusty_h265_enc -- input.yuv output.hevc \
    --width 1280 --height 720 --qp 26 --wpp --threads 8

# feedback ABR at 2.5 Mbit/s (add --two-pass and/or --cbr as needed)
cargo run --release --bin rusty_h265_enc -- input.yuv output.hevc \
    --width 1280 --height 720 --qp 38 --intra-period 30 --b-frames 2 \
    --bitrate 2500 --two-pass --cbr

# the same encoder through the main binary
cargo run --release --bin rusty_h265 -- encode input.yuv output.hevc \
    --width=1280 --height=720 --qp=26 --fps 30000/1001

# formats: yuv420p (default), yuv420p10le, yuv420p12le, yuv422p,
#          yuv422p10le, yuv422p12le, yuv444p, yuv444p10le, yuv444p12le,
#          gray, gray10le, gray12le
cargo run --release --bin rusty_h265_enc -- in.yuv out.hevc --width 640 --height 360 \
    --input-format yuv422p10le --qp 22 --intra-period 15 --b-frames 1
```

```rust
use rusty_h265::encoder::{encode_all, Encoder, EncoderConfig};

// Default: 4:2:0, 8-bit, QP 26, all-intra, sequential, deblock+SAO on.
let mut cfg = EncoderConfig { width: 640, height: 360, qp: 26, ..Default::default() };
// Inter + rate control + threads + tiles:
cfg.intra_period = 30;
cfg.b_frames = 2;          // requires intra_period >= b_frames + 2
cfg.refs = 2;              // references per list, 1..=4
cfg.tiles = 2;             // 2x2 tile grid, one slice NAL per tile
cfg.tile_rows = 0;         // 0 mirrors `tiles`; set e.g. 2 for a 4x2 grid
cfg.bitrate_kbps = 2500;   // 0 = constant QP; >0 = RC (see two_pass/cbr)
cfg.threads = 8;           // tiles, all-intra frames and B pictures run in parallel
let stream = encode_all(&cfg, &frames)?;   // frames: raw planar YUV bytes

// or stream one picture at a time (with inter, frames are buffered per GOP
// and emitted as chunks complete; threaded all-intra flushes in batches and
// ABR flushes per picture; finish() flushes the remainder)
let mut enc = Encoder::new(cfg)?;
let mut out = Vec::new();
for (i, frame_bytes) in frames.iter().enumerate() {
    enc.encode_frame(frame_bytes, Some(i as i64), &mut out)?;
}
enc.finish(&mut out)?;
```

`EncoderConfig` fields: `width`, `height`, `chroma_format_idc` (0/1/2/3),
`bit_depth_luma`, `bit_depth_chroma`, `qp`, `fps_num`, `fps_den`,
`intra_period` (IDR interval, default 1 = all-intra), `b_frames` (default 0),
`bitrate_kbps` (default 0 = constant QP), `threads` (default 1), `refs`
(default 1, 1..=4), `weighted_pred` (default false), `temporal_mvp` (default
true), `loop_filter` (default true), `sao` (default true), `tiles` (default 1,
1..=8 columns), `tile_rows` (default 0 = mirror `tiles`, 1..=8 rows),
`wpp` (default false, requires `tiles = 1` and `tile_rows = 0`),
`two_pass` (default false) and `cbr` (default false). Every field is validated up front; `Encoder::frame_bytes_len()` returns
the raw byte size of one input frame. On low-detail 8-bit 4:2:0 B streams the
encoder internally caps the B reference lists (and their anchors) to one
reference even when `refs` is larger; the benchmark harness passes `--refs 4`
to match the high-detail profile's capability against x265 medium's three
references.

The encoder reconstructs each picture through the decoder's own prediction,
dequantisation, inverse-transform and in-loop-filter code. The encoder's
reconstruction is bit-identical to the decoder's decoded output — checked for
all-intra and P/B sequences across every supported format, bit depth, tile
grid and loop-filter setting by the `recon_tests` unit tests — so inter
reference pictures cannot drift. Its output is deterministic, and streams
have been validated with both this crate's decoder and ffmpeg for 4:2:0,
4:2:2, tiled, B-frame and high-bit-depth streams.

On a 1280x720 30-frame `testsrc2` clip at QP 26 (M3 Max, release build; 1T
sequential, 8T uses the harness's compression-preserving tile grids: 2x2
tiles for low-detail all-intra, a 4x2 grid for low-detail P-only, tile-free
frame/B parallelism on high-detail and B streams):

| configuration | bytes | PSNR avg | encode time |
|---|---|---|---|
| all-intra, 1 thread | 870,330 | 49.83 dB | 1.75 s |
| all-intra, 8 threads (2x2 tiles) | 874,087 | 49.83 dB | 0.31 s |
| P-only, GOP 30, 1 thread | 621,422 | 49.94 dB | 0.95 s |
| P-only, GOP 30, 8 threads (4x2 tiles) | 632,859 | 50.05 dB | 0.41 s |
| B, GOP 30, 2 B pictures, 1 thread | 596,056 | 49.22 dB | 1.17 s |
| B, GOP 30, 2 B pictures, 8 threads (tiles=1, parallel B + anchor overlap) | 596,056 | 49.22 dB | 0.53 s |

The same configurations on the high-detail `mandelbrot` clip at QP 26 (its
rate-distortion outputs moved slightly under the high-detail speed tuning but
stay inside the 1% parity budget):

| configuration | bytes | PSNR avg | encode time |
|---|---|---|---|
| all-intra, 1 thread | 1,257,737 | 47.02 dB | 3.51 s |
| all-intra, 8 threads (tiles=1, frame-parallel) | 1,257,737 | 47.02 dB | 0.63 s |
| P-only, GOP 30, 1 thread | 719,475 | 46.92 dB | 1.98 s |
| P-only, GOP 30, 8 threads (tiles=1) | 719,475 | 46.92 dB | 1.52 s |
| B, GOP 30, 2 B pictures, 1 thread | 637,164 | 46.30 dB | 2.14 s |
| B, GOP 30, 2 B pictures, 8 threads (tiles=1, parallel B + anchor overlap) | 637,164 | 46.30 dB | 0.86 s |

All threaded outputs are byte-identical to the single-threaded streams for the
same tile grid. A sampled-luma-gradient probe selects the inter profile:
low-detail frames use merge-skip AMVP pruning, intra-skip on low-residual
leaves and fewer full RD candidates; high-detail frames use full motion search,
five full RD candidates, four references and skip intra trials in inter leaves.
In low-detail, B-free streams the policy is tighter still: all-intra uses one
full luma RD candidate and two SAO edge classes; P-only uses two full inter
candidates, an earlier merge/skip exit (`1.0` SAD per pixel) and two SAO edge
classes. Single-slice low-detail P streams (`tiles == 1`) spend their measured
BD-rate headroom on speed: one full inter candidate, merge/skip exit `2.2`,
an intra-skip threshold of `1.0` level per pixel instead of the default
`0.15`, and a single SAO edge class (horizontal) instead of two. 2x2-tiled 8T P keeps the two-candidate / `1.0` / `0.15` settings;
P on a grid of three or more tiles (the 4x2 harness default) uses three full
inter candidates (same `1.0` / `0.15` exits) to recover most of the
tile-boundary RD loss. These policies are gated on the B-free stream, so B
streams and P anchors in B streams keep the three-candidate/four-class policy
and their rate-distortion result. At QP >= 30 every inter stream additionally
evaluates one more full candidate (capped at five) to close the gap to x265's
exhaustive search at the high-quality end; the gate is a no-op below QP 30, so
the QP26 operating point and all existing streams are unchanged. Constant QP uses I-frame QP `-2`, B-frame QP `+2`, a 400-permille
quantiser rounding offset and a `1.5x` intra lambda. On low-detail 8-bit 4:2:0
B streams the B reference lists and their anchors are capped to one reference.
The SAO pass replays cached leaf decisions and reconstruction instead of
re-running mode search, which cut its cost from roughly half the encode to a
few percent; disable loop filters with `--no-loop-filter --no-sao` for the
filter-free path.

The encoder's rate control includes feedback ABR, two-pass ABR and a
model-based CBR/VBV leaky-bucket controller; two-pass buffers the sequence for
its analysis pass. Encoder-side tiles are uniform N x N (N = 1..=4) grids of
independent slice segments, so compression is slightly lower than the
single-slice picture. Tiles work on arbitrary coded sizes (including partial
edge CTBs) and are threaded within a picture; B pictures also run in parallel
when rate control is off. The mode search remains heuristic (not full RDO): no
transform skip, PCM or encoder-side long-term references, P-only chains are
sequential, and B pictures are encoded in parallel only in constant-QP mode.
It is a capable dependency-free encoder, not an x265 replacement.

Speed work behind these numbers (all bit-exact to the previous outputs unless
the low-detail P/I policy above applies): unrolled 4x4/8x8 Walsh-Hadamard SATD
with no temporary 64-entry buffer; 32-bit forward transform scratch arithmetic
(DCT and DST stay in `i32` because `DCT32` entries are at most 90 and residuals
are at most 12-bit) with fixed-size forward DCT specialisations for
4/8/16/32; NEON `planar` and transposed angular intra kernels on aarch64;
span-based reference substitution that skips per-sample availability flags
and reuses one gathered reference snapshot across intra mode trials; one
scratch levels/reconstruction buffer reused across RD trials with `Vec`
materialisation only for a winning candidate; a NEON SAD kernel for full-pel
search plus sub-pel scratch sized to the actual block; and SAO edge scoring
and merge re-evaluation with interior-CTB fast paths plus a shared base SSE.
Round 5 added an NEON 8x8 transpose inside the transposed-angular kernel,
linear-time top-k selection for intra candidate ranking (instead of a full
sort), and per-size cached DCT row norms. All of these are bit-exact to the
round-4 stream. Round 6 adds the single-slice low-detail P speed policy
described above. Round 7 removes the last per-leaf heap allocations from the
inter candidate ranking (fixed stack arrays for merge/ranked/approx/best
lists), adds an allocation-free luma-only SAD for bi-predicted merge
candidates (no chroma prediction or `McBlock` vectors), and adds a NEON
`avg_block` kernel for full-pel bi-prediction; all round-7 streams are
bit-exact to round 6. Round 8 adds a bit-exact 8-bit SAO best-band fast path
that accumulates per-band statistics in 32-bit integers (bounded by 1024
samples per CTB) instead of 64-bit. Round 9 fuses the prediction-SSE
accumulation into the residual-extraction loops of each inter RD trial (luma
and both chroma components) and replaces the per-trial reference-list `Vec`s
with stack slices, again bit-exact. Round 10 adopts a 3x3 tile grid for
low-detail P-only 8T streams with three full inter trials per leaf (the extra
trial recovers most of the tile-boundary RD loss): +0.88% BD-rate, inside the
1% budget, and 0.83 s versus 1.15 s for 2x2 tiles. Round 11 extends the 8-bit
32-bit-accumulator SAO fast path from best-band statistics to edge-candidate
classification sums and merge re-evaluation SSE (10/12-bit keeps i64), again
bit-exact. Round 12 overlaps encoding of the next P anchor on the calling
thread with the current two-picture parallel B run, then emits the anchor
after the B run (same decoding order and bitstream); 8T B QP26 time drops
from 1.196 s to 0.761 s. Round 15 skips the forward transform in
`quant_recon` for exactly all-zero residuals (the decoded reconstruction is
the prediction itself and every level is zero), which is bit-exact and cut
testsrc2 QP26 1T times by about 9-10% and 8T B to 0.694 s. Round 16 computes
the reconstruction SSE as `residual + pred - recon` instead of reloading the
source plane (bit-exact; no measurable timing change beyond noise). Round 17
rewrites `build_planes` row conversion with slice iterators so the compiler
can vectorise the 8-bit widening and 10/12-bit loads; A/B 1T P/B QP26 times
drop by about 2% (1.26 -> 1.23 s and 1.46 -> 1.44 s), streams unchanged.
Round 18 caches the `SeqTables` z-scan/tile-id tables per worker thread across
the filter passes and pictures (validated by `SeqTables::matches`, rebuilt on
geometry change), giving another ~1% on 1T P/B with identical streams.
Round 28 uses a branch-free row-slice u32 scan for the 8-bit `want_split`
quadtree activity probe (10/12-bit keeps i64), bit-exact and about 1.5-2%
faster on 1T P/B (1.17 -> 1.15 s, 1.41 -> 1.39 s). Round 29 switches the
SAO band histogram, region SSE and edge-candidate/merge loops to contiguous
row slices; streams stay identical and 1T P/B fall further to 1.13 / 1.35 s.
Round 30 adds an exact i32 dequant fast path for flat-weight 8-bit encoding
and row slices in the chroma mode search, bit-exact with all-intra 1T around
2.04 s. Round 31 literalizes the DCT32 row stride per transform size and
lets the 8-bit split probe stop a row early once its edge threshold is
exceeded, all bit-exact (1T P/B/AI about 1.10 / 1.32 / 2.02 s). Round 32
turns the luma mode-search SAD/residual loops and the luma reconstruction
commit into row-slice copies, again bit-exact: 1T P/B/AI fall to about
1.05 / 1.27 / 1.83 s. Round 33 tracks the quantized non-zero bounds inside
`forward_quant` and slices the intra NxN residual and reference-gather copies,
bit-exact (about 1.05 / 1.26 / 1.80 s). Round 35 cleans up the strided left
reference gather and the coarse SAD row stepping (about 1.04 / 1.26 / 1.79 s).
Round 36 converts the inter residual-extraction loops in `eval_inter` to row
slices, reaching about 1.01 / 1.22 / 1.79 s on 1T P/B/AI. Round 37 makes
the i32 dequant fast path branchless over row slices, bit-exact, for about
0.98 / 1.18 / 1.77 s. Round 38 makes `forward_quant` generic over the
transform size so all DCT/quant loop bounds and shifts are constants, giving
about 0.96 / 1.16 / 1.74 s at the same bitstreams. Round 39 replaces the SAO
edge-class `signum` calls with branchless comparisons (bit-exact, small P/B
gain).
The current acceptance numbers are in
`target/bench/r76_matrix_ts` (testsrc2, QP20-32, 1T+8T, plus the 2500 kbit/s
rate-control suite) and `target/bench/r76_matrix_mb` (mandelbrot, QP20-32,
1T+8T); `target/bench/r76_gate_full` holds the P/B 1T+8T sweep behind the
QP>=30 extra-trial gate. Earlier exact-speed sweeps remain under `r50_*` and
`final_mandel_*`.

Multi-reference B streams declare `MaxNumReorderPics` as
`max(b_frames, refs)` so the decoder holds the `refs` lookahead anchors until
the B pictures that precede them in output order are emitted; this is covered
by the `multiref_b_presentation_order_and_quality` integration test.

### Rate control at 2.5 Mbit/s

`encoder-vs-x265.py --rc` on the 30-frame `testsrc2` clip, B(2) GOP30, 1
thread, target 2500 kbit/s:

| arm | actual kbit/s | delta | PSNR | time |
|---|---:|---:|---:|---:|
| ours single-pass ABR | 2467 | -1.3% | 41.43 dB | 1.29 s |
| ours two-pass ABR | 2467 | -1.3% | 42.18 dB | 2.43 s |
| ours two-pass CBR | 2482 | -0.7% | 42.16 dB | 2.38 s |
| x265 single-pass ABR | 2473 | -1.1% | 42.14 dB | 0.89 s |
| x265 two-pass ABR | 2475 | -1.0% | 42.36 dB | 1.79 s |

All arms land within 1.3% of the target. Two-pass ABR/CBR are within 0.20 dB
of x265 two-pass; single-pass is 0.71 dB behind x265 single-pass, and our
rate-control encodes are about 1.3-1.5x slower than x265 (down from 1.9-2.0x
before the speed work).

### Compared with stock x265 4.1

Measured with `tools/bench/encoder-vs-x265.py` on two 1280x720 30-frame clips,
against x265 4.1+1 (`/opt/local/bin/x265`, 8-bit, preset `medium`, GOP
matched; 1T = one pool/frame thread, 8T = 8 pools/frame threads plus WPP).
PSNR is ffmpeg's average over Y/U/V after decoding both arms; times are wall
clock and vary by a few percent run to run on the M3 Max. The harness passes
`--refs 4` to our encoder (the thorough high-detail profile uses all four;
x265 medium uses three references). For 8T it selects compression-preserving
tile grids: 2x2 tiles for low-detail all-intra, a 4x2 grid for low-detail
P-only (one tile per worker), and `tiles=1` for high-detail and all B streams
(parallel B frames still use the worker pool). Full per-QP rows and
raw JSON are under `target/bench/r76_matrix_ts` and `r76_matrix_mb` (7-point
QP sweeps 20..32; BD-rate integrates log rate piecewise-linearly over the
overlapping PSNR range). Negative BD-rate is better. The time columns are the
QP26 encode time of ours and x265 interpolated to our QP26 PSNR (the
equal-quality comparison); a ratio below 1 means we are faster.

| clip | mode | 1T BD-rate | 8T BD-rate | 1T ours ms / x265 ms | 8T ours ms / x265 ms |
|---|---|---:|---:|---:|---:|
| testsrc2 | all-intra | **-0.40%** | **+0.01%** | 1752 / 5138 | 310 / 1019 |
| testsrc2 | P-only GOP30 | **+0.04%** | +1.17% | 949 / 1021 | 412 / 444 |
| testsrc2 | B(2) GOP30 | +1.00% | +1.04% | 1167 / 1099 | 531 / 251 |
| mandelbrot | all-intra | +0.87% | +0.87% | 3506 / 9809 | 634 / 1624 |
| mandelbrot | P-only GOP30 | +0.94% | +0.94% | 1980 / 1225 | 1524 / 426 |
| mandelbrot | B(2) GOP30 | **-0.22%** | **-0.22%** | 2137 / 1282 | 864 / 281 |

Over the full QP20-32 sweep, compression is within ~1.2% of x265 medium's
rate-distortion curve on every clip/mode/thread-count combination, and at the
QP26 operating point ours is never larger than x265's at equal PSNR (the
equal-PSNR size delta is +0.1% to +1.3% in our favour, and -0.2% on
mandelbrot P). The 1T time improvement since the first encoder is large
(18.3/33.7/41.5 s to 1.75/0.95/1.17 s on testsrc2). **All-intra meets the 2x
target at both thread counts on both clips**: testsrc2 1.752 s vs x265's
5.138 s at equal PSNR (2.9x faster) at 1T and 0.310 s vs 1.019 s (3.3x
faster) at 8T; mandelbrot 2.8x/2.6x faster. **The "2x faster at 1T and 8T
across all modes" target is not met for the inter modes**: on testsrc2 P-only
is 1.08x faster than equal-PSNR x265 at both thread counts (not 2x), and B is
1.06x slower at 1T and 2.1x slower at 8T (x265's 8T WPP is very strong here).
On the high-detail mandelbrot clip x265's motion estimation is 1.6-3.6x faster
than ours for P/B, traded for the +0.87%/+0.94%/-0.22% rate-distortion result.
Closing the inter speed gap needs wavefront-parallel encoding (the decoder
already parses WPP; the encoder does not yet emit it) plus assembly-level
SIMD, which is beyond the pure-Rust scope of this work. The remaining open
work is WPP encoding, B 8T parallelism, and the single-pass rate-control gap.


## Architecture

```text
  crates/rusty_h265           the decoder.  #![forbid(unsafe_code)]
        |
        |  runtime-dispatched seam: Scalar | Baseline (SSE2/NEON) | AVX2
        v
  crates/rusty_h265-accel     the kernels.  the ONE crate allowed `unsafe`
```

Every kernel in `-accel` is paired with a scalar twin that stays in the tree
forever -- as the differential-test oracle, and as the fallback on any CPU
without the instruction set. The seam carries a **census** (`RH265_CENSUS=1`)
counting which arm each call actually took, because a kernel with a test and a
benchmark but no production caller passes every gate while serving nothing.

## Verification

| gate | what it proves |
|---|---|
| `HEVC_v1` 147/147 | every conformance stream decodes byte-for-byte |
| picture-hash SEI 6,183/6,183 | per-picture MD5 matches the encoder's own |
| `*_matches_scalar` | each SIMD kernel is bit-identical to its scalar twin |
| census guards | every declared counter is actually incremented -- one that reads 0 forever is indistinguishable from a cold path |

```bash
# the full corpus (fetch the JCT-VC HEVC_v1 suite into hevc-vectors/ first)
HEVC_REQUIRE_VECTORS=1 cargo test --release
```

`HEVC_REQUIRE_VECTORS=1` turns the "no corpus, skip" path into a hard failure, so
CI cannot go green having verified nothing.

## Roadmap

- The rest of the range extensions: 16-bit (extended precision processing)
  and CABAC bypass alignment.
- Decoder parallelism: frame-level threading and within-picture WPP/tile
  parallelism are in place. Range-extension (4:2:2/4:4:4), dependent-slice and
  later-slice-segment streams still decode within a picture sequentially.
- Encoder: full RDO mode/partition search, faster single-pass SAO, strict VBV
  conformance, and broader tile-shape/parallelism options. Frame-level
  threading, tile-parallel encoding, sub-pel MC, multi-reference/weighted/TMVP
  inter, deblocking/SAO and two-pass/CBR rate control are in place.
- Closing the remaining gap to ffmpeg. MC, intra, deblocking and SAO are
  vectorised; the largest remaining scalar stage is CABAC, which is serial by
  construction.

## Security

The decoder eats untrusted bitstreams, so it is audited as critical-path code:

- [Threat model](docs/threat-model.md): assets, adversaries, entry points and a
  STRIDE pass.
- [SECURITY.md](SECURITY.md): how to report a vulnerability privately.
- Hardening audits, one per published crate:
  [`rusty_h265`](crates/rusty_h265/docs/plans/use-protection-please.md),
  [`rusty_h265-accel`](crates/rusty_h265-accel/docs/plans/use-protection-please.md)
  (and its [`unsafe` inventory](crates/rusty_h265-accel/UNSAFE.md)).
- Decoding untrusted input? Lower `Decoder::max_luma_samples` to the largest
  picture you accept; the default is the largest any HEVC level allows.

## License

Apache-2.0. See [LICENSE](LICENSE).

## About Mata Network

[Mata Network](https://www.mata.network/) builds memory-safe, permissively
licensed media infrastructure in Rust. **Remade With Rust** is its open-source
home.

---

<!-- HARDENING-TABLE:BEGIN generated by use-protection-please — edit docs/plans/use-protection-please.md, not this block -->
## Hardening status

**Tier** critical-path · **Audited** 2026-12-04 (deep) · **v1.0.0 gates** 14/16 · [Full checklist](crates/rusty_h265/docs/plans/use-protection-please.md)

`███████████████░░░░░` **75%** &nbsp;·&nbsp; 27 Completed · 0 Scheduled · 9 Incomplete · 19 N/A

| Phase | ✅ Completed | 🗓 Scheduled | ⬜ Incomplete | · N/A |
|---|--:|--:|--:|--:|
| 0 — Threat modeling | 2 | 0 | 0 | 0 |
| 1 — Toolchain | 4 | 0 | 0 | 0 |
| 2 — Supply chain | 7 | 0 | 1 | 0 |
| 3 — Code level | 5 | 0 | 1 | 1 |
| 4 — Static analysis | 1 | 0 | 0 | 0 |
| 5 — Dynamic analysis | 1 | 0 | 2 | 0 |
| 6 — Fuzzing and properties | 2 | 0 | 2 | 0 |
| 7 — Formal verification | 0 | 0 | 0 | 1 |
| 8 — Build and binary | 1 | 0 | 1 | 0 |
| 9 — Runtime privilege | 0 | 0 | 1 | 0 |
| 10 — Cryptography | 0 | 0 | 0 | 3 |
| 11 — CI/CD, release, and operations | 4 | 0 | 1 | 0 |
| 12 — Compliance controls | 0 | 0 | 0 | 14 |
| **Total** | **27** | **0** | **9** | **19** |

**Architect** — Tim Almond — accountable for this unit's security design; rendered
<!-- HARDENING-TABLE:END -->
