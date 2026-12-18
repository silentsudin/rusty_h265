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
> `#![forbid(unsafe_code)]` decoder core **and an all-intra encoder**,
> permissively licensed, with no C and no FFI. It was written from the ITU-T
> H.265 specification, not ported from libde265 or ffmpeg, and it decodes **all
> 147 streams of the JCT-VC `HEVC_v1` conformance suite byte-for-byte identical**
> to the reference. The encoder is a native Rust HEVC all-intra encoder
> (4:0:0 / 4:2:0 / 4:4:4 at 8, 10 and 12 bits) that produces standard Annex-B
> streams any HEVC decoder accepts.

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

### Apple Silicon and frame-level parallelism

The aarch64 path now has hand-written NEON kernels for the inverse transform and
deblocking (every one paired with its scalar twin and differential-tested), the
motion-compensation NEON path gained fused-output, symmetric-tap and zero-tap
elision, and the CABAC residual parser had its hot loops tightened. On this
machine the x265-encoded 720p clip moved from about 780 ms on the baseline tree
to **~553–581 ms single-threaded**, before any threading, with output unchanged
(MD5 identical). Frame-level threading then takes the same clip to **~309 ms on
4 threads**, while all-intra content scales near-linearly (**~68 ms on 8
threads**, about 7.2x); see [Multithreading](#multithreading). P-only chains are
serial by construction and stay at their single-thread speed rather than
regressing.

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

On the encoding side (all-intra only; see [Encoding](#encoding)):

- **Formats:** 4:0:0, 4:2:0 and 4:4:4 at 8, 10 and 12 bits (4:2:2 rejected).
- **Tools:** 32x32 CTUs with an activity-adaptive 8/16/32 quadtree, 2Nx2N intra
  prediction with all 35 luma modes and 5 chroma choices including DM, DCT
  transform up to 32x32, uniform-reconstruction quantisation, CABAC residual
  coding, SPS conformance window for non-multiple-of-8 sizes.
- **Output:** Annex-B VPS/SPS/PPS plus one IDR_W_RADL slice per frame. Not yet
  supported: inter (P/B) pictures, rate control, SAO in the encoder, 4:2:2, and
  multi-threaded encoding.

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
almost linearly. `--threads 1` (the library default) uses the original
sequential path and is bit-exact with every threaded configuration; the same
holds on all fixtures, tiles, multi-slice and corrupted streams. Worker errors
are reported through `next_frame()`/`take_error()` instead of being lost.
Encoding is currently single-threaded and deterministic.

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

`rusty_h265` also contains a pure-Rust HEVC **all-intra encoder**. Every picture
is an independent IDR, coded as one slice with 32x32 CTUs and an adaptive
32/16/8 CU quadtree, all 35 luma and 5 chroma intra modes, forward DCT and
quantisation, and CABAC-coded residual blocks. Supported input formats are
4:0:0, 4:2:0 and 4:4:4 at 8, 10 and 12 bits; 4:2:2 is rejected explicitly.
Pictures whose dimensions are not multiples of 8 are edge-padded to the next
multiple of 8 and cropped back with the SPS conformance window (4:2:0 needs even
width and height; 4:4:4 and 4:0:0 accept odd sizes). The output is a standard
Annex-B stream: VPS, SPS (with VUI timing), PPS, and one IDR_W_RADL NAL per
frame.

```bash
# raw planar YUV in, HEVC Annex-B out
cargo run --release --bin rusty_h265_enc -- input.yuv output.hevc \
    --width 1280 --height 720 --qp 26

# the same encoder through the main binary
cargo run --release --bin rusty_h265 -- encode input.yuv output.hevc \
    --width=1280 --height=720 --qp=26 --fps 30000/1001

# formats: yuv420p (default), yuv420p10le, yuv420p12le, yuv444p,
#          yuv444p10le, yuv444p12le, gray, gray10le, gray12le
cargo run --release --bin rusty_h265_enc -- in.yuv out.hevc --width 640 --height 360 \
    --input-format yuv444p10le --qp 22
```

```rust
use rusty_h265::encoder::{encode_all, Encoder, EncoderConfig};

let cfg = EncoderConfig { width: 640, height: 360, qp: 26, ..Default::default() };
let stream = encode_all(&cfg, &frames)?;            // frames: raw planar YUV bytes

// or stream one picture at a time
let mut enc = Encoder::new(cfg)?;
let mut out = Vec::new();
enc.encode_frame(&frame_bytes, Some(0), &mut out)?;
enc.finish(&mut out)?;
```

The encoder reconstructs each CU through the decoder's own intra-prediction,
dequantisation and inverse-transform code, so its reconstruction matches what a
decoder will produce and PSNR tracks the real output. On the 128x96 `testsrc2`
fixture at QP 26 it produces about 41.6 dB PSNR in 2.5 KB per frame; a 1280x720
frame encodes in roughly 0.25 s in release mode on this machine. The encoding
API is deterministic: identical input and configuration produce identical
bytes, and streams have been verified with both this crate's decoder and
ffmpeg (`ffmpeg -i out.hevc -f null -`).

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
- Decoder parallelism: frame-level threading is in place (see
  [Multithreading](#multithreading)); within a picture, tiles and wavefronts
  are parsed but still decoded sequentially.
- Encoder: inter (P/B) prediction, rate control and multi-threaded picture
  encoding, on top of the all-intra encoder.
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
