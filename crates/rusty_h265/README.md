# rusty_h265

[![Remade With Rust](https://img.shields.io/badge/Remade%20With-Rust-000?logo=rust&logoColor=fff)](https://github.com/remade-with-rust)
[![By Mata Network](https://img.shields.io/badge/by-Mata%20Network-5b2be0)](https://www.mata.network)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/LICENSE)

A pure-Rust **HEVC / H.265 video codec** — a complete decoder plus an
encoder with all-intra and inter (P/B) coding, rate control and threaded
encoding — no C, no FFI, no build scripts, zero dependencies,
`#![forbid(unsafe_code)]`, Apache-2.0. Written from ITU-T H.265 with the JCT-VC
HM reference decoder (BSD-3) as the transcribable source, and gated on the
**JCT-VC HEVC_v1 conformance suite** (147 streams, published YUV md5 + the
decoded-picture-hash SEI of every picture).

Scope: **Main, Main 10, Main Still Picture and the format range
extensions** — 4:0:0, 4:2:0, 4:2:2 and 4:4:4 at 8, 10 and 12 bit — with
every version-1 tool: CABAC, all intra modes, merge/AMVP/TMVP, weighted
prediction, PCM, lossless, transform skip, scaling lists, sign data hiding,
deblocking, SAO, slices, dependent slice segments, tiles and wavefront
parallel processing; and the range-extension tools: transform-skip rotation
and context, implicit/explicit RDPCM, cross-component prediction, persistent
Rice adaptation, large transform skip, chroma QP offset lists,
high-precision offsets, intra smoothing disabled and the SAO offset scale.
Gated on the JCT-VC RExt conformance streams as well. Bit depths above 12
(`extended_precision_processing_flag`), `cabac_bypass_alignment_enabled_flag`,
separate colour planes, screen content coding and the layered profiles are
refused with a named `Error::Unsupported`.

## Decoding

The API mirrors FFmpeg's send/receive convention: push NAL units (or whole
Annex-B chunks) in, pull frames out in output order; `Error::Again` means
"feed more input".

```rust
use rusty_h265::{Decoder, Error};

fn decode(annexb: &[u8]) -> Result<(), Error> {
    let mut dec = Decoder::new();
    dec.push_annexb(annexb, None)?;   // any number of NAL units, e.g. one access unit
    dec.flush();                      // end of stream
    while let Ok(frame) = dec.next_frame() {
        // frame.picture.planes[0..3] are Y/Cb/Cr u16 planes at the coded size;
        // frame.width / frame.height and picture.crop give the display window.
        println!("{}x{} poc {} {}-bit", frame.width, frame.height, frame.poc, frame.bit_depth());
    }
    Ok(())
}
```

`Decoder::verify_sei = true` checks every decoded picture against its
decoded-picture-hash SEI (MD5 / CRC / checksum) and counts mismatches in
`Decoder::stats` — the decoder carries its own conformance gate.

The `rusty_h265` binary is the conformance-harness front end:
`rusty_h265 <in.bit> <out.yuv> [--verify-sei]` writes the cropped pictures as
planar 4:2:0, or luma only for 4:0:0 (`u8`, or `u16` little-endian above 8
bits), in output order. Add `--threads N` (or `--threads auto`, or
`RH265_THREADS=N`) for parallel decoding; the library equivalent is
`Decoder::with_threads(n)`. Threaded output is bit-exact with the sequential
decoder. Parallelism works both **across frames** (independent pictures and B
pictures overlap as soon as references are ready) and **within a picture**:
streams using WPP (`entropy_coding_sync_enabled_flag`) and/or tiles are split
into their independent CABAC substreams and decoded on helper threads, with
boundary data published per CTB and merged in raster order before the in-loop
filters. Damaged streams fall back to sequential per slice. On 720p generated
`testsrc2` clips, WPP intra drops from 239 ms to 61 ms at 4 threads and 49 ms
at 8 threads, and 2x2/4x4 tile intra or tiles+WPP from ~234–252 ms to 36–40 ms
at 8 threads (bit-exact). Range-extension (4:2:2/4:4:4), later slice segments
and dependent slices currently stay sequential within a picture; inter slices
use at most four participants.

## Encoding

A pure-Rust HEVC encoder lives in `rusty_h265::encoder`:

```rust
use rusty_h265::encoder::{encode_all, EncoderConfig};

let mut cfg = EncoderConfig { width: 640, height: 360, qp: 26, ..Default::default() };
cfg.intra_period = 30;     // 1 = all-intra (default); >1 = IDR + P/B GOPs
cfg.b_frames = 2;          // B pictures between anchors (needs intra_period >= b+2)
cfg.refs = 2;              // references per list, 1..=4 (default 1)
cfg.tiles = 2;             // 2x2 tile grid, one slice NAL per tile (default 1 = off)
cfg.bitrate_kbps = 2500;   // 0 = constant QP; >0 = rate control (two_pass/cbr)
cfg.threads = 8;           // tiles, all-intra frames and B pictures in parallel
let hevc_annexb = encode_all(&cfg, &frames)?; // frames: raw planar YUV buffers
```

Each picture is one slice (or one independent slice segment per tile with
`tiles > 1`) with 32x32 CTUs, an adaptive 8/16/32 CU quadtree, 2Nx2N
prediction, DCT up to 32x32 and CABAC residual coding. Intra CUs try all 35
luma / 5 chroma modes; P/B slices add merge and AMVP candidates, quarter-luma
sub-pel motion compensation, up to four references per list, explicit weighted
prediction, temporal MVP, uni- and bi-predictive B CUs and skip mode. In-loop
deblocking and sample-adaptive offset (SAO) are wired to the decoder's exact
filter kernels; SAO parameters are selected per CTU against the source in a
first pass and coded in a second pass. Rate control supports feedback ABR,
two-pass ABR and CBR/VBV. Supported inputs are 4:0:0, 4:2:0, 4:2:2 and 4:4:4
at 8, 10 and 12 bits. Non-multiple-of-8 sizes are edge-padded and cropped
through the SPS conformance window; 4:2:0 requires even width/height and 4:2:2
an even width.

Defaults: `weighted_pred`, `temporal_mvp`, `loop_filter` and `sao` are on;
`refs = 1`, `tiles = 1`, `threads = 1`, `intra_period = 1`, `b_frames = 0`,
`bitrate_kbps = 0`, `two_pass = cbr = false`. `Encoder` streams frames with
`encode_frame` / `finish`: with all-intra single-threaded constant-QP each IDR
is emitted immediately; inter configurations buffer frames per GOP and emit at
GOP boundaries/finish, threaded all-intra flushes in batches, and ABR flushes
per picture. Output is deterministic and bit-identical for every `threads`
value at a fixed tile grid. From the shell:

```sh
cargo run --release --bin rusty_h265_enc -- in.yuv out.hevc --width 640 --height 360 --qp 26
cargo run --release --bin rusty_h265_enc -- in.yuv out.hevc --width 640 --height 360 \
    --qp 26 --intra-period 30 --b-frames 2 --tiles 4 --threads 8
cargo run --release --bin rusty_h265_enc -- in.yuv out.hevc --width 640 --height 360 \
    --qp 38 --intra-period 30 --b-frames 2 --bitrate 2500 --two-pass --cbr --threads 8
# same encoder through the main binary:
cargo run --release --bin rusty_h265 -- encode in.yuv out.hevc --width=640 --height=360 --qp=26
```

`--input-format` selects `yuv420p` (default), `yuv420p10le`, `yuv420p12le`,
`yuv422p`, `yuv422p10le`, `yuv422p12le`, `yuv444p`, `yuv444p10le`,
`yuv444p12le`, `gray`, `gray10le` or `gray12le`; `--weights/--no-weights`,
`--tmvp/--no-tmvp`, `--loop-filter/--no-loop-filter` and `--sao/--no-sao` toggle
the on-by-default tools, `--refs 1..=4` selects references per list and
`--tiles 1..=4` an N x N grid. Output has been validated with this crate's
decoder and with ffmpeg, including 4:2:2, tiled, B-frame and 10/12-bit
streams. The encoder's reconstruction is bit-identical to the decoder's output
for I/P/B sequences across formats, bit depths, tile grids and filter settings.

Encoder limitations: tiles are uniform N x N grids of independent slice
segments (slightly lower compression than one slice; loop filtering across
tile/slice boundaries is enabled); SAO runs the picture coding pass twice;
two-pass rate control buffers the sequence; the CBR/VBV controller is
model-based rather than strict VBV; mode/partition search is heuristic rather
than full RDO (no transform skip, PCM or encoder-side long-term references);
P-only chains stay sequential and B-picture threading is disabled when rate
control is on. On the 1280x720 30-frame `testsrc2` clip at QP 26 with the new
defaults (M3 Max): all-intra 1 thread 1,029,438 B / 49.69 dB / 18.3 s, 8
threads 2.69 s, 4x4 tiles 8 threads 1.79 s; P-only 773,743 B / 50.13 dB /
33.7 s; B(2) 805,604 B / 50.08 dB / 41.5 s (4x4 tiles + 8 threads 5.17 s).
Disabling deblocking/SAO restores the earlier ~9 s single-thread all-intra
speed. Against stock x265 4.1 preset medium on the same clip, x265 is 3.5x
faster all-intra and 31-35x faster P/B single-threaded at equal PSNR, with
12-17% smaller files; at equal bitrate its PSNR lead is +1.6 to +3.2 dB. See
the root README for the full comparison tables and methodology.

## Performance

Single-thread decode against FFmpeg 8.1.2's native `hevc` decoder
(`-threads 1`). Both arms pinned to one core at High priority, timed by their
own self-reported decode time, ABBA-interleaved, 15 pairs per stream, on an
i7-14650HX. Ours is built as it ships: rusty_alloc, AVX2 kernels by runtime
dispatch, everything else for the portable x86-64 baseline.

| stream | FFmpeg 1T | rusty_h265 | × FFmpeg | paired verdict |
|---|---:|---:|---:|---|
| x265-encoded 20 s 720p30 clip | 1,199 ms | 1,461 ms | **0.82×** | 0/15, z = −3.87 |
| JCT-VC 720p, 60 frames | 150 ms | 172 ms | **0.86×** | 0/15, z = −3.87 |
| all-intra 720p (`ipred_x24`) | 1,759 ms | 2,159 ms | **0.82×** | 0/15, z = −3.87 |

FFmpeg measured against itself reads 0.95×, so differences inside ~5% are
noise. On the JCT-VC streams the picture is wider: weighted prediction runs
**1.37× faster** than FFmpeg (20/21 pairs, z = +4.15), and deblocking-heavy and
10-bit content are at parity.

### What changed since 0.6

An instruction-count campaign, measured with callgrind on a deterministic
count rather than a clock, cut **34.0%** of the instructions on the x265 clip
and **36.7%** on all-intra content. Every step was gated bit-exact on all 147
JCT-VC conformance streams and every decoded-picture-hash SEI. The wall clock
agrees, against the 0.6 decoder on the same harness (11/11 pairs each, z = 3.32):

| stream | 0.6 | this release | speed-up |
|---|---:|---:|---:|
| x265-encoded 20 s 720p30 clip | 2,122 ms | 1,539 ms | **1.37×** |
| JCT-VC 720p, 60 frames | 260 ms | 186 ms | **1.39×** |
| all-intra 720p (`ipred_x24`) | 3,244 ms | 2,169 ms | **1.50×** |

- **SAO** runs one whole-CTB kernel when all eight neighbours are usable, instead of a per-sample border ring.
- **Inverse transform** runs one block kernel per size with both passes inside the SIMD boundary, and dequantization happens at the coefficient write.
- **Deblocking strength** is written at parse time by the CU, PU and TU that own each edge; the frame-wide edge scans are gone.
- **Deblocking** skips eight zero strengths at a time and computes its decisions inside the kernel.
- **Intra reference gathering** answers availability once per block and copies spans, not samples.
- **Motion compensation** folds the uni/bi output stage into the last interpolation pass.
- **Per-4x4 metadata** lives in one packed record, filled once per coding unit, instead of six maps.

### Apple Silicon (aarch64)

The aarch64 path has NEON kernels for the inverse transform and deblocking, a
NEON motion-compensation path with fused output and tap folding, tightened
CABAC/residual parsing and parallel decoding across frames and inside a
picture (WPP rows and tiles). On an Apple M3 Max the 720p 300-frame x265 clip
went from ~780 ms on the baseline tree to ~553–581 ms single-threaded (MD5
unchanged); with `--threads 4` it decodes in ~309–319 ms. All-intra 720p scales
near-linearly: ~495 ms on one thread, ~68 ms on eight (~7.2x). P-only chains
are serial and show no regression. On generated 1280x720 testsrc2 clips,
within-picture WPP/tile scheduling takes WPP intra from 239 ms (1 thread) to
61 ms (4 threads) / 49 ms (8 threads), and 2x2 or 4x4 tiles / tiles+WPP intra
from ~234–252 ms to 36–40 ms on 8 threads, all bit-identical to sequential.

## A faster build for modern CPUs

The SIMD kernels already run AVX2 wherever the CPU allows -- they carry
`#[target_feature]` and are selected at runtime. Everything **else**, roughly
87% of decode time (entropy coding, syntax, per-block bookkeeping), compiles for
the portable x86-64 baseline (SSE2), because the library has to build anywhere.
Building for `x86-64-v3` lets that majority use AVX2, BMI2 and sixteen `ymm`
registers as well:

```sh
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release
```

Measured **1.066x**, bit-identical output, on both an x265-encoded 20-second
720p30 clip (12/15, z = 2.32) and a JCT-VC conformance stream (14/15, z = 3.36).
`x86-64-v3` needs AVX2 + BMI1/2 + FMA -- Haswell (2013) and later -- and will
`SIGILL` on older hardware, so build it as a separate artifact from your portable
one. CI gates the bit-exactness on every push.

## Conformance

`cargo test -p rusty_h265 --release` runs the unit tests and, when
`hevc-vectors/` is present (fetched by `scripts/fetch-hevc-vectors.sh`), the
corpus gates. The full md5 verdict comes from the decoder-agnostic harness in
`tools/hevc/` (see its README for the standing table and the method).

## Sources and clean-room line

- ITU-T H.265 (the specification) and the HM reference software (BSD-3):
  the only sources code was transcribed from. `tools/hevc/hm-oracle.patch`
  is the instrumentation used to diff boundary strengths and filter
  decisions against HM during bring-up.
- FFmpeg's `hevc` decoder, libde265 and hpvcd were used only as black-box
  output oracles; no LGPL source was opened.

## Security

Audited as critical-path code (it decodes untrusted bitstreams): see the
[threat model](https://github.com/Remade-With-Rust/rusty_h265/blob/main/docs/threat-model.md), the
[hardening audit](https://github.com/Remade-With-Rust/rusty_h265/blob/main/crates/rusty_h265/docs/plans/use-protection-please.md)
and [SECURITY.md](https://github.com/Remade-With-Rust/rusty_h265/blob/main/SECURITY.md) for private vulnerability reports. When
decoding untrusted input, lower `Decoder::max_luma_samples` to the largest
picture you accept (default: the level 6.2 maximum, 35,651,584 luma samples).

## License

Apache-2.0. HEVC is subject to patents held by many parties; this crate
implements the standard and makes no licensing representation.

---

<!-- HARDENING-TABLE:BEGIN generated by use-protection-please — edit docs/plans/use-protection-please.md, not this block -->
## Hardening status

**Tier** critical-path · **Audited** 2026-12-04 (deep) · **v1.0.0 gates** 14/16 · [Full checklist](https://github.com/Remade-With-Rust/rusty_h265/blob/main/crates/rusty_h265/docs/plans/use-protection-please.md)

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
