# Encoder module — interfaces and implementation notes

All files here live in the same crate as the decoder, so `crate::tables`,
`crate::intra`, `crate::itx`, `crate::cabac` etc. are directly usable.
`#![forbid(unsafe_code)]`. Public entry points are in `mod.rs`
(`EncoderConfig`, `Encoder`, `encode_all`); the rest of this file records the
private contracts between the encoder files.

Shared types (already defined in `mod.rs`, do not redefine):
- `pub(crate) struct EncoderHeaders { width: usize, height: usize, coded_width: usize, coded_height: usize, chroma_format_idc: u8, bit_depth_luma: u8, bit_depth_chroma: u8, qp: i32, fps_num: u32, fps_den: u32 }`
  - `coded_width`/`coded_height` are `width`/`height` rounded up to multiples of 8. SPS codes the CODED size; conformance window crops back to `width`/`height` (SubWidthC/SubHeightC units; 4:2:0 requires even w/h). Plane buffers passed to picture.rs are coded size; edge-replicated padding is already filled by mod.rs. picture.rs encodes the coded picture.

## bitwriter.rs + headers.rs (owner: enc-headers)
```rust
pub(crate) struct BitWriter { ... }
impl BitWriter {
    pub fn new() -> Self;
    pub fn write_bit(&mut self, b: u32);
    pub fn write_bits(&mut self, n: u32, v: u32); // n <= 32, MSB first
    pub fn write_ue(&mut self, v: u32);
    pub fn write_se(&mut self, v: i32);
    pub fn byte_alignment(&mut self); // HEVC byte_alignment(): 1 then zero bits to byte
    pub fn rbsp_trailing_bits(&mut self); // cabac_zero / trailing: 1 then zeros
    pub fn into_bytes(self) -> Vec<u8>; // may pad final byte with zeros? document
}
```
`headers.rs`:
```rust
pub(crate) fn vps_nal(h: &EncoderHeaders) -> Vec<u8>;   // full NAL: 2-byte header + escaped payload, NO start code
pub(crate) fn sps_nal(h: &EncoderHeaders) -> Vec<u8>;
pub(crate) fn pps_nal(h: &EncoderHeaders) -> Vec<u8>;
pub(crate) fn idr_slice_header(h: &EncoderHeaders, poc: u32) -> Vec<u8>; // byte-aligned slice header RBSP bytes (CABAC starts at next byte)
```
Encoder bitstream assumptions (must match picture.rs / residual_enc.rs):
- NAL types: VPS=32, SPS=33, PPS=34, IDR_W_RADL=19 (or IDR_N_LP=20), layer 0, temporal_id_plus1=1.
- CTU size = 32 (`log2_min_cb=3`, `log2_diff_max_min_cb=2`), min CU 8, max CU 32.
- Transform: min TB 4, max TB 32, `max_transform_hierarchy_depth_intra=0`, inter=0. Picture encoder always uses one luma TU per CU (size = CU size, 8/16/32) and one chroma TU (size = CU/2 for 4:2:0; CU size for 4:4:4).
- Disable everything that complicates residual syntax: `sao_enabled=false`, `sign_data_hiding_enabled=false`, `transform_skip_enabled=false`, `cu_qp_delta_enabled=false`, `amp_enabled=false`, `pcm_enabled=false`, `transquant_bypass_enabled=false`, `scaling_list_enabled=false`, `tiles_enabled=false`, `entropy_coding_sync_enabled=false`, `dependent_slice_segments_enabled=false`, `output_flag_present=false`, `weighted_pred=false`, `weighted_bipred=false`, `constrained_intra_pred=false`, `strong_intra_smoothing_enabled=true`, `temporal_mvp_enabled=false`, `long_term_ref_pics_present=false`, `cabac_init_present=false`, `deblocking_filter_control_present_flag = true`, slice `deblocking_filter_disabled_flag = 1` (or PPS disabled=1 with control absent; decoder must see deblocking_filter_disabled true), `loop_filter_across_slices_enabled=false`.
- Slice: IDR, first_slice_segment_in_pic_flag=1, no_output_of_prior_pics_flag=0, pps_id=0, slice_type=I(2), no POC LSB for IDR, slice_qp_delta such that SliceQpY = headers.qp. Set PPS init_qp_minus26 = 0 so slice_qp_delta = qp? Either way document. No SAO flags (sao disabled), no deblocking offsets if slice deblocking disabled flag coded; check decoder parse_slice_header exactly.
- SPS/PPS must parse cleanly through `crate::ps::parse_sps` / `parse_pps` and slice header through `crate::slice::parse_slice_header`, and the resulting fields must satisfy the above. Write tests in headers.rs that round-trip through the decoder's parsers (use `crate::nal::unescape`, `crate::bits::BitReader`, etc.).
- `EncoderHeaders::chroma_format_idc` ∈ {0,1,3}; bit depths 8/10/12 with chroma == luma; width/height arbitrary (not necessarily multiples of 8/32); `pic_size_in_ctbs` covers ceil.

## cabac_enc.rs (owner: enc-cabac)
```rust
pub(crate) struct CabacEncoder { pub ctx: crate::cabac::Contexts }
impl CabacEncoder {
    pub fn new(ctx: crate::cabac::Contexts) -> Self;
    pub fn bin(&mut self, ctx_idx: usize, bin: u8);   // context-coded decision, updates ctx state
    pub fn bypass(&mut self, bin: u8);
    pub fn bypass_bits(&mut self, n: u32, value: u32); // n<=32, MSB first
    pub fn terminate(&mut self); // encode terminate bin = 1 (last CTU)
    pub fn terminate_zero(&mut self); // encode terminate bin = 0 (between CTUs)
    pub fn finish(self) -> Vec<u8>; // flush arithmetic coder, return RBSP bytes from CABAC start
}
```
Context state encoding is `state = pStateIdx*2 + valMps` and tables are `crate::cabac::{RANGE_LPS, STATE_TRANS, Contexts}`; `Contexts::init(0, qp)` for an I slice. Tests must encode random sequences of context/bypass bins and decode them with `crate::cabac::Cabac` (same initial contexts) checking exact equality, including terminate/finish. Remember decoder's `terminate()` must read true after your termination. No unsafe.

## residual_enc.rs (owner: enc-residual)
```rust
pub(crate) trait BinSink { fn bin(&mut self, ctx_idx: usize, bin: u8); fn bypass(&mut self, bin: u8); fn bypass_bits(&mut self, n: u32, value: u32); }
pub(crate) fn encode_residual_block<S: BinSink>(sink: &mut S, levels: &[i32], log2: usize, c_idx: usize, pred_mode_intra: u8, chroma_format_idc: u8);
```
`levels` is raster-order `n*n` quantized levels (`n = 1<<log2`), at least one non-zero (caller checks). `c_idx`: 0 luma, 1 Cb, 2 Cr. Mirror the decoder's `SliceDecoder::residual_block` for the main-profile path: no transform skip, no transquant bypass, no REXT, `sign_data_hiding=false`, no cu_qp_delta. Must emit: last_sig_coeff prefix/suffix, scan (including scan_idx selection based on mode/log2/c_idx), csbf, sig_coeff_flag, greater1, greater2, sign, abs_level_remaining with exact context derivation and Rice adaptation. `pred_mode_intra` is the component's intra mode (used for scan_idx; for chroma pass the chroma mode, for luma the luma mode). `chroma_format_idc` enables mode-based 8x8 scan selection for 4:4:4 chroma, matching the decoder's `R && cat == 3` rule. Read decoder lines ~593-1090 in `ctu/residual.rs` and `tables::scan_set`. Add unit tests for helpers (last-sig prefix/suffix inverse, coeff_remaining binarization).

## picture.rs (owner: enc-ctu)
```rust
pub(crate) fn encode_idr_picture(h: &EncoderHeaders, src: &[Plane; 3], recon: &mut [Plane; 3]) -> crate::Result<Vec<u8>>;
```
Returns complete NAL unit bytes: 2-byte NAL header (type 19, layer 0, tid+1=1) + escaped payload, no start code. Payload = `headers::idr_slice_header(h, 0)` bytes + CABAC bytes from `CabacEncoder::finish()`.
Algorithm as implemented:
- All-intra IDR, single slice, CTU 32 (`log2_min_cb=3`, `log2_diff_max_min_cb=2`), quadtree 32→16→8, single partition 2Nx2N per CU. A full node (`x+size<=coded_w && y+size<=coded_h`) decides split with `want_split`: split when the block contains a strong local edge (`max |adjacent difference| > 12 + qp/2`) or high mean activity; this keeps smooth regions in 32x32/16x16 CUs while detailed blocks fall to 8x8. Blocks crossing the coded picture edge split by inference (no split flag bit). `split_cu_flag` uses `CTX_SPLIT_CU + cond_l + cond_a` where `cond_*` is neighbour available and `ct_depth > depth` (depth map filled at leaves).
- Intra prediction reuses `crate::intra::{RefSamples, predict}` on the reconstructed planes. Reference availability follows the decoder's z-scan order (at 4x4 granularity): left/top are always earlier when present, while above-right at a CTU's right edge and below-left are unavailable; the five availability groups are gathered exactly as the decoder does, with `substitute` filling unavailable spans. Because `predict` filters refs in place, every mode trial re-gathers refs.
- Luma mode: SAD pre-selection over all 35 modes at 8x8 (19 representative modes at 16/32), then full residual RDO on the best 4: quantise, reconstruct, cost `sse + lambda * (4 + sum |levels|)`, `lambda = 0.3 * 2^((qp-12)/3)`. Chroma tries all 5 signalled choices (DM, planar, DC, H, V mapped with the decoder's mode-34 rule) with the same RDO.
- Forward transform uses `T[k][j] = DCT32[k*(32/n)][j]` and exact row norms `norm_k = sum_j T[k][j]^2`: `F = T r T^T`, `c[u][v] = round(F[u][v] * 2^(log2n+18) / (scale * norm_u * norm_v))`, `scale = LEVEL_SCALE[qdp%6] << (qdp/6)`, clamped to i16. This is the exact inverse of `itx::dequant` + `itx::inverse_transform` for the decoder's shifts, up to integer rounding. Luma `qdp = qp + 6*(bd-8)`; chroma `qdp = chroma_qp(qp, chroma_format_idc) + 6*(bd-8)`.
- Syntax mirrors `coding_quadtree`/`coding_unit`/`parse_intra_modes`/`transform_tree`: part_mode bin only at 8x8 (=1 for 2Nx2N), MPM derivation mirrors decoder `mpm_candidates` (above restricted to same CTU row), chroma `intra_chroma_pred_mode`, per-CU transform tree depth 0 has no split flag (`max_trafo_depth=0`), chroma cbf flags then luma cbf, residual blocks only when nonzero. After each CTU except the last, `cabac.terminate_zero()` encodes `end_of_slice_segment_flag = 0`; after the last CTU `terminate()` encodes it as 1, then `finish()`. (The decoder calls `cab.terminate()` after every CTU.)
- Chroma residual/recon block coords: 4:2:0 `log2c=log2-1`, 4:4:4 `log2c=log2`, 4:0:0 none. `recon` planes hold the coded-size reconstruction and become intra references for later blocks.
- NAL: `[0x26, 0x01]` (IDR_W_RADL, layer 0, tid+1=1) + escaped `idr_slice_header(h, 0)` + CABAC bytes. `mod.rs` prepends `[0,0,0,1]` for each of VPS, SPS, PPS once at the start of the stream.

Tests: `cargo test -p rusty_h265 --test encoder --release` (formats, odd/non-multiple-of-8 dims, high bit depth, QP rate/distortion, determinism, CLI spellings, ffmpeg decode), `cargo test -p rusty_h265 --lib encoder --release` (CABAC, residual, headers, bitwriter unit tests). A 720p frame encodes in ~0.25 s release on an M3 Max.
