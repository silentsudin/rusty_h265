//! VPS / SPS / PPS and slice-header writers for the HEVC encoder (I/P/B).
//!
//! The syntax follows ITU-T H.265 §7.3.2.1 (VPS), §7.3.2.2 (SPS), §7.3.2.3
//! (PPS), §7.3.3 (`profile_tier_level`), Annex E (VUI) and §7.3.6.1 (slice
//! segment header), in the exact order the decoder parses it
//! (`crate::ps::{parse_vps, parse_sps, parse_pps}`,
//! `crate::slice::parse_slice_header`).
//!
//! Everything the picture encoder does not use is signalled off, so the
//! parameter sets describe exactly the stream `picture.rs` produces:
//!
//! * CTU 32, min CU 8, max CU 32; min TB 4, max TB 32; no transform hierarchy
//!   (`max_transform_hierarchy_depth_intra/inter = 0`).
//! * SAO, sign data hiding, transform skip, `cu_qp_delta`, AMP, PCM, transquant
//!   bypass, scaling lists, tiles, WPP, dependent slices, output flag, weighted
//!   prediction, constrained intra, temporal MVP, long-term references and
//!   `cabac_init` off; strong intra smoothing on.
//! * PPS deblocking control is present and overridable with the PPS default
//!   enabled; the IDR slice overrides it with
//!   `deblocking_filter_disabled_flag = 1`. Loop filtering across slices is off.
//! * `init_qp_minus26 = 0`, so the slice writes `slice_qp_delta = qp - 26` and
//!   the decoder derives `SliceQpY == EncoderHeaders::qp`.
//!
//! Geometry: HEVC requires `pic_width/height_in_luma_samples` to be multiples
//! of `MinCbSizeY` (8 here), so the SPS codes [`EncoderHeaders::coded_width`] /
//! [`EncoderHeaders::coded_height`] and a conformance window crops the output
//! back to `width` × `height` when those are not multiples of 8. A 4:2:0
//! conformance window is signalled in chroma samples, so 4:2:0 output
//! dimensions must be even (`EncoderConfig::validate` rejects odd ones);
//! 4:4:4 and 4:0:0 crop in one-sample steps and support any size.
//!
//! The parameter-set writers return complete NAL units (2-byte NAL header +
//! emulation-prevention-escaped payload, no start code). The slice header is
//! returned as byte-aligned RBSP bytes: `picture.rs` prepends the IDR NAL
//! header (`[0x26, 0x01]`: `IDR_W_RADL`, layer 0, temporal id 0), appends the
//! CABAC bytes and escapes the concatenated payload.

use super::bitwriter::BitWriter;
use super::EncoderHeaders;
use crate::nal::escape_into;
use crate::ps::{PROFILE_MAIN, PROFILE_MAIN10, PROFILE_REXT};

/// Wraps one RBSP payload in a 2-byte NAL header (layer 0,
/// `nuh_temporal_id_plus1 = 1`) and emulation-prevention escaping.
fn nal_unit(nal_type: u8, rbsp: &[u8]) -> Vec<u8> {
    debug_assert!(nal_type < 64, "NAL unit type is 6 bits");
    let mut out = Vec::with_capacity(rbsp.len() + 4);
    // forbidden_zero_bit(1) = 0 | nal_unit_type(6) | nuh_layer_id high bit = 0.
    out.push((nal_type & 0x3f) << 1);
    // nuh_layer_id low 5 bits = 0 | nuh_temporal_id_plus1(3) = 1.
    out.push(0x01);
    escape_into(rbsp, &mut out);
    out
}

/// Profile to signal: Main for 8-bit 4:2:0, Main 10 for 10-bit 4:2:0, and the
/// format range extensions (profile idc 4) for every other supported
/// combination (4:4:4, 4:0:0, or 12-bit).
fn profile_for(h: &EncoderHeaders) -> u8 {
    match (h.chroma_format_idc, h.bit_depth_luma) {
        (1, 8) => PROFILE_MAIN,
        (1, 10) => PROFILE_MAIN10,
        _ => PROFILE_REXT,
    }
}

/// `general_level_idc` to signal: level 4.1 up to 1080p-sized pictures, 5.1 up
/// to 4K, 6.2 above (2160p is 8.3 M luma samples; 6.2 is the decoder's upper
/// bound). The level is chosen for the picture size only.
fn level_for(w: usize, h: usize) -> u8 {
    let luma = w.saturating_mul(h);
    if luma <= 2_228_224 {
        123 // level 4.1
    } else if luma <= 8_912_896 {
        153 // level 5.1
    } else {
        186 // level 6.2
    }
}

/// Largest DPB picture count (`MaxDpbSize`, §A.4.2) allowed at the level
/// [`level_for`] signals for this coded picture size.
///
/// For every level this encoder uses, `MaxDpbPicBuf` is 6: pictures at most a
/// quarter of `MaxLumaPs` may fill 16 DPB slots, at most half may fill 12, and
/// larger pictures only 6.
pub(crate) fn max_dpb_size(w: usize, h: usize) -> u32 {
    let luma = w.saturating_mul(h);
    let max_luma_ps = if luma <= 2_228_224 {
        2_228_224usize
    } else if luma <= 8_912_896 {
        8_912_896
    } else {
        35_651_584
    };
    let factor = if luma <= max_luma_ps / 4 {
        4
    } else if luma <= max_luma_ps / 2 {
        2
    } else {
        1
    };
    (factor * 6).min(16)
}

/// `SubWidthC`, `SubHeightC` for the supported chroma formats (Table 6-1).
fn sub_sampling(h: &EncoderHeaders) -> (usize, usize) {
    match h.chroma_format_idc {
        1 => (2, 2),
        2 => (2, 1),
        _ => (1, 1),
    }
}

/// Conformance-window offsets `[left, right, top, bottom]` in units of
/// `SubWidthC` / `SubHeightC` that crop the coded picture back to `width` ×
/// `height`. All cropping is on the right and bottom edges.
fn conf_win(h: &EncoderHeaders) -> [u32; 4] {
    let (sw, sh) = sub_sampling(h);
    debug_assert!(h.coded_width >= h.width && h.coded_height >= h.height);
    debug_assert_eq!(h.coded_width % 8, 0, "coded width must be a multiple of MinCbSizeY");
    debug_assert_eq!(h.coded_height % 8, 0, "coded height must be a multiple of MinCbSizeY");
    // `EncoderConfig::validate` keeps 4:2:0/4:2:2 output width (and 4:2:0
    // height) even so this is exact; the round-down is only a safety net for a
    // header built around validate().
    let out_w = h.width - h.width % sw;
    let out_h = h.height - h.height % sh;
    let right = (h.coded_width - out_w) / sw;
    let bottom = (h.coded_height - out_h) / sh;
    [0, right as u32, 0, bottom as u32]
}

/// `profile_tier_level(profilePresentFlag = 1, maxNumSubLayersMinus1 = 0)`
/// (§7.3.3). The SPS and VPS must carry the same PTL; both call this.
///
/// The 44 flag bits after the four source flags are the profile's constraint
/// flags plus reserved zero bits and `general_inbld_flag`:
/// * Main / Main 10: all zero (reserved, `one_picture_only = 0`, inbld = 0).
/// * `RExt` (profile idc 4): the 9 general constraints describe the bit depth,
///   chroma format and all-intra nature of the stream, then 34 reserved zero
///   bits and `general_inbld_flag = 0`.
fn write_ptl(w: &mut BitWriter, h: &EncoderHeaders) {
    let profile_idc = profile_for(h);
    w.write_bits(2, 0); // general_profile_space = 0
    w.write_bit(0); // general_tier_flag = 0 (Main tier)
    w.write_bits(5, u32::from(profile_idc));
    // general_profile_compatibility_flag[profile_idc] = 1.
    w.write_bits(32, 1u32 << (31 - profile_idc));
    w.write_bit(1); // general_progressive_source_flag
    w.write_bit(0); // general_interlaced_source_flag
    w.write_bit(0); // general_non_packed_constraint_flag
    w.write_bit(1); // general_frame_only_constraint_flag
    if profile_idc == PROFILE_REXT {
        let bd = h.bit_depth_luma;
        let cf = h.chroma_format_idc;
        w.write_bit(u32::from(bd <= 12)); // general_max_12bit_constraint_flag
        w.write_bit(u32::from(bd <= 10)); // general_max_10bit_constraint_flag
        w.write_bit(u32::from(bd <= 8)); // general_max_8bit_constraint_flag
        w.write_bit(u32::from(cf <= 2)); // general_max_422chroma_constraint_flag
        w.write_bit(u32::from(cf <= 1)); // general_max_420chroma_constraint_flag
        w.write_bit(u32::from(cf == 0)); // general_max_monochrome_constraint_flag
        w.write_bit(u32::from(!h.inter_coding)); // general_intra_constraint_flag (0: inter pictures allowed)
        w.write_bit(0); // general_one_picture_only_constraint_flag (multi-frame allowed)
        w.write_bit(1); // general_lower_bit_rate_constraint_flag
                        // general_reserved_zero_34bits + general_inbld_flag = 35 zero bits.
        w.write_bits(32, 0);
        w.write_bits(3, 0);
    } else {
        // Main / Main 10: general_reserved_zero_* + one_picture_only(0) +
        // general_inbld_flag(0): 44 zero bits.
        w.write_bits(32, 0);
        w.write_bits(12, 0);
    }
    w.write_bits(8, u32::from(level_for(h.coded_width, h.coded_height)));
}

/// `vui_parameters()` (§E.2.1), carrying only the timing information
/// (`time_scale / num_units_in_tick = fps_num / fps_den`); every optional
/// block is signalled absent.
fn write_vui(w: &mut BitWriter, h: &EncoderHeaders) {
    w.write_bit(0); // aspect_ratio_info_present_flag
    w.write_bit(0); // overscan_info_present_flag
    w.write_bit(0); // video_signal_type_present_flag
    w.write_bit(0); // chroma_loc_info_present_flag
    w.write_bit(0); // neutral_chroma_indication_flag
    w.write_bit(0); // field_seq_flag
    w.write_bit(0); // frame_field_info_present_flag
    w.write_bit(0); // default_display_window_flag
    w.write_bit(1); // vui_timing_info_present_flag
    w.write_bits(32, h.fps_den); // vui_num_units_in_tick
    w.write_bits(32, h.fps_num); // vui_time_scale
    w.write_bit(0); // vui_poc_proportional_to_timing_flag
    w.write_bit(0); // vui_hrd_parameters_present_flag
    w.write_bit(0); // bitstream_restriction_flag
}

/// VPS RBSP (§7.3.2.1): one layer, one sub-layer, same PTL and timing as SPS.
fn write_vps(h: &EncoderHeaders, w: &mut BitWriter) {
    w.write_bits(4, 0); // vps_video_parameter_set_id
    w.write_bit(1); // vps_base_layer_internal_flag
    w.write_bit(1); // vps_base_layer_available_flag
    w.write_bits(6, 0); // vps_max_layers_minus1
    w.write_bits(3, 0); // vps_max_sub_layers_minus1
    w.write_bit(1); // vps_temporal_id_nesting_flag
    w.write_bits(16, 0xffff); // vps_reserved_0xffff_16bits
    write_ptl(w, h);
    // vps_sub_layer_ordering_info_present_flag = 0: one entry for layer 0.
    w.write_bit(0);
    w.write_ue(h.max_dec_pic_buffering_minus1); // vps_max_dec_pic_buffering_minus1[0]
    w.write_ue(h.max_num_reorder_pics); // vps_max_num_reorder_pics[0]
    w.write_ue(0); // vps_max_latency_increase_plus1[0]
    w.write_bits(6, 0); // vps_max_layer_id
    w.write_ue(0); // vps_num_layer_sets_minus1
    w.write_bit(1); // vps_timing_info_present_flag
    w.write_bits(32, h.fps_den); // vps_num_units_in_tick
    w.write_bits(32, h.fps_num); // vps_time_scale
    w.write_bit(0); // vps_poc_proportional_to_timing_flag
    w.write_ue(0); // vps_num_hrd_parameters
    w.write_bit(0); // vps_extension_flag
    w.rbsp_trailing_bits();
}

/// VPS RBSP bytes (before the NAL header and escaping).
fn vps_rbsp(h: &EncoderHeaders) -> Vec<u8> {
    let mut w = BitWriter::new();
    write_vps(h, &mut w);
    w.into_bytes()
}

/// SPS RBSP (§7.3.2.2): all encoder tools, geometry and the conformance window.
fn write_sps(h: &EncoderHeaders, w: &mut BitWriter) {
    let crop = conf_win(h);
    w.write_bits(4, 0); // sps_video_parameter_set_id
    w.write_bits(3, 0); // sps_max_sub_layers_minus1
    w.write_bit(1); // sps_temporal_id_nesting_flag
    write_ptl(w, h);
    w.write_ue(0); // sps_seq_parameter_set_id
    w.write_ue(u32::from(h.chroma_format_idc));
    if h.chroma_format_idc == 3 {
        w.write_bit(0); // separate_colour_plane_flag
    }
    w.write_ue(h.coded_width as u32); // pic_width_in_luma_samples
    w.write_ue(h.coded_height as u32); // pic_height_in_luma_samples
    let has_crop = crop != [0; 4];
    w.write_bit(u32::from(has_crop)); // conformance_window_flag
    if has_crop {
        for o in crop {
            w.write_ue(o); // conf_win_left/right/top/bottom_offset
        }
    }
    w.write_ue(u32::from(h.bit_depth_luma - 8)); // bit_depth_luma_minus8
    w.write_ue(u32::from(h.bit_depth_chroma - 8)); // bit_depth_chroma_minus8
    w.write_ue(4); // log2_max_pic_order_cnt_lsb_minus4 => 8-bit POC LSB
                   // sps_sub_layer_ordering_info_present_flag = 0: one entry for layer 0.
    w.write_bit(0);
    w.write_ue(h.max_dec_pic_buffering_minus1); // sps_max_dec_pic_buffering_minus1[0]
    w.write_ue(h.max_num_reorder_pics); // sps_max_num_reorder_pics[0]
    w.write_ue(0); // sps_max_latency_increase_plus1[0]
    w.write_ue(0); // log2_min_luma_coding_block_size_minus3 => min CU 8
    w.write_ue(2); // log2_diff_max_min_luma_coding_block_size => max CU / CTU 32
    w.write_ue(0); // log2_min_luma_transform_block_size_minus2 => min TB 4
    w.write_ue(3); // log2_diff_max_min_luma_transform_block_size => max TB 32
    w.write_ue(0); // max_transform_hierarchy_depth_inter
    w.write_ue(0); // max_transform_hierarchy_depth_intra
    w.write_bit(0); // scaling_list_enabled_flag
    w.write_bit(0); // amp_enabled_flag
    w.write_bit(0); // sample_adaptive_offset_enabled_flag
    w.write_bit(0); // pcm_enabled_flag
    w.write_ue(0); // num_short_term_ref_pic_sets
    w.write_bit(0); // long_term_ref_pics_present_flag
    w.write_bit(0); // sps_temporal_mvp_enabled_flag
    w.write_bit(1); // strong_intra_smoothing_enabled_flag
    w.write_bit(1); // vui_parameters_present_flag
    write_vui(w, h);
    w.write_bit(0); // sps_extension_present_flag
    w.rbsp_trailing_bits();
}

/// SPS RBSP bytes (before the NAL header and escaping).
fn sps_rbsp(h: &EncoderHeaders) -> Vec<u8> {
    let mut w = BitWriter::new();
    write_sps(h, &mut w);
    w.into_bytes()
}

/// PPS RBSP (§7.3.2.3): all optional tools off; deblocking control present and
/// overridable, with the PPS default enabled so the slice can disable it.
fn write_pps(w: &mut BitWriter) {
    w.write_ue(0); // pps_pic_parameter_set_id
    w.write_ue(0); // pps_seq_parameter_set_id
    w.write_bit(0); // dependent_slice_segments_enabled_flag
    w.write_bit(0); // output_flag_present_flag
    w.write_bits(3, 0); // num_extra_slice_header_bits
    w.write_bit(0); // sign_data_hiding_enabled_flag
    w.write_bit(0); // cabac_init_present_flag
    w.write_ue(0); // num_ref_idx_l0_default_active_minus1
    w.write_ue(0); // num_ref_idx_l1_default_active_minus1
    w.write_se(0); // init_qp_minus26: pps.init_qp = 26
    w.write_bit(0); // constrained_intra_pred_flag
    w.write_bit(0); // transform_skip_enabled_flag
    w.write_bit(0); // cu_qp_delta_enabled_flag
    w.write_se(0); // pps_cb_qp_offset
    w.write_se(0); // pps_cr_qp_offset
    w.write_bit(0); // pps_slice_chroma_qp_offsets_present_flag
    w.write_bit(0); // weighted_pred_flag
    w.write_bit(0); // weighted_bipred_flag
    w.write_bit(0); // transquant_bypass_enabled_flag
    w.write_bit(0); // tiles_enabled_flag
    w.write_bit(0); // entropy_coding_sync_enabled_flag
    w.write_bit(0); // pps_loop_filter_across_slices_enabled_flag
    w.write_bit(1); // deblocking_filter_control_present_flag
    w.write_bit(1); // deblocking_filter_override_enabled_flag
    w.write_bit(0); // pps_deblocking_filter_disabled_flag (slice overrides to 1)
    w.write_se(0); // pps_beta_offset_div2
    w.write_se(0); // pps_tc_offset_div2
    w.write_bit(0); // pps_scaling_list_data_present_flag
    w.write_bit(0); // lists_modification_present_flag
    w.write_ue(0); // log2_parallel_merge_level_minus2 => 2
    w.write_bit(0); // slice_segment_header_extension_present_flag
    w.write_bit(0); // pps_extension_present_flag
    w.rbsp_trailing_bits();
}

/// PPS RBSP bytes (before the NAL header and escaping).
fn pps_rbsp() -> Vec<u8> {
    let mut w = BitWriter::new();
    write_pps(&mut w);
    w.into_bytes()
}

/// VPS NAL unit for the encoder settings: 2-byte header (type 32, layer 0,
/// temporal id 0) + escaped payload; no start code.
pub(crate) fn vps_nal(h: &EncoderHeaders) -> Vec<u8> {
    nal_unit(32, &vps_rbsp(h))
}

/// SPS NAL unit for the encoder settings: 2-byte header (type 33, layer 0,
/// temporal id 0) + escaped payload; no start code.
pub(crate) fn sps_nal(h: &EncoderHeaders) -> Vec<u8> {
    nal_unit(33, &sps_rbsp(h))
}

/// PPS NAL unit for the encoder settings: 2-byte header (type 34, layer 0,
/// temporal id 0) + escaped payload; no start code.
pub(crate) fn pps_nal(_h: &EncoderHeaders) -> Vec<u8> {
    nal_unit(34, &pps_rbsp())
}

/// IDR slice-segment header RBSP bytes, already `byte_alignment()`-ed so the
/// CABAC payload starts at the next byte boundary. `picture.rs` appends the
/// CABAC bytes after these and escapes the concatenation.
///
/// `poc` is accepted for the shared signature but not coded: an IDR picture
/// has no `slice_pic_order_cnt_lsb` syntax (its POC is 0 by definition).
///
/// The slice is `IDR_W_RADL` (NAL type 19), first slice segment, `pps_id = 0`,
/// `slice_type = I`, `no_output_of_prior_pics_flag = 0`. `slice_qp_delta =
/// h.qp - 26` because the PPS codes `init_qp_minus26 = 0` (so `SliceQpY =
/// 26 + delta = h.qp`). The PPS's deblocking override is used to signal
/// `slice_deblocking_filter_disabled_flag = 1`; no loop-filter-across-slices
/// flag follows because the PPS disables it.
pub(crate) fn idr_slice_header(h: &EncoderHeaders, _poc: u32) -> Vec<u8> {
    debug_assert!((0..=51).contains(&h.qp), "EncoderHeaders::qp must be in 0..=51");
    let mut w = BitWriter::new();
    w.write_bit(1); // first_slice_segment_in_pic_flag
    w.write_bit(0); // no_output_of_prior_pics_flag (IRAP; keep prior output)
    w.write_ue(0); // slice_pic_parameter_set_id
                   // first_slice_segment_in_pic_flag = 1: no dependent_slice_segment_flag or
                   // slice_segment_address.
    w.write_ue(2); // slice_type = I
                   // no pic_output_flag (PPS output_flag_present = 0), no colour_plane_id
                   // (separate_colour_plane_flag = 0), no POC/RPS/long-term/temporal-MVP
                   // syntax on an IDR picture, no SAO flags (SPS SAO disabled), and no
                   // reference-list/merge/weight syntax on an I slice.
    w.write_se(h.qp - 26); // slice_qp_delta
                           // no slice chroma QP offsets (PPS), no cu_chroma_qp_offset (PPS ext off).
    w.write_bit(1); // deblocking_filter_override_flag
    w.write_bit(1); // slice_deblocking_filter_disabled_flag (no beta/tc offsets)
                    // no loop_filter_across_slices_enabled_flag (PPS disables it), no entry
                    // points (tiles/WPP off), no slice_segment_header_extension.
    w.byte_alignment();
    w.into_bytes()
}

/// Picture kind for slice-header syntax. I pictures are IDR; P and B are
/// non-IDR `TRAIL_R` pictures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SliceKind {
    I,
    P,
    B,
}

/// Non-IDR slice header for a P or B picture with the encoder's single
/// reference per list: one negative short-term reference at `neg_delta`
/// (used by current picture), and for B one positive reference at `pos_delta`.
/// Both deltas are positive POC distances. The RPS is coded in the slice
/// header (`num_short_term_ref_pic_sets = 0` in the SPS), L0 = [past],
/// L1 = [future], one active reference in each list, no list modification,
/// no weighted prediction, no temporal MVP, `max_num_merge_cand` = 5.
pub(crate) fn inter_slice_header(h: &EncoderHeaders, kind: SliceKind, poc_lsb: u32, neg_delta: u32, pos_delta: u32) -> Vec<u8> {
    debug_assert!(matches!(kind, SliceKind::P | SliceKind::B));
    debug_assert!(neg_delta >= 1);
    debug_assert!(kind == SliceKind::B || pos_delta == 0);
    let mut w = BitWriter::new();
    w.write_bit(1); // first_slice_segment_in_pic_flag
    w.write_ue(0); // slice_pic_parameter_set_id
    w.write_ue(match kind {
        SliceKind::B => 0,
        SliceKind::P => 1,
        SliceKind::I => 2,
    }); // slice_type: B=0, P=1, I=2
    w.write_bits(8, poc_lsb & 0xff); // slice_pic_order_cnt_lsb (log2_max_poc_lsb = 8)
    w.write_bit(0); // short_term_ref_pic_set_sps_flag = 0: RPS in the slice header
    w.write_ue(1); // num_negative_pics
    w.write_ue(u32::from(kind == SliceKind::B)); // num_positive_pics
    w.write_ue(neg_delta - 1); // delta_poc_s0_minus1[0] => DeltaPocS0 = -neg_delta
    w.write_bit(1); // used_by_curr_pic_s0_flag[0]
    if kind == SliceKind::B {
        w.write_ue(pos_delta - 1); // delta_poc_s1_minus1[0] => DeltaPocS1 = +pos_delta
        w.write_bit(1); // used_by_curr_pic_s1_flag[0]
    }
    // long_term_ref_pics_present = 0, temporal_mvp_enabled = 0, SAO disabled:
    // no long-term, temporal-MVP or SAO flags follow.
    w.write_bit(0); // num_ref_idx_active_override_flag: PPS defaults (1 per list)
    if kind == SliceKind::B {
        w.write_bit(0); // mvd_l1_zero_flag: L1 MVD is coded
    }
    // cabac_init_present = 0, temporal MVP = 0, weighted prediction = 0.
    w.write_ue(0); // five_minus_max_num_merge_cand = 0 => 5 merge candidates
    w.write_se(h.qp - 26); // slice_qp_delta
                           // no chroma QP offsets, no cu_chroma_qp_offset, no deblocking override? PPS
                           // enables override, so code it and disable deblocking as on IDR slices.
    w.write_bit(1); // deblocking_filter_override_flag
    w.write_bit(1); // slice_deblocking_filter_disabled_flag (no beta/tc offsets)
    w.byte_alignment();
    w.into_bytes()
}

/// 2-byte NAL header (layer 0, `temporal_id_plus1` = 1) for a slice kind:
/// `IDR_W_RADL` (19) for I, `TRAIL_R` (1) for P/B.
pub(crate) fn slice_nal_header(kind: SliceKind) -> [u8; 2] {
    match kind {
        SliceKind::I => [(19u8 << 1) & 0x7e, 0x01],
        SliceKind::P | SliceKind::B => [(1u8 << 1) & 0x7e, 0x01],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;
    use crate::nal::{unescape, NalHeader, NalType};
    use crate::ps::{parse_pps, parse_sps, parse_vps, Pps, Sps};
    use crate::slice::{parse_slice_header, SliceType};

    fn mk_headers(width: usize, height: usize, chroma_format_idc: u8, bit_depth: u8, qp: i32) -> EncoderHeaders {
        EncoderHeaders {
            width,
            height,
            coded_width: width.div_ceil(8) * 8,
            coded_height: height.div_ceil(8) * 8,
            chroma_format_idc,
            bit_depth_luma: bit_depth,
            bit_depth_chroma: bit_depth,
            qp,
            fps_num: 30,
            fps_den: 1,
            inter_coding: false,
            max_num_reorder_pics: 0,
            max_dec_pic_buffering_minus1: 1,
        }
    }

    /// Parses the 2-byte NAL header and returns the unescaped payload,
    /// asserting the header fields and that the escaped payload carries no
    /// unescaped start-code / emulation-prevention pattern.
    fn split_nal(nal: &[u8], want_type: NalType) -> Vec<u8> {
        let hdr = NalHeader::parse(nal).expect("NAL header parses");
        assert_eq!(hdr.nal_type, want_type);
        assert_eq!(hdr.layer_id, 0);
        assert_eq!(hdr.temporal_id, 0);
        assert_eq!(nal[0], want_type.id() << 1);
        assert_eq!(nal[1], 0x01);
        let payload = &nal[2..];
        for win in payload.windows(3) {
            assert!(!(win[0] == 0 && win[1] == 0 && win[2] <= 2), "raw 00 00 00/01/02 in escaped NAL payload: {payload:02x?}");
        }
        unescape(payload).data
    }

    /// Full round trip: generate every header for `h`, parse each with the
    /// decoder's own parser and check every field against the encoder contract.
    fn check_round_trip(h: &EncoderHeaders) {
        let want_profile = match (h.chroma_format_idc, h.bit_depth_luma) {
            (1, 8) => PROFILE_MAIN,
            (1, 10) => PROFILE_MAIN10,
            _ => PROFILE_REXT,
        };
        let (sw, sh) = sub_sampling(h);
        let want_crop = conf_win(h);
        let want_level = level_for(h.coded_width, h.coded_height);

        // ---- VPS ----
        let vps_bytes = vps_nal(h);
        let vps_payload = split_nal(&vps_bytes, NalType::Vps);
        assert_eq!(vps_payload, vps_rbsp(h), "VPS NAL payload is the escaped RBSP");
        let vps = parse_vps(&vps_payload).expect("VPS parses");
        assert_eq!(vps.id, 0);
        assert_eq!(vps.max_layers_minus1, 0);
        assert_eq!(vps.max_sub_layers_minus1, 0);
        assert!(vps.temporal_id_nesting_flag);
        assert_eq!(vps.max_layer_id, 0);
        assert_eq!(vps.num_layer_sets_minus1, 0);
        assert_eq!(vps.ptl.profile(), want_profile);
        assert!(!vps.ptl.tier_flag);
        assert_eq!(vps.ptl.profile_space, 0);
        assert_eq!(vps.ptl.level_idc, want_level);
        assert_eq!(vps.ptl.profile_compatibility_flags, 1u32 << (31 - want_profile));
        assert!(vps.ptl.progressive_source_flag);
        assert!(!vps.ptl.interlaced_source_flag);
        assert!(!vps.ptl.non_packed_constraint_flag);
        assert!(vps.ptl.frame_only_constraint_flag);
        assert_eq!(vps.ordering[0].max_dec_pic_buffering_minus1, 1);
        assert_eq!(vps.ordering[0].max_num_reorder_pics, 0);
        assert_eq!(vps.ordering[0].max_latency_increase_plus1, 0);
        assert!(vps.timing_info_present);
        assert_eq!(vps.num_units_in_tick, h.fps_den);
        assert_eq!(vps.time_scale, h.fps_num);

        // ---- SPS ----
        let sps_bytes = sps_nal(h);
        let sps_payload = split_nal(&sps_bytes, NalType::Sps);
        assert_eq!(sps_payload, sps_rbsp(h), "SPS NAL payload is the escaped RBSP");
        let sps = parse_sps(&sps_payload).expect("SPS parses");
        assert_eq!(sps.vps_id, 0);
        assert_eq!(sps.id, 0);
        assert_eq!(sps.max_sub_layers_minus1, 0);
        assert!(sps.temporal_id_nesting_flag);
        assert_eq!(sps.ptl, vps.ptl, "SPS and VPS carry the same PTL");
        assert_eq!(sps.ptl.profile(), want_profile);
        assert_eq!(sps.chroma_format_idc, h.chroma_format_idc);
        assert!(!sps.separate_colour_plane_flag);
        assert_eq!(sps.width, h.coded_width as u32);
        assert_eq!(sps.height, h.coded_height as u32);
        assert_eq!(sps.conf_win, want_crop);
        assert_eq!(sps.output_size(), (h.width as u32, h.height as u32), "conformance window crops to the configured size");
        assert_eq!(sps.bit_depth_luma, h.bit_depth_luma);
        assert_eq!(sps.bit_depth_chroma, h.bit_depth_chroma);
        assert_eq!(sps.log2_max_poc_lsb, 8);
        assert_eq!(sps.ordering[0].max_dec_pic_buffering_minus1, 1);
        assert_eq!(sps.ordering[0].max_num_reorder_pics, 0);
        assert_eq!(sps.ordering[0].max_latency_increase_plus1, 0);
        assert_eq!(sps.log2_min_cb_size, 3, "min CU 8");
        assert_eq!(sps.log2_ctb_size, 5, "CTU 32");
        assert_eq!(sps.log2_min_tb_size, 2, "min TB 4");
        assert_eq!(sps.log2_max_tb_size, 5, "max TB 32");
        assert_eq!(sps.max_transform_hierarchy_depth_inter, 0);
        assert_eq!(sps.max_transform_hierarchy_depth_intra, 0);
        assert!(!sps.scaling_list_enabled);
        assert!(sps.scaling_list.is_none());
        assert!(!sps.amp_enabled);
        assert!(!sps.sao_enabled);
        assert!(!sps.pcm_enabled);
        assert_eq!(sps.pcm_bit_depth_luma, 0);
        assert_eq!(sps.pcm_bit_depth_chroma, 0);
        assert_eq!(sps.st_rps.len(), 0);
        assert!(!sps.long_term_ref_pics_present);
        assert_eq!(sps.lt_ref_pics.len(), 0);
        assert!(!sps.temporal_mvp_enabled);
        assert!(sps.strong_intra_smoothing_enabled);
        let vui = sps.vui.as_ref().expect("VUI present (timing info)");
        assert!(vui.timing_info_present);
        assert_eq!(vui.num_units_in_tick, h.fps_den);
        assert_eq!(vui.time_scale, h.fps_num);
        assert_eq!(vui.def_disp_win, [0; 4]);
        assert_eq!(vui.sar_width, 0);
        assert_eq!(vui.sar_height, 0);
        assert!(!vui.video_full_range_flag);
        assert!(!sps.range_extension);
        assert!(!sps.multilayer_extension);
        assert!(!sps.ext_3d);
        assert!(!sps.scc_extension);
        assert_eq!(sps.rext, crate::ps::SpsRangeExt::default());
        // Derived quantities (§7.4.3.2.1).
        assert_eq!(sps.chroma_array_type, h.chroma_format_idc);
        assert_eq!(sps.sub_width_c as usize, sw);
        assert_eq!(sps.sub_height_c as usize, sh);
        assert_eq!(sps.ctb_size, 32);
        assert_eq!(sps.min_cb_size, 8);
        assert_eq!(sps.pic_width_in_ctbs, (h.coded_width as u32).div_ceil(32));
        assert_eq!(sps.pic_height_in_ctbs, (h.coded_height as u32).div_ceil(32));
        assert_eq!(sps.pic_size_in_ctbs, sps.pic_width_in_ctbs * sps.pic_height_in_ctbs);
        assert_eq!(sps.pic_width_in_min_cbs, h.coded_width as u32 / 8);
        assert_eq!(sps.pic_height_in_min_cbs, h.coded_height as u32 / 8);
        assert_eq!(sps.qp_bd_offset_y, 6 * (i32::from(h.bit_depth_luma) - 8));
        assert_eq!(sps.qp_bd_offset_c, 6 * (i32::from(h.bit_depth_chroma) - 8));

        // ---- PPS ----
        let pps_bytes = pps_nal(h);
        let pps_payload = split_nal(&pps_bytes, NalType::Pps);
        assert_eq!(pps_payload, pps_rbsp(), "PPS NAL payload is the escaped RBSP");
        let pps = parse_pps(&pps_payload).expect("PPS parses");
        assert_eq!(pps.id, 0);
        assert_eq!(pps.sps_id, 0);
        assert!(!pps.dependent_slice_segments_enabled);
        assert!(!pps.output_flag_present);
        assert_eq!(pps.num_extra_slice_header_bits, 0);
        assert!(!pps.sign_data_hiding_enabled);
        assert!(!pps.cabac_init_present);
        assert_eq!(pps.num_ref_idx_l0_default_active, 1);
        assert_eq!(pps.num_ref_idx_l1_default_active, 1);
        assert_eq!(pps.init_qp, 26);
        assert!(!pps.constrained_intra_pred);
        assert!(!pps.transform_skip_enabled);
        assert!(!pps.cu_qp_delta_enabled);
        assert_eq!(pps.diff_cu_qp_delta_depth, 0);
        assert_eq!(pps.cb_qp_offset, 0);
        assert_eq!(pps.cr_qp_offset, 0);
        assert!(!pps.slice_chroma_qp_offsets_present);
        assert!(!pps.weighted_pred);
        assert!(!pps.weighted_bipred);
        assert!(!pps.transquant_bypass_enabled);
        assert!(!pps.tiles_enabled);
        assert!(!pps.entropy_coding_sync_enabled);
        assert_eq!(pps.num_tile_columns, 1);
        assert_eq!(pps.num_tile_rows, 1);
        assert!(!pps.uniform_spacing);
        assert_eq!(pps.column_widths.len(), 0);
        assert_eq!(pps.row_heights.len(), 0);
        assert!(pps.loop_filter_across_tiles_enabled);
        assert!(!pps.loop_filter_across_slices_enabled);
        assert!(pps.deblocking_filter_control_present);
        assert!(pps.deblocking_filter_override_enabled);
        assert!(!pps.deblocking_filter_disabled, "PPS default enabled; the IDR slice overrides it off");
        assert_eq!(pps.beta_offset_div2, 0);
        assert_eq!(pps.tc_offset_div2, 0);
        assert!(pps.scaling_list.is_none());
        assert!(!pps.lists_modification_present);
        assert_eq!(pps.log2_parallel_merge_level, 2);
        assert!(!pps.slice_segment_header_extension_present);
        assert!(!pps.range_extension);
        assert!(!pps.multilayer_extension);
        assert!(!pps.ext_3d);
        assert!(!pps.scc_extension);
        assert_eq!(pps.log2_max_transform_skip_block_size, 2);
        assert!(!pps.cross_component_prediction_enabled);
        assert!(!pps.chroma_qp_offset_list_enabled);
        assert_eq!(pps.cb_qp_offset_list.len(), 0);
        assert_eq!(pps.cr_qp_offset_list.len(), 0);
        assert_eq!(pps.log2_sao_offset_scale_luma, 0);
        assert_eq!(pps.log2_sao_offset_scale_chroma, 0);

        // ---- IDR slice header ----
        let slice_bytes = idr_slice_header(h, 0);
        // `poc` is not part of IDR syntax: any value produces the same header.
        assert_eq!(slice_bytes, idr_slice_header(h, 123_456));
        let nh = NalHeader::parse(&[0x26, 0x01]).expect("IDR_W_RADL NAL header");
        assert_eq!(nh.nal_type, NalType::IdrWRadl);
        assert_eq!((nh.layer_id, nh.temporal_id), (0, 0));
        let mut r = BitReader::new(&slice_bytes);
        let lookup = |id: u8| -> Option<(&Sps, &Pps)> {
            if id == pps.id {
                Some((&sps, &pps))
            } else {
                None
            }
        };
        let sh = parse_slice_header(&mut r, &nh, &lookup, None).expect("slice header parses");
        assert!(sh.first_slice_segment_in_pic);
        assert!(!sh.no_output_of_prior_pics);
        assert_eq!(sh.pps_id, 0);
        assert!(!sh.dependent_slice_segment);
        assert_eq!(sh.segment_address, 0);
        assert_eq!(sh.slice_type, SliceType::I);
        assert!(sh.pic_output_flag);
        assert_eq!(sh.colour_plane_id, 0);
        assert_eq!(sh.poc_lsb, 0);
        assert!(!sh.short_term_ref_pic_set_sps_flag);
        assert_eq!(sh.st_rps, crate::ps::ShortTermRps::default());
        assert_eq!(sh.st_rps_bits, 0);
        assert_eq!(sh.long_term.len(), 0);
        assert_eq!(sh.num_long_term_sps, 0);
        assert!(!sh.temporal_mvp_enabled);
        assert!(!sh.sao_luma);
        assert!(!sh.sao_chroma);
        assert_eq!(sh.num_ref_idx_l0_active, 0);
        assert_eq!(sh.num_ref_idx_l1_active, 0);
        assert!(sh.ref_pic_list_modification_l0.is_none());
        assert!(sh.ref_pic_list_modification_l1.is_none());
        assert!(!sh.mvd_l1_zero);
        assert!(!sh.cabac_init_flag);
        assert!(sh.collocated_from_l0);
        assert_eq!(sh.collocated_ref_idx, 0);
        assert!(sh.pred_weight.is_none());
        assert_eq!(sh.max_num_merge_cand, 5);
        assert_eq!(sh.slice_qp_delta, h.qp - 26);
        assert_eq!(sh.slice_qp, h.qp, "SliceQpY equals headers.qp");
        assert_eq!(sh.cb_qp_offset, 0);
        assert_eq!(sh.cr_qp_offset, 0);
        assert!(!sh.cu_chroma_qp_offset_enabled);
        assert!(sh.deblocking_filter_disabled, "slice disables the deblocking filter");
        assert_eq!(sh.beta_offset_div2, 0);
        assert_eq!(sh.tc_offset_div2, 0);
        assert!(!sh.loop_filter_across_slices_enabled);
        assert_eq!(sh.entry_point_offsets.len(), 0);
        assert_eq!(sh.data_offset, slice_bytes.len(), "CABAC data starts at the next byte boundary");
        assert_eq!(sh.num_pic_total_curr, 0);
        // The parser is left exactly at the end of the aligned header.
        assert!(r.is_byte_aligned());
        assert_eq!(r.byte_pos(), slice_bytes.len());
        assert_eq!(r.bit_pos(), slice_bytes.len() * 8);
    }

    #[test]
    fn headers_round_trip_through_decoder_parsers() {
        // Sizes: smallest CTU, exact CTU multiple, non-multiple-of-32 multiple
        // of 8, even non-multiple-of-8, and truly odd luma dimensions (4:4:4 /
        // 4:0:0 only: 4:2:0 output sizes are even in HEVC).
        let sizes: &[(usize, usize)] = &[(8, 8), (64, 64), (40, 24), (100, 60), (33, 17), (65, 31)];
        let qps = [0, 26, 51];
        let fps = [(30u32, 1u32), (30_000, 1001), (60, 1), (24_000, 1001), (25, 1), (50, 1)];
        let mut checked = 0usize;
        for &cf in &[0u8, 1, 3] {
            for &bd in &[8u8, 10, 12] {
                for (i, &(w, ht)) in sizes.iter().enumerate() {
                    // HEVC 4:2:0 conformance windows crop in chroma samples, so
                    // the output size must be even; odd 4:2:0 is rejected by
                    // EncoderConfig::validate and cannot be represented.
                    if cf == 1 && (w % 2 != 0 || ht % 2 != 0) {
                        continue;
                    }
                    let mut h = mk_headers(w, ht, cf, bd, qps[i % qps.len()]);
                    (h.fps_num, h.fps_den) = fps[i];
                    check_round_trip(&h);
                    checked += 1;
                }
            }
        }
        // 3 depths * (4 even sizes for 4:2:0 + 6 sizes each for 4:4:4 / 4:0:0).
        assert_eq!(checked, 3 * (4 + 6 + 6));
    }

    #[test]
    fn every_qp_round_trips_in_the_slice_header() {
        for qp in 0..=51 {
            check_round_trip(&mk_headers(64, 64, 1, 8, qp));
        }
    }

    #[test]
    fn timing_info_carries_full_u32_values() {
        let mut h = mk_headers(64, 64, 1, 8, 26);
        h.fps_num = u32::MAX;
        h.fps_den = 0x8000_0001;
        check_round_trip(&h);
    }

    #[test]
    fn conformance_window_crops_non_multiple_of_eight_sizes() {
        // 4:2:0: 100x60 -> 104x64 coded, offsets in chroma samples (2, 2).
        let h = mk_headers(100, 60, 1, 8, 26);
        assert_eq!((h.coded_width, h.coded_height), (104, 64));
        assert_eq!(conf_win(&h), [0, 2, 0, 2]);
        let sps = parse_sps(&sps_rbsp(&h)).expect("SPS parses");
        assert_eq!((sps.width, sps.height), (104, 64));
        assert_eq!(sps.output_size(), (100, 60));

        // 4:4:4 odd: 33x17 -> 40x24 coded, one-sample offsets (7, 7).
        let h = mk_headers(33, 17, 3, 8, 26);
        assert_eq!((h.coded_width, h.coded_height), (40, 24));
        assert_eq!(conf_win(&h), [0, 7, 0, 7]);
        let sps = parse_sps(&sps_rbsp(&h)).expect("SPS parses");
        assert_eq!((sps.width, sps.height), (40, 24));
        assert_eq!(sps.output_size(), (33, 17));

        // 4:0:0 odd: same one-sample offsets as 4:4:4.
        let h = mk_headers(65, 31, 0, 12, 26);
        assert_eq!((h.coded_width, h.coded_height), (72, 32));
        assert_eq!(conf_win(&h), [0, 7, 0, 1]);
        let sps = parse_sps(&sps_rbsp(&h)).expect("SPS parses");
        assert_eq!((sps.width, sps.height), (72, 32));
        assert_eq!(sps.output_size(), (65, 31));

        // Already a multiple of 8: no conformance window at all.
        let h = mk_headers(64, 32, 1, 8, 26);
        assert_eq!(conf_win(&h), [0, 0, 0, 0]);
        let sps = parse_sps(&sps_rbsp(&h)).expect("SPS parses");
        assert_eq!(sps.conf_win, [0; 4]);
        assert_eq!(sps.output_size(), (64, 32));
    }

    #[test]
    fn nal_headers_and_escaping_follow_the_contract() {
        let h = mk_headers(100, 60, 1, 10, 26);
        let vps = vps_nal(&h);
        let sps = sps_nal(&h);
        let pps = pps_nal(&h);
        assert_eq!(&vps[..2], &[0x40, 0x01]); // type 32
        assert_eq!(&sps[..2], &[0x42, 0x01]); // type 33
        assert_eq!(&pps[..2], &[0x44, 0x01]); // type 34
                                              // NAL payloads are escaped and unescape to the RBSP exactly.
        for (nal, rbsp) in [(&vps, vps_rbsp(&h)), (&sps, sps_rbsp(&h)), (&pps, pps_rbsp())] {
            let payload = &nal[2..];
            assert!(
                payload.windows(3).all(|w| !(w[0] == 0 && w[1] == 0 && w[2] <= 2)),
                "no raw 00 00 00/01/02 start-code pattern in escaped payload"
            );
            assert_eq!(unescape(payload).data, rbsp);
        }
        // The IDR NAL header used by picture.rs around idr_slice_header.
        let nh = NalHeader::parse(&[0x26, 0x01]).unwrap();
        assert_eq!(nh.nal_type, NalType::IdrWRadl);
        assert_eq!((nh.layer_id, nh.temporal_id), (0, 0));
    }

    #[test]
    fn inter_sps_and_pb_slice_headers_round_trip() {
        let mk = |b: u32| EncoderHeaders {
            inter_coding: true,
            max_num_reorder_pics: b,
            max_dec_pic_buffering_minus1: if b == 0 { 1 } else { b + 1 },
            ..mk_headers(64, 48, 1, 8, 30)
        };
        for b in [0u32, 1, 2, 4] {
            let h = mk(b);
            let sps = parse_sps(&sps_rbsp(&h)).unwrap();
            let pps = parse_pps(&pps_rbsp()).unwrap();
            assert!(sps.ordering[0].max_dec_pic_buffering_minus1 >= 1);
            assert_eq!(sps.ordering[0].max_num_reorder_pics, b);
            let lookup = |id: u8| -> Option<(&Sps, &Pps)> {
                if id == 0 {
                    Some((&sps, &pps))
                } else {
                    None
                }
            };
            // P picture at POC 3 referencing POC 0.
            let bytes = inter_slice_header(&h, SliceKind::P, 3, 3, 0);
            let nh = NalHeader::parse(&slice_nal_header(SliceKind::P)).unwrap();
            assert_eq!(nh.nal_type, NalType::TrailR);
            let mut r = BitReader::new(&bytes);
            let sh = parse_slice_header(&mut r, &nh, &lookup, None).unwrap();
            assert_eq!(sh.slice_type, SliceType::P);
            assert_eq!(sh.poc_lsb, 3);
            assert!(!sh.short_term_ref_pic_set_sps_flag);
            assert_eq!(sh.st_rps.neg, vec![(-3, true)]);
            assert_eq!(sh.st_rps.pos, vec![]);
            assert_eq!(sh.num_ref_idx_l0_active, 1);
            assert_eq!(sh.num_ref_idx_l1_active, 0);
            assert_eq!(sh.max_num_merge_cand, 5);
            assert_eq!(sh.slice_qp, h.qp);
            assert!(sh.deblocking_filter_disabled);
            assert_eq!(sh.data_offset, bytes.len());
            assert_eq!(r.bit_pos(), bytes.len() * 8);
            // B picture at POC 1 between past anchor 0 and future anchor 3.
            let bytes = inter_slice_header(&h, SliceKind::B, 1, 1, 2);
            let nh = NalHeader::parse(&slice_nal_header(SliceKind::B)).unwrap();
            assert_eq!(nh.nal_type, NalType::TrailR);
            let mut r = BitReader::new(&bytes);
            let sh = parse_slice_header(&mut r, &nh, &lookup, None).unwrap();
            assert_eq!(sh.slice_type, SliceType::B);
            assert_eq!(sh.poc_lsb, 1);
            assert_eq!(sh.st_rps.neg, vec![(-1, true)]);
            assert_eq!(sh.st_rps.pos, vec![(2, true)]);
            assert_eq!(sh.num_ref_idx_l0_active, 1);
            assert_eq!(sh.num_ref_idx_l1_active, 1);
            assert!(!sh.mvd_l1_zero);
            assert_eq!(sh.max_num_merge_cand, 5);
            assert_eq!(sh.slice_qp, h.qp);
            assert!(sh.deblocking_filter_disabled);
            assert_eq!(sh.data_offset, bytes.len());
            assert_eq!(r.bit_pos(), bytes.len() * 8);
        }
    }

    #[test]
    fn slice_header_is_byte_aligned_rbsp() {
        // qp 26: header bits are 1 | 0 | 1 | 011 | 1 | 1 | 1 | 1 | 000000,
        // i.e. byte_alignment's one bit lands at bit 9 and pads the byte.
        let h = mk_headers(64, 64, 1, 8, 26);
        let bytes = idr_slice_header(&h, 0);
        assert_eq!(bytes, vec![0xAF, 0xC0]);
        // Every QP produces a header whose final byte ends in the
        // alignment one-bit followed by zeros; parsing consumes exactly all
        // bits (checked in check_round_trip for every QP).
        for qp in 0..=51 {
            let h = mk_headers(64, 64, 1, 8, qp);
            let bytes = idr_slice_header(&h, 0);
            assert!(bytes.len() >= 2, "slice header has the flags and the alignment byte");
            let mut r = BitReader::new(&bytes);
            // Skip to the alignment bit: parse validates it via parse_slice_header.
            let nh = NalHeader::parse(&[0x26, 0x01]).unwrap();
            let sps = parse_sps(&sps_rbsp(&h)).unwrap();
            let pps = parse_pps(&pps_rbsp()).unwrap();
            let lookup = |id: u8| -> Option<(&Sps, &Pps)> {
                if id == 0 {
                    Some((&sps, &pps))
                } else {
                    None
                }
            };
            let sh = parse_slice_header(&mut r, &nh, &lookup, None).unwrap();
            assert_eq!(sh.data_offset, bytes.len());
            assert_eq!(r.bit_pos(), bytes.len() * 8);
            assert!(r.is_byte_aligned());
        }
    }
}
