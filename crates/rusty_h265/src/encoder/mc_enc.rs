//! Encoder motion compensation, bit-exact with the decoder.
//!
//! [`predict_block`] mirrors `ctu::inter::SliceDecoder::motion_compensate`
//! (§8.5.3.3): the same fractional split, full-pel fast paths, edge-clamped
//! footprints and explicit weighted prediction, built out of the decoder's own
//! kernels in [`crate::accel::mc`], [`crate::accel::pixel`] and
//! [`crate::mcscratch`]. Encoder mode decision can therefore evaluate any
//! sub-pel motion vector or weight table and know the decoder reconstructs
//! exactly the same prediction samples.

use std::cell::RefCell;

use crate::accel;
use crate::frame::Plane;
use crate::mcscratch::{pad_footprint, weighted_write, McScratch};
use crate::slice::WeightEntry;

/// The motion of one prediction block: which lists are used, the motion
/// vectors and reference indices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct McMotion {
    /// bit 0 = L0 used, bit 1 = L1 used
    pub flags: u8,
    /// quarter-luma-sample units, any integer (sub-pel allowed)
    pub mv: [[i32; 2]; 2],
    /// reference index within each list
    pub ref_idx: [u8; 2],
}

/// Explicit weighted-prediction parameters for one prediction block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct McWeights<'a> {
    pub luma_log2_denom: u32,
    pub chroma_log2_denom: u32,
    pub l0: &'a [WeightEntry],
    pub l1: &'a [WeightEntry],
}

/// One motion-compensated prediction: `n × n` luma and the matching square
/// chroma blocks for Cb and Cr, in chroma-plane coordinates.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct McBlock {
    /// n*n luma prediction, row-major, n = block size
    pub luma: Vec<u16>,
    /// per component, one entry per square chroma block: (x, y, nc, data) in chroma-plane coordinates
    pub cb: Vec<(usize, usize, usize, Vec<u16>)>,
    pub cr: Vec<(usize, usize, usize, Vec<u16>)>,
}

thread_local! {
    /// Reusable motion-compensation scratch for the calling encoder thread.
    static SCRATCH: RefCell<McScratch> = RefCell::new(McScratch::new());
}

/// Chroma log2 subsampling `(SubWidthC, SubHeightC)` for a supported
/// `chroma_format_idc`. 4:0:0 is never passed (it has no chroma planes).
fn chroma_subsampling(chroma_format_idc: u8) -> (usize, usize) {
    match chroma_format_idc {
        1 => (1, 1),
        2 => (1, 0),
        _ => (0, 0),
    }
}

/// Decoder-equivalent `neutral_wp_off` bring-up switch, so an encoder build
/// makes the same weighted/unweighted routing decision as the decoder.
fn neutral_wp_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var_os("RH265_NO_NEUTRAL_WP").is_some())
}

/// Is this component's explicit weighting the identity?
///
/// Mirrors `ctu::inter::neutral_weights`: with `w = 1 << denom, o = 0` the
/// weighted form collapses to the default one exactly, and the decoder routes
/// it to the cheaper unweighted path (including the full-pel fast path).
fn neutral_weights(t: &McWeights<'_>, motion: &McMotion, used: [bool; 2], c: usize, off: bool) -> bool {
    if off {
        return false;
    }
    let denom = if c == 0 { t.luma_log2_denom } else { t.chroma_log2_denom };
    let unit = 1i32 << denom;
    for l in 0..2usize {
        if !used[l] {
            continue;
        }
        let idx = motion.ref_idx[l] as usize;
        let e = if l == 0 { t.l0.get(idx) } else { t.l1.get(idx) };
        let Some(e) = e else { return false };
        let (w, o) = if c == 0 {
            (e.luma_weight, e.luma_offset)
        } else {
            (e.chroma_weight[c - 1], e.chroma_offset[c - 1])
        };
        if w != unit || o != 0 {
            return false;
        }
    }
    true
}

/// Clamp a footprint origin into the range where `pad_footprint`'s
/// edge-extension is identical to clamping every sample read. Valid 16-bit
/// motion vectors never leave this range; clamping keeps arbitrarily large
/// `i32` vectors safe without changing a single predicted sample.
#[inline]
fn pad_origin(v: i32, footprint: usize, extent: usize) -> i32 {
    v.clamp(-(footprint as i32), extent as i32 - 1)
}

/// Predict the luma block and its chroma blocks for one CU.
///
/// `l0` and `l1` are the active reference picture lists, each reference being
/// the coded-size planes. `x, y` are luma coordinates and `n` the CU size
/// (8/16/32). Chroma is emitted as square blocks: one for 4:2:0 or 4:4:4, two
/// stacked (upper `y`, lower `y + nc`) for 4:2:2, and none for 4:0:0.
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_block(
    l0: &[&[Plane; 3]],
    l1: &[&[Plane; 3]],
    motion: McMotion,
    weights: Option<&McWeights<'_>>,
    x: usize,
    y: usize,
    n: usize,
    chroma_format_idc: u8,
    bit_depth_luma: u8,
    bit_depth_chroma: u8,
) -> McBlock {
    predict_block_impl(l0, l1, motion, weights, x, y, n, chroma_format_idc, bit_depth_luma, bit_depth_chroma, false)
}

/// Motion-compensated prediction into caller-owned buffers. The vectors are
/// reused across RD trials; only their contents are overwritten.
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_block_into_parts(
    l0: &[&[Plane; 3]],
    l1: &[&[Plane; 3]],
    motion: McMotion,
    weights: Option<&McWeights<'_>>,
    x: usize,
    y: usize,
    n: usize,
    chroma_format_idc: u8,
    bit_depth_luma: u8,
    bit_depth_chroma: u8,
    luma: &mut Vec<u16>,
    cb: &mut Vec<(usize, usize, usize, Vec<u16>)>,
    cr: &mut Vec<(usize, usize, usize, Vec<u16>)>,
) {
    debug_assert!(chroma_format_idc <= 3, "unsupported chroma_format_idc {chroma_format_idc}");
    let rp = [
        if motion.flags & 1 != 0 {
            let idx = motion.ref_idx[0] as usize;
            Some(*l0.get(idx).unwrap_or_else(|| panic!("L0 ref_idx {idx} out of range for list of length {}", l0.len())))
        } else {
            None
        },
        if motion.flags & 2 != 0 {
            let idx = motion.ref_idx[1] as usize;
            Some(*l1.get(idx).unwrap_or_else(|| panic!("L1 ref_idx {idx} out of range for list of length {}", l1.len())))
        } else {
            None
        },
    ];
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        predict_block_scratch_into(rp, &motion, weights, x, y, n, chroma_format_idc, bit_depth_luma, bit_depth_chroma, false, &mut scratch, luma, cb, cr);
    });
}

/// Like [`predict_block`], with `force_weighted` bypassing the neutral-weight
/// collapse (the decoder's `RH265_NO_NEUTRAL_WP=1` route). Kept private so
/// tests can exercise the weighted write with neutral entries.
#[allow(clippy::too_many_arguments)]
fn predict_block_impl(
    l0: &[&[Plane; 3]],
    l1: &[&[Plane; 3]],
    motion: McMotion,
    weights: Option<&McWeights<'_>>,
    x: usize,
    y: usize,
    n: usize,
    chroma_format_idc: u8,
    bit_depth_luma: u8,
    bit_depth_chroma: u8,
    force_weighted: bool,
) -> McBlock {
    debug_assert!(chroma_format_idc <= 3, "unsupported chroma_format_idc {chroma_format_idc}");
    let rp = [
        if motion.flags & 1 != 0 {
            let idx = motion.ref_idx[0] as usize;
            Some(*l0.get(idx).unwrap_or_else(|| panic!("L0 ref_idx {idx} out of range for list of length {}", l0.len())))
        } else {
            None
        },
        if motion.flags & 2 != 0 {
            let idx = motion.ref_idx[1] as usize;
            Some(*l1.get(idx).unwrap_or_else(|| panic!("L1 ref_idx {idx} out of range for list of length {}", l1.len())))
        } else {
            None
        },
    ];
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        predict_block_scratch(rp, &motion, weights, x, y, n, chroma_format_idc, bit_depth_luma, bit_depth_chroma, force_weighted, &mut scratch)
    })
}

#[allow(clippy::too_many_arguments)]
fn predict_block_scratch(
    rp: [Option<&[Plane; 3]>; 2],
    motion: &McMotion,
    weights: Option<&McWeights<'_>>,
    x: usize,
    y: usize,
    n: usize,
    chroma_format_idc: u8,
    bit_depth_luma: u8,
    bit_depth_chroma: u8,
    force_weighted: bool,
    scratch: &mut McScratch,
) -> McBlock {
    let mut out = McBlock::default();
    predict_block_scratch_into(
        rp,
        motion,
        weights,
        x,
        y,
        n,
        chroma_format_idc,
        bit_depth_luma,
        bit_depth_chroma,
        force_weighted,
        scratch,
        &mut out.luma,
        &mut out.cb,
        &mut out.cr,
    );
    out
}

#[allow(clippy::too_many_arguments)]
fn predict_block_scratch_into(
    rp: [Option<&[Plane; 3]>; 2],
    motion: &McMotion,
    weights: Option<&McWeights<'_>>,
    x: usize,
    y: usize,
    n: usize,
    chroma_format_idc: u8,
    bit_depth_luma: u8,
    bit_depth_chroma: u8,
    force_weighted: bool,
    scratch: &mut McScratch,
    luma: &mut Vec<u16>,
    cb: &mut Vec<(usize, usize, usize, Vec<u16>)>,
    cr: &mut Vec<(usize, usize, usize, Vec<u16>)>,
) {
    luma.resize(n * n, 0);
    predict_component(rp, 0, x, y, n, n, motion, weights, 0, 0, bit_depth_luma, force_weighted, scratch, luma);

    if chroma_format_idc != 0 {
        let (sx, sy) = chroma_subsampling(chroma_format_idc);
        let nc = n >> sx;
        let xb = x >> sx;
        let yb = y >> sy;
        let ncy = n >> sy;
        let nblocks = ncy.checked_div(nc).unwrap_or(0);
        if cb.len() < nblocks {
            cb.resize_with(nblocks, || (xb, yb, nc, Vec::new()));
        }
        if cr.len() < nblocks {
            cr.resize_with(nblocks, || (xb, yb, nc, Vec::new()));
        }
        for sub in 0..nblocks {
            let yc = yb + sub * nc;
            let cbe = &mut cb[sub];
            cbe.0 = xb;
            cbe.1 = yc;
            cbe.2 = nc;
            cbe.3.resize(nc * nc, 0);
            predict_component(rp, 1, xb, yc, nc, nc, motion, weights, sx, sy, bit_depth_chroma, force_weighted, scratch, &mut cbe.3);
            let cre = &mut cr[sub];
            cre.0 = xb;
            cre.1 = yc;
            cre.2 = nc;
            cre.3.resize(nc * nc, 0);
            predict_component(rp, 2, xb, yc, nc, nc, motion, weights, sx, sy, bit_depth_chroma, force_weighted, scratch, &mut cre.3);
        }
        cb.truncate(nblocks);
        cr.truncate(nblocks);
    } else {
        cb.clear();
        cr.clear();
    }
}

/// One component block of one prediction: the per-component body of
/// `motion_compensate`, called once for luma and once per square chroma block.
#[allow(clippy::too_many_arguments)]
fn predict_component(
    rp: [Option<&[Plane; 3]>; 2],
    c: usize,
    xb: usize,
    yb: usize,
    bw: usize,
    bh: usize,
    motion: &McMotion,
    weights: Option<&McWeights<'_>>,
    sx: usize,
    sy: usize,
    bit_depth: u8,
    force_weighted: bool,
    scratch: &mut McScratch,
    dst: &mut [u16],
) {
    debug_assert_eq!(dst.len(), bw * bh);
    let dst_stride = bw;
    // Luma is quarter-sample with an 8-tap filter; chroma is eighth-sample with
    // a 4-tap filter and reads the vector at the component's scale.
    let (frac_bits, frac_mask, taps) = if c == 0 { (2u32, 3i32, 8usize) } else { (3u32, 7i32, 4usize) };
    let (mx, my) = if c == 0 { (0u32, 0u32) } else { (1u32 - sx as u32, 1u32 - sy as u32) };
    let m = taps / 2 - 1;
    let fw = bw + taps - 1;
    let fh = bh + taps - 1;

    let mut used = [false; 2];
    let mut geo = [(0i32, 0i32, 0usize, 0usize); 2];
    let mut fp_geo = [None; 2];
    let mut inner = [None; 2];
    for l in 0..2usize {
        let Some(r) = rp[l] else { continue };
        used[l] = true;
        let mv = motion.mv[l];
        let vx = mv[0].wrapping_shl(mx);
        let vy = mv[1].wrapping_shl(my);
        let xi = (xb as i32).wrapping_add(vx.wrapping_shr(frac_bits));
        let yi = (yb as i32).wrapping_add(vy.wrapping_shr(frac_bits));
        let fx = (vx & frac_mask) as usize;
        let fy = (vy & frac_mask) as usize;
        geo[l] = (xi, yi, fx, fy);
        let p = &r[c];
        if fx == 0 && fy == 0 && xi >= 0 && yi >= 0 && (xi as usize).wrapping_add(bw) <= p.width && (yi as usize).wrapping_add(bh) <= p.height {
            fp_geo[l] = Some(((yi as usize).wrapping_mul(p.stride).wrapping_add(xi as usize), p.stride));
        }
        let x0 = xi.wrapping_sub(m as i32);
        let y0 = yi.wrapping_sub(m as i32);
        if x0 >= 0 && y0 >= 0 && (x0 as usize).wrapping_add(fw) <= p.width && (y0 as usize).wrapping_add(fh) <= p.height {
            inner[l] = Some((y0 as usize).wrapping_mul(p.stride).wrapping_add(x0 as usize));
        }
    }

    let wp_off = weights.is_some() && (force_weighted || neutral_wp_off());
    let weights_eff = match weights {
        Some(t) if neutral_weights(t, motion, used, c, wp_off) => None,
        other => other,
    };
    let fp = if weights_eff.is_none() && bit_depth <= 12 { fp_geo } else { [None; 2] };

    let McScratch { pred, tmp, pad } = scratch;
    let interp = |l: usize, dst_pred: &mut [i16], pad: &mut Vec<u16>, tmp: &mut Vec<i16>, out: accel::mc::Out<'_>| {
        let r = rp[l].expect("list resolved");
        let plane = &r[c];
        let (xi, yi, fx, fy) = geo[l];
        let (src, stride): (&[u16], usize) = if let Some(o) = inner[l] {
            (&plane.data[o..], plane.stride)
        } else {
            let (x0, y0) = (pad_origin(xi.wrapping_sub(m as i32), fw, plane.width), pad_origin(yi.wrapping_sub(m as i32), fh, plane.height));
            pad_footprint(pad, plane, x0, y0, fw, fh);
            (&pad[..], fw)
        };
        if c == 0 {
            accel::mc::interp_luma(src, stride, fx, fy, bw, bh, bit_depth, dst_pred, tmp, out);
        } else {
            accel::mc::interp_chroma(src, stride, fx, fy, bw, bh, bit_depth, dst_pred, tmp, out);
        }
    };

    let refp = |l: usize| -> &[u16] { &rp[l].expect("list resolved")[c].data };
    let (p0, p1) = pred.split_at_mut(1);
    let (p0, p1) = (&mut p0[0], &mut p1[0]);
    match (used[0], used[1], weights_eff) {
        (true, false, None) | (false, true, None) => {
            let l = usize::from(!used[0]);
            match fp[l] {
                Some((o, ss)) => accel::pixel::copy_block(dst, dst_stride, &refp(l)[o..], ss, bw, bh),
                None => interp(l, p0, pad, tmp, accel::mc::Out::Uni { pic: dst, stride: dst_stride }),
            }
        }
        (true, true, None) => match (fp[0], fp[1]) {
            (Some((o0, s0)), Some((o1, s1))) => accel::pixel::avg_block(dst, dst_stride, &refp(0)[o0..], s0, &refp(1)[o1..], s1, bw, bh),
            (Some((o0, s0)), None) => {
                interp(1, p1, pad, tmp, accel::mc::Out::Pred);
                accel::pixel::put_bi_fp(dst, dst_stride, &refp(0)[o0..], s0, p1, bw, bh, bit_depth);
            }
            (None, Some((o1, s1))) => {
                interp(0, p0, pad, tmp, accel::mc::Out::Pred);
                accel::pixel::put_bi_fp(dst, dst_stride, &refp(1)[o1..], s1, p0, bw, bh, bit_depth);
            }
            (None, None) => {
                interp(0, p0, pad, tmp, accel::mc::Out::Pred);
                interp(
                    1,
                    p1,
                    pad,
                    tmp,
                    accel::mc::Out::Bi {
                        pic: dst,
                        stride: dst_stride,
                        other: p0,
                    },
                );
            }
        },
        // Explicit weighted prediction (§8.5.3.3.4.3): both lists are
        // interpolated into `pred`, then weighted_write combines them.
        (_, _, Some(t)) => {
            for l in 0..2usize {
                if used[l] && fp[l].is_none() {
                    interp(l, if l == 0 { &mut *p0 } else { &mut *p1 }, pad, tmp, accel::mc::Out::Pred);
                }
            }
            let denom = if c == 0 { t.luma_log2_denom } else { t.chroma_log2_denom };
            let e0 = used[0].then(|| &t.l0[motion.ref_idx[0] as usize]);
            let e1 = used[1].then(|| &t.l1[motion.ref_idx[1] as usize]);
            weighted_write(dst, dst_stride, pred, used, e0, e1, denom, c, bw, bh, bit_depth);
        }
        (false, false, None) => {}
    }
}

/// Sum of absolute differences between the source luma block at `(x, y)` and
/// a predicted luma block of the same `n × n` shape.
#[allow(dead_code)] // optional mode-decision helper; the integrator may compute SAD from `McBlock` itself
/// Luma-only prediction SAD of an arbitrary prediction (including
/// bi-predictive) without materialising the chroma blocks or allocating the
/// `McBlock` vectors. Used by the inter candidate ranking for merge
/// candidates, where only the luma distortion is needed.
pub(crate) fn luma_predict_sad(src: &Plane, rp: [Option<&[Plane; 3]>; 2], motion: &McMotion, x: usize, y: usize, n: usize, bit_depth_luma: u8) -> u32 {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let mut pred = [0u16; 1024];
        let pred = &mut pred[..n * n];
        predict_component(rp, 0, x, y, n, n, motion, None, 0, 0, bit_depth_luma, false, &mut scratch, pred);
        accel::pixel::sad_u16(&src.data[y * src.stride + x..], src.stride, pred, n, n, n)
    })
}

/// Luma prediction of one block into a caller-owned `n * n` buffer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_luma_into(rp: [Option<&[Plane; 3]>; 2], motion: &McMotion, weights: Option<&McWeights<'_>>, x: usize, y: usize, n: usize, bit_depth_luma: u8, out: &mut [u16]) {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        predict_component(rp, 0, x, y, n, n, motion, weights, 0, 0, bit_depth_luma, false, &mut scratch, out);
    });
}

pub(crate) fn luma_sad(src: &Plane, x: usize, y: usize, n: usize, pred: &[u16]) -> u32 {
    let mut sad = 0u32;
    for yy in 0..n {
        let row = &src.data[(y + yy) * src.stride + x..(y + yy) * src.stride + x + n];
        let p = &pred[yy * n..(yy + 1) * n];
        for (&a, &b) in row.iter().zip(p) {
            sad += u32::from(a.abs_diff(b));
        }
    }
    sad
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::mc::{CHROMA_FILTER, LUMA_FILTER};

    const FORMATS: [u8; 4] = [0, 1, 2, 3];
    const DEPTHS: [u8; 3] = [8, 10, 12];

    fn pattern_plane(w: usize, h: usize, bd: u8, seed: u32) -> Plane {
        let modulus = 1u32 << bd;
        let mut p = Plane::new(w, h);
        let mut s = seed;
        for v in &mut p.data {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = ((s >> 8) % modulus) as u16;
        }
        p
    }

    fn subsampling(fmt: u8) -> (usize, usize) {
        match fmt {
            1 => (1, 1),
            2 => (1, 0),
            _ => (0, 0),
        }
    }

    fn make_pic(w: usize, h: usize, fmt: u8, bd: u8, seed: u32) -> [Plane; 3] {
        let (sx, sy) = subsampling(fmt);
        let (cw, ch) = (w >> sx, h >> sy);
        if fmt == 0 {
            return [pattern_plane(w, h, bd, seed), Plane::new(0, 0), Plane::new(0, 0)];
        }
        [
            pattern_plane(w, h, bd, seed),
            pattern_plane(cw, ch, bd, seed.wrapping_add(1)),
            pattern_plane(cw, ch, bd, seed.wrapping_add(2)),
        ]
    }

    fn flat_pic(w: usize, h: usize, fmt: u8, y: u16, cb: u16, cr: u16) -> [Plane; 3] {
        let (sx, sy) = subsampling(fmt);
        let mut luma = Plane::new(w, h);
        luma.data.fill(y);
        if fmt == 0 {
            return [luma, Plane::new(0, 0), Plane::new(0, 0)];
        }
        let (cw, ch) = (w >> sx, h >> sy);
        let mut p1 = Plane::new(cw, ch);
        p1.data.fill(cb);
        let mut p2 = Plane::new(cw, ch);
        p2.data.fill(cr);
        [luma, p1, p2]
    }

    fn clamp_idx(v: i32, extent: usize) -> usize {
        v.clamp(0, extent as i32 - 1) as usize
    }

    /// Independent scalar reference for one component's 14-bit intermediate:
    /// the spec's filter arithmetic over clamped reads, with no kernels or
    /// scratch involved.
    #[allow(clippy::too_many_arguments)]
    fn scalar_pred14(pic: &[Plane; 3], c: usize, xb: usize, yb: usize, bw: usize, bh: usize, mv: [i32; 2], sx: usize, sy: usize, bd: u8) -> Vec<i32> {
        let plane = &pic[c];
        let taps = if c == 0 { 8usize } else { 4usize };
        let (frac_bits, frac_mask) = if c == 0 { (2u32, 3i32) } else { (3u32, 7i32) };
        let (mx, my) = if c == 0 { (0u32, 0u32) } else { (1u32 - sx as u32, 1u32 - sy as u32) };
        let vx = mv[0].wrapping_shl(mx);
        let vy = mv[1].wrapping_shl(my);
        let xi = (xb as i32).wrapping_add(vx.wrapping_shr(frac_bits));
        let yi = (yb as i32).wrapping_add(vy.wrapping_shr(frac_bits));
        let fx = (vx & frac_mask) as usize;
        let fy = (vy & frac_mask) as usize;
        let m = taps / 2 - 1;
        let shift1 = u32::from(bd).saturating_sub(8).min(4);
        let k = 14u32 - u32::from(bd);
        let (ht, vt): (&[i16], &[i16]) = if c == 0 { (&LUMA_FILTER[fx], &LUMA_FILTER[fy]) } else { (&CHROMA_FILTER[fx], &CHROMA_FILTER[fy]) };
        let src = |x: i32, y: i32| -> i32 { i32::from(plane.data[clamp_idx(y, plane.height) * plane.stride + clamp_idx(x, plane.width)]) };
        let mut out = vec![0i32; bw * bh];
        if fx == 0 && fy == 0 {
            for y in 0..bh {
                for x in 0..bw {
                    out[y * bw + x] = src(xi + x as i32, yi + y as i32) << k;
                }
            }
            return out;
        }
        if fx == 0 {
            for y in 0..bh {
                for x in 0..bw {
                    let mut acc = 0i32;
                    for (i, &t) in vt.iter().enumerate() {
                        acc += i32::from(t) * src(xi + x as i32, yi - m as i32 + (y + i) as i32);
                    }
                    out[y * bw + x] = acc >> shift1;
                }
            }
            return out;
        }
        if fy == 0 {
            for y in 0..bh {
                for x in 0..bw {
                    let mut acc = 0i32;
                    for (i, &t) in ht.iter().enumerate() {
                        acc += i32::from(t) * src(xi - m as i32 + (x + i) as i32, yi + y as i32);
                    }
                    out[y * bw + x] = acc >> shift1;
                }
            }
            return out;
        }
        let nrows = bh + taps - 1;
        let mut tmp = vec![0i16; bw * nrows];
        for y in 0..nrows {
            for x in 0..bw {
                let mut acc = 0i32;
                for (i, &t) in ht.iter().enumerate() {
                    acc += i32::from(t) * src(xi - m as i32 + (x + i) as i32, yi - m as i32 + y as i32);
                }
                tmp[y * bw + x] = (acc >> shift1) as i16;
            }
        }
        for y in 0..bh {
            for x in 0..bw {
                let mut acc = 0i32;
                for (i, &t) in vt.iter().enumerate() {
                    acc += i32::from(t) * i32::from(tmp[(y + i) * bw + x]);
                }
                out[y * bw + x] = acc >> 6;
            }
        }
        out
    }

    fn default_uni(pred14: &[i32], bd: u8) -> Vec<u16> {
        let k = 14i32 - i32::from(bd);
        let rnd = 1i32 << (k - 1);
        let max = (1i32 << bd) - 1;
        pred14.iter().map(|&p| ((p + rnd) >> k).clamp(0, max) as u16).collect()
    }

    fn default_bi(p0: &[i32], p1: &[i32], bd: u8) -> Vec<u16> {
        let k = 14i32 - i32::from(bd);
        let rnd = 1i32 << k;
        let max = (1i32 << bd) - 1;
        p0.iter().zip(p1).map(|(&a, &b)| ((a + b + rnd) >> (k + 1)).clamp(0, max) as u16).collect()
    }

    type ExpectedBlock = (Vec<u16>, Vec<(usize, usize, usize, Vec<u16>)>, Vec<(usize, usize, usize, Vec<u16>)>);

    #[allow(clippy::too_many_arguments)]
    fn expected_uni(pic: &[Plane; 3], x: usize, y: usize, n: usize, fmt: u8, bd: u8, mv: [i32; 2]) -> ExpectedBlock {
        let (sx, sy) = subsampling(fmt);
        let luma = default_uni(&scalar_pred14(pic, 0, x, y, n, n, mv, 0, 0, bd), bd);
        let mut cb = Vec::new();
        let mut cr = Vec::new();
        if fmt != 0 {
            let nc = n >> sx;
            let xb = x >> sx;
            let yb = y >> sy;
            let nblocks = (n >> sy) / nc;
            for sub in 0..nblocks {
                let yc = yb + sub * nc;
                cb.push((xb, yc, nc, default_uni(&scalar_pred14(pic, 1, xb, yc, nc, nc, mv, sx, sy, bd), bd)));
                cr.push((xb, yc, nc, default_uni(&scalar_pred14(pic, 2, xb, yc, nc, nc, mv, sx, sy, bd), bd)));
            }
        }
        (luma, cb, cr)
    }

    #[allow(clippy::too_many_arguments)]
    fn expected_bi(pic0: &[Plane; 3], pic1: &[Plane; 3], x: usize, y: usize, n: usize, fmt: u8, bd: u8, mv0: [i32; 2], mv1: [i32; 2]) -> ExpectedBlock {
        let (sx, sy) = subsampling(fmt);
        let l0 = scalar_pred14(pic0, 0, x, y, n, n, mv0, 0, 0, bd);
        let l1 = scalar_pred14(pic1, 0, x, y, n, n, mv1, 0, 0, bd);
        let luma = default_bi(&l0, &l1, bd);
        let mut cb = Vec::new();
        let mut cr = Vec::new();
        if fmt != 0 {
            let nc = n >> sx;
            let xb = x >> sx;
            let yb = y >> sy;
            let nblocks = (n >> sy) / nc;
            for sub in 0..nblocks {
                let yc = yb + sub * nc;
                let b0 = scalar_pred14(pic0, 1, xb, yc, nc, nc, mv0, sx, sy, bd);
                let b1 = scalar_pred14(pic1, 1, xb, yc, nc, nc, mv1, sx, sy, bd);
                cb.push((xb, yc, nc, default_bi(&b0, &b1, bd)));
                let r0 = scalar_pred14(pic0, 2, xb, yc, nc, nc, mv0, sx, sy, bd);
                let r1 = scalar_pred14(pic1, 2, xb, yc, nc, nc, mv1, sx, sy, bd);
                cr.push((xb, yc, nc, default_bi(&r0, &r1, bd)));
            }
        }
        (luma, cb, cr)
    }

    fn assert_block_eq(block: &McBlock, expected: &ExpectedBlock, context: &str) {
        assert_eq!(block.luma, expected.0, "luma mismatch: {context}");
        assert_eq!(block.cb, expected.1, "Cb mismatch: {context}");
        assert_eq!(block.cr, expected.2, "Cr mismatch: {context}");
    }

    fn neutral_entries(n: usize, denom: u32) -> Vec<WeightEntry> {
        let unit = 1i32 << denom;
        let entry = WeightEntry {
            luma_weight: unit,
            luma_offset: 0,
            chroma_weight: [unit, unit],
            chroma_offset: [0, 0],
        };
        vec![entry; n]
    }

    #[test]
    fn zero_mv_identity_for_all_formats_and_depths() {
        for fmt in FORMATS {
            for bd in DEPTHS {
                let pic = make_pic(32, 32, fmt, bd, 7 + u32::from(fmt) * 31 + u32::from(bd));
                let l0: [&[Plane; 3]; 1] = [&pic];
                let l1: [&[Plane; 3]; 1] = [&pic];
                let expected = expected_uni(&pic, 8, 16, 16, fmt, bd, [0, 0]);
                let motion0 = McMotion {
                    flags: 1,
                    mv: [[0, 0], [0, 0]],
                    ref_idx: [0, 0],
                };
                let block0 = predict_block(&l0, &l1, motion0, None, 8, 16, 16, fmt, bd, bd);
                assert_block_eq(&block0, &expected, &format!("zero L0 fmt={fmt} bd={bd}"));
                let motion1 = McMotion {
                    flags: 2,
                    mv: [[0, 0], [0, 0]],
                    ref_idx: [0, 0],
                };
                let block1 = predict_block(&l0, &l1, motion1, None, 8, 16, 16, fmt, bd, bd);
                assert_block_eq(&block1, &expected, &format!("zero L1 fmt={fmt} bd={bd}"));
                if fmt != 0 {
                    let (sx, _) = subsampling(fmt);
                    let nc = 16 >> sx;
                    let expected_blocks = if fmt == 2 { 2 } else { 1 };
                    assert_eq!(block0.cb.len(), expected_blocks);
                    assert_eq!(block0.cr.len(), expected_blocks);
                    assert_eq!(block0.cb[0].2, nc);
                    if fmt == 2 {
                        assert_eq!(block0.cb[1].1, block0.cb[0].1 + nc);
                        assert_eq!(block0.cr[1].1, block0.cr[0].1 + nc);
                    }
                } else {
                    assert!(block0.cb.is_empty() && block0.cr.is_empty());
                }
            }
        }
    }

    #[test]
    fn fractional_and_integer_uni_match_scalar_reference() {
        let mvs = [
            [0i32, 0],
            [1, 0],
            [0, 1],
            [1, 1],
            [2, 3],
            [3, 3],
            [-1, 0],
            [0, -1],
            [-2, -3],
            [5, -7],
            [8, 8],
            [-8, 4],
            [7, 0],
            [0, -7],
            [4, 4],
            [12, -20],
        ];
        for fmt in FORMATS {
            for bd in DEPTHS {
                let pic = make_pic(32, 32, fmt, bd, 101 + u32::from(fmt) * 17 + u32::from(bd));
                let l0: [&[Plane; 3]; 1] = [&pic];
                let l1: [&[Plane; 3]; 1] = [&pic];
                for mv in mvs {
                    let motion = McMotion {
                        flags: 1,
                        mv: [mv, [0, 0]],
                        ref_idx: [0, 0],
                    };
                    let block = predict_block(&l0, &l1, motion, None, 8, 8, 16, fmt, bd, bd);
                    let expected = expected_uni(&pic, 8, 8, 16, fmt, bd, mv);
                    assert_block_eq(&block, &expected, &format!("uni fmt={fmt} bd={bd} mv={mv:?}"));
                }
            }
        }
    }

    #[test]
    fn bi_matches_scalar_reference_for_all_formats_and_depths() {
        let pairs = [
            ([0i32, 0], [0, 0]),
            ([4, -4], [4, -4]),
            ([1, 1], [3, 2]),
            ([2, 0], [0, 2]),
            ([0, 0], [1, 3]),
            ([1, 3], [0, 0]),
            ([-5, 7], [6, -2]),
            ([8, 0], [0, 8]),
            ([12, -20], [-7, 3]),
            ([-1, -1], [-1, -1]),
        ];
        for fmt in FORMATS {
            for bd in DEPTHS {
                let pic0 = make_pic(32, 32, fmt, bd, 211 + u32::from(fmt) * 13 + u32::from(bd));
                let pic1 = make_pic(32, 32, fmt, bd, 307 + u32::from(fmt) * 19 + u32::from(bd));
                let l0: [&[Plane; 3]; 1] = [&pic0];
                let l1: [&[Plane; 3]; 1] = [&pic1];
                for (mv0, mv1) in pairs {
                    let motion = McMotion {
                        flags: 3,
                        mv: [mv0, mv1],
                        ref_idx: [0, 0],
                    };
                    let block = predict_block(&l0, &l1, motion, None, 8, 8, 16, fmt, bd, bd);
                    let expected = expected_bi(&pic0, &pic1, 8, 8, 16, fmt, bd, mv0, mv1);
                    assert_block_eq(&block, &expected, &format!("bi fmt={fmt} bd={bd} mv={mv0:?}/{mv1:?}"));
                }
            }
        }
    }

    #[test]
    fn integer_and_fractional_blocks_have_the_same_shape() {
        for fmt in FORMATS {
            for bd in DEPTHS {
                let pic = make_pic(32, 32, fmt, bd, 999 + u32::from(fmt) + u32::from(bd));
                let l0: [&[Plane; 3]; 1] = [&pic];
                let l1: [&[Plane; 3]; 1] = [&pic];
                let integer = predict_block(
                    &l0,
                    &l1,
                    McMotion {
                        flags: 1,
                        mv: [[4, 0], [0, 0]],
                        ref_idx: [0, 0],
                    },
                    None,
                    8,
                    8,
                    16,
                    fmt,
                    bd,
                    bd,
                );
                let fractional = predict_block(
                    &l0,
                    &l1,
                    McMotion {
                        flags: 1,
                        mv: [[1, 3], [0, 0]],
                        ref_idx: [0, 0],
                    },
                    None,
                    8,
                    8,
                    16,
                    fmt,
                    bd,
                    bd,
                );
                assert_eq!(integer.luma.len(), 16 * 16);
                assert_eq!(fractional.luma.len(), 16 * 16);
                assert_eq!(integer.cb.len(), fractional.cb.len());
                assert_eq!(integer.cr.len(), fractional.cr.len());
                for (a, b) in integer.cb.iter().zip(&fractional.cb) {
                    assert_eq!((a.0, a.1, a.2), (b.0, b.1, b.2));
                    assert_eq!(a.3.len(), b.3.len());
                }
                for (a, b) in integer.cr.iter().zip(&fractional.cr) {
                    assert_eq!((a.0, a.1, a.2), (b.0, b.1, b.2));
                    assert_eq!(a.3.len(), b.3.len());
                }
                assert_ne!(integer.luma, fractional.luma, "fractional luma should differ from integer fmt={fmt} bd={bd}");
            }
        }
    }

    #[test]
    fn out_of_picture_mvs_clamp_without_panic() {
        let mvs = [
            [-13i32, -13],
            [13, 13],
            [-9, 7],
            [9, -7],
            [-400, 400],
            [400, -400],
            [-20_000, 20_000],
            [20_000, -20_000],
            [i32::MAX, i32::MIN],
            [i32::MIN, i32::MAX],
        ];
        for fmt in FORMATS {
            for bd in DEPTHS {
                let pic = make_pic(32, 32, fmt, bd, 55 + u32::from(fmt) * 23 + u32::from(bd));
                let l0: [&[Plane; 3]; 1] = [&pic];
                let l1: [&[Plane; 3]; 1] = [&pic];
                for (x, y) in [(0usize, 0usize), (24, 24), (0, 24), (24, 0)] {
                    for mv in mvs {
                        let motion = McMotion {
                            flags: 1,
                            mv: [mv, [0, 0]],
                            ref_idx: [0, 0],
                        };
                        let block = predict_block(&l0, &l1, motion, None, x, y, 8, fmt, bd, bd);
                        let expected = expected_uni(&pic, x, y, 8, fmt, bd, mv);
                        assert_block_eq(&block, &expected, &format!("oob fmt={fmt} bd={bd} pos=({x},{y}) mv={mv:?}"));
                        let max = (1u16 << bd) - 1;
                        assert!(block.luma.iter().all(|&v| v <= max));
                    }
                }
            }
        }
    }

    #[test]
    fn neutral_weights_equal_unweighted_for_all_formats_and_depths() {
        let denom = 5u32;
        let l0w = neutral_entries(2, denom);
        let l1w = neutral_entries(2, denom);
        let weights = McWeights {
            luma_log2_denom: denom,
            chroma_log2_denom: denom,
            l0: &l0w,
            l1: &l1w,
        };
        let cases = [
            McMotion {
                flags: 1,
                mv: [[0, 0], [0, 0]],
                ref_idx: [0, 0],
            },
            McMotion {
                flags: 1,
                mv: [[5, -7], [0, 0]],
                ref_idx: [1, 0],
            },
            McMotion {
                flags: 2,
                mv: [[0, 0], [3, -2]],
                ref_idx: [0, 1],
            },
            McMotion {
                flags: 3,
                mv: [[1, 2], [3, -1]],
                ref_idx: [1, 1],
            },
        ];
        for fmt in FORMATS {
            for bd in DEPTHS {
                let pic0 = make_pic(32, 32, fmt, bd, 71 + u32::from(fmt) * 29 + u32::from(bd));
                let pic1 = make_pic(32, 32, fmt, bd, 113 + u32::from(fmt) * 37 + u32::from(bd));
                let l0: [&[Plane; 3]; 2] = [&pic0, &pic1];
                let l1: [&[Plane; 3]; 2] = [&pic1, &pic0];
                for motion in cases {
                    let unweighted = predict_block_impl(&l0, &l1, motion, None, 8, 8, 16, fmt, bd, bd, false);
                    let public = predict_block(&l0, &l1, motion, Some(&weights), 8, 8, 16, fmt, bd, bd);
                    let forced = predict_block_impl(&l0, &l1, motion, Some(&weights), 8, 8, 16, fmt, bd, bd, true);
                    assert_eq!(unweighted, public, "neutral public fmt={fmt} bd={bd} motion={motion:?}");
                    assert_eq!(unweighted, forced, "neutral forced weighted fmt={fmt} bd={bd} motion={motion:?}");
                }
            }
        }
    }

    #[test]
    fn weighted_offsets_apply_for_all_formats_and_depths() {
        let denom = 3u32;
        let wgt = 1i32 << denom;
        let (luma_o0, luma_o1) = (2i32, 4i32);
        let (cb_o0, cb_o1) = (1i32, 3i32);
        let (cr_o0, cr_o1) = (-1i32, 1i32);
        let e0 = WeightEntry {
            luma_weight: wgt,
            luma_offset: luma_o0,
            chroma_weight: [wgt, wgt],
            chroma_offset: [cb_o0, cr_o0],
        };
        let e1 = WeightEntry {
            luma_weight: wgt,
            luma_offset: luma_o1,
            chroma_weight: [wgt, wgt],
            chroma_offset: [cb_o1, cr_o1],
        };
        let wl0 = [e0];
        let wl1 = [e1];
        let weights = McWeights {
            luma_log2_denom: denom,
            chroma_log2_denom: denom,
            l0: &wl0,
            l1: &wl1,
        };
        for fmt in FORMATS {
            for bd in DEPTHS {
                let max = (1i32 << bd) - 1;
                let (y0, y1) = (max / 3, max / 4);
                let (c0, c1) = (max / 2, max / 3);
                let (r0, r1) = (max * 2 / 3, max / 5);
                let pic0 = flat_pic(32, 32, fmt, y0 as u16, c0 as u16, r0 as u16);
                let pic1 = flat_pic(32, 32, fmt, y1 as u16, c1 as u16, r1 as u16);
                let l0: [&[Plane; 3]; 1] = [&pic0];
                let l1: [&[Plane; 3]; 1] = [&pic1];
                let mv0 = [5i32, -7i32];
                let mv1 = [-2i32, 3i32];

                let uni = predict_block(
                    &l0,
                    &l1,
                    McMotion {
                        flags: 1,
                        mv: [mv0, [0, 0]],
                        ref_idx: [0, 0],
                    },
                    Some(&weights),
                    8,
                    8,
                    16,
                    fmt,
                    bd,
                    bd,
                );
                let ey = (y0 + luma_o0).clamp(0, max) as u16;
                let ecb = (c0 + cb_o0).clamp(0, max) as u16;
                let ecr = (r0 + cr_o0).clamp(0, max) as u16;
                assert!(uni.luma.iter().all(|&v| v == ey), "weighted uni luma fmt={fmt} bd={bd}");
                assert!(uni.cb.iter().all(|b| b.3.iter().all(|&v| v == ecb)), "weighted uni Cb fmt={fmt} bd={bd}");
                assert!(uni.cr.iter().all(|b| b.3.iter().all(|&v| v == ecr)), "weighted uni Cr fmt={fmt} bd={bd}");

                let bi = predict_block(
                    &l0,
                    &l1,
                    McMotion {
                        flags: 3,
                        mv: [mv0, mv1],
                        ref_idx: [0, 0],
                    },
                    Some(&weights),
                    8,
                    8,
                    16,
                    fmt,
                    bd,
                    bd,
                );
                let ey = ((y0 + y1 + luma_o0 + luma_o1 + 1) >> 1).clamp(0, max) as u16;
                let ecb = ((c0 + c1 + cb_o0 + cb_o1 + 1) >> 1).clamp(0, max) as u16;
                let ecr = ((r0 + r1 + cr_o0 + cr_o1 + 1) >> 1).clamp(0, max) as u16;
                assert!(bi.luma.iter().all(|&v| v == ey), "weighted bi luma fmt={fmt} bd={bd}");
                assert!(bi.cb.iter().all(|b| b.3.iter().all(|&v| v == ecb)), "weighted bi Cb fmt={fmt} bd={bd}");
                assert!(bi.cr.iter().all(|b| b.3.iter().all(|&v| v == ecr)), "weighted bi Cr fmt={fmt} bd={bd}");
            }
        }
    }

    #[test]
    fn luma_sad_counts_absolute_differences() {
        let mut p = Plane::new(8, 8);
        for y in 0..8 {
            for x in 0..8 {
                p.set(x, y, (x + y) as u16);
            }
        }
        let pred: Vec<u16> = (0..64).map(|i| ((i % 8) + (i / 8)) as u16).collect();
        assert_eq!(luma_sad(&p, 0, 0, 8, &pred), 0);
        let shifted: Vec<u16> = pred.iter().map(|&v| v + 1).collect();
        assert_eq!(luma_sad(&p, 0, 0, 8, &shifted), 64);
    }
}
