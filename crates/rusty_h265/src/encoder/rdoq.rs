//! Rate-distortion optimised quantisation.
//!
//! Works on coefficients already divided by the quantiser step, so distortion
//! is measured in squared levels and `lambda` is the picture lambda divided by
//! the squared step. Rates come from the live CABAC context states, following
//! the syntax order of [`super::residual_enc::encode_residual_block`].

// Fused multiply-add is a library call on baseline x86-64.
#![allow(clippy::suboptimal_flops)]

use super::cabac_enc::ENTROPY_BITS;
use crate::cabac::{Contexts, CTX_CSBF, CTX_GT1, CTX_GT2, CTX_LAST_X_PREFIX, CTX_LAST_Y_PREFIX, CTX_SIG};
use crate::tables::scan_set;

const BIT: f32 = 1.0 / 32768.0;

#[inline]
fn cost(ctx: &Contexts, idx: usize, bin: u8) -> f32 {
    ENTROPY_BITS[usize::from((ctx.0[idx] ^ bin) & 127)] as f32 * BIT
}

/// Bits of `coeff_abs_level_remaining`.
#[inline]
fn remaining_bits(rem: u32, rice: u32) -> f32 {
    if rem < (3 << rice) {
        ((rem >> rice) + 1 + rice) as f32
    } else {
        let l = ((rem >> rice) - 2).ilog2();
        (3 + l + 1 + l + rice) as f32
    }
}

/// `greater1`/`greater2`/remaining bits of one non-zero level (sign included).
#[inline]
fn level_bits(level: u32, g1: [f32; 2], g2: [f32; 2], c1_idx: u32, c2_idx: u32, rice: u32) -> f32 {
    let base = if c1_idx < 8 { 2 + u32::from(c2_idx == 0) } else { 1 };
    let mut bits = 1.0;
    if level >= base {
        bits += remaining_bits(level - base, rice);
        if c1_idx < 8 {
            bits += g1[1];
            if c2_idx == 0 {
                bits += g2[1];
            }
        }
    } else if level == 1 {
        bits += g1[0];
    } else {
        bits += g1[1] + g2[0];
    }
    bits
}

/// Bits of the last-position prefix and suffix for every coordinate `0..n`.
fn last_pos_bits(ctx: &Contexts, base: usize, log2: usize, c_idx: usize, out: &mut [f32; 32]) {
    let (off, shift) = if c_idx == 0 { (3 * (log2 - 2) + ((log2 - 1) >> 2), (log2 + 1) >> 2) } else { (15, log2 - 2) };
    let cmax = (log2 << 1) - 1;
    let mut ones = 0.0;
    let mut pos = 0usize;
    for prefix in 0..=cmax {
        let stop = if prefix < cmax { cost(ctx, base + off + (prefix >> shift), 0) } else { 0.0 };
        let suffix = if prefix > 3 { (prefix >> 1) - 1 } else { 0 };
        for _ in 0..1usize << suffix {
            out[pos] = ones + stop + suffix as f32;
            pos += 1;
        }
        if prefix < cmax {
            ones += cost(ctx, base + off + (prefix >> shift), 1);
        }
    }
}

/// Quantise one block. `q` holds coefficient magnitudes in units of the
/// quantiser step (raster order), `coef` their signs. `cbf_bits` is the rate of
/// coding the block's coded-block flag as 0 and as 1. Returns the number of
/// non-zero levels and the bounding box `(columns, rows)` that holds them.
#[allow(clippy::too_many_arguments)]
pub(super) fn quantise<const NN: usize>(
    ctx: &Contexts,
    q: &[f32; NN],
    coef: &[i32; NN],
    log2: usize,
    c_idx: usize,
    scan_idx: usize,
    lambda: f32,
    cbf_bits: [f32; 2],
    levels: &mut [i32],
) -> (usize, usize, usize) {
    let n = 1usize << log2;
    debug_assert_eq!(n * n, NN);
    let log2sb = log2 - 2;
    let nsb = 1usize << log2sb;
    let sc = scan_set(log2sb, scan_idx);
    let sig_base = CTX_SIG + if c_idx == 0 { 0 } else { 27 };
    let gt1_base = CTX_GT1 + if c_idx == 0 { 0 } else { 16 };
    let gt2_base = CTX_GT2 + if c_idx == 0 { 0 } else { 4 };
    levels[..NN].fill(0);

    // Per scan position: chosen level, its cost, the cost of its significance
    // flag, and the cost of having coded a zero there.
    let mut lev = [0u16; NN];
    let mut cost_coef = [0f32; NN];
    let mut cost_sig = [0f32; NN];
    let mut cost_zero = [0f32; NN];
    let mut sb_flag = [0f32; 64];
    let mut coded = 0u64;
    let mut csbf = 0u64;
    let mut c1 = 1usize;
    let mut started = false;
    let mut top = 0usize;
    // Cost of everything after the first considered coefficient, and the
    // all-zero cost of the whole block.
    let mut block_zero = 0f32;
    let mut total = 0f32;

    for i in (0..nsb * nsb).rev() {
        let (xs, ys) = (usize::from(sc.sb[i].0), usize::from(sc.sb[i].1));
        let mut v = [0f32; 16];
        let mut biggest = 0f32;
        for np in 0..16 {
            let (xp, yp) = (usize::from(sc.pos[np].0), usize::from(sc.pos[np].1));
            v[np] = q[((ys << 2) + yp) * n + (xs << 2) + xp];
            biggest = biggest.max(v[np]);
        }
        let mut zero = 0f32;
        for np in 0..16 {
            cost_zero[i * 16 + np] = v[np] * v[np];
            zero += v[np] * v[np];
        }
        block_zero += zero;
        if !started && biggest < 0.5 {
            total += zero;
            continue;
        }
        let right = xs + 1 < nsb && (csbf >> ((xs + 1) * 8 + ys)) & 1 != 0;
        let below = ys + 1 < nsb && (csbf >> (xs * 8 + ys + 1)) & 1 != 0;
        let sb_ctx = CTX_CSBF + usize::from(right || below) + if c_idx == 0 { 0 } else { 2 };
        let mid = i > 0 && started;
        if mid && biggest < 0.5 {
            // Nothing can be coded here: only the zero flag is paid for.
            sb_flag[i] = lambda * cost(ctx, sb_ctx, 0);
            total += zero + sb_flag[i];
            // The greater1 run state is carried unchanged past empty groups.
            continue;
        }
        let prev = usize::from(right) | (usize::from(below) << 1);
        let (sig_row, sig_off): (&[u8; 16], usize) = if log2 == 2 {
            (sc.sig_4x4, 0)
        } else if c_idx == 0 {
            let o = if xs > 0 || ys > 0 { 3 } else { 0 };
            (
                &sc.sig_nb[prev],
                o + if log2 == 3 {
                    if scan_idx == 0 {
                        9
                    } else {
                        15
                    }
                } else {
                    21
                },
            )
        } else {
            (&sc.sig_nb[prev], if log2 == 3 { 9 } else { 12 })
        };
        let ctx_set = (if i == 0 || c_idx > 0 { 0 } else { 2 }) + usize::from(c1 == 0);
        let c1_before = c1;
        c1 = 1;
        let g1_ctx = gt1_base + ctx_set * 4;
        let g2 = [cost(ctx, gt2_base + ctx_set, 0), cost(ctx, gt2_base + ctx_set, 1)];
        let (mut c1_idx, mut c2_idx, mut rice) = (0u32, 0u32, 0u32);
        let mut sb_cost = 0f32;
        let mut nz = 0u32;
        let mut nz_before_dc = 0u32;
        let started_before = started;
        let mut sig_dc = 0f32;
        for np in (0..16).rev() {
            let at = i * 16 + np;
            let a = v[np];
            let max = (a + 0.5) as u32;
            if !started {
                if max == 0 {
                    total += cost_zero[at];
                    continue;
                }
                started = true;
                top = at;
            }
            let is_top = at == top;
            let sig_ctx = sig_base + if i == 0 && np == 0 { 0 } else { usize::from(sig_row[np]) + sig_off };
            let sig = if is_top { [0.0, 0.0] } else { [lambda * cost(ctx, sig_ctx, 0), lambda * cost(ctx, sig_ctx, 1)] };
            let mut best = (f32::INFINITY, 0u32);
            if max < 3 && !is_top {
                best = (cost_zero[at] + sig[0], 0);
            }
            if max > 0 {
                let g1 = [cost(ctx, g1_ctx + c1, 0), cost(ctx, g1_ctx + c1, 1)];
                for l in (max.max(2) - 1..=max).rev() {
                    let d = a - l as f32;
                    let c = d * d + lambda * level_bits(l, g1, g2, c1_idx, c2_idx, rice) + sig[1];
                    if c < best.0 {
                        best = (c, l);
                    }
                }
            }
            let l = best.1;
            lev[at] = l.min(32767) as u16;
            cost_coef[at] = best.0;
            cost_sig[at] = if l > 0 { sig[1] } else { sig[0] };
            sb_cost += best.0;
            if np == 0 {
                sig_dc = cost_sig[at];
            }
            if l > 0 {
                nz += 1;
                nz_before_dc += u32::from(np > 0);
                let base = if c1_idx < 8 { 2 + u32::from(c2_idx == 0) } else { 1 };
                if l >= base && l > 3 << rice {
                    rice = (rice + 1).min(4);
                }
                if c1_idx < 8 {
                    if l > 1 {
                        c1 = 0;
                        c2_idx += 1;
                    } else if (1..3).contains(&c1) {
                        c1 += 1;
                    }
                }
                c1_idx += 1;
            }
        }
        if mid && started_before {
            // An intermediate group codes a flag, may infer its DC, and can be
            // dropped as a whole when that is cheaper.
            let drop_cost = zero + lambda * cost(ctx, sb_ctx, 0);
            if nz == 0 {
                sb_flag[i] = lambda * cost(ctx, sb_ctx, 0);
                total += drop_cost;
                c1 = c1_before;
                for np in 0..16 {
                    cost_coef[i * 16 + np] = cost_zero[i * 16 + np];
                    cost_sig[i * 16 + np] = 0.0;
                }
                continue;
            }
            if nz_before_dc == 0 {
                sb_cost -= sig_dc;
                cost_coef[i * 16] -= sig_dc;
                cost_sig[i * 16] = 0.0;
            }
            let keep_cost = sb_cost + lambda * cost(ctx, sb_ctx, 1);
            if drop_cost < keep_cost {
                for np in 0..16 {
                    let at = i * 16 + np;
                    lev[at] = 0;
                    cost_coef[at] = cost_zero[at];
                    cost_sig[at] = 0.0;
                }
                sb_flag[i] = lambda * cost(ctx, sb_ctx, 0);
                total += drop_cost;
                c1 = c1_before;
                continue;
            }
            sb_flag[i] = lambda * cost(ctx, sb_ctx, 1);
            total += keep_cost;
        } else {
            total += sb_cost;
        }
        coded |= 1 << i;
        csbf |= 1 << (xs * 8 + ys);
    }
    if !started {
        return (0, 0, 0);
    }

    // Choose the last significant position. `total` is the cost with the last
    // coefficient at `top` minus its position bits; walking down, coefficients
    // above the candidate become free zeros.
    let mut last_x = [0f32; 32];
    let mut last_y = [0f32; 32];
    last_pos_bits(ctx, CTX_LAST_X_PREFIX, log2, c_idx, &mut last_x);
    last_pos_bits(ctx, CTX_LAST_Y_PREFIX, log2, c_idx, &mut last_y);
    let mut best_cost = block_zero + lambda * cbf_bits[0];
    let mut best_last: Option<usize> = None;
    let mut running = total + lambda * cbf_bits[1];
    'search: for i in (0..=top >> 4).rev() {
        running -= sb_flag[i];
        if (coded >> i) & 1 == 0 {
            continue;
        }
        let (xs, ys) = (usize::from(sc.sb[i].0), usize::from(sc.sb[i].1));
        let first = if i == top >> 4 { top & 15 } else { 15 };
        for np in (0..=first).rev() {
            let at = i * 16 + np;
            if lev[at] > 0 {
                let x = (xs << 2) + usize::from(sc.pos[np].0);
                let y = (ys << 2) + usize::from(sc.pos[np].1);
                let (tx, ty) = if scan_idx == 2 { (y, x) } else { (x, y) };
                let c = running - cost_sig[at] + lambda * (last_x[tx] + last_y[ty]);
                if c < best_cost {
                    best_cost = c;
                    best_last = Some(at);
                }
                if lev[at] > 1 {
                    break 'search;
                }
            }
            running += cost_zero[at] - cost_coef[at];
        }
    }
    let Some(last) = best_last else {
        return (0, 0, 0);
    };
    let (mut count, mut w, mut h) = (0usize, 0usize, 0usize);
    for (at, &l) in lev[..=last].iter().enumerate() {
        if l == 0 {
            continue;
        }
        let (xs, ys) = (usize::from(sc.sb[at >> 4].0), usize::from(sc.sb[at >> 4].1));
        let x = (xs << 2) + usize::from(sc.pos[at & 15].0);
        let y = (ys << 2) + usize::from(sc.pos[at & 15].1);
        let i = y * n + x;
        levels[i] = if coef[i] < 0 { -i32::from(l) } else { i32::from(l) };
        count += 1;
        w = w.max(x + 1);
        h = h.max(y + 1);
    }
    (count, w, h)
}
