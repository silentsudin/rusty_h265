//! Encoder-side SAO edge-statistics kernels.
//!
//! SAO parameter search needs per-edge-category counts, error sums and squared
//! error sums. The scalar path is the oracle; the NEON and AVX2 twins perform the same
//! per-sample arithmetic in the same raster order, so the resulting statistics
//! (and therefore the chosen SAO syntax) are identical.

/// One edge-class direction pair.
pub type EdgeDir = ((i32, i32), (i32, i32));

/// Per-category statistics in `edgeIdx` order: categories 1, 2, 3, 4.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EdgeStats {
    pub count: [u32; 4],
    pub sum: [i64; 4],
    pub sumsq: [i64; 4],
}

/// Statistics for one edge direction over an interior rectangle.
///
/// `src`/`rec` are 8-bit sample planes stored as `u16`. The rectangle and both
/// neighbour footprints must lie inside the supplied planes. The caller uses
/// this only for CTB interiors; picture/tile boundaries keep the scalar
/// availability-aware path in the encoder.
pub fn edge_stats_8bit(
    src: &[u16],
    src_stride: usize,
    rec: &[u16],
    rec_stride: usize,
    rec_width: usize,
    rec_height: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    da: (i32, i32),
    db: (i32, i32),
) -> EdgeStats {
    assert!(x0 < x1 && y0 < y1, "edge stats rectangle must be non-empty");
    assert!(x1 <= src_stride && y1 <= src.len() / src_stride.max(1), "source rectangle out of bounds");
    assert!(rec_stride >= rec_width && rec.len() >= rec_stride * rec_height, "reconstruction plane too small");
    let inside = |dx: i32, dy: i32| {
        let nx0 = x0 as i64 + i64::from(dx);
        let ny0 = y0 as i64 + i64::from(dy);
        let nx1 = x1 as i64 + i64::from(dx);
        let ny1 = y1 as i64 + i64::from(dy);
        nx0 >= 0 && ny0 >= 0 && nx1 <= rec_width as i64 && ny1 <= rec_height as i64
    };
    assert!(inside(da.0, da.1) && inside(db.0, db.1), "edge neighbour footprint out of bounds");
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if (x1 - x0) % 8 == 0 {
            // SAFETY: rectangle and neighbour footprints were checked above;
            // the NEON loop only loads eight-sample chunks inside them.
            return unsafe { edge_stats_neon(src, src_stride, rec, rec_stride, x0, y0, x1, y1, da, db) };
        }
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if (x1 - x0) % 8 == 0 && (x1 - x0).saturating_mul(y1 - y0) <= crate::enc_x86::EDGE_MAX_AREA && crate::isa() == crate::Isa::Avx2 {
            // SAFETY: AVX2 was detected; rectangle and neighbour footprints were
            // checked above.
            return unsafe { crate::enc_x86::edge_stats(src, src_stride, rec, rec_stride, x0, y0, x1, y1, (da, db)) };
        }
    }
    edge_stats_scalar(src, src_stride, rec, rec_stride, x0, y0, x1, y1, da, db)
}

/// Statistics for up to four edge directions in one pass. The center and
/// source samples are shared, so the reconstruction is read once per sample
/// instead of once per direction.
pub fn edge_stats_8bit4(
    src: &[u16],
    src_stride: usize,
    rec: &[u16],
    rec_stride: usize,
    rec_width: usize,
    rec_height: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    dirs: &[EdgeDir],
) -> [EdgeStats; 4] {
    assert!(dirs.len() <= 4);
    assert!(x0 < x1 && y0 < y1, "edge stats rectangle must be non-empty");
    assert!(x1 <= src_stride && y1 <= src.len() / src_stride.max(1), "source rectangle out of bounds");
    assert!(rec_stride >= rec_width && rec.len() >= rec_stride * rec_height, "reconstruction plane too small");
    for &(da, db) in dirs {
        for (dx, dy) in [da, db] {
            let nx0 = x0 as i64 + i64::from(dx);
            let ny0 = y0 as i64 + i64::from(dy);
            let nx1 = x1 as i64 + i64::from(dx);
            let ny1 = y1 as i64 + i64::from(dy);
            assert!(nx0 >= 0 && ny0 >= 0 && nx1 <= rec_width as i64 && ny1 <= rec_height as i64, "edge neighbour footprint out of bounds");
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if (x1 - x0) % 8 == 0 {
            // SAFETY: rectangle and neighbour footprints were checked above;
            // the NEON loop only loads eight-sample chunks inside them.
            return unsafe { edge_stats_neon4(src, src_stride, rec, rec_stride, x0, y0, x1, y1, dirs) };
        }
    }
    let mut out = [EdgeStats::default(); 4];
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if (x1 - x0) % 8 == 0 && (x1 - x0).saturating_mul(y1 - y0) <= crate::enc_x86::EDGE_MAX_AREA && crate::isa() == crate::Isa::Avx2 {
            // SAFETY: AVX2 was detected; rectangle and neighbour footprints were
            // checked above.
            for (slot, &dir) in out.iter_mut().zip(dirs) {
                *slot = unsafe { crate::enc_x86::edge_stats(src, src_stride, rec, rec_stride, x0, y0, x1, y1, dir) };
            }
            return out;
        }
    }
    for (a, &(da, db)) in dirs.iter().enumerate() {
        out[a] = edge_stats_scalar(src, src_stride, rec, rec_stride, x0, y0, x1, y1, da, db);
    }
    out
}

fn edge_stats_scalar(src: &[u16], src_stride: usize, rec: &[u16], rec_stride: usize, x0: usize, y0: usize, x1: usize, y1: usize, da: (i32, i32), db: (i32, i32)) -> EdgeStats {
    let mut out = EdgeStats::default();
    for y in y0..y1 {
        for x in x0..x1 {
            let v = i32::from(rec[y * rec_stride + x]);
            let a = i32::from(rec[((y as i32 + da.1) as usize) * rec_stride + (x as i32 + da.0) as usize]);
            let b = i32::from(rec[((y as i32 + db.1) as usize) * rec_stride + (x as i32 + db.0) as usize]);
            let e = 2 + (v > a) as i32 - (v < a) as i32 + (v > b) as i32 - (v < b) as i32;
            let k = [1u8, 2, 0, 3, 4][e as usize];
            if k != 0 {
                let d = i32::from(src[y * src_stride + x]) - v;
                let idx = (k as usize - 1) & 3;
                out.count[idx] += 1;
                out.sum[idx] += i64::from(d);
                out.sumsq[idx] += i64::from(d * d);
            }
        }
    }
    out
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn edge_stats_neon(src: &[u16], src_stride: usize, rec: &[u16], rec_stride: usize, x0: usize, y0: usize, x1: usize, y1: usize, da: (i32, i32), db: (i32, i32)) -> EdgeStats {
    use std::arch::aarch64::*;
    let zero = vdupq_n_s32(0);
    let mut sums = [zero; 4];
    let mut sumsq = [zero; 4];
    let mut counts = [vdupq_n_u32(0); 4];
    let one16 = vdupq_n_u16(1);
    let two16 = vdupq_n_u16(2);
    let categories = [0u16, 1, 3, 4];
    let sp = src.as_ptr();
    let rp = rec.as_ptr();
    for y in y0..y1 {
        let row = y * rec_stride;
        let srow = y * src_stride;
        let aoff = (y as i32 + da.1) as usize * rec_stride;
        let boff = (y as i32 + db.1) as usize * rec_stride;
        let mut x = x0;
        while x < x1 {
            // SAFETY: the caller proved the center and neighbour footprints;
            // x1-x0 is a multiple of eight, so these loads stay in bounds.
            let v = unsafe { vld1q_u16(rp.add(row + x)) };
            let s = unsafe { vld1q_u16(sp.add(srow + x)) };
            let a = unsafe { vld1q_u16(rp.add(aoff + (x as i32 + da.0) as usize)) };
            let b = unsafe { vld1q_u16(rp.add(boff + (x as i32 + db.0) as usize)) };
            let sv = vreinterpretq_s16_u16(s);
            let vv = vreinterpretq_s16_u16(v);
            let d16 = vsubq_s16(sv, vv);
            let d_lo = vmovl_s16(vget_low_s16(d16));
            let d_hi = vmovl_s16(vget_high_s16(d16));
            let d2_lo = vmulq_s32(d_lo, d_lo);
            let d2_hi = vmulq_s32(d_hi, d_hi);
            let gt_a = vandq_u16(vcgtq_u16(v, a), one16);
            let lt_a = vandq_u16(vcltq_u16(v, a), one16);
            let gt_b = vandq_u16(vcgtq_u16(v, b), one16);
            let lt_b = vandq_u16(vcltq_u16(v, b), one16);
            let e = vaddq_u16(vaddq_u16(vsubq_u16(gt_a, lt_a), vsubq_u16(gt_b, lt_b)), two16);
            for k in 0..4 {
                let m16 = vceqq_u16(e, vdupq_n_u16(categories[k]));
                let m_lo = vmovl_s16(vget_low_s16(vreinterpretq_s16_u16(m16)));
                let m_hi = vmovl_s16(vget_high_s16(vreinterpretq_s16_u16(m16)));
                sums[k] = vaddq_s32(sums[k], vandq_s32(d_lo, m_lo));
                sums[k] = vaddq_s32(sums[k], vandq_s32(d_hi, m_hi));
                sumsq[k] = vaddq_s32(sumsq[k], vandq_s32(d2_lo, m_lo));
                sumsq[k] = vaddq_s32(sumsq[k], vandq_s32(d2_hi, m_hi));
                counts[k] = vsubq_u32(counts[k], vreinterpretq_u32_s32(m_lo));
                counts[k] = vsubq_u32(counts[k], vreinterpretq_u32_s32(m_hi));
            }
            x += 8;
        }
    }
    EdgeStats {
        count: [vaddvq_u32(counts[0]), vaddvq_u32(counts[1]), vaddvq_u32(counts[2]), vaddvq_u32(counts[3])],
        sum: [
            i64::from(vaddvq_s32(sums[0])),
            i64::from(vaddvq_s32(sums[1])),
            i64::from(vaddvq_s32(sums[2])),
            i64::from(vaddvq_s32(sums[3])),
        ],
        sumsq: [
            i64::from(vaddvq_s32(sumsq[0])),
            i64::from(vaddvq_s32(sumsq[1])),
            i64::from(vaddvq_s32(sumsq[2])),
            i64::from(vaddvq_s32(sumsq[3])),
        ],
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn edge_stats_neon4(src: &[u16], src_stride: usize, rec: &[u16], rec_stride: usize, x0: usize, y0: usize, x1: usize, y1: usize, dirs: &[EdgeDir]) -> [EdgeStats; 4] {
    use std::arch::aarch64::*;
    let zero = vdupq_n_s32(0);
    let mut sums = [[zero; 4]; 4];
    let mut sumsq = [[zero; 4]; 4];
    let mut counts = [[vdupq_n_u32(0); 4]; 4];
    let one16 = vdupq_n_u16(1);
    let two16 = vdupq_n_u16(2);
    let categories = [0u16, 1, 3, 4];
    let sp = src.as_ptr();
    let rp = rec.as_ptr();
    let nd = dirs.len();
    for y in y0..y1 {
        let row = y * rec_stride;
        let srow = y * src_stride;
        let mut x = x0;
        while x < x1 {
            // SAFETY: caller proved the center footprint; x1-x0 is a
            // multiple of eight, so these loads stay in bounds.
            let v = unsafe { vld1q_u16(rp.add(row + x)) };
            let s = unsafe { vld1q_u16(sp.add(srow + x)) };
            let sv = vreinterpretq_s16_u16(s);
            let vv = vreinterpretq_s16_u16(v);
            let d16 = vsubq_s16(sv, vv);
            let d_lo = vmovl_s16(vget_low_s16(d16));
            let d_hi = vmovl_s16(vget_high_s16(d16));
            let d2_lo = vmulq_s32(d_lo, d_lo);
            let d2_hi = vmulq_s32(d_hi, d_hi);
            for a in 0..nd {
                let (da, db) = dirs[a];
                let aoff = (y as i32 + da.1) as usize * rec_stride;
                let boff = (y as i32 + db.1) as usize * rec_stride;
                let av = unsafe { vld1q_u16(rp.add(aoff + (x as i32 + da.0) as usize)) };
                let bv = unsafe { vld1q_u16(rp.add(boff + (x as i32 + db.0) as usize)) };
                let gt_a = vandq_u16(vcgtq_u16(v, av), one16);
                let lt_a = vandq_u16(vcltq_u16(v, av), one16);
                let gt_b = vandq_u16(vcgtq_u16(v, bv), one16);
                let lt_b = vandq_u16(vcltq_u16(v, bv), one16);
                let e = vaddq_u16(vaddq_u16(vsubq_u16(gt_a, lt_a), vsubq_u16(gt_b, lt_b)), two16);
                for k in 0..4 {
                    let m16 = vceqq_u16(e, vdupq_n_u16(categories[k]));
                    let m_lo = vmovl_s16(vget_low_s16(vreinterpretq_s16_u16(m16)));
                    let m_hi = vmovl_s16(vget_high_s16(vreinterpretq_s16_u16(m16)));
                    sums[a][k] = vaddq_s32(sums[a][k], vandq_s32(d_lo, m_lo));
                    sums[a][k] = vaddq_s32(sums[a][k], vandq_s32(d_hi, m_hi));
                    sumsq[a][k] = vaddq_s32(sumsq[a][k], vandq_s32(d2_lo, m_lo));
                    sumsq[a][k] = vaddq_s32(sumsq[a][k], vandq_s32(d2_hi, m_hi));
                    counts[a][k] = vsubq_u32(counts[a][k], vreinterpretq_u32_s32(m_lo));
                    counts[a][k] = vsubq_u32(counts[a][k], vreinterpretq_u32_s32(m_hi));
                }
            }
            x += 8;
        }
    }
    let mut out = [EdgeStats::default(); 4];
    for a in 0..nd {
        out[a] = EdgeStats {
            count: [vaddvq_u32(counts[a][0]), vaddvq_u32(counts[a][1]), vaddvq_u32(counts[a][2]), vaddvq_u32(counts[a][3])],
            sum: [
                i64::from(vaddvq_s32(sums[a][0])),
                i64::from(vaddvq_s32(sums[a][1])),
                i64::from(vaddvq_s32(sums[a][2])),
                i64::from(vaddvq_s32(sums[a][3])),
            ],
            sumsq: [
                i64::from(vaddvq_s32(sumsq[a][0])),
                i64::from(vaddvq_s32(sumsq[a][1])),
                i64::from(vaddvq_s32(sumsq[a][2])),
                i64::from(vaddvq_s32(sumsq[a][3])),
            ],
        };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }

    #[test]
    fn edge_stats_matches_scalar() {
        let dirs = [((-1i32, 0i32), (1i32, 0i32)), ((0, -1), (0, 1)), ((-1, -1), (1, 1)), ((1, -1), (-1, 1))];
        let mut st = 0x1234_5678u32;
        for &(w, h) in &[(32usize, 32usize), (16, 16), (24, 8), (8, 8)] {
            let stride = w + 5;
            let rec_w = w + 4;
            let rec_h = h + 4;
            let src: Vec<u16> = (0..stride * (h + 2)).map(|_| (lcg(&mut st) >> 16) as u16 & 0xFF).collect();
            let rec: Vec<u16> = (0..stride * rec_h).map(|_| (lcg(&mut st) >> 16) as u16 & 0xFF).collect();
            for &(da, db) in &dirs {
                let got = edge_stats_8bit(&src, stride, &rec, stride, rec_w, rec_h, 2, 2, 2 + w, 2 + h, da, db);
                let want = edge_stats_scalar(&src, stride, &rec, stride, 2, 2, 2 + w, 2 + h, da, db);
                assert_eq!(got, want, "{w}x{h} da={da:?} db={db:?}");
            }
        }
    }
}
