//! AVX2 twins of the encoder-side kernels (`fdct`, `sao_stats`, the SAD family
//! and the split gradient).
//!
//! These entry points used to be NEON-only, so an x86-64 encoder ran the scalar
//! path for the motion-search SAD, the forward DCT and the SAO edge statistics.
//! Every function computes exactly what its scalar twin computes; the SAD
//! early-outs differ only in *which* partial sum above `limit` they return.

use crate::sao_stats::{EdgeDir, EdgeStats};
use std::arch::x86_64::*;

/// Sum of the eight `i32` lanes.
#[target_feature(enable = "avx2")]
fn hsum(v: __m256i) -> i32 {
    let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0x4e>(s));
    _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<0xb1>(s)))
}

/// Pairwise-widen sixteen `u16` lanes into eight `u32` sums, for any `u16`.
#[target_feature(enable = "avx2")]
fn widen(v: __m256i) -> __m256i {
    _mm256_add_epi32(_mm256_and_si256(v, _mm256_set1_epi32(0xffff)), _mm256_srli_epi32::<16>(v))
}

#[target_feature(enable = "avx2")]
fn absdiff(a: __m256i, b: __m256i) -> __m256i {
    _mm256_or_si256(_mm256_subs_epu16(a, b), _mm256_subs_epu16(b, a))
}

/// Load sixteen samples, or eight with the upper lanes zeroed.
///
/// # Safety
/// `p` must be readable for sixteen (`wide`) or eight samples.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load(p: *const u16, wide: bool) -> __m256i {
    // SAFETY: this function's contract.
    unsafe {
        if wide {
            _mm256_loadu_si256(p.cast())
        } else {
            _mm256_zextsi128_si256(_mm_loadu_si128(p.cast()))
        }
    }
}

/// # Safety
/// `w` is a multiple of eight and both `w x h` footprints are readable.
#[target_feature(enable = "avx2")]
pub unsafe fn sad_limit(a: *const u16, a_stride: usize, b: *const u16, b_stride: usize, w: usize, h: usize, limit: u32) -> u32 {
    let mut acc = _mm256_setzero_si256();
    for y in 0..h {
        let mut x = 0;
        while x < w {
            let wide = x + 16 <= w;
            // SAFETY: `x + 8 <= w` (`x + 16 <= w` when wide) and `y < h`.
            let (va, vb) = unsafe { (load(a.add(y * a_stride + x), wide), load(b.add(y * b_stride + x), wide)) };
            acc = _mm256_add_epi32(acc, widen(absdiff(va, vb)));
            x += if wide { 16 } else { 8 };
        }
        if y & 3 == 3 {
            let partial = hsum(acc) as u32;
            if partial > limit {
                return partial;
            }
        }
    }
    hsum(acc) as u32
}

/// # Safety
/// `base` addresses a readable `size x size` block; `size` is a nonzero
/// multiple of eight.
#[target_feature(enable = "avx2")]
pub unsafe fn split_grad(base: *const u16, stride: usize, size: usize, threshold: u32) -> (u32, u32, u32, bool) {
    let mut acc = _mm256_setzero_si256();
    let mut max = _mm256_setzero_si256();
    let limit = _mm256_set1_epi16(threshold.min(0xffff) as u16 as i16);
    let low7 = _mm_srli_si128::<2>(_mm_set1_epi16(-1));
    for y in 0..size {
        // SAFETY: `y < size`.
        let cur = unsafe { base.add(y * stride) };
        let mut add = |d: __m256i| {
            acc = _mm256_add_epi32(acc, widen(d));
            max = _mm256_max_epu16(max, d);
        };
        // Horizontal differences: whole chunks while the load at `x + 1` stays
        // in the block, then the last seven from one shifted load.
        let mut x = 0;
        while x + 8 < size {
            let wide = x + 16 < size;
            // SAFETY: the load at `x + 1` ends at `x + 9` or `x + 17`, `<= size`.
            let (a, b) = unsafe { (load(cur.add(x), wide), load(cur.add(x + 1), wide)) };
            add(absdiff(a, b));
            x += if wide { 16 } else { 8 };
        }
        // SAFETY: the last eight samples of the row.
        let t = unsafe { _mm_loadu_si128(cur.add(size - 8).cast()) };
        add(absdiff(_mm256_zextsi128_si256(_mm_and_si128(t, low7)), _mm256_zextsi128_si256(_mm_srli_si128::<2>(t))));
        if y + 1 < size {
            let mut x = 0;
            while x < size {
                let wide = x + 16 <= size;
                // SAFETY: `y + 1 < size`, and the chunk ends at or before `size`.
                let (a, b) = unsafe { (load(cur.add(x), wide), load(cur.add(stride + x), wide)) };
                add(absdiff(a, b));
                x += if wide { 16 } else { 8 };
            }
        }
        let over = _mm256_subs_epu16(max, limit);
        if _mm256_testz_si256(over, over) == 0 {
            return (0, 0, 0, true);
        }
    }
    let mut lanes = [0u16; 16];
    // SAFETY: `lanes` is exactly one vector.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), max) };
    let max = lanes.iter().fold(0, |m, &v| m.max(v));
    (hsum(acc) as u32, (2 * size * (size - 1)) as u32, u32::from(max), false)
}

/// Largest rectangle [`edge_stats`] accepts: `area * 255^2` must fit `i32`.
pub const EDGE_MAX_AREA: usize = 64 * 64;

/// Edge statistics of one direction, over 8-bit samples.
///
/// # Safety
/// The rectangle's width is a multiple of eight, its area at most
/// [`EDGE_MAX_AREA`], and it and both neighbour footprints are readable.
#[target_feature(enable = "avx2")]
pub unsafe fn edge_stats(src: &[u16], src_stride: usize, rec: &[u16], rec_stride: usize, x0: usize, y0: usize, x1: usize, y1: usize, (da, db): EdgeDir) -> EdgeStats {
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi16(1);
    let (mut count, mut sum, mut sumsq) = ([zero; 4], [zero; 4], [zero; 4]);
    let offset = |(dx, dy): (i32, i32)| dy as isize * rec_stride as isize + dx as isize;
    let (oa, ob) = (offset(da), offset(db));
    for y in y0..y1 {
        let mut x = x0;
        while x < x1 {
            let wide = x + 16 <= x1;
            // SAFETY: the chunk is inside the rectangle, and the caller proved
            // the rectangle and both displaced copies readable.
            let (v, a, b, s) = unsafe {
                let r = rec.as_ptr().add(y * rec_stride + x);
                (load(r, wide), load(r.offset(oa), wide), load(r.offset(ob), wide), load(src.as_ptr().add(y * src_stride + x), wide))
            };
            // sign(v - n) per lane; zeroed lanes land in class 0 (no edge).
            let sign = |n| _mm256_sub_epi16(_mm256_cmpgt_epi16(n, v), _mm256_cmpgt_epi16(v, n));
            let e = _mm256_add_epi16(sign(a), sign(b));
            let d = _mm256_sub_epi16(s, v);
            for (k, class) in [-2i16, -1, 1, 2].into_iter().enumerate() {
                let m = _mm256_cmpeq_epi16(e, _mm256_set1_epi16(class));
                let dm = _mm256_and_si256(d, m);
                count[k] = _mm256_sub_epi32(count[k], _mm256_madd_epi16(m, one));
                sum[k] = _mm256_add_epi32(sum[k], _mm256_madd_epi16(dm, one));
                sumsq[k] = _mm256_add_epi32(sumsq[k], _mm256_madd_epi16(dm, dm));
            }
            x += if wide { 16 } else { 8 };
        }
    }
    let mut out = EdgeStats::default();
    for k in 0..4 {
        out.count[k] = hsum(count[k]) as u32;
        out.sum[k] = i64::from(hsum(sum[k]));
        out.sumsq[k] = i64::from(hsum(sumsq[k]));
    }
    out
}

/// Sub-pel uni-prediction and SAD in one pass over 8-bit samples.
///
/// # Safety
/// `n` is 8, 16 or 32; `src` covers `n x n` and `r` covers `(n+7) x (n+7)`
/// starting three samples up and left of the block. `h`/`v` are luma filters.
#[target_feature(enable = "avx2")]
pub unsafe fn fused_sad(src: *const u16, ss: usize, r: *const u16, rs: usize, n: usize, h: Option<&[i16; 8]>, v: Option<&[i16; 8]>, limit: u32) -> u32 {
    let wide = n >= 16;
    let mut acc = _mm256_setzero_si256();
    let bias = _mm256_set1_epi16(32);
    let max = _mm256_set1_epi16(255);
    for x in (0..n).step_by(16) {
        // One row of the horizontal stage at 14-bit-free 8-bit scale: the
        // taps' absolute sum is at most 112, so it fits `i16`.
        let row = |y: usize| {
            // SAFETY: tap 7 of the last chunk ends at sample `n + 6`, and
            // `y <= n + 6`: inside the caller's `(n+7) x (n+7)` footprint.
            let at = |i: usize| unsafe { load(r.add(y * rs + x + i), wide) };
            h.map_or_else(
                || at(3),
                |h| {
                    let mut z = _mm256_mullo_epi16(at(0), _mm256_set1_epi16(h[0]));
                    for i in 1..8 {
                        z = _mm256_add_epi16(z, _mm256_mullo_epi16(at(i), _mm256_set1_epi16(h[i])));
                    }
                    z
                },
            )
        };
        let mut w = [_mm256_setzero_si256(); 8];
        if v.is_some() {
            for (y, slot) in w.iter_mut().take(7).enumerate() {
                *slot = row(y);
            }
        }
        for y in 0..n {
            let raw = if let Some(v) = v {
                w[7] = row(y + 7);
                let z = if h.is_none() {
                    let mut z = _mm256_mullo_epi16(w[0], _mm256_set1_epi16(v[0]));
                    for j in 1..8 {
                        z = _mm256_add_epi16(z, _mm256_mullo_epi16(w[j], _mm256_set1_epi16(v[j])));
                    }
                    z
                } else {
                    let mut lo = _mm256_setzero_si256();
                    let mut hi = lo;
                    for j in 0..4 {
                        let (a, b) = (w[2 * j], w[2 * j + 1]);
                        let taps = _mm256_unpacklo_epi16(_mm256_set1_epi16(v[2 * j]), _mm256_set1_epi16(v[2 * j + 1]));
                        lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), taps));
                        hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), taps));
                    }
                    _mm256_packs_epi32(_mm256_srai_epi32::<6>(lo), _mm256_srai_epi32::<6>(hi))
                };
                for j in 0..7 {
                    w[j] = w[j + 1];
                }
                z
            } else {
                row(y + 3)
            };
            // Saturating only where the result clips to 255 anyway.
            let pred = _mm256_srai_epi16::<6>(_mm256_adds_epi16(raw, bias));
            let pred = _mm256_min_epi16(_mm256_max_epi16(pred, _mm256_setzero_si256()), max);
            // SAFETY: `y < n` and the chunk ends at or before `n`.
            let s = unsafe { load(src.add(y * ss + x), wide) };
            acc = _mm256_add_epi32(acc, widen(absdiff(s, pred)));
            if y & 3 == 3 {
                let partial = hsum(acc) as u32;
                if partial > limit {
                    return partial;
                }
            }
        }
    }
    hsum(acc) as u32
}

/// Odd-row half matrices of the 8- and 16-point DCT (H.265 8.6.4.2).
const ODD8: [[i32; 4]; 4] = [[89, 75, 50, 18], [75, -18, -89, -50], [50, -89, 18, 75], [18, -50, 75, -89]];
const ODD16: [[i32; 8]; 8] = [
    [90, 87, 80, 70, 57, 43, 25, 9],
    [87, 57, 9, -43, -80, -90, -70, -25],
    [80, 9, -70, -87, -25, 57, 90, 43],
    [70, -43, -87, 9, 90, 25, -80, -57],
    [57, -80, -25, 90, -9, -87, 43, 70],
    [43, -90, 57, 25, -87, 70, 9, -80],
    [25, -70, 90, -80, 43, 9, -57, 87],
    [9, -25, 43, -57, 70, -80, 87, -90],
];

#[inline]
#[target_feature(enable = "avx2")]
fn dot<const N: usize>(x: &[__m256i; N], c: &[i32; N]) -> __m256i {
    let mut z = _mm256_mullo_epi32(x[0], _mm256_set1_epi32(c[0]));
    for i in 1..N {
        z = _mm256_add_epi32(z, _mm256_mullo_epi32(x[i], _mm256_set1_epi32(c[i])));
    }
    z
}

/// Eight independent 8-point forward DCTs, one per lane.
#[inline]
#[target_feature(enable = "avx2")]
fn dct8(x: &[__m256i; 8]) -> [__m256i; 8] {
    let mut s = [_mm256_setzero_si256(); 4];
    let mut a = s;
    for i in 0..4 {
        s[i] = _mm256_add_epi32(x[i], x[7 - i]);
        a[i] = _mm256_sub_epi32(x[i], x[7 - i]);
    }
    let (s03, s12) = (_mm256_add_epi32(s[0], s[3]), _mm256_add_epi32(s[1], s[2]));
    let d = [_mm256_sub_epi32(s[0], s[3]), _mm256_sub_epi32(s[1], s[2])];
    [
        _mm256_slli_epi32::<6>(_mm256_add_epi32(s03, s12)),
        dot(&a, &ODD8[0]),
        dot(&d, &[83, 36]),
        dot(&a, &ODD8[1]),
        _mm256_slli_epi32::<6>(_mm256_sub_epi32(s03, s12)),
        dot(&a, &ODD8[2]),
        dot(&d, &[36, -83]),
        dot(&a, &ODD8[3]),
    ]
}

/// Eight independent 16-point forward DCTs, one per lane.
#[inline]
#[target_feature(enable = "avx2")]
fn dct16(x: &[__m256i; 16]) -> [__m256i; 16] {
    let mut s = [_mm256_setzero_si256(); 8];
    let mut a = s;
    for i in 0..8 {
        s[i] = _mm256_add_epi32(x[i], x[15 - i]);
        a[i] = _mm256_sub_epi32(x[i], x[15 - i]);
    }
    let even = dct8(&s);
    let mut out = [_mm256_setzero_si256(); 16];
    for i in 0..8 {
        out[2 * i] = even[i];
        out[2 * i + 1] = dot(&a, &ODD16[i]);
    }
    out
}

#[inline]
#[target_feature(enable = "avx2")]
fn transpose8(x: &[__m256i; 8]) -> [__m256i; 8] {
    let mut q = [_mm256_setzero_si256(); 8];
    for i in 0..2 {
        let g = 4 * i;
        let a = _mm256_unpacklo_epi32(x[g], x[g + 1]);
        let b = _mm256_unpackhi_epi32(x[g], x[g + 1]);
        let c = _mm256_unpacklo_epi32(x[g + 2], x[g + 3]);
        let d = _mm256_unpackhi_epi32(x[g + 2], x[g + 3]);
        q[g] = _mm256_unpacklo_epi64(a, c);
        q[g + 1] = _mm256_unpackhi_epi64(a, c);
        q[g + 2] = _mm256_unpacklo_epi64(b, d);
        q[g + 3] = _mm256_unpackhi_epi64(b, d);
    }
    let mut out = q;
    for i in 0..4 {
        out[i] = _mm256_permute2x128_si256::<0x20>(q[i], q[i + 4]);
        out[i + 4] = _mm256_permute2x128_si256::<0x31>(q[i], q[i + 4]);
    }
    out
}

#[target_feature(enable = "avx2")]
pub fn fdct8(res: &[i32; 64], coef: &mut [i32; 64]) {
    let mut x = [_mm256_setzero_si256(); 8];
    for (v, row) in x.iter_mut().zip(res.chunks_exact(8)) {
        // SAFETY: `row` is exactly eight `i32`.
        *v = unsafe { _mm256_loadu_si256(row.as_ptr().cast()) };
    }
    let out = transpose8(&dct8(&transpose8(&dct8(&x))));
    for (v, row) in out.iter().zip(coef.chunks_exact_mut(8)) {
        // SAFETY: as above.
        unsafe { _mm256_storeu_si256(row.as_mut_ptr().cast(), *v) };
    }
}

/// Column transform of a 16x16 block, written out transposed.
#[target_feature(enable = "avx2")]
fn dct16_pass(src: &[i32; 256], dst: &mut [i32; 256]) {
    for half in 0..2 {
        let mut x = [_mm256_setzero_si256(); 16];
        for (v, row) in x.iter_mut().zip(src.chunks_exact(16)) {
            // SAFETY: each half of a sixteen-element row is one vector.
            *v = unsafe { _mm256_loadu_si256(row.as_ptr().add(8 * half).cast()) };
        }
        let y = dct16(&x);
        for part in 0..2 {
            let mut q = [_mm256_setzero_si256(); 8];
            q.copy_from_slice(&y[8 * part..8 * part + 8]);
            for (v, row) in transpose8(&q).iter().zip(dst.chunks_exact_mut(16).skip(8 * half)) {
                // SAFETY: as above.
                unsafe { _mm256_storeu_si256(row.as_mut_ptr().add(8 * part).cast(), *v) };
            }
        }
    }
}

#[target_feature(enable = "avx2")]
pub fn fdct16(res: &[i32; 256], coef: &mut [i32; 256]) {
    let mut tmp = [0i32; 256];
    dct16_pass(res, &mut tmp);
    dct16_pass(&tmp, coef);
}

/// Eight 8-point Hadamard transforms down the columns, minus the last
/// butterfly, whose two outputs `a + b` and `a - b` are left paired.
#[inline]
#[target_feature(enable = "avx2")]
fn hadamard_cols<const LAST: bool>(m: &mut [__m256i; 8]) {
    for half in [4usize, 2, 1] {
        if half == 1 && !LAST {
            break;
        }
        for i in (0..8).filter(|i| i & half == 0) {
            let (a, b) = (m[i], m[i + half]);
            m[i] = _mm256_add_epi16(a, b);
            m[i + half] = _mm256_sub_epi16(a, b);
        }
    }
}

/// SATD of 8x8 blocks, two at a time: `sum((sum(|H d H|) + 2) >> 2)`.
///
/// # Safety
/// `w` and `h` are multiples of eight, both footprints are readable, and every
/// difference fits eleven signed bits (samples of at most ten bits).
#[target_feature(enable = "avx2")]
pub unsafe fn satd8(a: *const u16, a_stride: usize, b: *const u16, b_stride: usize, w: usize, h: usize) -> u32 {
    let one = _mm256_set1_epi16(1);
    let mut total = 0u32;
    for y in (0..h).step_by(8) {
        let mut x = 0;
        while x < w {
            let wide = x + 16 <= w;
            let mut m = [_mm256_setzero_si256(); 8];
            for (i, r) in m.iter_mut().enumerate() {
                // SAFETY: `y + i < h` and the chunk ends at or before `w`.
                let (va, vb) = unsafe { (load(a.add((y + i) * a_stride + x), wide), load(b.add((y + i) * b_stride + x), wide)) };
                *r = _mm256_sub_epi16(va, vb);
            }
            // 11 bits grow to 14 here, and to 16 over the next two stages.
            hadamard_cols::<true>(&mut m);
            let mut t = m;
            for i in 0..4 {
                t[i] = _mm256_unpacklo_epi16(m[2 * i], m[2 * i + 1]);
                t[i + 4] = _mm256_unpackhi_epi16(m[2 * i], m[2 * i + 1]);
            }
            let mut u = t;
            for g in [0, 4] {
                u[g] = _mm256_unpacklo_epi32(t[g], t[g + 1]);
                u[g + 1] = _mm256_unpackhi_epi32(t[g], t[g + 1]);
                u[g + 2] = _mm256_unpacklo_epi32(t[g + 2], t[g + 3]);
                u[g + 3] = _mm256_unpackhi_epi32(t[g + 2], t[g + 3]);
            }
            let mut v = [
                _mm256_unpacklo_epi64(u[0], u[2]),
                _mm256_unpackhi_epi64(u[0], u[2]),
                _mm256_unpacklo_epi64(u[1], u[3]),
                _mm256_unpackhi_epi64(u[1], u[3]),
                _mm256_unpacklo_epi64(u[4], u[6]),
                _mm256_unpackhi_epi64(u[4], u[6]),
                _mm256_unpacklo_epi64(u[5], u[7]),
                _mm256_unpackhi_epi64(u[5], u[7]),
            ];
            hadamard_cols::<false>(&mut v);
            // |a + b| + |a - b| = 2 max(|a|, |b|).
            let mut acc = _mm256_setzero_si256();
            for i in [0, 2, 4, 6] {
                let m = _mm256_max_epi16(_mm256_abs_epi16(v[i]), _mm256_abs_epi16(v[i + 1]));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(m, one));
            }
            let half = |v: __m128i| {
                let v = _mm_add_epi32(v, _mm_shuffle_epi32::<0x4e>(v));
                _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32::<0xb1>(v))) as u32
            };
            total += (half(_mm256_castsi256_si128(acc)) + 1) >> 1;
            total += (half(_mm256_extracti128_si256::<1>(acc)) + 1) >> 1;
            x += if wide { 16 } else { 8 };
        }
    }
    total
}

/// Odd rows of the 32-point DCT, first half of the columns.
const ODD32: [[i32; 16]; 16] = {
    const B: [i32; 33] = [
        64, 90, 90, 90, 89, 88, 87, 85, 83, 82, 80, 78, 75, 73, 70, 67, 64, 61, 57, 54, 50, 46, 43, 38, 36, 31, 25, 22, 18, 13, 9, 4, 0,
    ];
    let mut m = [[0; 16]; 16];
    let mut k = 0;
    while k < 16 {
        let mut n = 0;
        while n < 16 {
            let a = (2 * n + 1) * (2 * k + 1) % 128;
            m[k][n] = if a <= 32 {
                B[a]
            } else if a <= 64 {
                -B[64 - a]
            } else if a <= 96 {
                -B[a - 64]
            } else {
                B[128 - a]
            };
            n += 1;
        }
        k += 1;
    }
    m
};

/// Column transform of a 32x32 block, written out transposed.
#[target_feature(enable = "avx2")]
fn dct32_pass(src: &[i32; 1024], dst: &mut [i32; 1024]) {
    for col in 0..4 {
        let mut s = [_mm256_setzero_si256(); 16];
        let mut a = s;
        for i in 0..16 {
            // SAFETY: `8 * col + 8 <= 32`: inside rows `i` and `31 - i`.
            let (p, q) = unsafe {
                (
                    _mm256_loadu_si256(src.as_ptr().add(i * 32 + 8 * col).cast()),
                    _mm256_loadu_si256(src.as_ptr().add((31 - i) * 32 + 8 * col).cast()),
                )
            };
            s[i] = _mm256_add_epi32(p, q);
            a[i] = _mm256_sub_epi32(p, q);
        }
        let even = dct16(&s);
        let mut y = [_mm256_setzero_si256(); 32];
        for i in 0..16 {
            y[2 * i] = even[i];
            y[2 * i + 1] = dot(&a, &ODD32[i]);
        }
        for part in 0..4 {
            let mut q = [_mm256_setzero_si256(); 8];
            q.copy_from_slice(&y[8 * part..8 * part + 8]);
            for (v, row) in transpose8(&q).iter().zip(dst.chunks_exact_mut(32).skip(8 * col)) {
                // SAFETY: `8 * part + 8 <= 32`, the row's length.
                unsafe { _mm256_storeu_si256(row.as_mut_ptr().add(8 * part).cast(), *v) };
            }
        }
    }
}

#[target_feature(enable = "avx2")]
pub fn fdct32(res: &[i32; 1024], coef: &mut [i32; 1024]) {
    let mut tmp = [0i32; 1024];
    dct32_pass(res, &mut tmp);
    dct32_pass(&tmp, coef);
}
