//! Deblocking filter kernels (§8.7.2.5).
//!
//! This was the last large stage of the decoder with no kernel at all. Priced
//! with the paired instrument -- `RH265_NO_SAO` against `RH265_NO_LF`, two arms
//! differing by exactly deblocking -- it is **13.3% of decode** (1.154x, 19/20,
//! z = 4.02), more than SAO, which has been fully vectorised for some time.
//!
//! # Layout: one lane per LINE, `i32` throughout
//!
//! A luma edge segment is four lines of eight samples, `p3 p2 p1 p0 | q0 q1 q2 q3`,
//! and the filter treats the four lines independently. So the natural vector
//! layout is **one lane per line**: eight registers, one per tap position, each
//! holding that tap's value for lines 0..3.
//!
//! Four `i32` lanes is exactly one `__m128i`, which is why the arithmetic is
//! `i32` and not `i16`. It could be `i16` -- the samples and every intermediate
//! fit at 8 and 10 bits -- and that would process eight lines at once. It is
//! deliberately not: the previous campaign found two kernels that were correct
//! only because a bound was asserted in a distant SPS check, and narrowing the
//! lanes here would buy throughput in exchange for exactly that class of latent
//! defect. `i32` makes this kernel bit-identical to its scalar twin by
//! construction, at any bit depth, with nothing to prove.
//!
//! # Getting the samples into that layout
//!
//! `dir` decides which axis is contiguous, and the two cases are not symmetric:
//!
//! * **Horizontal edges** (`dir == 1`): tap `t` is a whole ROW, and the four
//!   lines are four adjacent columns. One 8-byte load per tap already IS the
//!   layout -- no transpose, either way.
//! * **Vertical edges** (`dir == 0`): line `k` is a row of eight contiguous
//!   samples, so one 16-byte load holds all eight taps of ONE line. That is the
//!   transpose of what is wanted, so four loads are transposed 4x8 -> 8x4 on the
//!   way in and back on the way out.
//!
//! # Decisions stay scalar, on purpose
//!
//! `dd >= beta` rejects the whole segment before any filtering, and the
//! strong/weak choice and `dep`/`deq` are per SEGMENT, not per line -- they read
//! twelve samples from lines 0 and 3 only. Computing them scalar keeps the
//! early-out cheap: a rejected segment never pays for the eight-tap gather. Only
//! `|delta| < 10*tc` in the weak path is per line, and that becomes a lane mask.

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use std::arch::x86_64::*;

use crate::census;

/// Scalar twin -- the oracle, and the path on any non-SIMD build.
///
/// A literal transcription of §8.7.2.5.3 / 8.7.2.5.6 / 8.7.2.5.7, kept in the
/// tree forever. `luma_edge_matches_scalar` pins the kernel to it.
#[allow(clippy::too_many_arguments)]
pub fn luma_edge_scalar(data: &mut [u16], stride: usize, x: usize, y: usize, dir: usize, beta: i32, tc: i32, no_p: bool, no_q: bool, max: i32) {
    let (line_step, tap_step): (isize, isize) = if dir == 0 { (stride as isize, 1) } else { (1, stride as isize) };
    let origin = (y * stride + x) as isize;
    let toff: [isize; 8] = core::array::from_fn(|t| (t as isize - 4) * tap_step);
    let idx = |k: usize, i: i32| -> usize { (origin + k as isize * line_step + toff[(i + 4) as usize]) as usize };

    let g = |d: &[u16], k: usize, i: i32| d[idx(k, i)] as i32;
    let dp0 = (g(data, 0, -3) - 2 * g(data, 0, -2) + g(data, 0, -1)).abs();
    let dp3 = (g(data, 3, -3) - 2 * g(data, 3, -2) + g(data, 3, -1)).abs();
    let dq0 = (g(data, 0, 2) - 2 * g(data, 0, 1) + g(data, 0, 0)).abs();
    let dq3 = (g(data, 3, 2) - 2 * g(data, 3, 1) + g(data, 3, 0)).abs();
    let dpq0 = dp0 + dq0;
    let dpq3 = dp3 + dq3;
    let dp = dp0 + dp3;
    let dq = dq0 + dq3;
    if dpq0 + dpq3 >= beta {
        return;
    }
    let dsam = |k: usize, dpq: i32| -> bool {
        dpq < (beta >> 2) && (g(data, k, -4) - g(data, k, -1)).abs() + (g(data, k, 0) - g(data, k, 3)).abs() < (beta >> 3) && (g(data, k, -1) - g(data, k, 0)).abs() < ((5 * tc + 1) >> 1)
    };
    let strong = dsam(0, 2 * dpq0) && dsam(3, 2 * dpq3);
    let dep = dp < ((beta + (beta >> 1)) >> 3);
    let deq = dq < ((beta + (beta >> 1)) >> 3);

    let mut out = [[0i32; 8]; 4];
    let mut write = [[false; 8]; 4];
    for k in 0..4 {
        let p0 = g(data, k, -1);
        let p1 = g(data, k, -2);
        let p2 = g(data, k, -3);
        let p3 = g(data, k, -4);
        let q0 = g(data, k, 0);
        let q1 = g(data, k, 1);
        let q2 = g(data, k, 2);
        let q3 = g(data, k, 3);
        if strong {
            let t2 = 2 * tc;
            let sp = p0 + q0;
            let u = p1 + p2;
            let v = q1 + q2;
            let a = sp + 2;
            let w = 2 * sp + p1 + q1 + 4;
            let b = sp + 4;
            out[k][3] = ((w + u) >> 3).clamp(p0 - t2, p0 + t2);
            out[k][2] = ((a + u) >> 2).clamp(p1 - t2, p1 + t2);
            out[k][1] = ((b + u + 2 * (p2 + p3)) >> 3).clamp(p2 - t2, p2 + t2);
            out[k][4] = ((w + v) >> 3).clamp(q0 - t2, q0 + t2);
            out[k][5] = ((a + v) >> 2).clamp(q1 - t2, q1 + t2);
            out[k][6] = ((b + v + 2 * (q2 + q3)) >> 3).clamp(q2 - t2, q2 + t2);
            for i in 1..7 {
                write[k][i] = true;
            }
        } else {
            let da = q0 - p0;
            let db = q1 - p1;
            let t = da + (da << 1) - db;
            let mut delta = (t + (t << 1) + 8) >> 4;
            if delta.abs() < tc * 10 {
                delta = delta.clamp(-tc, tc);
                out[k][3] = (p0 + delta).clamp(0, max);
                out[k][4] = (q0 - delta).clamp(0, max);
                write[k][3] = true;
                write[k][4] = true;
                if dep {
                    let dlt = ((((p2 + p0 + 1) >> 1) - p1 + delta) >> 1).clamp(-(tc >> 1), tc >> 1);
                    out[k][2] = (p1 + dlt).clamp(0, max);
                    write[k][2] = true;
                }
                if deq {
                    let dlt = ((((q2 + q0 + 1) >> 1) - q1 - delta) >> 1).clamp(-(tc >> 1), tc >> 1);
                    out[k][5] = (q1 + dlt).clamp(0, max);
                    write[k][5] = true;
                }
            }
        }
    }
    for k in 0..4 {
        for i in 0..8usize {
            if !write[k][i] {
                continue;
            }
            let pos = i as i32 - 4;
            if (pos < 0 && no_p) || (pos >= 0 && no_q) {
                continue;
            }
            data[idx(k, pos)] = out[k][i] as u16;
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86 {
    use super::*;

    /// `min`/`max` on `i32` lanes are SSE4.1; this kernel targets the SSE2
    /// baseline so every machine gets it, so both are a compare and a select.
    ///
    /// # Safety
    /// Register-only: the CPU must support the instruction set this function
    /// is compiled for (the x86-64 / aarch64 baseline, or the feature the
    /// dispatcher detected).
    #[inline(always)]
    unsafe fn min32(a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: register-only SIMD; the CPU feature is guaranteed by `min32`'s contract.
        unsafe {
            let m = _mm_cmpgt_epi32(a, b);
            _mm_or_si128(_mm_and_si128(m, b), _mm_andnot_si128(m, a))
        }
    }

    /// # Safety
    /// Register-only: the CPU must support the instruction set this function
    /// is compiled for (the x86-64 / aarch64 baseline, or the feature the
    /// dispatcher detected).
    #[inline(always)]
    unsafe fn max32(a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: register-only SIMD; the CPU feature is guaranteed by `max32`'s contract.
        unsafe {
            let m = _mm_cmpgt_epi32(a, b);
            _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b))
        }
    }

    /// # Safety
    /// Register-only: the CPU must support the instruction set this function
    /// is compiled for (the x86-64 / aarch64 baseline, or the feature the
    /// dispatcher detected).
    #[inline(always)]
    unsafe fn clamp32(v: __m128i, lo: __m128i, hi: __m128i) -> __m128i {
        // SAFETY: register-only SIMD; the CPU feature is guaranteed by `clamp32`'s contract.
        unsafe { min32(max32(v, lo), hi) }
    }

    /// `|v|` without SSSE3's `pabsd`.
    ///
    /// # Safety
    /// Register-only: the CPU must support the instruction set this function
    /// is compiled for (the x86-64 / aarch64 baseline, or the feature the
    /// dispatcher detected).
    #[inline(always)]
    unsafe fn abs32(v: __m128i) -> __m128i {
        // SAFETY: register-only SIMD; the CPU feature is guaranteed by `abs32`'s contract.
        unsafe {
            let s = _mm_srai_epi32(v, 31);
            _mm_sub_epi32(_mm_xor_si128(v, s), s)
        }
    }

    /// # Safety
    /// Register-only: the CPU must support the instruction set this function
    /// is compiled for (the x86-64 / aarch64 baseline, or the feature the
    /// dispatcher detected).
    #[inline(always)]
    unsafe fn sel(mask: __m128i, t: __m128i, f: __m128i) -> __m128i {
        // SAFETY: register-only SIMD; the CPU feature is guaranteed by `sel`'s contract.
        unsafe { _mm_or_si128(_mm_and_si128(mask, t), _mm_andnot_si128(mask, f)) }
    }

    /// # Safety
    /// The caller has bounds-checked every access the segment makes.
    /// Lane 0 and lane 3 of a four-lane `i32` vector -- lines 0 and 3 of the
    /// segment, which are the ones §8.7.2.5.3 reads for its decisions.
    #[inline(always)]
    unsafe fn lanes03(v: __m128i) -> (i32, i32) {
        // SAFETY: register-only SIMD; the CPU feature is guaranteed by `lanes03`'s contract.
        unsafe { (_mm_cvtsi128_si32(v), _mm_cvtsi128_si32(_mm_shuffle_epi32(v, 0xFF))) }
    }

    /// # Safety
    /// Every pointer must be valid for the footprint this kernel reads and
    /// writes (described above; the safe dispatcher proves it with
    /// overflow-checked arithmetic before calling), and the CPU must support
    /// the instruction set this function is compiled for.
    #[target_feature(enable = "sse2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn luma_edge_sse2(data: *mut u16, stride: usize, x: usize, y: usize, dir: usize, beta: i32, tc: i32, no_p: bool, no_q: bool, max: i32) {
        // SAFETY: inside `luma_edge_sse2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
        let base = unsafe { data.add(crate::at(y, stride, x)) };
        let z = _mm_setzero_si128();
        let mut t = [z; 8];

        if dir == 1 {
            // Tap `i` is a whole row; the four lines are four adjacent columns,
            // so one 8-byte load per tap already is the layout.
            for (i, slot) in t.iter_mut().enumerate() {
                // SAFETY: inside `luma_edge_sse2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                let row = unsafe { base.sub(crate::at(4, stride, 0)).add(crate::at(i, stride, 0)) };
                // SAFETY: inside `luma_edge_sse2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                *slot = _mm_unpacklo_epi16(unsafe { _mm_loadl_epi64(row as *const __m128i) }, z);
            }
        } else {
            // Line `k` is eight contiguous samples -- one load holds all eight
            // taps of ONE line, which is the transpose of what is wanted.
            let mut r = [z; 4];
            for (k, slot) in r.iter_mut().enumerate() {
                // SAFETY: inside `luma_edge_sse2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                let p = unsafe { base.add(crate::at(k, stride, 0)).offset(-4) };
                // SAFETY: inside `luma_edge_sse2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                *slot = unsafe { _mm_loadu_si128(p as *const __m128i) };
            }
            let a0 = _mm_unpacklo_epi16(r[0], r[1]);
            let a1 = _mm_unpackhi_epi16(r[0], r[1]);
            let a2 = _mm_unpacklo_epi16(r[2], r[3]);
            let a3 = _mm_unpackhi_epi16(r[2], r[3]);
            let u0 = _mm_unpacklo_epi32(a0, a2);
            let u1 = _mm_unpackhi_epi32(a0, a2);
            let u2 = _mm_unpacklo_epi32(a1, a3);
            let u3 = _mm_unpackhi_epi32(a1, a3);
            t[0] = _mm_unpacklo_epi16(u0, z);
            t[1] = _mm_unpackhi_epi16(u0, z);
            t[2] = _mm_unpacklo_epi16(u1, z);
            t[3] = _mm_unpackhi_epi16(u1, z);
            t[4] = _mm_unpacklo_epi16(u2, z);
            t[5] = _mm_unpackhi_epi16(u2, z);
            t[6] = _mm_unpacklo_epi16(u3, z);
            t[7] = _mm_unpackhi_epi16(u3, z);
        }

        let (p3, p2, p1, p0) = (t[0], t[1], t[2], t[3]);
        let (q0, q1, q2, q3) = (t[4], t[5], t[6], t[7]);

        // The segment decisions (§8.7.2.5.3), from the vectors just loaded.
        //
        // They used to be derived scalar in the dispatcher -- twelve to twenty
        // indexed loads with runtime strides, before this kernel loaded the
        // same samples again -- and only then was the kernel called. Here the
        // second-derivative and flatness terms are four-lane ops on the taps
        // already in registers, and lines 0 and 3 are two lane extractions.
        // Same integer arithmetic, same tests, bit-identical decisions.
        // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
        let dp = unsafe { abs32(_mm_sub_epi32(_mm_add_epi32(p2, p0), _mm_slli_epi32(p1, 1))) };
        // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
        let dq = unsafe { abs32(_mm_sub_epi32(_mm_add_epi32(q2, q0), _mm_slli_epi32(q1, 1))) };
        // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
        let (dp0, dp3) = unsafe { lanes03(dp) };
        // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
        let (dq0, dq3) = unsafe { lanes03(dq) };
        // Every lane value here is a sum of absolute differences of `u16`
        // samples (at most 4 * 65535 < 2^18), so these sums and doublings stay
        // below 2^21: exact in `i32` by the sample TYPE, and written wrapping
        // only because the compiler cannot see a bound through a lane
        // extraction (H-05: each was an overflow branch per edge segment).
        debug_assert!([dp0, dp3, dq0, dq3].iter().all(|v| (0..1 << 18).contains(v)));
        let (dpq0, dpq3) = (dp0.wrapping_add(dq0), dp3.wrapping_add(dq3));
        if dpq0.wrapping_add(dpq3) >= beta {
            return;
        }
        // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
        let flat = unsafe { _mm_add_epi32(abs32(_mm_sub_epi32(p3, p0)), abs32(_mm_sub_epi32(q0, q3))) };
        // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
        let step = unsafe { abs32(_mm_sub_epi32(p0, q0)) };
        // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
        let (flat0, flat3) = unsafe { lanes03(flat) };
        // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
        let (step0, step3) = unsafe { lanes03(step) };
        let dsam = |dpq: i32, fl: i32, st: i32| dpq < (beta >> 2) && fl < (beta >> 3) && st < ((5 * tc + 1) >> 1);
        let strong = dsam(dpq0.wrapping_mul(2), flat0, step0) && dsam(dpq3.wrapping_mul(2), flat3, step3);
        let side = (beta + (beta >> 1)) >> 3;
        let dep = dp0.wrapping_add(dp3) < side;
        let deq = dq0.wrapping_add(dq3) < side;
        if census::ALWAYS {
            census::route(strong, &census::RT_DEBLOCK_STRONG, &census::RT_DEBLOCK_WEAK);
        }

        let mut o = t; // unwritten taps keep their original value

        if strong {
            // The factored form: every output shares `p0+q0`, and the two sides
            // are one expression pair with `p1+p2` / `q1+q2` exchanged.
            let t2 = _mm_set1_epi32(2 * tc);
            let sp = _mm_add_epi32(p0, q0);
            let u = _mm_add_epi32(p1, p2);
            let v = _mm_add_epi32(q1, q2);
            let a = _mm_add_epi32(sp, _mm_set1_epi32(2));
            let w = _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32(sp, 1), _mm_add_epi32(p1, q1)), _mm_set1_epi32(4));
            let b = _mm_add_epi32(sp, _mm_set1_epi32(4));
            // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
            o[3] = unsafe { clamp32(_mm_srai_epi32(_mm_add_epi32(w, u), 3), _mm_sub_epi32(p0, t2), _mm_add_epi32(p0, t2)) };
            // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
            o[2] = unsafe { clamp32(_mm_srai_epi32(_mm_add_epi32(a, u), 2), _mm_sub_epi32(p1, t2), _mm_add_epi32(p1, t2)) };
            let e1 = _mm_add_epi32(_mm_add_epi32(b, u), _mm_slli_epi32(_mm_add_epi32(p2, p3), 1));
            // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
            o[1] = unsafe { clamp32(_mm_srai_epi32(e1, 3), _mm_sub_epi32(p2, t2), _mm_add_epi32(p2, t2)) };
            // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
            o[4] = unsafe { clamp32(_mm_srai_epi32(_mm_add_epi32(w, v), 3), _mm_sub_epi32(q0, t2), _mm_add_epi32(q0, t2)) };
            // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
            o[5] = unsafe { clamp32(_mm_srai_epi32(_mm_add_epi32(a, v), 2), _mm_sub_epi32(q1, t2), _mm_add_epi32(q1, t2)) };
            let e6 = _mm_add_epi32(_mm_add_epi32(b, v), _mm_slli_epi32(_mm_add_epi32(q2, q3), 1));
            // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
            o[6] = unsafe { clamp32(_mm_srai_epi32(e6, 3), _mm_sub_epi32(q2, t2), _mm_add_epi32(q2, t2)) };
        } else {
            let maxv = _mm_set1_epi32(max);
            let tcv = _mm_set1_epi32(tc);
            let da = _mm_sub_epi32(q0, p0);
            let db = _mm_sub_epi32(q1, p1);
            let s = _mm_sub_epi32(_mm_add_epi32(da, _mm_slli_epi32(da, 1)), db);
            let delta = _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(s, _mm_slli_epi32(s, 1)), _mm_set1_epi32(8)), 4);
            // `|delta| < 10*tc` is the one PER-LINE decision, so it is a mask.
            // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
            let live = _mm_cmpgt_epi32(_mm_set1_epi32(tc * 10), unsafe { abs32(delta) });
            // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
            let d = unsafe { clamp32(delta, _mm_sub_epi32(z, tcv), tcv) };
            // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
            o[3] = unsafe { sel(live, clamp32(_mm_add_epi32(p0, d), z, maxv), p0) };
            // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
            o[4] = unsafe { sel(live, clamp32(_mm_sub_epi32(q0, d), z, maxv), q0) };
            let half = _mm_set1_epi32(tc >> 1);
            let nhalf = _mm_sub_epi32(z, half);
            if dep {
                let avg = _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(p2, p0), _mm_set1_epi32(1)), 1);
                // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
                let dlt = unsafe { clamp32(_mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(avg, p1), d), 1), nhalf, half) };
                // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
                o[2] = unsafe { sel(live, clamp32(_mm_add_epi32(p1, dlt), z, maxv), p1) };
            }
            if deq {
                let avg = _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(q2, q0), _mm_set1_epi32(1)), 1);
                // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
                let dlt = unsafe { clamp32(_mm_srai_epi32(_mm_sub_epi32(_mm_sub_epi32(avg, q1), d), 1), nhalf, half) };
                // SAFETY: register-only SIMD; the CPU feature is guaranteed by `luma_edge_sse2`'s contract.
                o[5] = unsafe { sel(live, clamp32(_mm_add_epi32(q1, dlt), z, maxv), q1) };
            }
        }

        // A suppressed side keeps its original samples, so the stores below need
        // no masking: an unwritten tap stores the value it already held.
        if no_p {
            o[1] = t[1];
            o[2] = t[2];
            o[3] = t[3];
        }
        if no_q {
            o[4] = t[4];
            o[5] = t[5];
            o[6] = t[6];
        }

        if dir == 1 {
            for i in 1..7usize {
                // SAFETY: inside `luma_edge_sse2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                let row = unsafe { base.sub(crate::at(4, stride, 0)).add(crate::at(i, stride, 0)) };
                // SAFETY: inside `luma_edge_sse2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                unsafe { _mm_storel_epi64(row as *mut __m128i, _mm_packs_epi32(o[i], o[i])) };
            }
        } else {
            // 8x4 -> 4x8, then one 16-byte store per line. `p3`/`q3` go back
            // unchanged, which is why the whole row can be written at once.
            let a = _mm_unpacklo_epi32(o[0], o[1]);
            let b = _mm_unpackhi_epi32(o[0], o[1]);
            let c = _mm_unpacklo_epi32(o[2], o[3]);
            let d = _mm_unpackhi_epi32(o[2], o[3]);
            let lo = [_mm_unpacklo_epi64(a, c), _mm_unpackhi_epi64(a, c), _mm_unpacklo_epi64(b, d), _mm_unpackhi_epi64(b, d)];
            let a = _mm_unpacklo_epi32(o[4], o[5]);
            let b = _mm_unpackhi_epi32(o[4], o[5]);
            let c = _mm_unpacklo_epi32(o[6], o[7]);
            let d = _mm_unpackhi_epi32(o[6], o[7]);
            let hi = [_mm_unpacklo_epi64(a, c), _mm_unpackhi_epi64(a, c), _mm_unpacklo_epi64(b, d), _mm_unpackhi_epi64(b, d)];
            for k in 0..4usize {
                // SAFETY: inside `luma_edge_sse2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                let p = unsafe { base.add(crate::at(k, stride, 0)).offset(-4) };
                // SAFETY: inside `luma_edge_sse2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                unsafe { _mm_storeu_si128(p as *mut __m128i, _mm_packs_epi32(lo[k], hi[k])) };
            }
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod arm {
    use std::arch::aarch64::*;

    use super::*;

    /// Transpose four rows of four `i32` lanes: `(a0, a1, a2, a3)^T`.
    ///
    /// Used in both directions: on the way in for vertical edges (four rows of
    /// eight samples become eight tap vectors of four lanes), and on the way
    /// out to put the filtered taps back into rows.
    /// # Safety
    /// Register-only NEON; the caller's target has the `neon` feature.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn transpose4(a0: int32x4_t, a1: int32x4_t, a2: int32x4_t, a3: int32x4_t) -> (int32x4_t, int32x4_t, int32x4_t, int32x4_t) {
        let t0 = vtrn1q_s32(a0, a1);
        let t1 = vtrn2q_s32(a0, a1);
        let t2 = vtrn1q_s32(a2, a3);
        let t3 = vtrn2q_s32(a2, a3);
        let c0 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
        let c1 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
        let c2 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
        let c3 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
        (c0, c1, c2, c3)
    }

    /// Lane 0 and lane 3: lines 0 and 3 of the segment, which §8.7.2.5.3 reads
    /// for its decisions.
    /// # Safety
    /// Register-only NEON; the caller's target has the `neon` feature.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn lanes03(v: int32x4_t) -> (i32, i32) {
        (vgetq_lane_s32::<0>(v), vgetq_lane_s32::<3>(v))
    }

    /// # Safety
    /// Register-only NEON; the caller's target has the `neon` feature.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn clamp32(v: int32x4_t, lo: int32x4_t, hi: int32x4_t) -> int32x4_t {
        vminq_s32(vmaxq_s32(v, lo), hi)
    }

    /// # Safety
    /// Register-only NEON; the caller's target has the `neon` feature.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn sel(mask: uint32x4_t, t: int32x4_t, f: int32x4_t) -> int32x4_t {
        vbslq_s32(mask, t, f)
    }

    /// Narrow four `i32` lanes to `u16` and store `lines` (2 or 4) of them.
    ///
    /// # Safety
    /// `ptr` must be valid for `lines` `u16` writes; the caller's target has
    /// the `neon` feature.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store_lines(ptr: *mut u16, v: int32x4_t, lines: usize) {
        let narrowed = vqmovn_u32(vreinterpretq_u32_s32(v));
        if lines == 4 {
            // SAFETY: the caller proved the four-sample footprint at `ptr`.
            unsafe { vst1_u16(ptr, narrowed) };
        } else {
            let mut tmp = [0u16; 4];
            // SAFETY: local four-lane spill buffer.
            unsafe { vst1_u16(tmp.as_mut_ptr(), narrowed) };
            // SAFETY: the caller proved `lines == 2` samples at `ptr`.
            unsafe {
                *ptr = tmp[0];
                *ptr.add(1) = tmp[1];
            }
        }
    }

    /// NEON twin of the SSE2 luma kernel: one lane per line, `i32` throughout,
    /// the same operations in the same order as `luma_edge_scalar`.
    ///
    /// # Safety
    /// Every pointer must be valid for the footprint this kernel reads and
    /// writes (described on [`luma_edge`]; the safe dispatcher proves it with
    /// overflow-checked arithmetic before calling).
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn luma_edge_neon(data: *mut u16, stride: usize, x: usize, y: usize, dir: usize, beta: i32, tc: i32, no_p: bool, no_q: bool, max: i32) {
        // SAFETY: inside `luma_edge_neon`'s `# Safety` contract: pointer
        // accesses stay in the footprint the dispatcher proved.
        let base = unsafe { data.add(crate::at(y, stride, x)) };
        let zero = vdupq_n_s32(0);
        let mut t = [zero; 8];

        if dir == 1 {
            // Tap `i` is a whole row; the four lines are four adjacent columns,
            // so one 8-byte load per tap widens to the four-lane layout.
            for (i, slot) in t.iter_mut().enumerate() {
                // SAFETY: inside `luma_edge_neon`'s `# Safety` contract.
                let row = unsafe { base.sub(crate::at(4, stride, 0)).add(crate::at(i, stride, 0)) };
                // SAFETY: inside `luma_edge_neon`'s `# Safety` contract.
                let v = unsafe { vld1_u16(row.cast_const()) };
                *slot = vreinterpretq_s32_u32(vmovl_u16(v));
            }
        } else {
            // Line `k` is eight contiguous samples; widen the two halves and
            // transpose each 4x4 block so tap `t` ends up with four lanes.
            let mut lo = [zero; 4];
            let mut hi = [zero; 4];
            for k in 0..4usize {
                // SAFETY: inside `luma_edge_neon`'s `# Safety` contract.
                let p = unsafe { base.add(crate::at(k, stride, 0)).offset(-4) }.cast_const();
                // SAFETY: inside `luma_edge_neon`'s `# Safety` contract.
                let v = unsafe { vld1q_u16(p) };
                lo[k] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v)));
                hi[k] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(v)));
            }
            // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
            let (c0, c1, c2, c3) = unsafe { transpose4(lo[0], lo[1], lo[2], lo[3]) };
            // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
            let (c4, c5, c6, c7) = unsafe { transpose4(hi[0], hi[1], hi[2], hi[3]) };
            t = [c0, c1, c2, c3, c4, c5, c6, c7];
        }

        let (p3, p2, p1, p0) = (t[0], t[1], t[2], t[3]);
        let (q0, q1, q2, q3) = (t[4], t[5], t[6], t[7]);

        // The segment decisions (§8.7.2.5.3), four-lane ops on the loaded taps.
        let dp = vabsq_s32(vsubq_s32(vaddq_s32(p2, p0), vshlq_n_s32(p1, 1)));
        let dq = vabsq_s32(vsubq_s32(vaddq_s32(q2, q0), vshlq_n_s32(q1, 1)));
        // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
        let (dp0, dp3) = unsafe { lanes03(dp) };
        // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
        let (dq0, dq3) = unsafe { lanes03(dq) };
        // Every lane value here is a sum of absolute differences of `u16`
        // samples (at most 4 * 65535 < 2^18), so these sums and doublings stay
        // below 2^21: exact in `i32` by the sample TYPE, and written wrapping
        // only because the compiler cannot see a bound through a lane
        // extraction.
        debug_assert!([dp0, dp3, dq0, dq3].iter().all(|v| (0..1 << 18).contains(v)));
        let (dpq0, dpq3) = (dp0.wrapping_add(dq0), dp3.wrapping_add(dq3));
        if dpq0.wrapping_add(dpq3) >= beta {
            return;
        }
        let flat = vaddq_s32(vabsq_s32(vsubq_s32(p3, p0)), vabsq_s32(vsubq_s32(q0, q3)));
        let step = vabsq_s32(vsubq_s32(p0, q0));
        // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
        let (flat0, flat3) = unsafe { lanes03(flat) };
        // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
        let (step0, step3) = unsafe { lanes03(step) };
        let dsam = |dpq: i32, fl: i32, st: i32| dpq < (beta >> 2) && fl < (beta >> 3) && st < ((5 * tc + 1) >> 1);
        let strong = dsam(dpq0.wrapping_mul(2), flat0, step0) && dsam(dpq3.wrapping_mul(2), flat3, step3);
        let side = (beta + (beta >> 1)) >> 3;
        let dep = dp0.wrapping_add(dp3) < side;
        let deq = dq0.wrapping_add(dq3) < side;
        if census::ALWAYS {
            census::route(strong, &census::RT_DEBLOCK_STRONG, &census::RT_DEBLOCK_WEAK);
        }

        let mut o = t; // unwritten taps keep their original value

        if strong {
            // Same factored form as the scalar/SSE2 kernels.
            let t2 = vdupq_n_s32(2 * tc);
            let sp = vaddq_s32(p0, q0);
            let u = vaddq_s32(p1, p2);
            let v = vaddq_s32(q1, q2);
            let a = vaddq_s32(sp, vdupq_n_s32(2));
            let w = vaddq_s32(vaddq_s32(vshlq_n_s32(sp, 1), vaddq_s32(p1, q1)), vdupq_n_s32(4));
            let b = vaddq_s32(sp, vdupq_n_s32(4));
            // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
            o[3] = unsafe { clamp32(vshrq_n_s32::<3>(vaddq_s32(w, u)), vsubq_s32(p0, t2), vaddq_s32(p0, t2)) };
            // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
            o[2] = unsafe { clamp32(vshrq_n_s32::<2>(vaddq_s32(a, u)), vsubq_s32(p1, t2), vaddq_s32(p1, t2)) };
            let e1 = vaddq_s32(vaddq_s32(b, u), vshlq_n_s32(vaddq_s32(p2, p3), 1));
            // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
            o[1] = unsafe { clamp32(vshrq_n_s32::<3>(e1), vsubq_s32(p2, t2), vaddq_s32(p2, t2)) };
            // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
            o[4] = unsafe { clamp32(vshrq_n_s32::<3>(vaddq_s32(w, v)), vsubq_s32(q0, t2), vaddq_s32(q0, t2)) };
            // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
            o[5] = unsafe { clamp32(vshrq_n_s32::<2>(vaddq_s32(a, v)), vsubq_s32(q1, t2), vaddq_s32(q1, t2)) };
            let e6 = vaddq_s32(vaddq_s32(b, v), vshlq_n_s32(vaddq_s32(q2, q3), 1));
            // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
            o[6] = unsafe { clamp32(vshrq_n_s32::<3>(e6), vsubq_s32(q2, t2), vaddq_s32(q2, t2)) };
        } else {
            let maxv = vdupq_n_s32(max);
            let tcv = vdupq_n_s32(tc);
            let da = vsubq_s32(q0, p0);
            let db = vsubq_s32(q1, p1);
            let s = vsubq_s32(vaddq_s32(da, vshlq_n_s32(da, 1)), db);
            let delta = vshrq_n_s32::<4>(vaddq_s32(vaddq_s32(s, vshlq_n_s32(s, 1)), vdupq_n_s32(8)));
            // `|delta| < 10*tc` is the one PER-LINE decision, so it is a mask.
            let live = vcgtq_s32(vdupq_n_s32(tc * 10), vabsq_s32(delta));
            // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
            let d = unsafe { clamp32(delta, vsubq_s32(zero, tcv), tcv) };
            // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
            o[3] = unsafe { sel(live, clamp32(vaddq_s32(p0, d), zero, maxv), p0) };
            // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
            o[4] = unsafe { sel(live, clamp32(vsubq_s32(q0, d), zero, maxv), q0) };
            let half = vdupq_n_s32(tc >> 1);
            let nhalf = vsubq_s32(zero, half);
            if dep {
                let avg = vshrq_n_s32::<1>(vaddq_s32(vaddq_s32(p2, p0), vdupq_n_s32(1)));
                // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
                let dlt = unsafe { clamp32(vshrq_n_s32::<1>(vaddq_s32(vsubq_s32(avg, p1), d)), nhalf, half) };
                // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
                o[2] = unsafe { sel(live, clamp32(vaddq_s32(p1, dlt), zero, maxv), p1) };
            }
            if deq {
                let avg = vshrq_n_s32::<1>(vaddq_s32(vaddq_s32(q2, q0), vdupq_n_s32(1)));
                // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
                let dlt = unsafe { clamp32(vshrq_n_s32::<1>(vsubq_s32(vsubq_s32(avg, q1), d)), nhalf, half) };
                // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
                o[5] = unsafe { sel(live, clamp32(vaddq_s32(q1, dlt), zero, maxv), q1) };
            }
        }

        // A suppressed side keeps its original samples, so the stores below
        // need no masking: an unwritten tap stores the value it already held.
        if no_p {
            o[1] = t[1];
            o[2] = t[2];
            o[3] = t[3];
        }
        if no_q {
            o[4] = t[4];
            o[5] = t[5];
            o[6] = t[6];
        }

        if dir == 1 {
            for i in 1..7usize {
                // SAFETY: inside `luma_edge_neon`'s `# Safety` contract.
                let row = unsafe { base.sub(crate::at(4, stride, 0)).add(crate::at(i, stride, 0)) };
                let packed = vqmovn_u32(vreinterpretq_u32_s32(o[i]));
                // SAFETY: inside `luma_edge_neon`'s `# Safety` contract.
                unsafe { vst1_u16(row, packed) };
            }
        } else {
            // Transpose the tap vectors back into four rows, combine low/high
            // quarters and store one 16-byte row per line (p3/q3 unchanged).
            // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
            let (c0, c1, c2, c3) = unsafe { transpose4(o[0], o[1], o[2], o[3]) };
            // SAFETY: register-only NEON; the CPU feature is guaranteed by `luma_edge_neon`'s contract.
            let (c4, c5, c6, c7) = unsafe { transpose4(o[4], o[5], o[6], o[7]) };
            let lo = [c0, c1, c2, c3];
            let hi = [c4, c5, c6, c7];
            for k in 0..4usize {
                // SAFETY: inside `luma_edge_neon`'s `# Safety` contract.
                let p = unsafe { base.add(crate::at(k, stride, 0)).offset(-4) };
                let l = vqmovn_u32(vreinterpretq_u32_s32(lo[k]));
                let h = vqmovn_u32(vreinterpretq_u32_s32(hi[k]));
                // SAFETY: inside `luma_edge_neon`'s `# Safety` contract.
                unsafe { vst1q_u16(p, vcombine_u16(l, h)) };
            }
        }
    }

    /// NEON twin of the chroma edge filter (§8.7.2.5.5 / 8.7.2.5.8).
    ///
    /// `lines` is 2 when the axis along the edge is subsampled (4:2:0 has both
    /// axes subsampled) and 4 otherwise. Unlike luma, the chroma filter only
    /// touches p0 and q0, with one `tc`-clamped delta per line.
    ///
    /// # Safety
    /// Every pointer must be valid for the footprint this kernel reads and
    /// writes (described on [`chroma_edge`]; the safe dispatcher proves it with
    /// overflow-checked arithmetic before calling), and `lines` is 2 or 4.
    #[inline]
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn chroma_edge_neon(data: *mut u16, stride: usize, x: usize, y: usize, dir: usize, lines: usize, tc: i32, no_p: bool, no_q: bool, max: i32) {
        // SAFETY: inside `chroma_edge_neon`'s `# Safety` contract: pointer
        // accesses stay in the footprint the dispatcher proved.
        let base = unsafe { data.add(crate::at(y, stride, x)) };
        let zero = vdupq_n_s32(0);
        let maxv = vdupq_n_s32(max);
        let tcv = vdupq_n_s32(tc);
        let ntcv = vsubq_s32(zero, tcv);

        let (p1, p0, q0, q1);
        if dir == 0 {
            // Each line is a row of four contiguous samples p1 p0 q0 q1;
            // widen and transpose so lanes become the lines along the edge.
            let mut rows = [zero; 4];
            for (k, slot) in rows.iter_mut().enumerate().take(lines) {
                // SAFETY: inside `chroma_edge_neon`'s `# Safety` contract.
                let ptr = unsafe { base.add(crate::at(k, stride, 0)).offset(-2) }.cast_const();
                // SAFETY: inside `chroma_edge_neon`'s `# Safety` contract.
                let v = unsafe { vld1_u16(ptr) };
                *slot = vreinterpretq_s32_u32(vmovl_u16(v));
            }
            // SAFETY: register-only NEON; the CPU feature is guaranteed by `chroma_edge_neon`'s contract.
            let tr = unsafe { transpose4(rows[0], rows[1], rows[2], rows[3]) };
            (p1, p0, q0, q1) = tr;
        } else {
            // Horizontal edge: a line is a column, so each row of the four
            // taps is a contiguous `lines`-sample vector at column x.
            let mut t = [zero; 4];
            for (i, slot) in t.iter_mut().enumerate() {
                // SAFETY: inside `chroma_edge_neon`'s `# Safety` contract.
                let ptr = unsafe { base.sub(crate::at(2, stride, 0)).add(crate::at(i, stride, 0)) }.cast_const();
                if lines == 4 {
                    // SAFETY: inside `chroma_edge_neon`'s `# Safety` contract.
                    let v = unsafe { vld1_u16(ptr) };
                    *slot = vreinterpretq_s32_u32(vmovl_u16(v));
                } else {
                    // Load exactly two samples: the footprint may end at the
                    // row edge, so a four-sample load would read past it.
                    let mut tmp = [0u16; 4];
                    // SAFETY: inside `chroma_edge_neon`'s `# Safety` contract.
                    unsafe {
                        tmp[0] = *ptr;
                        tmp[1] = *ptr.add(1);
                    }
                    // SAFETY: local four-lane spill buffer.
                    let v = unsafe { vld1_u16(tmp.as_ptr()) };
                    *slot = vreinterpretq_s32_u32(vmovl_u16(v));
                }
            }
            (p1, p0, q0, q1) = (t[0], t[1], t[2], t[3]);
        }

        // §8.7.2.5.5: delta = Clip3(-tc, tc, (((q0 - p0) << 2) + p1 - q1 + 4) >> 3).
        let num = vaddq_s32(vaddq_s32(vshlq_n_s32(vsubq_s32(q0, p0), 2), vsubq_s32(p1, q1)), vdupq_n_s32(4));
        // SAFETY: register-only NEON; the CPU feature is guaranteed by `chroma_edge_neon`'s contract.
        let d = unsafe { clamp32(vshrq_n_s32::<3>(num), ntcv, tcv) };
        // SAFETY: register-only NEON; the CPU feature is guaranteed by `chroma_edge_neon`'s contract.
        let newp = unsafe { clamp32(vaddq_s32(p0, d), zero, maxv) };
        // SAFETY: register-only NEON; the CPU feature is guaranteed by `chroma_edge_neon`'s contract.
        let newq = unsafe { clamp32(vsubq_s32(q0, d), zero, maxv) };
        let outp = if no_p { p0 } else { newp };
        let outq = if no_q { q0 } else { newq };

        if dir == 0 {
            // Transpose back to rows (p1, p0, q0, q1) and store each row's
            // four samples; p1/q1 are the originals, so the whole row is exact.
            // SAFETY: register-only NEON; the CPU feature is guaranteed by `chroma_edge_neon`'s contract.
            let back = unsafe { transpose4(p1, outp, outq, q1) };
            let rows = [back.0, back.1, back.2, back.3];
            for (k, rowv) in rows.iter().enumerate().take(lines) {
                // SAFETY: inside `chroma_edge_neon`'s `# Safety` contract.
                let ptr = unsafe { base.add(crate::at(k, stride, 0)).offset(-2) };
                // SAFETY: inside `chroma_edge_neon`'s `# Safety` contract.
                unsafe { store_lines(ptr, *rowv, 4) };
            }
        } else {
            if !no_p {
                // SAFETY: inside `chroma_edge_neon`'s `# Safety` contract.
                let row = unsafe { base.sub(stride) };
                // SAFETY: inside `chroma_edge_neon`'s `# Safety` contract.
                unsafe { store_lines(row, outp, lines) };
            }
            if !no_q {
                // SAFETY: inside `chroma_edge_neon`'s `# Safety` contract.
                let row = base;
                // SAFETY: inside `chroma_edge_neon`'s `# Safety` contract.
                unsafe { store_lines(row, outq, lines) };
            }
        }
    }
}

/// Bring-up switch: `RH265_SCALAR_DEBLOCK=1` forces the scalar twin.
#[cfg_attr(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))), allow(dead_code))] // only the SIMD dispatches consult it
fn scalar_deblock() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RH265_SCALAR_DEBLOCK").is_some())
}

/// One four-line luma edge segment.
///
/// `dir` 0 = vertical edge at column `x`, 1 = horizontal edge at row `y`.
#[allow(clippy::too_many_arguments)]
pub fn luma_edge(data: &mut [u16], stride: usize, x: usize, y: usize, dir: usize, beta: i32, tc: i32, no_p: bool, no_q: bool, max: i32) {
    // The segment's whole footprint, so the kernel's loads and stores need no
    // further checks. Vertical edges touch `x-4 ..= x+3` on rows `y ..= y+3`;
    // horizontal edges touch column `x ..= x+3` on rows `y-4 ..= y+3`.
    // (`x >= 4` is a vertical-edge condition only: a horizontal edge at x = 0
    // -- every picture's left column -- is legal and its footprint starts at x.)
    // Overflow-checked: a safe `pub fn` must stay sound for any arguments,
    // and `(y + 4) * stride` wraps in release builds.
    let ok = x.checked_add(4).is_some_and(|e| e <= stride) && y.checked_add(4).and_then(|r| r.checked_mul(stride)).is_some_and(|n| n <= data.len()) && if dir == 0 { x >= 4 } else { y >= 4 };
    debug_assert!(ok, "deblock bounds: dir={dir} x={x} y={y} stride={stride} len={}", data.len());

    #[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
    if ok && !scalar_deblock() && crate::isa() != crate::Isa::Scalar {
        if census::ALWAYS {
            census::bump(&census::DEBLOCK_LUMA_SIMD, 1);
        }
        // The decisions live inside the kernel now, derived from the vectors
        // it loads anyway. (`RT_DEBLOCK_SKIP` is the kernel's early-out and is
        // no longer counted separately; `RT_DEBLOCK_STRONG + RT_DEBLOCK_WEAK`
        // against `DEBLOCK_LUMA_SIMD` gives the same population.)
        // SAFETY: `ok` above covers every load and store the kernel makes.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::luma_edge_sse2(data.as_mut_ptr(), stride, x, y, dir, beta, tc, no_p, no_q, max);
        };
        #[cfg(target_arch = "aarch64")]
        unsafe {
            arm::luma_edge_neon(data.as_mut_ptr(), stride, x, y, dir, beta, tc, no_p, no_q, max);
        };
        return;
    }
    if census::ALWAYS {
        census::bump(&census::DEBLOCK_LUMA_SCALAR, 1);
    }
    luma_edge_scalar(data, stride, x, y, dir, beta, tc, no_p, no_q, max);
}

/// Scalar twin for one chroma edge segment (§8.7.2.5.5 / 8.7.2.5.8).
///
/// This is the reference for [`chroma_edge`]: `lines` is 2 along a subsampled
/// axis, 4 otherwise; only p0 and q0 are filtered, with one `tc`-clamped delta
/// per line.
#[allow(clippy::too_many_arguments)]
pub fn chroma_edge_scalar(data: &mut [u16], stride: usize, x: usize, y: usize, dir: usize, lines: usize, tc: i32, no_p: bool, no_q: bool, max: i32) {
    debug_assert!((1..=4).contains(&lines), "chroma lines {lines}");
    let line = |p1: i32, p0: i32, q0: i32, q1: i32| -> i32 { ((((q0 - p0) << 2) + p1 - q1 + 4) >> 3).clamp(tc.wrapping_neg(), tc) };
    let origin = y * stride + x;
    if dir == 0 {
        // Vertical edge: a line is four contiguous samples at x-2..=x+1 on
        // rows y..y+lines.
        let lo = origin - 2;
        let w = &mut data[lo..lo + (lines - 1) * stride + 4];
        for k in 0..lines {
            let b = k * stride;
            let (p1, p0, q0, q1) = (w[b] as i32, w[b + 1] as i32, w[b + 2] as i32, w[b + 3] as i32);
            let d = line(p1, p0, q0, q1);
            if !no_p {
                w[b + 1] = p0.wrapping_add(d).clamp(0, max) as u16;
            }
            if !no_q {
                w[b + 2] = q0.wrapping_sub(d).clamp(0, max) as u16;
            }
        }
    } else {
        // Horizontal edge: a line is a column at rows y-2..=y+1, columns x..
        // x+lines-1.
        let lo = origin - 2 * stride;
        let w = &mut data[lo..lo + 3 * stride + lines];
        for k in 0..lines {
            let (p1, p0, q0, q1) = (w[k] as i32, w[stride + k] as i32, w[2 * stride + k] as i32, w[3 * stride + k] as i32);
            let d = line(p1, p0, q0, q1);
            if !no_p {
                w[stride + k] = p0.wrapping_add(d).clamp(0, max) as u16;
            }
            if !no_q {
                w[2 * stride + k] = q0.wrapping_sub(d).clamp(0, max) as u16;
            }
        }
    }
}

/// One chroma edge segment of `lines` lines (`2` along a subsampled axis, `4`
/// otherwise).
///
/// `dir` 0 = vertical edge at column `x`, 1 = horizontal edge at row `y`.
///
/// # Panics
/// Panics if the segment footprint is outside `data` (the scalar twin indexes
/// the slice directly); on aarch64 with `simd`, the NEON kernel is only called
/// after this footprint is proved with overflow-checked arithmetic.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn chroma_edge(data: &mut [u16], stride: usize, x: usize, y: usize, dir: usize, lines: usize, tc: i32, no_p: bool, no_q: bool, max: i32) {
    // The segment's whole footprint, proved with `span`:
    //   dir 0: rows y..y+lines, columns x-2..=x+1 (4 samples per row);
    //   dir 1: rows y-2..=y+1, columns x..x+lines-1 (`lines` samples per row).
    // The row width is checked too, so a footprint never borrows samples from
    // the next row; `covered` adds the overflow-checked `span` and compares
    // against the slice length.
    let covered = |start: Option<usize>, rows: usize, w: usize| start.and_then(|s| crate::span(stride, rows, w)?.checked_add(s)).is_some_and(|end| end <= data.len());
    let ok = lines >= 1
        && if dir == 0 {
            x >= 2 && x.checked_add(2).is_some_and(|e| e <= stride) && covered(y.checked_mul(stride).and_then(|o| o.checked_add(x - 2)), lines, 4)
        } else {
            y >= 2 && x.checked_add(lines).is_some_and(|e| e <= stride) && covered(y.checked_sub(2).and_then(|r| r.checked_mul(stride)).and_then(|o| o.checked_add(x)), 4, lines)
        };
    debug_assert!(ok, "chroma deblock bounds: dir={dir} x={x} y={y} lines={lines} stride={stride} len={}", data.len());

    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if ok && (lines == 2 || lines == 4) && !scalar_deblock() && crate::isa() != crate::Isa::Scalar {
        // SAFETY: `ok` above covers every load and store the kernel makes, and
        // `lines` is 2 or 4 as required by the NEON kernel.
        unsafe { arm::chroma_edge_neon(data.as_mut_ptr(), stride, x, y, dir, lines, tc, no_p, no_q, max) };
        return;
    }
    chroma_edge_scalar(data, stride, x, y, dir, lines, tc, no_p, no_q, max);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u32) -> u32 {
        *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *s >> 8
    }

    #[derive(Default, Debug)]
    struct LumaArms {
        skipped: usize,
        strong: usize,
        weak: usize,
        weak_dep: usize,
        weak_no_dep: usize,
        weak_deq: usize,
        weak_no_deq: usize,
        weak_live: usize,
        weak_dead: usize,
    }

    #[derive(Default, Debug)]
    struct ChromaArms {
        pos_clamp: usize,
        neg_clamp: usize,
        p_clip: usize,
        q_clip: usize,
        changed: usize,
    }

    /// Record which luma decisions the scalar oracle takes for this input, so
    /// the sweep can assert every arm was reached instead of trusting it.
    #[allow(clippy::too_many_arguments)]
    fn observe_luma_arms(orig: &[u16], stride: usize, x: usize, y: usize, dir: usize, beta: i32, tc: i32, arms: &mut LumaArms) {
        let (line_step, tap_step): (isize, isize) = if dir == 0 { (stride as isize, 1) } else { (1, stride as isize) };
        let origin = (y * stride + x) as isize;
        let g = |k: usize, i: i32| -> i32 { orig[(origin + k as isize * line_step + i as isize * tap_step) as usize] as i32 };
        let dp0 = (g(0, -3) - 2 * g(0, -2) + g(0, -1)).abs();
        let dp3 = (g(3, -3) - 2 * g(3, -2) + g(3, -1)).abs();
        let dq0 = (g(0, 2) - 2 * g(0, 1) + g(0, 0)).abs();
        let dq3 = (g(3, 2) - 2 * g(3, 1) + g(3, 0)).abs();
        let dpq0 = dp0 + dq0;
        let dpq3 = dp3 + dq3;
        if dpq0 + dpq3 >= beta {
            arms.skipped += 1;
            return;
        }
        let dsam = |k: usize, dpq: i32| -> bool { dpq < (beta >> 2) && (g(k, -4) - g(k, -1)).abs() + (g(k, 0) - g(k, 3)).abs() < (beta >> 3) && (g(k, -1) - g(k, 0)).abs() < ((5 * tc + 1) >> 1) };
        if dsam(0, 2 * dpq0) && dsam(3, 2 * dpq3) {
            arms.strong += 1;
            return;
        }
        arms.weak += 1;
        let side = (beta + (beta >> 1)) >> 3;
        let dep = dp0 + dp3 < side;
        let deq = dq0 + dq3 < side;
        if dep {
            arms.weak_dep += 1;
        } else {
            arms.weak_no_dep += 1;
        }
        if deq {
            arms.weak_deq += 1;
        } else {
            arms.weak_no_deq += 1;
        }
        for k in 0..4 {
            let da = g(k, 0) - g(k, -1);
            let db = g(k, 1) - g(k, -2);
            let t = da + (da << 1) - db;
            let delta = (t + (t << 1) + 8) >> 4;
            if delta.abs() < tc * 10 {
                arms.weak_live += 1;
            } else {
                arms.weak_dead += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn observe_chroma_arms(orig: &[u16], stride: usize, x: usize, y: usize, dir: usize, lines: usize, tc: i32, max: i32, arms: &mut ChromaArms) {
        let g = |k: usize, i: i32| -> i32 {
            let (line_step, tap_step): (isize, isize) = if dir == 0 { (stride as isize, 1) } else { (1, stride as isize) };
            orig[((y * stride + x) as isize + k as isize * line_step + i as isize * tap_step) as usize] as i32
        };
        for k in 0..lines {
            let (p1, p0, q0, q1) = (g(k, -2), g(k, -1), g(k, 0), g(k, 1));
            let raw = (((q0 - p0) << 2) + p1 - q1 + 4) >> 3;
            if raw > tc {
                arms.pos_clamp += 1;
            }
            if raw < -tc {
                arms.neg_clamp += 1;
            }
            let d = raw.clamp(tc.wrapping_neg(), tc);
            if p0 + d < 0 || p0 + d > max {
                arms.p_clip += 1;
            }
            if q0 - d < 0 || q0 - d > max {
                arms.q_clip += 1;
            }
            if d != 0 {
                arms.changed += 1;
            }
        }
    }

    fn luma_pattern(pattern: usize, px: usize, py: usize, x: usize, y: usize, dir: usize, max: i32, st: &mut u32) -> u16 {
        let across = if dir == 0 { px } else { py };
        let edge = if dir == 0 { x } else { y };
        let v = match pattern {
            0 => {
                // flat either side of the edge -> strong-filter material
                let base = (max / 8).max(8);
                if across < edge {
                    base
                } else {
                    (base + 4).min(max)
                }
            }
            1 => {
                // gentle ramp crossing the edge
                let v = (max / 16) + ((px + py) * 3) as i32 % (max / 8 + 1);
                v.clamp(0, max)
            }
            2 => {
                // near-flat with per-sample jitter -> weak filter, dep/deq
                let base = max / 8;
                let j = (lcg(st) % 9) as i32 - 4;
                (base + j).clamp(0, max)
            }
            3 => (lcg(st) & max as u32) as i32,
            4 => {
                // extremes at 0 / max -> clamp endpoints
                if across < edge {
                    max - (lcg(st) % 3) as i32
                } else {
                    (lcg(st) % 3) as i32
                }
            }
            _ => {
                // high-frequency checker -> early-outs and dead weak lanes
                if (px + py) % 2 == 0 {
                    max / 2
                } else {
                    0
                }
            }
        };
        v as u16
    }

    fn chroma_pattern(pattern: usize, px: usize, py: usize, x: usize, y: usize, dir: usize, max: i32, st: &mut u32) -> u16 {
        let across = if dir == 0 { px } else { py };
        let edge = if dir == 0 { x } else { y };
        let v = match pattern {
            0 => (lcg(st) & max as u32) as i32,
            1 => {
                // flat-ish either side with jitter
                let base = max / 2;
                let j = (lcg(st) % 9) as i32 - 4;
                if across < edge {
                    (base + j).clamp(0, max)
                } else {
                    (base + 2 + j).clamp(0, max)
                }
            }
            2 => {
                // extremes 0 / max / mid -> tc clamp and sample clip
                match lcg(st) % 4 {
                    0 => 0,
                    1 => max,
                    2 => max / 2,
                    _ => max / 4,
                }
            }
            // p1=p0=q0=max, q1=0 -> positive tc clamp and p0 sample clip
            3 => {
                if across as isize == edge as isize + 1 {
                    0
                } else {
                    max
                }
            }
            // p1=0, p0=q0=q1=max -> negative tc clamp and q0 sample clip
            _ => {
                if across as isize == edge as isize - 2 {
                    0
                } else {
                    max
                }
            }
        };
        v as u16
    }

    /// Luma differential suite: the public dispatcher (NEON on aarch64) against
    /// `luma_edge_scalar`, sweeping bit depth 8/10/12, both directions, all
    /// four `no_p`/`no_q` combinations, and beta/tc across each table's scaled
    /// range. Also returns the arms the inputs reached.
    fn run_luma_suite(mut kernel: impl FnMut(&mut [u16], usize, usize, usize, usize, i32, i32, bool, bool, i32)) -> LumaArms {
        let mut st = 0xd3b1_0c47u32;
        let stride = 64usize;
        let h = 48usize;
        let (x, y) = (20usize, 20usize);
        let mut arms = LumaArms::default();
        for &bd in &[8u8, 10, 12] {
            let sh = i32::from(bd) - 8;
            let max = (1i32 << bd) - 1;
            let betas = [0, 6 << sh, 16 << sh, 40 << sh, 64 << sh];
            let tcs = [0, 1 << sh, 3 << sh, 9 << sh, 18 << sh, 24 << sh];
            for &beta in &betas {
                for &tc in &tcs {
                    for dir in 0..2usize {
                        for &(no_p, no_q) in &[(false, false), (true, false), (false, true), (true, true)] {
                            for pattern in 0..6usize {
                                let mut a = vec![0u16; stride * h];
                                for i in 0..a.len() {
                                    let (px, py) = (i % stride, i / stride);
                                    a[i] = luma_pattern(pattern, px, py, x, y, dir, max, &mut st);
                                }
                                observe_luma_arms(&a, stride, x, y, dir, beta, tc, &mut arms);
                                let mut b = a.clone();
                                luma_edge_scalar(&mut a, stride, x, y, dir, beta, tc, no_p, no_q, max);
                                kernel(&mut b, stride, x, y, dir, beta, tc, no_p, no_q, max);
                                assert_eq!(a, b, "bd={bd} pat={pattern} beta={beta} tc={tc} dir={dir} no_p={no_p} no_q={no_q}");
                            }
                        }
                    }
                }
            }
        }
        arms
    }

    /// Luma boundary/tail suite: every footprint touches a plane edge at some
    /// case, including a minimal width-8 window, odd strides (unaligned loads
    /// and stores) and the last rows of the plane.
    fn run_luma_boundary_suite(mut kernel: impl FnMut(&mut [u16], usize, usize, usize, usize, i32, i32, bool, bool, i32)) {
        let mut st = 0x51a7_c0deu32;
        for &bd in &[8u8, 10, 12] {
            let sh = i32::from(bd) - 8;
            let max = (1i32 << bd) - 1;
            for &(stride, h) in &[(8usize, 12usize), (16, 24), (43, 24), (64, 24)] {
                for dir in 0..2usize {
                    let xs: Vec<usize> = if dir == 0 { vec![4, 5, stride / 2, stride - 4] } else { vec![0, 1, stride / 2, stride - 4] };
                    let ys: Vec<usize> = if dir == 0 { vec![0, 1, h - 4] } else { vec![4, 5, h - 4] };
                    for &x in &xs {
                        for &y in &ys {
                            // Skip duplicate positions (e.g. stride 8 has one 8-tap window).
                            if dir == 0 && (x < 4 || x + 4 > stride) {
                                continue;
                            }
                            if dir == 1 && (y < 4 || x + 4 > stride || y + 4 > h) {
                                continue;
                            }
                            for &(beta, tc) in &[(6 << sh, 1 << sh), (16 << sh, 3 << sh), (40 << sh, 9 << sh), (64 << sh, 24 << sh)] {
                                for &(no_p, no_q) in &[(false, false), (true, false), (false, true), (true, true)] {
                                    for pattern in 0..6usize {
                                        let mut a = vec![0u16; stride * h];
                                        for i in 0..a.len() {
                                            let (px, py) = (i % stride, i / stride);
                                            a[i] = luma_pattern(pattern, px, py, x, y, dir, max, &mut st);
                                        }
                                        let mut b = a.clone();
                                        luma_edge_scalar(&mut a, stride, x, y, dir, beta, tc, no_p, no_q, max);
                                        kernel(&mut b, stride, x, y, dir, beta, tc, no_p, no_q, max);
                                        assert_eq!(a, b, "bd={bd} stride={stride} h={h} x={x} y={y} dir={dir} pat={pattern} beta={beta} tc={tc} no_p={no_p} no_q={no_q}");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Chroma differential suite: the public dispatcher against
    /// `chroma_edge_scalar` over 8/10/12-bit, both directions, both line counts
    /// (2 and 4), all `no_p`/`no_q` combinations, tc sweeps and boundary positions.
    fn run_chroma_suite(mut kernel: impl FnMut(&mut [u16], usize, usize, usize, usize, usize, i32, bool, bool, i32)) -> ChromaArms {
        let mut st = 0xc0ff_ee11u32;
        let mut arms = ChromaArms::default();
        for &bd in &[8u8, 10, 12] {
            let sh = i32::from(bd) - 8;
            let max = (1i32 << bd) - 1;
            let tcs = [0, 1 << sh, 3 << sh, 9 << sh, 18 << sh, 24 << sh];
            for &(stride, h) in &[(16usize, 16usize), (32, 24), (43, 24)] {
                for lines in [2usize, 4] {
                    for dir in 0..2usize {
                        let positions: Vec<(usize, usize)> = if dir == 0 {
                            let mut v = vec![(2, 0), (stride / 2, (h - lines) / 2), (stride - 2, h - lines)];
                            if stride > 16 {
                                v.push((stride / 2, h - lines));
                            }
                            v
                        } else {
                            let mut v = vec![(0, 2), (stride - lines, 2), (stride / 2, h - 2), (stride - lines, h - 2)];
                            v.retain(|&(x, y)| x + lines <= stride && y >= 2 && y + 2 <= h);
                            v
                        };
                        for &(x, y) in &positions {
                            if dir == 0 && (x < 2 || x + 2 > stride || y + lines > h) {
                                continue;
                            }
                            if dir == 1 && (y < 2 || x + lines > stride || y + 2 > h) {
                                continue;
                            }
                            for &tc in &tcs {
                                for &(no_p, no_q) in &[(false, false), (true, false), (false, true), (true, true)] {
                                    for pattern in 0..5usize {
                                        let mut a = vec![0u16; stride * h];
                                        for i in 0..a.len() {
                                            let (px, py) = (i % stride, i / stride);
                                            a[i] = chroma_pattern(pattern, px, py, x, y, dir, max, &mut st);
                                        }
                                        observe_chroma_arms(&a, stride, x, y, dir, lines, tc, max, &mut arms);
                                        let mut b = a.clone();
                                        chroma_edge_scalar(&mut a, stride, x, y, dir, lines, tc, no_p, no_q, max);
                                        kernel(&mut b, stride, x, y, dir, lines, tc, no_p, no_q, max);
                                        assert_eq!(a, b, "bd={bd} stride={stride} h={h} x={x} y={y} lines={lines} dir={dir} pat={pattern} tc={tc} no_p={no_p} no_q={no_q}");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        arms
    }

    fn assert_luma_arms(arms: &LumaArms) {
        assert!(arms.skipped > 0, "early-out arm not reached: {arms:?}");
        assert!(arms.strong > 0, "strong arm not reached: {arms:?}");
        assert!(arms.weak > 0, "weak arm not reached: {arms:?}");
        assert!(arms.weak_dep > 0 && arms.weak_no_dep > 0, "dep arms not reached: {arms:?}");
        assert!(arms.weak_deq > 0 && arms.weak_no_deq > 0, "deq arms not reached: {arms:?}");
        assert!(arms.weak_live > 0 && arms.weak_dead > 0, "weak live/dead lanes not reached: {arms:?}");
    }

    fn assert_chroma_arms(arms: &ChromaArms) {
        assert!(arms.pos_clamp > 0, "tc upper clamp not reached: {arms:?}");
        assert!(arms.neg_clamp > 0, "tc lower clamp not reached: {arms:?}");
        assert!(arms.p_clip > 0 && arms.q_clip > 0, "sample clips not reached: {arms:?}");
        assert!(arms.changed > 0, "chroma delta never changed a sample: {arms:?}");
    }

    /// The public dispatcher against the scalar oracle. On aarch64 this is the
    /// NEON path; on x86-64 it is the SSE2 path.
    #[test]
    fn luma_edge_matches_scalar() {
        let arms = run_luma_suite(luma_edge);
        assert_luma_arms(&arms);
        run_luma_boundary_suite(luma_edge);
    }

    #[test]
    fn chroma_edge_matches_scalar() {
        let arms = run_chroma_suite(chroma_edge);
        assert_chroma_arms(&arms);
    }

    /// On aarch64, call the NEON twins directly as well as through the
    /// dispatcher, so the kernels are exercised even if `RH265_SCALAR_DEBLOCK`
    /// or an ISA cap routes the public dispatcher to the scalar fallback.
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    #[test]
    fn neon_deblock_kernels_match_scalar_directly() {
        let luma_arms = run_luma_suite(|d, stride, x, y, dir, beta, tc, no_p, no_q, max| {
            // SAFETY: the suite builds planes at least as large as the segment
            // footprint; NEON is baseline on aarch64.
            unsafe { arm::luma_edge_neon(d.as_mut_ptr(), stride, x, y, dir, beta, tc, no_p, no_q, max) };
        });
        assert_luma_arms(&luma_arms);
        run_luma_boundary_suite(|d, stride, x, y, dir, beta, tc, no_p, no_q, max| {
            // SAFETY: the boundary suite builds planes covering the footprint.
            unsafe { arm::luma_edge_neon(d.as_mut_ptr(), stride, x, y, dir, beta, tc, no_p, no_q, max) };
        });
        let chroma_arms = run_chroma_suite(|d, stride, x, y, dir, lines, tc, no_p, no_q, max| {
            // SAFETY: the suite builds planes covering the footprint, and only
            // calls with lines 2 or 4, as the NEON kernel requires.
            unsafe { arm::chroma_edge_neon(d.as_mut_ptr(), stride, x, y, dir, lines, tc, no_p, no_q, max) };
        });
        assert_chroma_arms(&chroma_arms);
    }
}
