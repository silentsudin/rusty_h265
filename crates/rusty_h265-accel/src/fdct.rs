//! Forward transform kernels for the encoder.
//!
//! The scalar forward DCT in `picture.rs` is exact and heavily unrolled, but
//! its 8x8 case is still the dominant arithmetic in inter RD trials. This
//! kernel evaluates the same 8-point butterfly for four columns at a time
//! with NEON, then transposes and repeats for the rows. The arithmetic is
//! identical wrapping `i32`; results are byte-for-byte the scalar transform.

/// 8x8 forward DCT (`kind == Dct`) in place into `coef` (`coef[k*8+l]`).
/// Returns `false` when no SIMD kernel applies and the scalar path should run.
pub fn fdct8(res: &[i32], coef: &mut [i32]) -> bool {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if res.len() >= 64 && coef.len() >= 64 {
            // SAFETY: both slices have at least 64 elements; the helper only
            // reads `res[0..64]` and writes `coef[0..64]`.
            unsafe { fdct8_neon(res, coef) };
            return true;
        }
    }
    let _ = (res, coef);
    false
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn fdct8_neon(res: &[i32], coef: &mut [i32]) {
    use std::arch::aarch64::*;
    #[target_feature(enable = "neon")]
    unsafe fn xf8(x: [int32x4_t; 8]) -> [int32x4_t; 8] {
        let s0 = vaddq_s32(x[0], x[7]);
        let s1 = vaddq_s32(x[1], x[6]);
        let s2 = vaddq_s32(x[2], x[5]);
        let s3 = vaddq_s32(x[3], x[4]);
        let a0 = vsubq_s32(x[0], x[7]);
        let a1 = vsubq_s32(x[1], x[6]);
        let a2 = vsubq_s32(x[2], x[5]);
        let a3 = vsubq_s32(x[3], x[4]);
        let s03 = vaddq_s32(s0, s3);
        let s12 = vaddq_s32(s1, s2);
        let a03 = vsubq_s32(s0, s3);
        let a12 = vsubq_s32(s1, s2);
        let e0 = vmulq_n_s32(vaddq_s32(s03, s12), 64);
        let e2 = vmulq_n_s32(vsubq_s32(s03, s12), 64);
        let e4 = vmlaq_n_s32(vmulq_n_s32(a03, 83), a12, 36);
        let e6 = vmlaq_n_s32(vmulq_n_s32(a03, 36), a12, -83);
        let o1 = vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(a0, 89), a1, 75), a2, 50), a3, 18);
        let o3 = vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(a0, 75), a1, -18), a2, -89), a3, -50);
        let o5 = vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(a0, 50), a1, -89), a2, 18), a3, 75);
        let o7 = vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(a0, 18), a1, -50), a2, 75), a3, -89);
        [e0, o1, e4, o3, e2, o5, e6, o7]
    }

    let rp = res.as_ptr();
    let mut lo_in = [vdupq_n_s32(0); 8];
    let mut hi_in = [vdupq_n_s32(0); 8];
    for y in 0..8 {
        lo_in[y] = unsafe { vld1q_s32(rp.add(y * 8)) };
        hi_in[y] = unsafe { vld1q_s32(rp.add(y * 8 + 4)) };
    }
    let lo_y = unsafe { xf8(lo_in) };
    let hi_y = unsafe { xf8(hi_in) };
    // Transpose the vertically transformed matrix so the second pass runs
    // the same four-lane butterfly across frequency rows.
    let mut m = [0i32; 64];
    for k in 0..8 {
        unsafe {
            vst1q_s32(m.as_mut_ptr().add(k * 8), lo_y[k]);
            vst1q_s32(m.as_mut_ptr().add(k * 8 + 4), hi_y[k]);
        }
    }
    let mut t = [0i32; 64];
    for x in 0..8 {
        for k in 0..8 {
            t[x * 8 + k] = m[k * 8 + x];
        }
    }
    let mut lo_in = [vdupq_n_s32(0); 8];
    let mut hi_in = [vdupq_n_s32(0); 8];
    for x in 0..8 {
        lo_in[x] = unsafe { vld1q_s32(t.as_ptr().add(x * 8)) };
        hi_in[x] = unsafe { vld1q_s32(t.as_ptr().add(x * 8 + 4)) };
    }
    let lo_u = unsafe { xf8(lo_in) };
    let hi_u = unsafe { xf8(hi_in) };
    let mut u = [0i32; 64];
    for l in 0..8 {
        unsafe {
            vst1q_s32(u.as_mut_ptr().add(l * 8), lo_u[l]);
            vst1q_s32(u.as_mut_ptr().add(l * 8 + 4), hi_u[l]);
        }
    }
    let cp = coef.as_mut_ptr();
    for k in 0..8 {
        for l in 0..8 {
            unsafe { *cp.add(k * 8 + l) = u[l * 8 + k] };
        }
    }
}
