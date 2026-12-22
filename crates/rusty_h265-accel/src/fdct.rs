//! Forward transform kernels for the encoder.
//!
//! The scalar forward DCT in `picture.rs` is exact and heavily unrolled, but
//! its 8x8 case is still the dominant arithmetic in inter RD trials. This
//! kernel evaluates the same 8-point butterfly for four columns at a time
//! with NEON (eight with AVX2, `enc_x86.rs`), then transposes and repeats for
//! the rows. The arithmetic is
//! identical wrapping `i32`; results are byte-for-byte the scalar transform.

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
use std::arch::aarch64::*;

/// 32x32 forward DCT into `coef` (`coef[k*32+l]`). Returns `false` when no
/// SIMD kernel applies and the scalar path should run.
pub fn fdct32(res: &[i32], coef: &mut [i32]) -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::isa() == crate::Isa::Avx2 {
        if let (Some(res), Some(coef)) = (res.first_chunk::<1024>(), coef.first_chunk_mut::<1024>()) {
            // SAFETY: AVX2 was detected; the array types carry the lengths.
            unsafe { crate::enc_x86::fdct32(res, coef) };
            return true;
        }
    }
    let _ = (res, coef);
    false
}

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
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::isa() == crate::Isa::Avx2 {
        if let (Some(res), Some(coef)) = (res.first_chunk::<64>(), coef.first_chunk_mut::<64>()) {
            // SAFETY: AVX2 was detected; the array types carry the lengths.
            unsafe { crate::enc_x86::fdct8(res, coef) };
            return true;
        }
    }
    let _ = (res, coef);
    false
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn transpose4(x: [int32x4_t; 4]) -> [int32x4_t; 4] {
    let t0 = vtrn1q_s32(x[0], x[1]);
    let t1 = vtrn2q_s32(x[0], x[1]);
    let t2 = vtrn1q_s32(x[2], x[3]);
    let t3 = vtrn2q_s32(x[2], x[3]);
    let (t0, t1, t2, t3) = (vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t2), vreinterpretq_s64_s32(t3));
    let o0 = vtrn1q_s64(t0, t2);
    let o1 = vtrn1q_s64(t1, t3);
    let o2 = vtrn2q_s64(t0, t2);
    let o3 = vtrn2q_s64(t1, t3);
    [vreinterpretq_s32_s64(o0), vreinterpretq_s32_s64(o1), vreinterpretq_s32_s64(o2), vreinterpretq_s32_s64(o3)]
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
    // Transpose the vertically transformed 8x8 matrix so the second pass runs
    // the same four-lane butterfly across frequency rows. The matrix is four
    // 4x4 blocks; each is transposed with `vtrn1q/vtrn2q`.
    let a0 = unsafe { transpose4([lo_y[0], lo_y[1], lo_y[2], lo_y[3]]) };
    let a1 = unsafe { transpose4([lo_y[4], lo_y[5], lo_y[6], lo_y[7]]) };
    let b0 = unsafe { transpose4([hi_y[0], hi_y[1], hi_y[2], hi_y[3]]) };
    let b1 = unsafe { transpose4([hi_y[4], hi_y[5], hi_y[6], hi_y[7]]) };
    let t_lo = [a0[0], a0[1], a0[2], a0[3], b0[0], b0[1], b0[2], b0[3]];
    let t_hi = [a1[0], a1[1], a1[2], a1[3], b1[0], b1[1], b1[2], b1[3]];
    let lo_u = unsafe { xf8(t_lo) };
    let hi_u = unsafe { xf8(t_hi) };
    // Transpose back: output row k, columns l0..3 and l4..7.
    let c0 = unsafe { transpose4([lo_u[0], lo_u[1], lo_u[2], lo_u[3]]) }; // k0..3, l0..3
    let c1 = unsafe { transpose4([lo_u[4], lo_u[5], lo_u[6], lo_u[7]]) }; // k0..3, l4..7
    let c2 = unsafe { transpose4([hi_u[0], hi_u[1], hi_u[2], hi_u[3]]) }; // k4..7, l0..3
    let c3 = unsafe { transpose4([hi_u[4], hi_u[5], hi_u[6], hi_u[7]]) }; // k4..7, l4..7
    let cp = coef.as_mut_ptr();
    for k in 0..4 {
        unsafe {
            vst1q_s32(cp.add(k * 8), c0[k]);
            vst1q_s32(cp.add(k * 8 + 4), c1[k]);
            vst1q_s32(cp.add((k + 4) * 8), c2[k]);
            vst1q_s32(cp.add((k + 4) * 8 + 4), c3[k]);
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn xf16(x: [int32x4_t; 16]) -> [int32x4_t; 16] {
    use std::arch::aarch64::*;
    let v0 = vaddq_s32(x[0], x[15]);
    let v1 = vsubq_s32(x[0], x[15]);
    let v2 = vaddq_s32(x[1], x[14]);
    let v3 = vsubq_s32(x[1], x[14]);
    let v4 = vaddq_s32(x[2], x[13]);
    let v5 = vsubq_s32(x[2], x[13]);
    let v6 = vaddq_s32(x[3], x[12]);
    let v7 = vsubq_s32(x[3], x[12]);
    let v8 = vaddq_s32(x[4], x[11]);
    let v9 = vsubq_s32(x[4], x[11]);
    let v10 = vaddq_s32(x[5], x[10]);
    let v11 = vsubq_s32(x[5], x[10]);
    let v12 = vaddq_s32(x[6], x[9]);
    let v13 = vsubq_s32(x[6], x[9]);
    let v14 = vaddq_s32(x[7], x[8]);
    let v15 = vsubq_s32(x[7], x[8]);
    let v16 = vaddq_s32(v0, v14);
    let v17 = vsubq_s32(v0, v14);
    let v18 = vaddq_s32(v2, v12);
    let v19 = vsubq_s32(v2, v12);
    let v20 = vaddq_s32(v4, v10);
    let v21 = vsubq_s32(v4, v10);
    let v22 = vaddq_s32(v6, v8);
    let v23 = vsubq_s32(v6, v8);
    let v24 = vaddq_s32(v16, v22);
    let v25 = vsubq_s32(v16, v22);
    let v26 = vaddq_s32(v18, v20);
    let v27 = vsubq_s32(v18, v20);
    let v28 = vaddq_s32(v24, v26);
    let v29 = vsubq_s32(v24, v26);
    let v30 = vmulq_n_s32(v28, 64);
    let v31 = vmulq_n_s32(v29, 64);
    let v32 = vmulq_n_s32(v25, 83);
    let v33 = vmlaq_n_s32(v32, v27, 36);
    let v34 = vmulq_n_s32(v25, 36);
    let v35 = vmlsq_n_s32(v34, v27, 83);
    let v36 = vmulq_n_s32(v17, 89);
    let v37 = vmlaq_n_s32(v36, v19, 75);
    let v38 = vmlaq_n_s32(v37, v21, 50);
    let v39 = vmlaq_n_s32(v38, v23, 18);
    let v40 = vmulq_n_s32(v17, 75);
    let v41 = vmlsq_n_s32(v40, v19, 18);
    let v42 = vmlsq_n_s32(v41, v21, 89);
    let v43 = vmlsq_n_s32(v42, v23, 50);
    let v44 = vmulq_n_s32(v17, 50);
    let v45 = vmlsq_n_s32(v44, v19, 89);
    let v46 = vmlaq_n_s32(v45, v21, 18);
    let v47 = vmlaq_n_s32(v46, v23, 75);
    let v48 = vmulq_n_s32(v17, 18);
    let v49 = vmlsq_n_s32(v48, v19, 50);
    let v50 = vmlaq_n_s32(v49, v21, 75);
    let v51 = vmlsq_n_s32(v50, v23, 89);
    let v52 = vmulq_n_s32(v1, 90);
    let v53 = vmlaq_n_s32(v52, v3, 87);
    let v54 = vmlaq_n_s32(v53, v5, 80);
    let v55 = vmlaq_n_s32(v54, v7, 70);
    let v56 = vmlaq_n_s32(v55, v9, 57);
    let v57 = vmlaq_n_s32(v56, v11, 43);
    let v58 = vmlaq_n_s32(v57, v13, 25);
    let v59 = vmlaq_n_s32(v58, v15, 9);
    let v60 = vmulq_n_s32(v1, 87);
    let v61 = vmlaq_n_s32(v60, v3, 57);
    let v62 = vmlaq_n_s32(v61, v5, 9);
    let v63 = vmlsq_n_s32(v62, v7, 43);
    let v64 = vmlsq_n_s32(v63, v9, 80);
    let v65 = vmlsq_n_s32(v64, v11, 90);
    let v66 = vmlsq_n_s32(v65, v13, 70);
    let v67 = vmlsq_n_s32(v66, v15, 25);
    let v68 = vmulq_n_s32(v1, 80);
    let v69 = vmlaq_n_s32(v68, v3, 9);
    let v70 = vmlsq_n_s32(v69, v5, 70);
    let v71 = vmlsq_n_s32(v70, v7, 87);
    let v72 = vmlsq_n_s32(v71, v9, 25);
    let v73 = vmlaq_n_s32(v72, v11, 57);
    let v74 = vmlaq_n_s32(v73, v13, 90);
    let v75 = vmlaq_n_s32(v74, v15, 43);
    let v76 = vmulq_n_s32(v1, 70);
    let v77 = vmlsq_n_s32(v76, v3, 43);
    let v78 = vmlsq_n_s32(v77, v5, 87);
    let v79 = vmlaq_n_s32(v78, v7, 9);
    let v80 = vmlaq_n_s32(v79, v9, 90);
    let v81 = vmlaq_n_s32(v80, v11, 25);
    let v82 = vmlsq_n_s32(v81, v13, 80);
    let v83 = vmlsq_n_s32(v82, v15, 57);
    let v84 = vmulq_n_s32(v1, 57);
    let v85 = vmlsq_n_s32(v84, v3, 80);
    let v86 = vmlsq_n_s32(v85, v5, 25);
    let v87 = vmlaq_n_s32(v86, v7, 90);
    let v88 = vmlsq_n_s32(v87, v9, 9);
    let v89 = vmlsq_n_s32(v88, v11, 87);
    let v90 = vmlaq_n_s32(v89, v13, 43);
    let v91 = vmlaq_n_s32(v90, v15, 70);
    let v92 = vmulq_n_s32(v1, 43);
    let v93 = vmlsq_n_s32(v92, v3, 90);
    let v94 = vmlaq_n_s32(v93, v5, 57);
    let v95 = vmlaq_n_s32(v94, v7, 25);
    let v96 = vmlsq_n_s32(v95, v9, 87);
    let v97 = vmlaq_n_s32(v96, v11, 70);
    let v98 = vmlaq_n_s32(v97, v13, 9);
    let v99 = vmlsq_n_s32(v98, v15, 80);
    let v100 = vmulq_n_s32(v1, 25);
    let v101 = vmlsq_n_s32(v100, v3, 70);
    let v102 = vmlaq_n_s32(v101, v5, 90);
    let v103 = vmlsq_n_s32(v102, v7, 80);
    let v104 = vmlaq_n_s32(v103, v9, 43);
    let v105 = vmlaq_n_s32(v104, v11, 9);
    let v106 = vmlsq_n_s32(v105, v13, 57);
    let v107 = vmlaq_n_s32(v106, v15, 87);
    let v108 = vmulq_n_s32(v1, 9);
    let v109 = vmlsq_n_s32(v108, v3, 25);
    let v110 = vmlaq_n_s32(v109, v5, 43);
    let v111 = vmlsq_n_s32(v110, v7, 57);
    let v112 = vmlaq_n_s32(v111, v9, 70);
    let v113 = vmlsq_n_s32(v112, v11, 80);
    let v114 = vmlaq_n_s32(v113, v13, 87);
    let v115 = vmlsq_n_s32(v114, v15, 90);
    [v30, v59, v39, v67, v33, v75, v43, v83, v31, v91, v47, v99, v35, v107, v51, v115]
}

/// 16x16 forward DCT into `coef` (`coef[k*16+l]`); returns false when no
/// SIMD kernel applies (caller runs the scalar transform).
pub fn fdct16(res: &[i32], coef: &mut [i32]) -> bool {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if res.len() >= 256 && coef.len() >= 256 {
            // SAFETY: both slices hold the full 16x16 block.
            unsafe { fdct16_neon(res, coef) };
            return true;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::isa() == crate::Isa::Avx2 {
        if let (Some(res), Some(coef)) = (res.first_chunk::<256>(), coef.first_chunk_mut::<256>()) {
            // SAFETY: AVX2 was detected; the array types carry the lengths.
            unsafe { crate::enc_x86::fdct16(res, coef) };
            return true;
        }
    }
    let _ = (res, coef);
    false
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn fdct16_neon(res: &[i32], coef: &mut [i32]) {
    use std::arch::aarch64::*;
    let rp = res.as_ptr();
    let mut tmp = [0i32; 256];
    for g in 0..4usize {
        let mut x = [vdupq_n_s32(0); 16];
        for y in 0..16 {
            x[y] = unsafe { vld1q_s32(rp.add(y * 16 + g * 4)) };
        }
        let yv = unsafe { xf16(x) };
        for k in 0..16 {
            unsafe { vst1q_s32(tmp.as_mut_ptr().add(k * 16 + g * 4), yv[k]) };
        }
    }
    let mut t = [0i32; 256];
    for rb in 0..4usize {
        for cb in 0..4usize {
            let a = [
                unsafe { vld1q_s32(tmp.as_ptr().add((rb * 4) * 16 + cb * 4)) },
                unsafe { vld1q_s32(tmp.as_ptr().add((rb * 4 + 1) * 16 + cb * 4)) },
                unsafe { vld1q_s32(tmp.as_ptr().add((rb * 4 + 2) * 16 + cb * 4)) },
                unsafe { vld1q_s32(tmp.as_ptr().add((rb * 4 + 3) * 16 + cb * 4)) },
            ];
            let o = unsafe { transpose4(a) };
            for j in 0..4usize {
                unsafe { vst1q_s32(t.as_mut_ptr().add((cb * 4 + j) * 16 + rb * 4), o[j]) };
            }
        }
    }
    let mut u = [0i32; 256];
    for g in 0..4usize {
        let mut x = [vdupq_n_s32(0); 16];
        for y in 0..16 {
            x[y] = unsafe { vld1q_s32(t.as_ptr().add(y * 16 + g * 4)) };
        }
        let uv = unsafe { xf16(x) };
        for l in 0..16 {
            unsafe { vst1q_s32(u.as_mut_ptr().add(l * 16 + g * 4), uv[l]) };
        }
    }
    let cp = coef.as_mut_ptr();
    for rb in 0..4usize {
        for cb in 0..4usize {
            let a = [
                unsafe { vld1q_s32(u.as_ptr().add((rb * 4) * 16 + cb * 4)) },
                unsafe { vld1q_s32(u.as_ptr().add((rb * 4 + 1) * 16 + cb * 4)) },
                unsafe { vld1q_s32(u.as_ptr().add((rb * 4 + 2) * 16 + cb * 4)) },
                unsafe { vld1q_s32(u.as_ptr().add((rb * 4 + 3) * 16 + cb * 4)) },
            ];
            let o = unsafe { transpose4(a) };
            for j in 0..4usize {
                unsafe { vst1q_s32(cp.add((cb * 4 + j) * 16 + rb * 4), o[j]) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DCT_BASE: [i16; 33] = [
        64, 90, 90, 90, 89, 88, 87, 85, 83, 82, 80, 78, 75, 73, 70, 67, 64, 61, 57, 54, 50, 46, 43, 38, 36, 31, 25, 22, 18, 13, 9, 4, 0,
    ];

    fn build_dct32() -> [[i16; 32]; 32] {
        let mut m = [[0i16; 32]; 32];
        for (k, row) in m.iter_mut().enumerate() {
            for (n, slot) in row.iter_mut().enumerate() {
                let a = ((2 * n + 1) * k) % 128;
                *slot = if k == 0 {
                    64
                } else if a <= 32 {
                    DCT_BASE[a]
                } else if a <= 64 {
                    -DCT_BASE[64 - a]
                } else if a <= 96 {
                    -DCT_BASE[a - 64]
                } else {
                    DCT_BASE[128 - a]
                };
            }
        }
        m
    }

    /// Two-pass direct matrix product with wrapping i32: the same transform
    /// the recursive butterfly computes.
    fn reference(res: &[i32], n: usize) -> Vec<i32> {
        let tab = build_dct32();
        let step = 32 / n;
        let mut tmp = vec![0i32; n * n];
        for k in 0..n {
            for x in 0..n {
                let mut sum = 0i32;
                for y in 0..n {
                    sum = sum.wrapping_add(i32::from(tab[k * step][y]).wrapping_mul(res[y * n + x]));
                }
                tmp[k * n + x] = sum;
            }
        }
        let mut out = vec![0i32; n * n];
        for k in 0..n {
            for l in 0..n {
                let mut sum = 0i32;
                for x in 0..n {
                    sum = sum.wrapping_add(tmp[k * n + x].wrapping_mul(i32::from(tab[l * step][x])));
                }
                out[k * n + l] = sum;
            }
        }
        out
    }

    fn lcg(s: &mut u32) -> u32 {
        *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *s
    }

    #[test]
    fn fdct8_matches_reference() {
        let mut st = 0x1234_5678u32;
        for _ in 0..8 {
            let res: Vec<i32> = (0..64).map(|_| (lcg(&mut st) % 2049) as i32 - 1024).collect();
            let mut coef = [0i32; 64];
            if fdct8(&res, &mut coef) {
                assert_eq!(coef.to_vec(), reference(&res, 8));
            }
        }
    }

    #[test]
    fn fdct16_matches_reference() {
        let mut st = 0x9abc_def1u32;
        for _ in 0..4 {
            let res: Vec<i32> = (0..256).map(|_| (lcg(&mut st) % 4097) as i32 - 2048).collect();
            let mut coef = [0i32; 256];
            if fdct16(&res, &mut coef) {
                assert_eq!(coef.to_vec(), reference(&res, 16));
            }
        }
    }

    #[test]
    fn fdct32_matches_reference() {
        let mut st = 0x0bad_cafeu32;
        for _ in 0..4 {
            let res: Vec<i32> = (0..1024).map(|_| (lcg(&mut st) % 8191) as i32 - 4095).collect();
            let mut coef = [0i32; 1024];
            if fdct32(&res, &mut coef) {
                assert_eq!(coef.to_vec(), reference(&res, 32));
            }
        }
    }

    #[test]
    fn fdct_zero_is_zero() {
        let res = [0i32; 64];
        let mut coef = [1i32; 64];
        if fdct8(&res, &mut coef) {
            assert!(coef.iter().all(|&c| c == 0));
        }
        let res = [0i32; 256];
        let mut coef = [1i32; 256];
        if fdct16(&res, &mut coef) {
            assert!(coef.iter().all(|&c| c == 0));
        }
    }
}
