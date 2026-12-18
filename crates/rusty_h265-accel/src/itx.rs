//! Inverse-transform kernels (§8.6.4).
//!
//! The transform was the decoder's largest stage (27.1% before the scalar
//! rewrite) and the last one with no kernel at all.
//!
//! # What this kernel is
//!
//! One primitive, called from the butterfly's two accumulation sites:
//!
//! ```text
//!   out[j] = SUM over k of  src[k * s_in] * tab[k * tstep][j],  j < LEN
//! ```
//!
//! -- the coefficient-outer form the scalar code was already restructured into.
//! That restructuring is what makes a kernel possible: written output-outer, the
//! inner loop walks the table DOWN a column at a stride of 32 `i16`, which no
//! vector unit wants. Written coefficient-outer it is a contiguous row scan.
//!
//! # Why the compiler would not do it
//!
//! LLVM was given the same loop and declined -- the scalar `idct_sums` emits
//! seven vector instructions, which is incidental register traffic, not a
//! vectorised loop. Three reasons, and the kernel answers each:
//!
//! * **The trip count is 2, 4, 8 or 16**, usually below the threshold LLVM will
//!   widen for. Here `LEN` is a const generic, so the shape is fixed at compile
//!   time and there is no threshold to clear.
//! * **The table is `i16` and the accumulator `i32`**, so every lane needs a
//!   widening the compiler must prove worthwhile. `vpmovsxwd` does it as one
//!   instruction with the load folded in as a memory operand.
//! * **The accumulator spills.** Sixteen `i32` live across the coefficient loop
//!   is sixteen registers; the scalar form keeps them on the stack and reloads
//!   and restores them for every coefficient. Two `ymm` registers hold the same
//!   sixteen values, so the accumulator never leaves the register file.
//!
//! `i32` lanes are what the preceding scalar pass bought: with the `i64`
//! accumulators this code had until today, a 256-bit register would hold four
//! lanes instead of eight.

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use std::arch::x86_64::*;

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
use std::arch::aarch64::*;

use crate::census;

/// Coefficient range after scaling and between the two transform passes
/// (§8.6.4.2: `coeffMin`/`coeffMax` at `extended_precision_processing_flag = 0`).
pub const COEFF_MIN: i32 = -32768;
pub const COEFF_MAX: i32 = 32767;

/// The 4-point DCT (`DCT32[8k][0..4]`), the 4x4 DST (§8.6.4.2) and the
/// 8-point DCT (`DCT32[4k][0..8]`), as `i32` for the broadcast kernels.
/// Pinned to the decoder's `DCT32` by `small_transform_tables_match_dct32`.
pub const DCT4: [[i32; 4]; 4] = [[64, 64, 64, 64], [83, 36, -36, -83], [64, -64, -64, 64], [36, -83, 83, -36]];
pub const DST4: [[i32; 4]; 4] = [[29, 55, 74, 84], [74, 74, 0, -74], [84, -29, -74, 55], [55, -84, 74, -29]];
pub const DCT8: [[i32; 8]; 8] = [
    [64, 64, 64, 64, 64, 64, 64, 64],
    [89, 75, 50, 18, -18, -50, -75, -89],
    [83, 36, -36, -83, -83, -36, 36, 83],
    [75, -18, -89, -50, 50, 89, 18, -75],
    [64, -64, -64, 64, 64, -64, -64, 64],
    [50, -89, 18, 75, -75, -18, 89, -50],
    [36, -83, 83, -36, -36, 83, -83, 36],
    [18, -50, 75, -89, 89, -75, 50, -18],
];

/// `nz` per butterfly level, exactly as `idct_sums` derives it: level `d`
/// has size `n >> d`, and the live count halves with a `div_ceil` and
/// clamps to the level's size.
#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
fn level_nzs(n: usize, nz: usize) -> [usize; 4] {
    let levels = n.trailing_zeros() as usize - 2;
    let mut nzs = [0usize; 4];
    let mut z = nz.min(n);
    let mut m = n;
    for slot in nzs.iter_mut().take(levels + 1) {
        *slot = z;
        if m > 4 {
            m /= 2;
            z = z.div_ceil(2).min(m);
        }
    }
    nzs
}

/// Both passes of an `n x n` inverse DCT, or the 4x4 DST when `dst`, in one
/// kernel call. Returns `false` when no kernel applies, and the caller runs
/// its scalar twin -- the oracle, kept in `rusty_h265::itx`.
///
/// `tab` is the flat 32x32 DCT table and `dst_tab` the flat padded 4x32 DST
/// table; the kernel reads `tab[k * tstep * 32 + j]` exactly as `accum` does.
#[allow(clippy::too_many_arguments)]
pub fn idct_block(d: &mut [i32], tmp: &mut [i32], n: usize, nz_w: usize, nz_h: usize, bd_shift: u32, dst: bool, tab: &[i16], dst_tab: &[i16]) -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let ok = matches!(n, 4 | 8 | 16 | 32)
            && d.len() >= n * n
            && tmp.len() >= n * n
            && (1..=n).contains(&nz_w)
            && (1..=n).contains(&nz_h)
            && (1..32).contains(&bd_shift)
            && tab.len() >= 32 * 32
            && dst_tab.len() >= 4 * 32
            && (!dst || n == 4);
        if ok && kernel_isa() >= crate::Isa::Avx2 {
            if census::ALWAYS {
                census::bump(&census::ITX_FUSED_SIMD, 1);
            }
            // SAFETY: `ok` proves every load and store: both buffers hold the
            // block, the live counts are inside it, and the tables are the
            // full 32-row DCT and 4-row padded DST.
            unsafe {
                let (dp, tp, t, dt) = (d.as_mut_ptr(), tmp.as_mut_ptr(), tab.as_ptr(), dst_tab.as_ptr());
                match (n, dst) {
                    // The two small sizes take the broadcast-row kernels; the
                    // butterfly block kernel below serves 16 and 32.
                    (4, true) => x86::idct4_avx2::<true>(dp, bd_shift),
                    (4, false) => x86::idct4_avx2::<false>(dp, bd_shift),
                    (8, _) => x86::idct8_avx2(dp, nz_w, nz_h, bd_shift, &DCT8),
                    (16, _) => x86::idct_block_avx2::<16, false>(dp, tp, nz_w, nz_h, bd_shift, t, dt),
                    _ => x86::idct_block_avx2::<32, false>(dp, tp, nz_w, nz_h, bd_shift, t, dt),
                }
            }
            return true;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        let ok = matches!(n, 4 | 8 | 16 | 32)
            && crate::fits(d.len(), n, n, n)
            && crate::fits(tmp.len(), n, n, n)
            && (1..=n).contains(&nz_w)
            && (1..=n).contains(&nz_h)
            && (1..32).contains(&bd_shift)
            && tab.len() >= 32 * 32
            && dst_tab.len() >= 4 * 32
            && (!dst || n == 4);
        if ok && use_kernel() {
            if census::ALWAYS {
                census::bump(&census::ITX_FUSED_SIMD, 1);
            }
            // SAFETY: `ok` proves every load and store: `crate::fits` checks
            // both blocks against their `n x n` footprint, the live counts are
            // inside it, and the tables are the full 32-row DCT and 4-row
            // padded DST.
            unsafe {
                let (dp, tp, t, dt) = (d.as_mut_ptr(), tmp.as_mut_ptr(), tab.as_ptr(), dst_tab.as_ptr());
                match (n, dst) {
                    (4, true) => arm::idct4_neon::<true>(dp, bd_shift),
                    (4, false) => arm::idct4_neon::<false>(dp, bd_shift),
                    (8, _) => arm::idct8_neon(dp, tp, nz_w, nz_h, bd_shift, &DCT8),
                    (16, _) => arm::idct_block_neon::<16, false>(dp, tp, nz_w, nz_h, bd_shift, t, dt),
                    _ => arm::idct_block_neon::<32, false>(dp, tp, nz_w, nz_h, bd_shift, t, dt),
                }
            }
            return true;
        }
    }
    let _ = (d, tmp, n, nz_w, nz_h, bd_shift, dst, tab, dst_tab);
    false
}

/// Scalar twin -- the oracle, and the path on any non-AVX2 machine.
///
/// `tab` is a flat table of 32-wide `i16` rows; coefficient `k` uses row
/// `k * tstep`.
pub fn accum_scalar(out: &mut [i32], src: &[i32], s_in: usize, tab: &[i16], tstep: usize, k0: usize, kstep: usize, nz: usize, len: usize) {
    out[..len].fill(0);
    let mut k = k0;
    while k < nz {
        let c = src[k * s_in];
        if c != 0 {
            let row = &tab[k * tstep * 32..];
            for j in 0..len {
                out[j] += c * row[j] as i32;
            }
        }
        k += kstep;
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86 {
    use super::*;

    /// # Safety
    /// `out` holds `LEN` writable `i32`; every `src[k * s_in]` for
    /// `k = k0, k0+kstep, .. < nz` is readable; each `tab[k * tstep * 32 ..]`
    /// has `LEN` readable `i16`. `LEN` is 4, 8 or 16.
    #[target_feature(enable = "avx2")]
    pub unsafe fn accum_avx2<const LEN: usize>(out: *mut i32, src: *const i32, s_in: usize, tab: *const i16, tstep: usize, k0: usize, kstep: usize, nz: usize) {
        // The accumulator lives here, in registers, for the whole coefficient
        // loop -- the single largest difference from the scalar form.
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut s0 = _mm_setzero_si128();

        // The table row stride, formed once (and overflow-checked once) instead
        // of per live coefficient; the per-coefficient offsets go through
        // `crate::at`, whose bound is this function's `# Safety` contract.
        let trow = tstep * 32;
        let mut k = k0;
        while k < nz {
            // SAFETY: inside `accum_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            let c = unsafe { *src.add(crate::at(k, s_in, 0)) };
            // One test per COEFFICIENT skips a whole table row. Sparse blocks
            // are the common case -- the anatomy measured 2.85% of coefficient
            // area live -- so this branch is well predicted and load-bearing.
            if c != 0 {
                // SAFETY: inside `accum_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                let row = unsafe { tab.add(crate::at(k, trow, 0)) };
                if LEN >= 8 {
                    // The coefficient broadcast is written ONCE and reused, as
                    // `accum_butterfly_avx2` already does. Spelled inline at
                    // both uses it relies on the compiler to common them up,
                    // and the two kernels then read differently for no reason.
                    let cv = _mm256_set1_epi32(c);
                    // `vpmovsxwd` widens eight `i16` to eight `i32` in one
                    // instruction, taking its load as a memory operand.
                    // SAFETY: inside `accum_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                    let t0 = _mm256_cvtepi16_epi32(unsafe { _mm_loadu_si128(row as *const __m128i) });
                    a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(t0, cv));
                    if LEN >= 16 {
                        // SAFETY: inside `accum_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                        let t1 = _mm256_cvtepi16_epi32(unsafe { _mm_loadu_si128(row.add(8) as *const __m128i) });
                        a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(t1, cv));
                    }
                } else {
                    // LEN == 4: a half register is the whole row.
                    // SAFETY: inside `accum_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                    let t = _mm_cvtepi16_epi32(unsafe { _mm_loadl_epi64(row as *const __m128i) });
                    s0 = _mm_add_epi32(s0, _mm_mullo_epi32(t, _mm_set1_epi32(c)));
                }
            }
            k += kstep;
        }

        if LEN >= 8 {
            // SAFETY: inside `accum_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            unsafe { _mm256_storeu_si256(out as *mut __m256i, a0) };
            if LEN >= 16 {
                // SAFETY: inside `accum_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                unsafe { _mm256_storeu_si256(out.add(8) as *mut __m256i, a1) };
            }
        } else {
            // SAFETY: inside `accum_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            unsafe { _mm_storeu_si128(out as *mut __m128i, s0) };
        }
    }

    /// Accumulate the odd part AND apply the butterfly output stage, without
    /// the round trip between them.
    ///
    /// Split across two kernels the odd sums are stored to a scratch array by
    /// one and immediately reloaded by the other -- `HALF` stores and `HALF`
    /// loads, 1.66 million times a clip, for values that were already in
    /// registers. Fused, they never leave. The high half is written in REVERSE,
    /// which `vpermd` does in one instruction so the store stays contiguous.
    ///
    /// # Safety
    /// `out` holds `2 * HALF` writable `i32`; `src[k * s_in]` is readable for
    /// every odd `k < nz`; each `tab[k * tstep * 32 ..]` has `HALF` readable
    /// `i16`. `HALF` is 4, 8 or 16.
    #[target_feature(enable = "avx2")]
    pub unsafe fn accum_butterfly_avx2<const HALF: usize>(out: *mut i32, src: *const i32, s_in: usize, tab: *const i16, tstep: usize, nz: usize) {
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut s0 = _mm_setzero_si128();
        // The table row stride, formed once (and overflow-checked once) instead
        // of per live coefficient; the per-coefficient offsets go through
        // `crate::at`, whose bound is this function's `# Safety` contract.
        let trow = tstep * 32;
        let mut k = 1;
        while k < nz {
            // SAFETY: inside `accum_butterfly_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            let c = unsafe { *src.add(crate::at(k, s_in, 0)) };
            if c != 0 {
                // SAFETY: inside `accum_butterfly_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                let row = unsafe { tab.add(crate::at(k, trow, 0)) };
                let cv = _mm256_set1_epi32(c);
                if HALF >= 8 {
                    // SAFETY: inside `accum_butterfly_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                    let t0 = _mm256_cvtepi16_epi32(unsafe { _mm_loadu_si128(row as *const __m128i) });
                    a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(t0, cv));
                    if HALF >= 16 {
                        // SAFETY: inside `accum_butterfly_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                        let t1 = _mm256_cvtepi16_epi32(unsafe { _mm_loadu_si128(row.add(8) as *const __m128i) });
                        a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(t1, cv));
                    }
                } else {
                    // SAFETY: inside `accum_butterfly_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                    let t = _mm_cvtepi16_epi32(unsafe { _mm_loadl_epi64(row as *const __m128i) });
                    s0 = _mm_add_epi32(s0, _mm_mullo_epi32(t, _mm_set1_epi32(c)));
                }
            }
            k += 2;
        }

        let n = 2 * HALF;
        let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        if HALF >= 8 {
            // SAFETY: inside `accum_butterfly_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            let e0 = unsafe { _mm256_loadu_si256(out as *const __m256i) };
            // SAFETY: inside `accum_butterfly_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            unsafe { _mm256_storeu_si256(out as *mut __m256i, _mm256_add_epi32(e0, a0)) };
            let d0 = _mm256_permutevar8x32_epi32(_mm256_sub_epi32(e0, a0), rev);
            // SAFETY: inside `accum_butterfly_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            unsafe { _mm256_storeu_si256(out.add(n - 8) as *mut __m256i, d0) };
            if HALF >= 16 {
                // SAFETY: inside `accum_butterfly_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                let e1 = unsafe { _mm256_loadu_si256(out.add(8) as *const __m256i) };
                // SAFETY: inside `accum_butterfly_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                unsafe { _mm256_storeu_si256(out.add(8) as *mut __m256i, _mm256_add_epi32(e1, a1)) };
                let d1 = _mm256_permutevar8x32_epi32(_mm256_sub_epi32(e1, a1), rev);
                // SAFETY: inside `accum_butterfly_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                unsafe { _mm256_storeu_si256(out.add(n - 16) as *mut __m256i, d1) };
            }
        } else {
            // SAFETY: inside `accum_butterfly_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            let e = unsafe { _mm_loadu_si128(out as *const __m128i) };
            // SAFETY: inside `accum_butterfly_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            unsafe { _mm_storeu_si128(out as *mut __m128i, _mm_add_epi32(e, s0)) };
            let d = _mm_shuffle_epi32(_mm_sub_epi32(e, s0), 0x1b);
            // SAFETY: inside `accum_butterfly_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            unsafe { _mm_storeu_si128(out.add(n - 4) as *mut __m128i, d) };
        }
    }

    /// # Safety
    /// Both pointers hold `n` elements and `n` is a positive multiple of 8.
    #[target_feature(enable = "avx2")]
    pub unsafe fn shift_clip_avx2<const CLIP: bool>(dst: *mut i32, src: *const i32, n: usize, shift: u32, lo: i32, hi: i32) {
        let addv = _mm256_set1_epi32(1i32 << (shift - 1));
        let sh = _mm_cvtsi32_si128(shift as i32);
        let lov = _mm256_set1_epi32(lo);
        let hiv = _mm256_set1_epi32(hi);
        // Two vectors per trip. The body is three or five instructions and the
        // loop's own bookkeeping two, so one vector per trip spent a third of
        // the loop on the counter. `n` is a transform dimension -- 4, 8, 16 or
        // 32 -- so the pair covers everything from 16 up and the single-vector
        // arm below finishes 8 and any odd remainder.
        let one = |i: usize| {
            // SAFETY: inside `shift_clip_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            let v = unsafe { _mm256_loadu_si256(src.add(i) as *const __m256i) };
            let mut r = _mm256_sra_epi32(_mm256_add_epi32(v, addv), sh);
            if CLIP {
                r = _mm256_min_epi32(_mm256_max_epi32(r, lov), hiv);
            }
            // SAFETY: inside `shift_clip_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            unsafe { _mm256_storeu_si256(dst.add(i) as *mut __m256i, r) };
        };
        let mut i = 0;
        while i + 16 <= n {
            one(i);
            one(i + 8);
            i += 16;
        }
        while i + 8 <= n {
            one(i);
            i += 8;
        }
    }

    /// The flattened partial butterfly for ONE `N`-point 1-D transform, with
    /// `nzs` precomputed by the caller. Same calls, same order and same
    /// arithmetic as `rusty_h265::itx::idct_sums`, so the result is
    /// bit-identical to it; what differs is that this is inlined into a
    /// `#[target_feature]` caller that holds the whole block, so the per-call
    /// dispatch, bounds proof and `OnceLock` read of the four `accum` /
    /// `accum_butterfly` entry points are paid once per BLOCK instead of once
    /// per 1-D transform (23 M of them on a 20 s 720p clip, 53 per block).
    ///
    /// # Safety
    /// `out` holds `N` writable `i32`; `src[k * s_in]` is readable for every
    /// `k < nzs[0]`; `tab` is the flat 32x32 DCT table.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn idct_sums_avx2<const N: usize>(out: *mut i32, src: *const i32, s_in: usize, tab: *const i16, nzs: &[usize; 4]) {
        // SAFETY: register-only SIMD; the CPU feature is guaranteed by `idct_sums_avx2`'s contract.
        unsafe {
            match N {
                4 => accum_avx2::<4>(out, src, s_in, tab, 8, 0, 1, nzs[0]),
                8 => {
                    accum_avx2::<4>(out, src, s_in << 1, tab, 8, 0, 1, nzs[1]);
                    accum_butterfly_avx2::<4>(out, src, s_in, tab, 4, nzs[0]);
                }
                16 => {
                    accum_avx2::<4>(out, src, s_in << 2, tab, 8, 0, 1, nzs[2]);
                    accum_butterfly_avx2::<4>(out, src, s_in << 1, tab, 4, nzs[1]);
                    accum_butterfly_avx2::<8>(out, src, s_in, tab, 2, nzs[0]);
                }
                _ => {
                    accum_avx2::<4>(out, src, s_in << 3, tab, 8, 0, 1, nzs[3]);
                    accum_butterfly_avx2::<4>(out, src, s_in << 2, tab, 4, nzs[2]);
                    accum_butterfly_avx2::<8>(out, src, s_in << 1, tab, 2, nzs[1]);
                    accum_butterfly_avx2::<16>(out, src, s_in, tab, 1, nzs[0]);
                }
            }
        }
    }

    /// Both passes of an `N x N` inverse DCT (or the 4x4 DST when `DST`) in one
    /// kernel call.
    ///
    /// Stage 1 runs the `nz_w` live columns, clipping to the coefficient range
    /// into `tmp`; stage 2 runs every row over its `nz_w` live inputs into `d`.
    /// The arithmetic is the scalar path's, operation for operation -- only the
    /// call structure moved: `nzs` is derived once per block rather than once
    /// per 1-D transform (it is the same for every column, and again for every
    /// row), the sums never leave this frame, and the shift/clip of each 1-D
    /// result is a vector op on the sums rather than a dispatched kernel.
    ///
    /// # Safety
    /// `d` and `tmp` each hold `N * N` `i32`; `tab` is the flat 32x32 DCT
    /// table and `dst_tab` the flat 4x32 padded DST table; `nz_w, nz_h` in
    /// `1..=N`; `bd_shift` in `1..=31`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn idct_block_avx2<const N: usize, const DST: bool>(d: *mut i32, tmp: *mut i32, nz_w: usize, nz_h: usize, bd_shift: u32, tab: *const i16, dst_tab: *const i16) {
        let mut sums = [0i32; 32];
        let sp = sums.as_mut_ptr();
        // Stage 1: columns, clipped to 16 bits.
        let nzs1 = level_nzs(N, nz_h);
        let add7 = _mm256_set1_epi32(64);
        let lo = _mm256_set1_epi32(super::COEFF_MIN);
        let hi = _mm256_set1_epi32(super::COEFF_MAX);
        for x in 0..nz_w {
            // SAFETY: inside `idct_block_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            unsafe {
                if DST {
                    accum_avx2::<4>(sp, d.add(x), N, dst_tab, 1, 0, 1, nz_h.min(4));
                } else {
                    idct_sums_avx2::<N>(sp, d.add(x), N, tab, &nzs1);
                }
            }
            if N == 4 {
                // SAFETY: inside `idct_block_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                let v = unsafe { _mm_loadu_si128(sp as *const __m128i) };
                let r = _mm_srai_epi32(_mm_add_epi32(v, _mm_set1_epi32(64)), 7);
                let r = _mm_min_epi32(_mm_max_epi32(r, _mm_set1_epi32(super::COEFF_MIN)), _mm_set1_epi32(super::COEFF_MAX));
                // SAFETY: inside `idct_block_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                unsafe { _mm_storeu_si128(sp as *mut __m128i, r) };
            } else {
                let mut i = 0;
                while i < N {
                    // SAFETY: inside `idct_block_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                    let v = unsafe { _mm256_loadu_si256(sp.add(i) as *const __m256i) };
                    let r = _mm256_srai_epi32(_mm256_add_epi32(v, add7), 7);
                    let r = _mm256_min_epi32(_mm256_max_epi32(r, lo), hi);
                    // SAFETY: inside `idct_block_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                    unsafe { _mm256_storeu_si256(sp.add(i) as *mut __m256i, r) };
                    i += 8;
                }
            }
            // The column is strided in `tmp`; N scalar stores.
            for i in 0..N {
                // SAFETY: inside `idct_block_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                unsafe { *tmp.add(crate::at(i, N, x)) = *sp.add(i) };
            }
        }
        // Stage 2: rows, over the `nz_w` live inputs, no clip.
        let nzs2 = level_nzs(N, nz_w);
        let addb = _mm256_set1_epi32(1i32 << (bd_shift - 1));
        let shb = _mm_cvtsi32_si128(bd_shift as i32);
        for y in 0..N {
            // SAFETY: inside `idct_block_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            let row = unsafe { tmp.add(crate::at(y, N, 0)) };
            // SAFETY: inside `idct_block_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            let out = unsafe { d.add(crate::at(y, N, 0)) };
            // SAFETY: register-only SIMD; the CPU feature is guaranteed by `idct_block_avx2`'s contract.
            unsafe {
                if DST {
                    accum_avx2::<4>(sp, row, 1, dst_tab, 1, 0, 1, nz_w.min(4));
                } else {
                    idct_sums_avx2::<N>(sp, row, 1, tab, &nzs2);
                }
            }
            if N == 4 {
                // SAFETY: inside `idct_block_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                let v = unsafe { _mm_loadu_si128(sp as *const __m128i) };
                let r = _mm_sra_epi32(_mm_add_epi32(v, _mm_set1_epi32(1i32 << (bd_shift - 1))), shb);
                // SAFETY: inside `idct_block_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                unsafe { _mm_storeu_si128(out as *mut __m128i, r) };
            } else {
                let mut i = 0;
                while i < N {
                    // SAFETY: inside `idct_block_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                    let v = unsafe { _mm256_loadu_si256(sp.add(i) as *const __m256i) };
                    let r = _mm256_sra_epi32(_mm256_add_epi32(v, addb), shb);
                    // SAFETY: inside `idct_block_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                    unsafe { _mm256_storeu_si256(out.add(i) as *mut __m256i, r) };
                    i += 8;
                }
            }
        }
    }

    /// 4x4 inverse transform, both passes in registers.
    ///
    /// The butterfly kernels vectorise along the OUTPUT of one 1-D transform,
    /// which for a 4-point transform is half a register, eight times per block.
    /// Vectorising across the block's other dimension instead gives:
    ///
    /// ```text
    ///   stage 1   tmp[j] (a row over x) = clip( Σ_k T[k][j] · d[k] )     broadcast table, row vector
    ///   stage 2   out[y] (a row over j) =       Σ_k tmp[y][k] · T[k]     broadcast sample, table row
    /// ```
    ///
    /// -- no transpose, no scratch, no per-1-D call, every coefficient loaded
    /// once. Integer sums are exact in any order, so this is bit-identical to
    /// the scalar twin. `t` is the 4-point DCT or the DST.
    ///
    /// # Safety
    /// `d` holds 16 `i32`; `nz_w, nz_h` in `1..=4`; `bd_shift` in `1..=31`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn idct4_avx2<const DST: bool>(d: *mut i32, bd_shift: u32) {
        // Every one of the sixteen coefficients is read: a 4x4 block is one
        // scan sub-block, so the parser cleared ALL of it (`scan_bbox` of a
        // 4x4 is the block), and a zero row contributes nothing. That is what
        // lets this be straight-line code with no `nz` bound and no loop --
        // the bounded-loop form measured 280 instructions a block, this ~100.
        // SAFETY: inside `idct4_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
        let r0 = unsafe { _mm_loadu_si128(d as *const __m128i) };
        // SAFETY: inside `idct4_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
        let r1 = unsafe { _mm_loadu_si128(d.add(4) as *const __m128i) };
        // SAFETY: inside `idct4_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
        let r2 = unsafe { _mm_loadu_si128(d.add(8) as *const __m128i) };
        // SAFETY: inside `idct4_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
        let r3 = unsafe { _mm_loadu_si128(d.add(12) as *const __m128i) };
        let c = |v: i32| _mm_set1_epi32(v);
        let mul = |a: __m128i, v: i32| _mm_mullo_epi32(a, c(v));
        // Stage 1: tmp[j] (a row over x) = Σ_k T[k][j] · r_k.
        let (t0, t1, t2, t3) = if DST {
            // DST4 rows [29,55,74,84] [74,74,0,-74] [84,-29,-74,55] [55,-84,74,-29].
            (
                _mm_add_epi32(_mm_add_epi32(mul(r0, 29), mul(r1, 74)), _mm_add_epi32(mul(r2, 84), mul(r3, 55))),
                _mm_add_epi32(_mm_add_epi32(mul(r0, 55), mul(r1, 74)), _mm_sub_epi32(mul(r3, -84), mul(r2, 29))),
                _mm_add_epi32(_mm_sub_epi32(mul(r0, 74), mul(r2, 74)), mul(r3, 74)),
                _mm_add_epi32(_mm_sub_epi32(mul(r0, 84), mul(r1, 74)), _mm_sub_epi32(mul(r2, 55), mul(r3, 29))),
            )
        } else {
            // Even part from rows 0 and 2 (64·(r0 ± r2), a shift), odd part
            // from rows 1 and 3 -- the 4-point butterfly.
            let e0 = _mm_slli_epi32(_mm_add_epi32(r0, r2), 6);
            let e1 = _mm_slli_epi32(_mm_sub_epi32(r0, r2), 6);
            let o0 = _mm_add_epi32(mul(r1, 83), mul(r3, 36));
            let o1 = _mm_sub_epi32(mul(r1, 36), mul(r3, 83));
            (_mm_add_epi32(e0, o0), _mm_add_epi32(e1, o1), _mm_sub_epi32(e1, o1), _mm_sub_epi32(e0, o0))
        };
        let add7 = c(64);
        let lo = c(super::COEFF_MIN);
        let hi = c(super::COEFF_MAX);
        let clip = |v: __m128i| _mm_min_epi32(_mm_max_epi32(_mm_srai_epi32(_mm_add_epi32(v, add7), 7), lo), hi);
        let tmp = [clip(t0), clip(t1), clip(t2), clip(t3)];
        // Stage 2: out[y] (a row over j) = Σ_k tmp[y][k] · T[k].
        let (k0, k1, k2, k3) = if DST {
            (
                _mm_setr_epi32(29, 55, 74, 84),
                _mm_setr_epi32(74, 74, 0, -74),
                _mm_setr_epi32(84, -29, -74, 55),
                _mm_setr_epi32(55, -84, 74, -29),
            )
        } else {
            (
                _mm_setr_epi32(64, 64, 64, 64),
                _mm_setr_epi32(83, 36, -36, -83),
                _mm_setr_epi32(64, -64, -64, 64),
                _mm_setr_epi32(36, -83, 83, -36),
            )
        };
        let addb = c(1i32 << (bd_shift - 1));
        let shb = _mm_cvtsi32_si128(bd_shift as i32);
        for (y, &ty) in tmp.iter().enumerate() {
            let acc = _mm_add_epi32(
                _mm_add_epi32(_mm_mullo_epi32(_mm_shuffle_epi32(ty, 0x00), k0), _mm_mullo_epi32(_mm_shuffle_epi32(ty, 0x55), k1)),
                _mm_add_epi32(_mm_mullo_epi32(_mm_shuffle_epi32(ty, 0xAA), k2), _mm_mullo_epi32(_mm_shuffle_epi32(ty, 0xFF), k3)),
            );
            // SAFETY: inside `idct4_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            unsafe { _mm_storeu_si128(d.add(y * 4) as *mut __m128i, _mm_sra_epi32(_mm_add_epi32(acc, addb), shb)) };
        }
    }

    /// 8x8 inverse DCT, both passes in registers. Same scheme as
    /// [`idct4_avx2`] at a full `ymm` per row.
    ///
    /// # Safety
    /// `d` holds 64 `i32`; `nz_w, nz_h` in `1..=8`; `bd_shift` in `1..=31`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn idct8_avx2(d: *mut i32, nz_w: usize, nz_h: usize, bd_shift: u32, t: &[[i32; 8]; 8]) {
        let zero = _mm256_setzero_si256();
        let mut rows = [zero; 8];
        for (k, r) in rows.iter_mut().enumerate().take(nz_h) {
            // SAFETY: inside `idct8_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            *r = unsafe { _mm256_loadu_si256(d.add(k * 8) as *const __m256i) };
        }
        let add7 = _mm256_set1_epi32(64);
        let lo = _mm256_set1_epi32(super::COEFF_MIN);
        let hi = _mm256_set1_epi32(super::COEFF_MAX);
        let mut tmp = [zero; 8];
        for (j, o) in tmp.iter_mut().enumerate() {
            let mut acc = zero;
            for k in 0..nz_h {
                acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(_mm256_set1_epi32(t[k][j]), rows[k]));
            }
            *o = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(acc, add7), 7), lo), hi);
        }
        let addb = _mm256_set1_epi32(1i32 << (bd_shift - 1));
        let shb = _mm_cvtsi32_si128(bd_shift as i32);
        let mut trow = [zero; 8];
        for (k, r) in trow.iter_mut().enumerate().take(nz_w) {
            // SAFETY: inside `idct8_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            *r = unsafe { _mm256_loadu_si256(t[k].as_ptr() as *const __m256i) };
        }
        for (y, &ty) in tmp.iter().enumerate() {
            let mut acc = zero;
            for k in 0..nz_w {
                // Lane `k` of `tmp[y]` broadcast to all eight lanes.
                let b = _mm256_permutevar8x32_epi32(ty, _mm256_set1_epi32(k as i32));
                acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(b, trow[k]));
            }
            // SAFETY: inside `idct8_avx2`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            unsafe { _mm256_storeu_si256(d.add(y * 8) as *mut __m256i, _mm256_sra_epi32(_mm256_add_epi32(acc, addb), shb)) };
        }
    }

    // ---- SSE4.1 mirrors -----------------------------------------------------
    //
    // Four `i32` lanes instead of eight, and otherwise the same kernel: SSE4.1
    // is where `pmulld`, `pmovsxwd` and `pminsd`/`pmaxsd` arrive, which is
    // exactly the instruction set this transform needs and exactly what SSE2
    // lacks. Before this rung existed, every pre-2013 machine ran the whole
    // transform scalar.

    /// # Safety
    /// As [`accum_avx2`], with `LEN` a multiple of 4 up to 16.
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn accum_sse41<const LEN: usize>(out: *mut i32, src: *const i32, s_in: usize, tab: *const i16, tstep: usize, k0: usize, kstep: usize, nz: usize) {
        let mut acc = [_mm_setzero_si128(); 4];
        // The table row stride, formed once (and overflow-checked once) instead
        // of per live coefficient; the per-coefficient offsets go through
        // `crate::at`, whose bound is this function's `# Safety` contract.
        let trow = tstep * 32;
        let mut k = k0;
        while k < nz {
            // SAFETY: inside `accum_sse41`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            let c = unsafe { *src.add(crate::at(k, s_in, 0)) };
            if c != 0 {
                // SAFETY: inside `accum_sse41`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                let row = unsafe { tab.add(crate::at(k, trow, 0)) };
                let cv = _mm_set1_epi32(c);
                let mut b = 0;
                while b < LEN / 4 {
                    // SAFETY: inside `accum_sse41`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                    let t = _mm_cvtepi16_epi32(unsafe { _mm_loadl_epi64(row.add(b * 4) as *const __m128i) });
                    acc[b] = _mm_add_epi32(acc[b], _mm_mullo_epi32(t, cv));
                    b += 1;
                }
            }
            k += kstep;
        }
        let mut b = 0;
        while b < LEN / 4 {
            // SAFETY: inside `accum_sse41`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            unsafe { _mm_storeu_si128(out.add(b * 4) as *mut __m128i, acc[b]) };
            b += 1;
        }
    }

    /// # Safety
    /// As [`accum_butterfly_avx2`], with `HALF` a multiple of 4 up to 16.
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn accum_butterfly_sse41<const HALF: usize>(out: *mut i32, src: *const i32, s_in: usize, tab: *const i16, tstep: usize, nz: usize) {
        let mut acc = [_mm_setzero_si128(); 4];
        // The table row stride, formed once (and overflow-checked once) instead
        // of per live coefficient; the per-coefficient offsets go through
        // `crate::at`, whose bound is this function's `# Safety` contract.
        let trow = tstep * 32;
        let mut k = 1;
        while k < nz {
            // SAFETY: inside `accum_butterfly_sse41`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            let c = unsafe { *src.add(crate::at(k, s_in, 0)) };
            if c != 0 {
                // SAFETY: inside `accum_butterfly_sse41`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                let row = unsafe { tab.add(crate::at(k, trow, 0)) };
                let cv = _mm_set1_epi32(c);
                let mut b = 0;
                while b < HALF / 4 {
                    // SAFETY: inside `accum_butterfly_sse41`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
                    let t = _mm_cvtepi16_epi32(unsafe { _mm_loadl_epi64(row.add(b * 4) as *const __m128i) });
                    acc[b] = _mm_add_epi32(acc[b], _mm_mullo_epi32(t, cv));
                    b += 1;
                }
            }
            k += 2;
        }
        let n = 2 * HALF;
        let mut b = 0;
        while b < HALF / 4 {
            let j = b * 4;
            // SAFETY: inside `accum_butterfly_sse41`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            let e = unsafe { _mm_loadu_si128(out.add(j) as *const __m128i) };
            // SAFETY: inside `accum_butterfly_sse41`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            unsafe { _mm_storeu_si128(out.add(j) as *mut __m128i, _mm_add_epi32(e, acc[b])) };
            // 0x1b reverses the four lanes, so `out[n-1-j] ..= out[n-4-j]`
            // descending becomes one contiguous store at `n - 4 - j`.
            let d = _mm_shuffle_epi32(_mm_sub_epi32(e, acc[b]), 0x1b);
            // SAFETY: inside `accum_butterfly_sse41`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            unsafe { _mm_storeu_si128(out.add(n - 4 - j) as *mut __m128i, d) };
            b += 1;
        }
    }

    /// # Safety
    /// Both pointers hold `n` elements and `n` is a positive multiple of 4.
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn shift_clip_sse41<const CLIP: bool>(dst: *mut i32, src: *const i32, n: usize, shift: u32, lo: i32, hi: i32) {
        let addv = _mm_set1_epi32(1i32 << (shift - 1));
        let sh = _mm_cvtsi32_si128(shift as i32);
        let lov = _mm_set1_epi32(lo);
        let hiv = _mm_set1_epi32(hi);
        // Two vectors per trip, as in the AVX2 twin.
        let one = |i: usize| {
            // SAFETY: inside `shift_clip_sse41`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            let v = unsafe { _mm_loadu_si128(src.add(i) as *const __m128i) };
            let mut r = _mm_sra_epi32(_mm_add_epi32(v, addv), sh);
            if CLIP {
                r = _mm_min_epi32(_mm_max_epi32(r, lov), hiv);
            }
            // SAFETY: inside `shift_clip_sse41`'s `# Safety` contract: pointer accesses stay in the footprint the dispatcher proved, and the CPU feature is guaranteed.
            unsafe { _mm_storeu_si128(dst.add(i) as *mut __m128i, r) };
        };
        let mut i = 0;
        while i + 8 <= n {
            one(i);
            one(i + 4);
            i += 8;
        }
        while i + 4 <= n {
            one(i);
            i += 4;
        }
    }
}

// ---------------------------------------------------------------------------
// aarch64: NEON is baseline
// ---------------------------------------------------------------------------

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod arm {
    use super::*;

    /// Reverse four `i32` lanes. `vrev64q_s32` reverses within each 64-bit
    /// half (`[1, 0, 3, 2]`); swapping the two halves then gives `[3, 2, 1,
    /// 0]`, the NEON form of x86's `_mm_shuffle_epi32(..., 0x1b)`.
    macro_rules! rev4 {
        ($x:expr) => {{
            let r = vrev64q_s32($x);
            vcombine_s32(vget_high_s32(r), vget_low_s32(r))
        }};
    }

    /// NEON twin of [`accum_avx2`]: same coefficient-outer sum, same order,
    /// same `i32` results; four `i32` lanes per register.
    ///
    /// Coefficients in the HEVC coefficient range (`i16::MIN..=i16::MAX`, which
    /// is every value the decoder produces) take the widening `s16 * s16 ->
    /// s32` multiply-accumulate path: one `vmlal_s16` covers four products,
    /// with the table row loaded once per coefficient. Values outside that
    /// range fall back to the full `i32` multiply inside this kernel so the
    /// safe `accum` entry point stays exact for arbitrary callers.
    ///
    /// # Safety
    /// `out` holds `LEN` writable `i32`; every `src[k * s_in]` for
    /// `k = k0, k0+kstep, .. < nz` is readable; each `tab[k * tstep * 32 ..]`
    /// has `LEN` readable `i16`. `LEN` is 4, 8 or 16.
    #[target_feature(enable = "neon")]
    #[inline]
    pub unsafe fn accum_neon<const LEN: usize>(out: *mut i32, src: *const i32, s_in: usize, tab: *const i16, tstep: usize, k0: usize, kstep: usize, nz: usize) {
        let mut a0 = vdupq_n_s32(0);
        let mut a1 = vdupq_n_s32(0);
        let mut a2 = vdupq_n_s32(0);
        let mut a3 = vdupq_n_s32(0);
        let trow = tstep * 32;
        let mut k = k0;
        while k < nz {
            // SAFETY: inside `accum_neon`'s `# Safety` contract: pointer
            // accesses stay in the footprint the dispatcher proved.
            let c = unsafe { *src.add(crate::at(k, s_in, 0)) };
            if c != 0 {
                // SAFETY: inside `accum_neon`'s `# Safety` contract: pointer
                // accesses stay in the footprint the dispatcher proved.
                let row = unsafe { tab.add(crate::at(k, trow, 0)) };
                if (c as i16 as i32) == c {
                    if LEN >= 8 {
                        let cv = vdupq_n_s16(c as i16);
                        // SAFETY: inside `accum_neon`'s `# Safety` contract.
                        let v0 = unsafe { vld1q_s16(row) };
                        a0 = vmlal_s16(a0, vget_low_s16(v0), vget_low_s16(cv));
                        a1 = vmlal_high_s16(a1, v0, cv);
                        if LEN >= 16 {
                            // SAFETY: inside `accum_neon`'s `# Safety` contract.
                            let v1 = unsafe { vld1q_s16(row.add(8)) };
                            a2 = vmlal_s16(a2, vget_low_s16(v1), vget_low_s16(cv));
                            a3 = vmlal_high_s16(a3, v1, cv);
                        }
                    } else {
                        let cv = vdup_n_s16(c as i16);
                        // SAFETY: inside `accum_neon`'s `# Safety` contract.
                        let v0 = unsafe { vld1_s16(row) };
                        a0 = vmlal_s16(a0, v0, cv);
                    }
                } else {
                    let cv = vdupq_n_s32(c);
                    if LEN >= 8 {
                        // SAFETY: inside `accum_neon`'s `# Safety` contract.
                        let v0 = unsafe { vld1q_s16(row) };
                        a0 = vmlaq_s32(a0, vmovl_s16(vget_low_s16(v0)), cv);
                        a1 = vmlaq_s32(a1, vmovl_high_s16(v0), cv);
                        if LEN >= 16 {
                            // SAFETY: inside `accum_neon`'s `# Safety` contract.
                            let v1 = unsafe { vld1q_s16(row.add(8)) };
                            a2 = vmlaq_s32(a2, vmovl_s16(vget_low_s16(v1)), cv);
                            a3 = vmlaq_s32(a3, vmovl_high_s16(v1), cv);
                        }
                    } else {
                        // SAFETY: inside `accum_neon`'s `# Safety` contract.
                        let t0 = vmovl_s16(unsafe { vld1_s16(row) });
                        a0 = vmlaq_s32(a0, t0, cv);
                    }
                }
            }
            k += kstep;
        }
        // SAFETY: inside `accum_neon`'s `# Safety` contract: `out` holds `LEN`
        // writable `i32` and the 4-lane stores cover exactly those lanes.
        unsafe {
            vst1q_s32(out, a0);
            if LEN >= 8 {
                vst1q_s32(out.add(4), a1);
                if LEN >= 16 {
                    vst1q_s32(out.add(8), a2);
                    vst1q_s32(out.add(12), a3);
                }
            }
        }
    }

    /// NEON twin of [`accum_butterfly_avx2`]: odd accumulation fused with the
    /// butterfly output stage. The high half is reversed four lanes at a time
    /// with `vrev64q_s32` so each store stays contiguous.
    ///
    /// # Safety
    /// `out` holds `2 * HALF` writable `i32`; `src[k * s_in]` is readable for
    /// every odd `k < nz`; each `tab[k * tstep * 32 ..]` has `HALF` readable
    /// `i16`. `HALF` is 4, 8 or 16.
    #[target_feature(enable = "neon")]
    #[inline]
    pub unsafe fn accum_butterfly_neon<const HALF: usize>(out: *mut i32, src: *const i32, s_in: usize, tab: *const i16, tstep: usize, nz: usize) {
        let mut a0 = vdupq_n_s32(0);
        let mut a1 = vdupq_n_s32(0);
        let mut a2 = vdupq_n_s32(0);
        let mut a3 = vdupq_n_s32(0);
        let trow = tstep * 32;
        let mut k = 1usize;
        while k < nz {
            // SAFETY: inside `accum_butterfly_neon`'s `# Safety` contract:
            // pointer accesses stay in the footprint the dispatcher proved.
            let c = unsafe { *src.add(crate::at(k, s_in, 0)) };
            if c != 0 {
                // SAFETY: inside `accum_butterfly_neon`'s `# Safety` contract.
                let row = unsafe { tab.add(crate::at(k, trow, 0)) };
                if (c as i16 as i32) == c {
                    if HALF >= 8 {
                        let cv = vdupq_n_s16(c as i16);
                        // SAFETY: inside `accum_butterfly_neon`'s `# Safety` contract.
                        let v0 = unsafe { vld1q_s16(row) };
                        a0 = vmlal_s16(a0, vget_low_s16(v0), vget_low_s16(cv));
                        a1 = vmlal_high_s16(a1, v0, cv);
                        if HALF >= 16 {
                            // SAFETY: inside `accum_butterfly_neon`'s `# Safety` contract.
                            let v1 = unsafe { vld1q_s16(row.add(8)) };
                            a2 = vmlal_s16(a2, vget_low_s16(v1), vget_low_s16(cv));
                            a3 = vmlal_high_s16(a3, v1, cv);
                        }
                    } else {
                        let cv = vdup_n_s16(c as i16);
                        // SAFETY: inside `accum_butterfly_neon`'s `# Safety` contract.
                        let v0 = unsafe { vld1_s16(row) };
                        a0 = vmlal_s16(a0, v0, cv);
                    }
                } else {
                    let cv = vdupq_n_s32(c);
                    if HALF >= 8 {
                        // SAFETY: inside `accum_butterfly_neon`'s `# Safety` contract.
                        let v0 = unsafe { vld1q_s16(row) };
                        a0 = vmlaq_s32(a0, vmovl_s16(vget_low_s16(v0)), cv);
                        a1 = vmlaq_s32(a1, vmovl_high_s16(v0), cv);
                        if HALF >= 16 {
                            // SAFETY: inside `accum_butterfly_neon`'s `# Safety` contract.
                            let v1 = unsafe { vld1q_s16(row.add(8)) };
                            a2 = vmlaq_s32(a2, vmovl_s16(vget_low_s16(v1)), cv);
                            a3 = vmlaq_s32(a3, vmovl_high_s16(v1), cv);
                        }
                    } else {
                        // SAFETY: inside `accum_butterfly_neon`'s `# Safety` contract.
                        let t0 = vmovl_s16(unsafe { vld1_s16(row) });
                        a0 = vmlaq_s32(a0, t0, cv);
                    }
                }
            }
            k += 2;
        }

        let n = 2 * HALF;
        if HALF >= 8 {
            if HALF >= 16 {
                // SAFETY: inside `accum_butterfly_neon`'s `# Safety` contract:
                // `out` holds `2 * HALF` `i32`.
                let e0 = unsafe { vld1q_s32(out) };
                // SAFETY: inside `accum_butterfly_neon`'s `# Safety` contract.
                let e1 = unsafe { vld1q_s32(out.add(4)) };
                // SAFETY: inside `accum_butterfly_neon`'s `# Safety` contract.
                let e2 = unsafe { vld1q_s32(out.add(8)) };
                // SAFETY: inside `accum_butterfly_neon`'s `# Safety` contract.
                let e3 = unsafe { vld1q_s32(out.add(12)) };
                let d0 = rev4!(vsubq_s32(e0, a0));
                let d1 = rev4!(vsubq_s32(e1, a1));
                let d2 = rev4!(vsubq_s32(e2, a2));
                let d3 = rev4!(vsubq_s32(e3, a3));
                // SAFETY: inside `accum_butterfly_neon`'s `# Safety` contract.
                unsafe {
                    vst1q_s32(out, vaddq_s32(e0, a0));
                    vst1q_s32(out.add(4), vaddq_s32(e1, a1));
                    vst1q_s32(out.add(8), vaddq_s32(e2, a2));
                    vst1q_s32(out.add(12), vaddq_s32(e3, a3));
                    vst1q_s32(out.add(n - 16), d3);
                    vst1q_s32(out.add(n - 12), d2);
                    vst1q_s32(out.add(n - 8), d1);
                    vst1q_s32(out.add(n - 4), d0);
                }
            } else {
                // SAFETY: inside `accum_butterfly_neon`'s `# Safety` contract.
                let e0 = unsafe { vld1q_s32(out) };
                // SAFETY: inside `accum_butterfly_neon`'s `# Safety` contract.
                let e1 = unsafe { vld1q_s32(out.add(4)) };
                let d0 = rev4!(vsubq_s32(e0, a0));
                let d1 = rev4!(vsubq_s32(e1, a1));
                // SAFETY: inside `accum_butterfly_neon`'s `# Safety` contract.
                unsafe {
                    vst1q_s32(out, vaddq_s32(e0, a0));
                    vst1q_s32(out.add(4), vaddq_s32(e1, a1));
                    vst1q_s32(out.add(n - 8), d1);
                    vst1q_s32(out.add(n - 4), d0);
                }
            }
        } else {
            // SAFETY: inside `accum_butterfly_neon`'s `# Safety` contract.
            let e0 = unsafe { vld1q_s32(out) };
            let d0 = rev4!(vsubq_s32(e0, a0));
            // SAFETY: inside `accum_butterfly_neon`'s `# Safety` contract.
            unsafe {
                vst1q_s32(out, vaddq_s32(e0, a0));
                vst1q_s32(out.add(n - 4), d0);
            }
        }
    }

    /// NEON twin of [`shift_clip_avx2`], plus a scalar tail for lengths that
    /// are not a multiple of four (4, 8, 16 and 32 are; a caller of the safe
    /// `shift_clip` entry point is not limited to them).
    ///
    /// # Safety
    /// Both pointers hold `n` elements; `shift` is in `1..=31`; when `CLIP`,
    /// `lo <= hi`.
    #[target_feature(enable = "neon")]
    pub unsafe fn shift_clip_neon<const CLIP: bool>(dst: *mut i32, src: *const i32, n: usize, shift: u32, lo: i32, hi: i32) {
        let addv = vdupq_n_s32(1i32 << (shift - 1));
        let sh = vdupq_n_s32(-(shift as i32));
        let lov = vdupq_n_s32(lo);
        let hiv = vdupq_n_s32(hi);
        let one = |i: usize| {
            // SAFETY: inside `shift_clip_neon`'s `# Safety` contract.
            let v = unsafe { vld1q_s32(src.add(i)) };
            let mut r = vshlq_s32(vaddq_s32(v, addv), sh);
            if CLIP {
                r = vminq_s32(vmaxq_s32(r, lov), hiv);
            }
            // SAFETY: inside `shift_clip_neon`'s `# Safety` contract.
            unsafe { vst1q_s32(dst.add(i), r) };
        };
        let mut i = 0;
        while i + 8 <= n {
            one(i);
            one(i + 4);
            i += 8;
        }
        while i + 4 <= n {
            one(i);
            i += 4;
        }
        while i < n {
            // SAFETY: inside `shift_clip_neon`'s `# Safety` contract.
            let v = unsafe { *src.add(i) };
            let mut r = (v + (1i32 << (shift - 1))) >> shift;
            if CLIP {
                r = r.clamp(lo, hi);
            }
            // SAFETY: inside `shift_clip_neon`'s `# Safety` contract.
            unsafe { *dst.add(i) = r };
            i += 1;
        }
    }

    /// 4x4 inverse transform, both passes in registers; NEON twin of
    /// [`idct4_avx2`]. A `q` register is exactly one row of four `i32`, so
    /// this is the x86 kernel with four-lane vectors throughout.
    ///
    /// # Safety
    /// `d` holds 16 `i32`; `bd_shift` in `1..=31`.
    #[target_feature(enable = "neon")]
    pub unsafe fn idct4_neon<const DST: bool>(d: *mut i32, bd_shift: u32) {
        // SAFETY: inside `idct4_neon`'s `# Safety` contract.
        let r0 = unsafe { vld1q_s32(d) };
        // SAFETY: inside `idct4_neon`'s `# Safety` contract.
        let r1 = unsafe { vld1q_s32(d.add(4)) };
        // SAFETY: inside `idct4_neon`'s `# Safety` contract.
        let r2 = unsafe { vld1q_s32(d.add(8)) };
        // SAFETY: inside `idct4_neon`'s `# Safety` contract.
        let r3 = unsafe { vld1q_s32(d.add(12)) };
        let mul = |a: int32x4_t, v: i32| vmulq_s32(a, vdupq_n_s32(v));
        // Stage 1: tmp[j] (a row over x) = sum_k T[k][j] * r_k.
        let (t0, t1, t2, t3) = if DST {
            // DST4 rows [29,55,74,84] [74,74,0,-74] [84,-29,-74,55] [55,-84,74,-29].
            (
                vaddq_s32(vaddq_s32(mul(r0, 29), mul(r1, 74)), vaddq_s32(mul(r2, 84), mul(r3, 55))),
                vaddq_s32(vaddq_s32(mul(r0, 55), mul(r1, 74)), vsubq_s32(mul(r3, -84), mul(r2, 29))),
                vaddq_s32(vsubq_s32(mul(r0, 74), mul(r2, 74)), mul(r3, 74)),
                vaddq_s32(vsubq_s32(mul(r0, 84), mul(r1, 74)), vsubq_s32(mul(r2, 55), mul(r3, 29))),
            )
        } else {
            // Even part from rows 0 and 2 (64 * (r0 +/- r2), a shift), odd part
            // from rows 1 and 3 -- the 4-point butterfly.
            let e0 = vshlq_n_s32(vaddq_s32(r0, r2), 6);
            let e1 = vshlq_n_s32(vsubq_s32(r0, r2), 6);
            let o0 = vaddq_s32(mul(r1, 83), mul(r3, 36));
            let o1 = vsubq_s32(mul(r1, 36), mul(r3, 83));
            (vaddq_s32(e0, o0), vaddq_s32(e1, o1), vsubq_s32(e1, o1), vsubq_s32(e0, o0))
        };
        let add7 = vdupq_n_s32(64);
        let lo = vdupq_n_s32(super::COEFF_MIN);
        let hi = vdupq_n_s32(super::COEFF_MAX);
        let clip = |v: int32x4_t| vminq_s32(vmaxq_s32(vshrq_n_s32::<7>(vaddq_s32(v, add7)), lo), hi);
        let tmp = [clip(t0), clip(t1), clip(t2), clip(t3)];
        let (k0, k1, k2, k3) = if DST {
            // SAFETY: constant four-element rows of the DST table.
            unsafe { (vld1q_s32(DST4[0].as_ptr()), vld1q_s32(DST4[1].as_ptr()), vld1q_s32(DST4[2].as_ptr()), vld1q_s32(DST4[3].as_ptr())) }
        } else {
            // SAFETY: constant four-element rows of the DCT table.
            unsafe { (vld1q_s32(DCT4[0].as_ptr()), vld1q_s32(DCT4[1].as_ptr()), vld1q_s32(DCT4[2].as_ptr()), vld1q_s32(DCT4[3].as_ptr())) }
        };
        let addb = vdupq_n_s32(1i32 << (bd_shift - 1));
        let shb = vdupq_n_s32(-(bd_shift as i32));
        for (y, &ty) in tmp.iter().enumerate() {
            let acc = vaddq_s32(
                vaddq_s32(vmulq_s32(vdupq_n_s32(vgetq_lane_s32::<0>(ty)), k0), vmulq_s32(vdupq_n_s32(vgetq_lane_s32::<1>(ty)), k1)),
                vaddq_s32(vmulq_s32(vdupq_n_s32(vgetq_lane_s32::<2>(ty)), k2), vmulq_s32(vdupq_n_s32(vgetq_lane_s32::<3>(ty)), k3)),
            );
            let r = vshlq_s32(vaddq_s32(acc, addb), shb);
            // SAFETY: inside `idct4_neon`'s `# Safety` contract.
            unsafe { vst1q_s32(d.add(y * 4), r) };
        }
    }

    /// 8x8 inverse DCT, both passes vectorised across the eight columns of the
    /// block; NEON twin of [`idct8_avx2`], staged through `tmp` because a row
    /// of eight `i32` is two `q` registers rather than one `ymm`.
    ///
    /// # Safety
    /// `d` and `tmp` each hold 64 `i32`; `nz_w, nz_h` in `1..=8`; `bd_shift`
    /// in `1..=31`.
    #[target_feature(enable = "neon")]
    pub unsafe fn idct8_neon(d: *mut i32, tmp: *mut i32, nz_w: usize, nz_h: usize, bd_shift: u32, t: &[[i32; 8]; 8]) {
        let zero = vdupq_n_s32(0);
        let mut e_lo = [zero; 4];
        let mut e_hi = [zero; 4];
        let mut o_lo = [zero; 4];
        let mut o_hi = [zero; 4];
        // Stage 1, coefficient-outer: even rows contribute the symmetric half,
        // odd rows the antisymmetric half, so only four outputs per parity are
        // summed and the other four come free as E +/- O.
        let mut k = 0usize;
        while k < nz_h {
            // SAFETY: inside `idct8_neon`'s `# Safety` contract.
            let row_lo = unsafe { vld1q_s32(d.add(k * 8)) };
            // SAFETY: inside `idct8_neon`'s `# Safety` contract.
            let row_hi = unsafe { vld1q_s32(d.add(k * 8 + 4)) };
            for j in 0..4 {
                let cj = vdupq_n_s32(t[k][j]);
                e_lo[j] = vmlaq_s32(e_lo[j], row_lo, cj);
                e_hi[j] = vmlaq_s32(e_hi[j], row_hi, cj);
            }
            k += 2;
        }
        let mut k = 1usize;
        while k < nz_h {
            // SAFETY: inside `idct8_neon`'s `# Safety` contract.
            let row_lo = unsafe { vld1q_s32(d.add(k * 8)) };
            // SAFETY: inside `idct8_neon`'s `# Safety` contract.
            let row_hi = unsafe { vld1q_s32(d.add(k * 8 + 4)) };
            for j in 0..4 {
                let cj = vdupq_n_s32(t[k][j]);
                o_lo[j] = vmlaq_s32(o_lo[j], row_lo, cj);
                o_hi[j] = vmlaq_s32(o_hi[j], row_hi, cj);
            }
            k += 2;
        }
        let add7 = vdupq_n_s32(64);
        let lo = vdupq_n_s32(super::COEFF_MIN);
        let hi = vdupq_n_s32(super::COEFF_MAX);
        let clip = |v: int32x4_t| vminq_s32(vmaxq_s32(vshrq_n_s32::<7>(vaddq_s32(v, add7)), lo), hi);
        for j in 0..4 {
            let (el, eh) = (e_lo[j], e_hi[j]);
            let (ol, oh) = (o_lo[j], o_hi[j]);
            let lo_sum = clip(vaddq_s32(el, ol));
            let hi_sum = clip(vaddq_s32(eh, oh));
            let lo_dif = clip(vsubq_s32(el, ol));
            let hi_dif = clip(vsubq_s32(eh, oh));
            // SAFETY: inside `idct8_neon`'s `# Safety` contract: `tmp` holds 64
            // `i32`, and `j` and `7 - j` are rows of it.
            unsafe {
                vst1q_s32(tmp.add(j * 8), lo_sum);
                vst1q_s32(tmp.add(j * 8 + 4), hi_sum);
                vst1q_s32(tmp.add((7 - j) * 8), lo_dif);
                vst1q_s32(tmp.add((7 - j) * 8 + 4), hi_dif);
            }
        }
        // Stage 2: out[y][x] = sum_{k < nz_w} tmp[y][k] * t[k][x]. The table
        // rows are held in two `q` registers each and reused for all eight y.
        let mut trow_lo = [zero; 8];
        let mut trow_hi = [zero; 8];
        for k in 0..nz_w {
            // SAFETY: `t` is the 8x8 DCT8 table; each row has eight `i32`.
            trow_lo[k] = unsafe { vld1q_s32(t[k].as_ptr()) };
            // SAFETY: `t` is the 8x8 DCT8 table; each row has eight `i32`.
            trow_hi[k] = unsafe { vld1q_s32(t[k].as_ptr().add(4)) };
        }
        let addb = vdupq_n_s32(1i32 << (bd_shift - 1));
        let shb = vdupq_n_s32(-(bd_shift as i32));
        for y in 0..8 {
            let mut acc_lo = zero;
            let mut acc_hi = zero;
            for k in 0..nz_w {
                // SAFETY: inside `idct8_neon`'s `# Safety` contract: `tmp`
                // holds 64 `i32` and `y * 8 + k < 64`.
                let b = vdupq_n_s32(unsafe { *tmp.add(y * 8 + k) });
                acc_lo = vmlaq_s32(acc_lo, b, trow_lo[k]);
                acc_hi = vmlaq_s32(acc_hi, b, trow_hi[k]);
            }
            let r_lo = vshlq_s32(vaddq_s32(acc_lo, addb), shb);
            let r_hi = vshlq_s32(vaddq_s32(acc_hi, addb), shb);
            // SAFETY: inside `idct8_neon`'s `# Safety` contract.
            unsafe {
                vst1q_s32(d.add(y * 8), r_lo);
                vst1q_s32(d.add(y * 8 + 4), r_hi);
            }
        }
    }

    /// Flattened partial butterfly for one `N`-point 1-D transform, NEON twin
    /// of `idct_sums_avx2`. Same calls, same order and same arithmetic as
    /// `rusty_h265::itx::idct_sums`.
    ///
    /// # Safety
    /// `out` holds `N` writable `i32`; `src[k * s_in]` is readable for every
    /// `k < nzs[0]`; `tab` is the flat 32x32 DCT table.
    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn idct_sums_neon<const N: usize>(out: *mut i32, src: *const i32, s_in: usize, tab: *const i16, nzs: &[usize; 4]) {
        // SAFETY: register-only SIMD; the CPU feature is guaranteed by
        // `idct_sums_neon`'s contract.
        unsafe {
            match N {
                4 => accum_neon::<4>(out, src, s_in, tab, 8, 0, 1, nzs[0]),
                8 => {
                    accum_neon::<4>(out, src, s_in << 1, tab, 8, 0, 1, nzs[1]);
                    accum_butterfly_neon::<4>(out, src, s_in, tab, 4, nzs[0]);
                }
                16 => {
                    accum_neon::<4>(out, src, s_in << 2, tab, 8, 0, 1, nzs[2]);
                    accum_butterfly_neon::<4>(out, src, s_in << 1, tab, 4, nzs[1]);
                    accum_butterfly_neon::<8>(out, src, s_in, tab, 2, nzs[0]);
                }
                _ => {
                    accum_neon::<4>(out, src, s_in << 3, tab, 8, 0, 1, nzs[3]);
                    accum_butterfly_neon::<4>(out, src, s_in << 2, tab, 4, nzs[2]);
                    accum_butterfly_neon::<8>(out, src, s_in << 1, tab, 2, nzs[1]);
                    accum_butterfly_neon::<16>(out, src, s_in, tab, 1, nzs[0]);
                }
            }
        }
    }

    /// Both passes of an `N x N` inverse DCT (or the 4x4 DST when `DST`) in
    /// one kernel call; NEON twin of `idct_block_avx2`.
    ///
    /// # Safety
    /// `d` and `tmp` each hold `N * N` `i32`; `tab` is the flat 32x32 DCT
    /// table and `dst_tab` the flat 4x32 padded DST table; `nz_w, nz_h` in
    /// `1..=N`; `bd_shift` in `1..=31`.
    #[target_feature(enable = "neon")]
    pub unsafe fn idct_block_neon<const N: usize, const DST: bool>(d: *mut i32, tmp: *mut i32, nz_w: usize, nz_h: usize, bd_shift: u32, tab: *const i16, dst_tab: *const i16) {
        let mut sums = [0i32; 32];
        let sp = sums.as_mut_ptr();
        // Stage 1: columns, clipped to 16 bits.
        let nzs1 = level_nzs(N, nz_h);
        let add7 = vdupq_n_s32(64);
        let lo = vdupq_n_s32(super::COEFF_MIN);
        let hi = vdupq_n_s32(super::COEFF_MAX);
        for x in 0..nz_w {
            // SAFETY: inside `idct_block_neon`'s `# Safety` contract: pointer
            // accesses stay in the footprint the dispatcher proved.
            unsafe {
                if DST {
                    accum_neon::<4>(sp, d.add(x), N, dst_tab, 1, 0, 1, nz_h.min(4));
                } else {
                    idct_sums_neon::<N>(sp, d.add(x), N, tab, &nzs1);
                }
            }
            let mut i = 0;
            while i < N {
                // SAFETY: inside `idct_block_neon`'s `# Safety` contract.
                let v = unsafe { vld1q_s32(sp.add(i)) };
                let r = vminq_s32(vmaxq_s32(vshrq_n_s32::<7>(vaddq_s32(v, add7)), lo), hi);
                // SAFETY: inside `idct_block_neon`'s `# Safety` contract.
                unsafe { vst1q_s32(sp.add(i), r) };
                i += 4;
            }
            // The column is strided in `tmp`; N scalar stores.
            for i in 0..N {
                // SAFETY: inside `idct_block_neon`'s `# Safety` contract.
                unsafe { *tmp.add(crate::at(i, N, x)) = *sp.add(i) };
            }
        }
        // Stage 2: rows, over the `nz_w` live inputs, no clip.
        let nzs2 = level_nzs(N, nz_w);
        let addb = vdupq_n_s32(1i32 << (bd_shift - 1));
        let shb = vdupq_n_s32(-(bd_shift as i32));
        for y in 0..N {
            // SAFETY: inside `idct_block_neon`'s `# Safety` contract.
            let row = unsafe { tmp.add(crate::at(y, N, 0)) };
            // SAFETY: inside `idct_block_neon`'s `# Safety` contract.
            let out = unsafe { d.add(crate::at(y, N, 0)) };
            // SAFETY: inside `idct_block_neon`'s `# Safety` contract.
            unsafe {
                if DST {
                    accum_neon::<4>(sp, row, 1, dst_tab, 1, 0, 1, nz_w.min(4));
                } else {
                    idct_sums_neon::<N>(sp, row, 1, tab, &nzs2);
                }
            }
            let mut i = 0;
            while i < N {
                // SAFETY: inside `idct_block_neon`'s `# Safety` contract.
                let v = unsafe { vld1q_s32(sp.add(i)) };
                let r = vshlq_s32(vaddq_s32(v, addb), shb);
                // SAFETY: inside `idct_block_neon`'s `# Safety` contract.
                unsafe { vst1q_s32(out.add(i), r) };
                i += 4;
            }
        }
    }
}

/// The instruction set these kernels will actually use, cached.
///
/// One relaxed load for the whole decision, rather than an env lookup and an
/// `isa()` probe on every one of millions of calls. `RH265_SCALAR_ITX` reports
/// `Scalar`, which is how the bring-up switch and the ISA rung share a path.
#[cfg_attr(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))), allow(dead_code))] // only the SIMD dispatches consult it
#[inline(always)]
fn kernel_isa() -> crate::Isa {
    use std::sync::OnceLock;
    static LVL: OnceLock<crate::Isa> = OnceLock::new();
    *LVL.get_or_init(|| if std::env::var_os("RH265_SCALAR_ITX").is_some() { crate::Isa::Scalar } else { crate::isa() })
}

/// Whether any vector arm is available.
#[cfg_attr(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))), allow(dead_code))] // only the SIMD dispatches consult it
#[inline(always)]
fn use_kernel() -> bool {
    // On aarch64 the baseline rung IS NEON, so any non-Scalar answer selects
    // the vector arms; on x86-64 the inverse-transform kernels need SSE4.1
    // (`pmulld`/`pmovsxwd`/`pminsd`), not merely baseline SSE2.
    #[cfg(target_arch = "aarch64")]
    {
        kernel_isa() != crate::Isa::Scalar
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        kernel_isa() >= crate::Isa::Sse41
    }
}

/// `out[j] = sum_k src[k * s_in] * tab[k * tstep][j]` for `j < len`, over
/// `k = k0, k0 + kstep, ... < nz`.
///
/// `len` is always 4, 8 or 16 (a butterfly half, or the 4-point base case), so
/// the dispatch is a match on three const-generic shapes rather than a loop
/// bound the kernel has to carry.
#[allow(clippy::too_many_arguments)]
pub fn accum(out: &mut [i32], src: &[i32], s_in: usize, tab: &[i16], tstep: usize, k0: usize, kstep: usize, nz: usize, len: usize) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        // Bounds, proven once here so the kernel needs no checks.
        //
        // `kmax` was `k0 + ((nz - 1 - k0) / kstep) * kstep` -- an integer
        // DIVISION, in a function called 2.47 million times a clip. `nz - 1`
        // bounds every k this can touch for either call site (`kstep` is 1 or
        // 2), which is the same guarantee without the divide.
        let kmax = nz.saturating_sub(1);
        // Overflow-checked (`reach`): a safe `pub fn` must stay sound for any
        // arguments, and `kmax * s_in` wraps in release builds. `kstep == 0`
        // would never advance the kernel's `k`.
        let ok = out.len() >= len && kstep > 0 && (nz <= k0 || reach(src.len(), tab.len(), kmax, s_in, tstep, len)) && matches!(len, 4 | 8 | 16);
        // ONE relaxed load for the whole decision. It was two -- a `OnceLock`
        // for the switch and `isa()` for the ISA -- and `isa()`'s own docs say
        // callers hoist it above their loops. This is that hoist: the answer
        // cannot change during a run, so it is computed once per process.
        if ok && use_kernel() {
            if census::ALWAYS {
                census::bump(&census::ITX_ACCUM_SIMD, 1);
            }
            // SAFETY: `ok` covers every load and store the kernel makes.
            unsafe {
                let (o, s, t) = (out.as_mut_ptr(), src.as_ptr(), tab.as_ptr());
                if kernel_isa() >= crate::Isa::Avx2 {
                    match len {
                        4 => x86::accum_avx2::<4>(o, s, s_in, t, tstep, k0, kstep, nz),
                        8 => x86::accum_avx2::<8>(o, s, s_in, t, tstep, k0, kstep, nz),
                        _ => x86::accum_avx2::<16>(o, s, s_in, t, tstep, k0, kstep, nz),
                    }
                } else {
                    match len {
                        4 => x86::accum_sse41::<4>(o, s, s_in, t, tstep, k0, kstep, nz),
                        8 => x86::accum_sse41::<8>(o, s, s_in, t, tstep, k0, kstep, nz),
                        _ => x86::accum_sse41::<16>(o, s, s_in, t, tstep, k0, kstep, nz),
                    }
                }
            }
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        let kmax = nz.saturating_sub(1);
        let ok = out.len() >= len && kstep > 0 && (nz <= k0 || reach(src.len(), tab.len(), kmax, s_in, tstep, len)) && matches!(len, 4 | 8 | 16);
        if ok && use_kernel() {
            if census::ALWAYS {
                census::bump(&census::ITX_ACCUM_SIMD, 1);
            }
            // SAFETY: `ok` covers every load and store the kernel makes.
            unsafe {
                let (o, s, t) = (out.as_mut_ptr(), src.as_ptr(), tab.as_ptr());
                match len {
                    4 => arm::accum_neon::<4>(o, s, s_in, t, tstep, k0, kstep, nz),
                    8 => arm::accum_neon::<8>(o, s, s_in, t, tstep, k0, kstep, nz),
                    _ => arm::accum_neon::<16>(o, s, s_in, t, tstep, k0, kstep, nz),
                }
            }
            return;
        }
    }
    if census::ALWAYS {
        census::bump(&census::ITX_ACCUM_SCALAR, 1);
    }
    accum_scalar(out, src, s_in, tab, tstep, k0, kstep, nz, len);
}

/// The butterfly's output stage, scalar.
///
/// Kept because [`accum_butterfly_scalar`] is built from it; the SIMD arm folds
/// this into the accumulate rather than calling it, which is why there is no
/// standalone vector twin -- a kernel with no production caller is a defect, not
/// a spare part.
pub fn butterfly_scalar(out: &mut [i32], odd: &[i32], n: usize) {
    let half = n / 2;
    for j in 0..half {
        let even = out[j];
        out[j] = even + odd[j];
        out[n - 1 - j] = even - odd[j];
    }
}

/// `#[cold]`: the SIMD guard above it succeeds on every block of a conformant
/// stream -- the `*_SCALAR` census counters read 0 across the corpus -- so this
/// is the fallback for a shape the kernels decline, not a path decode takes.
/// Inlined it padded the dispatcher, which IS on the hot path, with a body that
/// never runs. Same reason `Cabac::refill_tail` is out of line.
#[cold]
#[inline(never)]
/// Scalar twin of [`shift_clip`].
pub fn shift_clip_scalar<const CLIP: bool>(dst: &mut [i32], src: &[i32], n: usize, shift: u32, lo: i32, hi: i32) {
    let add = 1i32 << (shift - 1);
    for i in 0..n {
        let v = (src[i] + add) >> shift;
        dst[i] = if CLIP { v.clamp(lo, hi) } else { v };
    }
}

/// `src[kmax * s_in]` and `tab[kmax * tstep * 32 .. + len]` are in bounds,
/// with every product overflow-checked.
#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
fn reach(src_len: usize, tab_len: usize, kmax: usize, s_in: usize, tstep: usize, len: usize) -> bool {
    let src_ok = kmax.checked_mul(s_in).is_some_and(|i| i < src_len);
    let tab_ok = kmax
        .checked_mul(tstep)
        .and_then(|r| r.checked_mul(32))
        .and_then(|r| r.checked_add(len))
        .is_some_and(|need| need <= tab_len);
    src_ok && tab_ok
}

/// `dst[i] = ((src[i] + 2^(shift-1)) >> shift)`, clamped when `CLIP`.
///
/// The final pass of every 1-D transform: `n` per transform, and the second
/// stage's destination is contiguous, which is the majority of the population
/// (`n` row transforms against `nz_w` column transforms).
pub fn shift_clip<const CLIP: bool>(dst: &mut [i32], src: &[i32], n: usize, shift: u32, lo: i32, hi: i32) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if dst.len() >= n && src.len() >= n && use_kernel() && n % 4 == 0 && n >= 4 {
            if census::ALWAYS {
                census::bump(&census::ITX_SHIFT_SIMD, 1);
            }
            // SAFETY: both slices hold `n` elements, `n` a multiple of 4
            // (and of 8 for the wide arm).
            unsafe {
                if kernel_isa() >= crate::Isa::Avx2 && n % 8 == 0 {
                    x86::shift_clip_avx2::<CLIP>(dst.as_mut_ptr(), src.as_ptr(), n, shift, lo, hi);
                } else {
                    x86::shift_clip_sse41::<CLIP>(dst.as_mut_ptr(), src.as_ptr(), n, shift, lo, hi);
                }
            }
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        // NEON is the baseline rung on aarch64; any non-Scalar answer uses it.
        // The kernel covers any `n` with a scalar tail, so the guard only has
        // to prove the slices and the arithmetic domain the scalar twin
        // defines.
        let ok = n > 0 && dst.len() >= n && src.len() >= n && (1..=31).contains(&shift) && (!CLIP || lo <= hi) && use_kernel();
        if ok {
            if census::ALWAYS {
                census::bump(&census::ITX_SHIFT_SIMD, 1);
            }
            // SAFETY: both slices hold `n` elements, `shift` is in 1..=31 and
            // when CLIP `lo <= hi`, so the kernel matches the scalar twin.
            unsafe { arm::shift_clip_neon::<CLIP>(dst.as_mut_ptr(), src.as_ptr(), n, shift, lo, hi) };
            return;
        }
    }
    if census::ALWAYS {
        census::bump(&census::ITX_SHIFT_SCALAR, 1);
    }
    shift_clip_scalar::<CLIP>(dst, src, n, shift, lo, hi);
}

/// Scalar twin of [`accum_butterfly`].
pub fn accum_butterfly_scalar(out: &mut [i32], src: &[i32], s_in: usize, tab: &[i16], tstep: usize, nz: usize, n: usize) {
    let half = n / 2;
    let mut odd = [0i32; 16];
    accum_scalar(&mut odd[..half], src, s_in, tab, tstep, 1, 2, nz, half);
    butterfly_scalar(out, &odd[..half], n);
}

/// The odd accumulation and the butterfly output stage as one pass, so the odd
/// sums never round-trip through memory.
#[allow(clippy::too_many_arguments)]
pub fn accum_butterfly(out: &mut [i32], src: &[i32], s_in: usize, tab: &[i16], tstep: usize, nz: usize, n: usize) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let half = n / 2;
        let kmax = nz.saturating_sub(1);
        let ok = out.len() >= n && matches!(half, 4 | 8 | 16) && (nz <= 1 || reach(src.len(), tab.len(), kmax, s_in, tstep, half));
        if ok && use_kernel() {
            if census::ALWAYS {
                census::bump(&census::ITX_FUSED_SIMD, 1);
            }
            // SAFETY: `ok` covers every access the kernel makes.
            unsafe {
                let (o, sp, t) = (out.as_mut_ptr(), src.as_ptr(), tab.as_ptr());
                if kernel_isa() >= crate::Isa::Avx2 {
                    match half {
                        4 => x86::accum_butterfly_avx2::<4>(o, sp, s_in, t, tstep, nz),
                        8 => x86::accum_butterfly_avx2::<8>(o, sp, s_in, t, tstep, nz),
                        _ => x86::accum_butterfly_avx2::<16>(o, sp, s_in, t, tstep, nz),
                    }
                } else {
                    match half {
                        4 => x86::accum_butterfly_sse41::<4>(o, sp, s_in, t, tstep, nz),
                        8 => x86::accum_butterfly_sse41::<8>(o, sp, s_in, t, tstep, nz),
                        _ => x86::accum_butterfly_sse41::<16>(o, sp, s_in, t, tstep, nz),
                    }
                }
            }
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        let half = n / 2;
        let kmax = nz.saturating_sub(1);
        let ok = out.len() >= n && matches!(half, 4 | 8 | 16) && (nz <= 1 || reach(src.len(), tab.len(), kmax, s_in, tstep, half));
        if ok && use_kernel() {
            if census::ALWAYS {
                census::bump(&census::ITX_FUSED_SIMD, 1);
            }
            // SAFETY: `ok` covers every access the kernel makes.
            unsafe {
                let (o, sp, t) = (out.as_mut_ptr(), src.as_ptr(), tab.as_ptr());
                match half {
                    4 => arm::accum_butterfly_neon::<4>(o, sp, s_in, t, tstep, nz),
                    8 => arm::accum_butterfly_neon::<8>(o, sp, s_in, t, tstep, nz),
                    _ => arm::accum_butterfly_neon::<16>(o, sp, s_in, t, tstep, nz),
                }
            }
            return;
        }
    }
    if census::ALWAYS {
        census::bump(&census::ITX_FUSED_SCALAR, 1);
    }
    accum_butterfly_scalar(out, src, s_in, tab, tstep, nz, n);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernel against the scalar oracle, over every shape the butterfly
    /// produces: both accumulation sites (`k0`/`kstep` of 0/1 and 1/2), all
    /// three lengths, every `nz`, and the strides the two transform passes use.
    ///
    /// Coefficients are drawn across the full clipped range including zero, so
    /// the per-coefficient skip is exercised rather than assumed.
    #[test]
    fn accum_matches_scalar() {
        let mut st = 0x17c0_ffeeu32;
        let rnd = |s: &mut u32| {
            *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((*s >> 8) as i32 % 65536) - 32768
        };
        // A stand-in for DCT32: 32 rows of 32 `i16` in the real table's range.
        let tab: Vec<i16> = (0..32 * 32).map(|_| (rnd(&mut st) % 91) as i16).collect();
        let mut checked = 0usize;
        for &len in &[4usize, 8, 16] {
            for &tstep in &[1usize, 2, 4, 8] {
                for &(k0, kstep) in &[(0usize, 1usize), (1, 2)] {
                    for nz in 1..=32usize {
                        if nz > 32 / tstep.max(1) {
                            continue;
                        }
                        for &s_in in &[1usize, 32, 35] {
                            let src: Vec<i32> = (0..32 * s_in + 8)
                                .map(|_| {
                                    let v = rnd(&mut st);
                                    if v % 3 == 0 {
                                        0
                                    } else {
                                        v
                                    }
                                })
                                .collect();
                            // Three extra sentinel slots past `len` prove the
                            // kernel writes only the footprint it names.
                            let mut a = vec![0i32; len + 3];
                            let mut b = vec![0i32; len + 3];
                            a[len..].fill(0x1234_5678);
                            b[len..].fill(0x1234_5678);
                            accum_scalar(&mut a, &src, s_in, &tab, tstep, k0, kstep, nz, len);
                            accum(&mut b, &src, s_in, &tab, tstep, k0, kstep, nz, len);
                            assert_eq!(a, b, "len={len} tstep={tstep} k0={k0} kstep={kstep} nz={nz} s_in={s_in}");
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert!(checked > 500, "sweep collapsed to {checked} cases");
    }

    /// The shift-and-clip stage against its scalar twin, both arms of `CLIP`,
    /// including values that land outside the coefficient range so the clamp is
    /// exercised rather than assumed.
    #[test]
    fn shift_clip_matches_scalar() {
        let mut st = 0x5417_c11au32;
        let rnd = |s: &mut u32| {
            *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (*s >> 4) as i32 - (1 << 27)
        };
        // 1..=7 and the odd sizes above 8 are the scalar tail of the NEON
        // kernel; 8, 16 and 32 are the shapes the transform actually calls.
        for &n in &[1usize, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 31, 32, 33] {
            for &shift in &[7u32, 10, 12] {
                let mut src: Vec<i32> = (0..n).map(|_| rnd(&mut st)).collect();
                if n >= 8 {
                    // Values that round to exactly `COEFF_MIN`/`COEFF_MAX` and
                    // one past each edge, so the clamp is exercised at its
                    // boundaries and not merely somewhere far outside them.
                    let add = 1i32 << (shift - 1);
                    src[0] = COEFF_MIN << shift;
                    src[1] = (COEFF_MIN << shift) - add - 1;
                    src[2] = COEFF_MIN << shift;
                    src[3] = COEFF_MAX << shift;
                    src[4] = (COEFF_MAX << shift) + add;
                    src[5] = (COEFF_MAX << shift) + add + 1;
                    src[6] = i32::MAX / 2;
                    src[7] = i32::MIN / 2;
                }
                // Three untouched sentinel slots past `n` check both the tail
                // handling and that no store reaches past the output.
                let mut a = vec![0i32; n + 3];
                let mut b = vec![0i32; n + 3];
                a[n..].fill(0x0bad_beef);
                b[n..].fill(0x0bad_beef);
                shift_clip_scalar::<true>(&mut a, &src, n, shift, -32768, 32767);
                shift_clip::<true>(&mut b, &src, n, shift, -32768, 32767);
                assert_eq!(a, b, "clip n={n} shift={shift}");
                shift_clip_scalar::<false>(&mut a, &src, n, shift, -32768, 32767);
                shift_clip::<false>(&mut b, &src, n, shift, -32768, 32767);
                assert_eq!(a, b, "noclip n={n} shift={shift}");
            }
        }
    }

    /// The fused accumulate-and-butterfly against the two-step scalar form.
    ///
    /// Fusing moves the odd sums from a scratch array into registers, so a
    /// mistake shows as the high half being right and the low half stale, or
    /// vice versa -- this compares the whole output, both halves, at every size.
    #[test]
    fn accum_butterfly_matches_scalar() {
        let mut st = 0xfabc_0de1u32;
        let rnd = |s: &mut u32| {
            *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((*s >> 8) as i32 % 65536) - 32768
        };
        let tab: Vec<i16> = (0..32 * 32).map(|_| (rnd(&mut st) % 91) as i16).collect();
        let mut checked = 0usize;
        for &n in &[8usize, 16, 32] {
            // `tstep` is not free: the butterfly reaches row `k * (32 / n)` of a
            // 32-row table, so the two are linked. Sweeping them independently
            // generates combinations the decoder cannot produce -- and the first
            // version of this test did, walking the SCALAR twin off the end of
            // the table. The oracle found it, which is the point of having one.
            {
                let tstep = 32 / n;
                for nz in 1..=n {
                    for &s_in in &[1usize, 32, 35] {
                        for _rep in 0..3 {
                            let src: Vec<i32> = (0..32 * s_in + 8)
                                .map(|_| {
                                    let v = rnd(&mut st);
                                    if v % 3 == 0 {
                                        0
                                    } else {
                                        v
                                    }
                                })
                                .collect();
                            let base: Vec<i32> = (0..n + 3).map(|i| if i < n { rnd(&mut st) } else { 0x1357_2468 }).collect();
                            let mut a = base.clone();
                            let mut b = base;
                            accum_butterfly_scalar(&mut a, &src, s_in, &tab, tstep, nz, n);
                            accum_butterfly(&mut b, &src, s_in, &tab, tstep, nz, n);
                            assert_eq!(a, b, "n={n} tstep={tstep} nz={nz} s_in={s_in}");
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert!(checked > 300, "sweep collapsed to {checked}");
    }

    /// Coefficients outside `i16` exercise the NEON kernels' full `i32`
    /// multiply fallback. The decoder's coefficients are always in
    /// `COEFF_MIN..=COEFF_MAX`, but `accum` is a safe public entry point and
    /// must agree with its scalar twin for every value whose sum fits `i32`.
    #[test]
    fn accum_out_of_i16_range_matches_scalar() {
        let mut st = 0x0bad_c0deu32;
        let rnd = |s: &mut u32| {
            *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((*s >> 8) as i32 % 500_001) - 250_000
        };
        let tab: Vec<i16> = (0..32 * 32).map(|_| (rnd(&mut st) % 91) as i16).collect();
        let mut checked = 0usize;
        for &len in &[4usize, 8, 16] {
            for &tstep in &[1usize, 2, 4, 8] {
                for &(k0, kstep) in &[(0usize, 1usize), (1, 2)] {
                    for nz in 1..=32usize {
                        if nz > 32 / tstep.max(1) {
                            continue;
                        }
                        for &s_in in &[1usize, 32, 35] {
                            let src: Vec<i32> = (0..32 * s_in + 8)
                                .map(|_| {
                                    let v = rnd(&mut st);
                                    if v % 3 == 0 {
                                        0
                                    } else {
                                        v
                                    }
                                })
                                .collect();
                            assert!(src.iter().any(|&v| v < i32::from(i16::MIN) || v > i32::from(i16::MAX)), "sweep must include coefficients outside i16");
                            let mut a = vec![0i32; len + 3];
                            let mut b = vec![0i32; len + 3];
                            a[len..].fill(0x2468_1357);
                            b[len..].fill(0x2468_1357);
                            accum_scalar(&mut a, &src, s_in, &tab, tstep, k0, kstep, nz, len);
                            accum(&mut b, &src, s_in, &tab, tstep, k0, kstep, nz, len);
                            assert_eq!(a, b, "len={len} tstep={tstep} k0={k0} kstep={kstep} nz={nz} s_in={s_in}");
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert!(checked > 500, "sweep collapsed to {checked} cases");
    }

    /// The fused butterfly's full-`i32` fallback path, including the high half
    /// and the three untouched sentinel slots past `n`.
    #[test]
    fn accum_butterfly_out_of_i16_range_matches_scalar() {
        let mut st = 0x0bad_f00du32;
        let rnd = |s: &mut u32| {
            *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((*s >> 8) as i32 % 500_001) - 250_000
        };
        let tab: Vec<i16> = (0..32 * 32).map(|_| (rnd(&mut st) % 91) as i16).collect();
        let mut checked = 0usize;
        for &n in &[8usize, 16, 32] {
            let tstep = 32 / n;
            for nz in 1..=n {
                for &s_in in &[1usize, 32, 35] {
                    let src: Vec<i32> = (0..32 * s_in + 8)
                        .map(|_| {
                            let v = rnd(&mut st);
                            if v % 3 == 0 {
                                0
                            } else {
                                v
                            }
                        })
                        .collect();
                    assert!(src.iter().any(|&v| v < i32::from(i16::MIN) || v > i32::from(i16::MAX)));
                    let base: Vec<i32> = (0..n + 3).map(|i| if i < n { rnd(&mut st) } else { 0x1357_2468 }).collect();
                    let mut a = base.clone();
                    let mut b = base;
                    accum_butterfly_scalar(&mut a, &src, s_in, &tab, tstep, nz, n);
                    accum_butterfly(&mut b, &src, s_in, &tab, tstep, nz, n);
                    assert_eq!(a, b, "n={n} tstep={tstep} nz={nz} s_in={s_in}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 100, "sweep collapsed to {checked}");
    }

    /// Scalar reference for the generic block kernel: the same two passes as
    /// `rusty_h265::itx::inverse_transform` (and [`idct_block`]'s scalar
    /// fallback), assembled from this module's scalar twins.
    fn idct_sums_ref(out: &mut [i32], src: &[i32], s_in: usize, n: usize, nz: usize, tab: &[i16]) {
        let levels = n.trailing_zeros() as usize - 2;
        let mut nzs = [0usize; 4];
        let mut z = nz.min(n);
        let mut m = n;
        for slot in nzs.iter_mut().take(levels + 1) {
            *slot = z;
            if m > 4 {
                m /= 2;
                z = z.div_ceil(2).min(m);
            }
        }
        accum_scalar(&mut out[..4], src, s_in << levels, tab, 8, 0, 1, nzs[levels], 4);
        for d in (0..levels).rev() {
            let m = n >> d;
            accum_butterfly_scalar(&mut out[..m], src, s_in << d, tab, 32 >> m.trailing_zeros(), nzs[d], m);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn idct_block_ref(d: &mut [i32], tmp: &mut [i32], n: usize, nz_w: usize, nz_h: usize, bd_shift: u32, dst: bool, tab: &[i16], dst_tab: &[i16]) {
        let mut sums = [0i32; 32];
        // Stage 1: columns, shift 7 with clipping to the coefficient range.
        for x in 0..nz_w {
            let count = if dst {
                accum_scalar(&mut sums[..4], &d[x..], n, dst_tab, 1, 0, 1, nz_h.min(4), 4);
                4
            } else {
                idct_sums_ref(&mut sums[..n], &d[x..], n, n, nz_h, tab);
                n
            };
            for i in 0..count {
                let v = (sums[i] + 64) >> 7;
                tmp[i * n + x] = v.clamp(COEFF_MIN, COEFF_MAX);
            }
        }
        // Stage 2: rows over the `nz_w` live inputs, shift `bd_shift`, no clip.
        for y in 0..n {
            let count = if dst {
                accum_scalar(&mut sums[..4], &tmp[y * n..], 1, dst_tab, 1, 0, 1, nz_w.min(4), 4);
                4
            } else {
                idct_sums_ref(&mut sums[..n], &tmp[y * n..], 1, n, nz_w, tab);
                n
            };
            shift_clip_scalar::<false>(&mut d[y * n..], &sums[..count], count, bd_shift, COEFF_MIN, COEFF_MAX);
        }
    }

    /// The fused block kernels (4x4 DCT/DST, 8x8 special kernel and the
    /// 16/32 butterfly block) against the scalar two-pass reference, over all
    /// sizes, both DST arms, `nz_w` 1..=n, sampled `nz_h`, three bit depths.
    ///
    /// The synthetic table is pinned to `DCT8` on the rows the 8x8 special
    /// kernel reads and to `DCT4` on the rows the 4x4 straight-line kernel
    /// reads, so the one table serves the generic and specialised arms alike.
    /// Stale garbage is left outside the live rectangle (for n > 4) to prove
    /// both passes honour `nz_w`/`nz_h`; a 4x4 block is a whole scan sub-block
    /// and its kernel reads all sixteen coefficients, so there the test follows
    /// the parser's clear-the-whole-block contract instead.
    #[test]
    fn idct_block_matches_scalar() {
        let mut st = 0x1d0c_7b10u32;
        let rnd = |s: &mut u32| {
            *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((*s >> 8) as i32 % 65536) - 32768
        };
        let mut tab = vec![0i16; 32 * 32];
        for v in &mut tab {
            *v = (rnd(&mut st) % 91) as i16;
        }
        for k in 0..8 {
            for j in 0..8 {
                tab[(4 * k) * 32 + j] = DCT8[k][j] as i16;
            }
        }
        for k in 0..4 {
            for j in 0..4 {
                tab[(8 * k) * 32 + j] = DCT4[k][j] as i16;
            }
        }
        let mut dst_tab = vec![0i16; 4 * 32];
        for k in 0..4 {
            for j in 0..4 {
                dst_tab[k * 32 + j] = DST4[k][j] as i16;
            }
        }
        let mut tmp = vec![0x5a5a_5a5ai32; 32 * 32];
        let mut checked = 0usize;
        for &n in &[4usize, 8, 16, 32] {
            let kinds: &[bool] = if n == 4 { &[false, true] } else { &[false] };
            let hs: &[usize] = match n {
                4 => &[1, 2, 3, 4],
                8 => &[1, 2, 3, 4, 5, 6, 7, 8],
                16 => &[1, 2, 3, 5, 8, 11, 15, 16],
                _ => &[1, 2, 3, 4, 7, 8, 15, 16, 23, 31, 32],
            };
            for &dst in kinds {
                for &bd in &[8u8, 10, 12] {
                    let bd_shift = 20 - bd as u32;
                    for nz_w in 1..=n {
                        for &nz_h in hs {
                            let mut d = vec![0i32; n * n];
                            for (y, row) in d.chunks_mut(n).enumerate() {
                                for (x, v) in row.iter_mut().enumerate() {
                                    *v = if n == 4 && (y >= nz_h || x >= nz_w) {
                                        // A 4x4 block is cleared as one unit.
                                        0
                                    } else {
                                        // Live coefficients and, for n > 4, stale
                                        // garbage outside the live rectangle.
                                        rnd(&mut st)
                                    };
                                }
                            }
                            let mut want = d.clone();
                            let mut got = d.clone();
                            tmp.fill(0x5a5a_5a5ai32);
                            idct_block_ref(&mut want, &mut tmp, n, nz_w, nz_h, bd_shift, dst, &tab, &dst_tab);
                            tmp.fill(0x5a5a_5a5ai32);
                            let ran = idct_block(&mut got, &mut tmp, n, nz_w, nz_h, bd_shift, dst, &tab, &dst_tab);
                            if use_kernel() {
                                assert!(ran, "kernel declined a valid block n={n} dst={dst} bd={bd} nz=({nz_w},{nz_h})");
                            }
                            if !ran {
                                continue;
                            }
                            assert_eq!(want, got, "n={n} dst={dst} bd={bd} nz=({nz_w},{nz_h})");
                            checked += 1;
                        }
                    }
                }
            }
        }
        if use_kernel() {
            assert!(checked > 1000, "sweep collapsed to {checked} blocks");
        }
    }

    /// The dispatcher refuses every shape its kernels do not cover, before it
    /// converts any of them to a raw pointer.
    #[test]
    fn idct_block_declines_invalid_bounds() {
        let tab = vec![0i16; 32 * 32];
        let dst_tab = vec![0i16; 4 * 32];
        let mut d = vec![0i32; 32 * 32];
        let mut tmp = vec![0i32; 32 * 32];
        // Slices one element short of the 4x4 block are refused too.
        let mut short_d = vec![0i32; 15];
        let mut short_tmp = vec![0i32; 15];
        assert!(!idct_block(&mut short_d, &mut tmp, 4, 1, 1, 12, false, &tab, &dst_tab), "short d");
        assert!(!idct_block(&mut d, &mut short_tmp, 4, 1, 1, 12, false, &tab, &dst_tab), "short tmp");
        // Valid, in-bounds calls for both table shapes.
        let mut call = |n: usize, nz_w: usize, nz_h: usize, bd: u32, dst: bool, tab: &[i16], dst_tab: &[i16]| idct_block(&mut d, &mut tmp, n, nz_w, nz_h, bd, dst, tab, dst_tab);
        assert!(!call(6, 1, 1, 12, false, &tab, &dst_tab), "n must be 4/8/16/32");
        assert!(!call(4, 0, 1, 12, false, &tab, &dst_tab), "nz_w starts at 1");
        assert!(!call(4, 5, 1, 12, false, &tab, &dst_tab), "nz_w ends at n");
        assert!(!call(4, 1, 0, 12, false, &tab, &dst_tab), "nz_h starts at 1");
        assert!(!call(4, 1, 5, 12, false, &tab, &dst_tab), "nz_h ends at n");
        assert!(!call(4, 1, 1, 0, false, &tab, &dst_tab), "bd_shift starts at 1");
        assert!(!call(4, 1, 1, 32, false, &tab, &dst_tab), "bd_shift ends at 31");
        assert!(!call(4, 1, 1, 12, false, &tab[..32 * 32 - 1], &dst_tab), "short DCT table");
        assert!(!call(4, 1, 1, 12, true, &tab, &dst_tab[..4 * 32 - 1]), "short DST table");
        assert!(!call(8, 1, 1, 12, true, &tab, &dst_tab), "DST is 4x4 only");
        assert!(!call(16, 1, 1, 12, true, &tab, &dst_tab), "DST is 4x4 only");
        assert!(!call(32, 1, 1, 12, true, &tab, &dst_tab), "DST is 4x4 only");
        // A valid block still dispatches when a kernel is available.
        let ran = call(4, 1, 1, 12, false, &tab, &dst_tab);
        if use_kernel() {
            assert!(ran, "valid 4x4 block must dispatch");
        }
    }

    /// On aarch64, call every NEON twin directly as well as through its
    /// dispatcher, so the kernels are exercised even if `RH265_SCALAR_ITX`
    /// routes the public dispatchers to the scalar fallback. This also pins
    /// the full-`i32` coefficient path, the shift/clip scalar tail and the
    /// 8x8/4x4 straight-line formulas against their scalar twins.
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    #[test]
    fn neon_itx_kernels_match_scalar_directly() {
        let mut st = 0x9e37_79b9u32;
        let rnd = |s: &mut u32| {
            *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (*s >> 8) as i32
        };
        let coef = |s: &mut u32| {
            *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((*s >> 8) as i32 % 65536) - 32768
        };
        let mut tab = vec![0i16; 32 * 32];
        for v in &mut tab {
            *v = (rnd(&mut st) % 91) as i16;
        }
        let mut dst_tab = vec![0i16; 4 * 32];
        for k in 0..4 {
            for j in 0..4 {
                dst_tab[k * 32 + j] = DST4[k][j] as i16;
            }
        }

        // accum: every length, both accumulations, the i16 fast path and the
        // full-i32 fallback, with sentinel output slots.
        let mut checked = 0usize;
        for &len in &[4usize, 8, 16] {
            for &tstep in &[1usize, 4, 8] {
                for &(k0, kstep) in &[(0usize, 1usize), (1, 2)] {
                    for &nz in &[1usize, 2, 7, 16, 32] {
                        if nz > 32 / tstep {
                            continue;
                        }
                        for &s_in in &[1usize, 32, 35] {
                            let src: Vec<i32> = (0..32 * s_in + 8)
                                .map(|i| {
                                    let v = rnd(&mut st);
                                    if i % 5 == 0 {
                                        0
                                    } else if i % 2 == 0 {
                                        // Outside i16: exercises the i32 path.
                                        (v % 500_001) - 250_000
                                    } else {
                                        // Inside i16: exercises the widening path.
                                        ((v >> 8) % 65536) - 32768
                                    }
                                })
                                .collect();
                            let mut want = vec![0i32; len + 3];
                            let mut got = vec![0i32; len + 3];
                            want[len..].fill(0x1111_2222);
                            got[len..].fill(0x1111_2222);
                            accum_scalar(&mut want, &src, s_in, &tab, tstep, k0, kstep, nz, len);
                            // SAFETY: `want`/`got` hold len+3; the table is the
                            // full 32x32 and `reach`'s conditions hold for this
                            // sweep, with the LEN matching the const generic.
                            unsafe {
                                match len {
                                    4 => arm::accum_neon::<4>(got.as_mut_ptr(), src.as_ptr(), s_in, tab.as_ptr(), tstep, k0, kstep, nz),
                                    8 => arm::accum_neon::<8>(got.as_mut_ptr(), src.as_ptr(), s_in, tab.as_ptr(), tstep, k0, kstep, nz),
                                    _ => arm::accum_neon::<16>(got.as_mut_ptr(), src.as_ptr(), s_in, tab.as_ptr(), tstep, k0, kstep, nz),
                                }
                            }
                            assert_eq!(want, got, "direct accum len={len} tstep={tstep} k0={k0} kstep={kstep} nz={nz} s_in={s_in}");
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert!(checked > 50, "direct accum sweep collapsed to {checked}");

        // accum_butterfly: all three HALF sizes, both halves, wide coefficients.
        let mut checked = 0usize;
        for &n in &[8usize, 16, 32] {
            let tstep = 32 / n;
            for &nz in &[1usize, 3, n / 2, n] {
                let s_in = 35usize;
                let src: Vec<i32> = (0..32 * s_in + 8)
                    .map(|i| {
                        let v = rnd(&mut st);
                        if i % 5 == 0 {
                            0
                        } else if i % 2 == 0 {
                            (v % 500_001) - 250_000
                        } else {
                            ((v >> 8) % 65536) - 32768
                        }
                    })
                    .collect();
                let base: Vec<i32> = (0..n + 3).map(|i| if i < n { (rnd(&mut st) % 400_001) - 200_000 } else { 0x3333_4444 }).collect();
                let mut want = base.clone();
                let mut got = base;
                accum_butterfly_scalar(&mut want, &src, s_in, &tab, tstep, nz, n);
                // SAFETY: `got` holds n+3; the table is the full 32x32 and the
                // sweep keeps every reachable row inside it.
                unsafe {
                    match n {
                        8 => arm::accum_butterfly_neon::<4>(got.as_mut_ptr(), src.as_ptr(), s_in, tab.as_ptr(), tstep, nz),
                        16 => arm::accum_butterfly_neon::<8>(got.as_mut_ptr(), src.as_ptr(), s_in, tab.as_ptr(), tstep, nz),
                        _ => arm::accum_butterfly_neon::<16>(got.as_mut_ptr(), src.as_ptr(), s_in, tab.as_ptr(), tstep, nz),
                    }
                }
                assert_eq!(want, got, "direct butterfly n={n} tstep={tstep} nz={nz}");
                checked += 1;
            }
        }
        assert!(checked >= 12, "direct butterfly sweep collapsed to {checked}");

        // shift_clip: both CLIP arms over the vector body and every scalar
        // tail, with sentinels past `n`.
        for &n in &[1usize, 2, 3, 4, 5, 6, 7, 8, 9, 13, 15, 16, 17, 31, 32, 33] {
            for &shift in &[7u32, 10, 12] {
                let add = 1i32 << (shift - 1);
                let src: Vec<i32> = (0..n)
                    .map(|i| match i {
                        0 => i32::MAX / 2,
                        1 => i32::MIN / 2,
                        2 => COEFF_MAX << shift,
                        3 => (COEFF_MAX << shift) + add,
                        4 => COEFF_MIN << shift,
                        5 => (COEFF_MIN << shift) - add - 1,
                        _ => (rnd(&mut st) % (1 << 28)) - (1 << 27),
                    })
                    .collect();
                for &clip in &[false, true] {
                    let mut want = vec![0x5555_6666i32; n + 3];
                    let mut got = want.clone();
                    if clip {
                        shift_clip_scalar::<true>(&mut want, &src, n, shift, COEFF_MIN, COEFF_MAX);
                        // SAFETY: `got` holds n+3, `shift` is 7/10/12 and
                        // `src` holds the n values the kernel reads.
                        unsafe {
                            arm::shift_clip_neon::<true>(got.as_mut_ptr(), src.as_ptr(), n, shift, COEFF_MIN, COEFF_MAX);
                        }
                    } else {
                        shift_clip_scalar::<false>(&mut want, &src, n, shift, COEFF_MIN, COEFF_MAX);
                        // SAFETY: as above.
                        unsafe {
                            arm::shift_clip_neon::<false>(got.as_mut_ptr(), src.as_ptr(), n, shift, COEFF_MIN, COEFF_MAX);
                        }
                    }
                    assert_eq!(want, got, "direct shift_clip clip={clip} n={n} shift={shift}");
                }
            }
        }

        // 4x4 straight-line DCT and DST kernels.
        let mut tab4 = vec![0i16; 32 * 32];
        for k in 0..4 {
            for j in 0..4 {
                tab4[(8 * k) * 32 + j] = DCT4[k][j] as i16;
            }
        }
        for &dst in &[false, true] {
            for &bd in &[8u8, 10, 12] {
                let bd_shift = 20 - bd as u32;
                let d: Vec<i32> = (0..16).map(|_| coef(&mut st)).collect();
                let mut want = d.clone();
                let mut got = d;
                let mut tmp = vec![0i32; 64];
                idct_block_ref(&mut want, &mut tmp, 4, 4, 4, bd_shift, dst, &tab4, &dst_tab);
                // SAFETY: `got` holds 16 i32; bd_shift is in 1..=31.
                unsafe {
                    if dst {
                        arm::idct4_neon::<true>(got.as_mut_ptr(), bd_shift);
                    } else {
                        arm::idct4_neon::<false>(got.as_mut_ptr(), bd_shift);
                    }
                }
                assert_eq!(want, got, "direct idct4 dst={dst} bd={bd}");
            }
        }

        // 8x8 special kernel: the table rows the scalar reference reads are the
        // DCT8 rows the kernel uses.
        let mut tab8 = vec![0i16; 32 * 32];
        for k in 0..8 {
            for j in 0..8 {
                tab8[(4 * k) * 32 + j] = DCT8[k][j] as i16;
            }
        }
        for &(nz_w, nz_h) in &[(1usize, 1usize), (3, 5), (5, 3), (7, 8), (8, 7), (8, 8)] {
            for &bd in &[8u8, 10, 12] {
                let bd_shift = 20 - bd as u32;
                let d: Vec<i32> = (0..64).map(|_| coef(&mut st)).collect();
                let mut want = d.clone();
                let mut tmp = vec![0x7777_8888i32; 64];
                idct_block_ref(&mut want, &mut tmp, 8, nz_w, nz_h, bd_shift, false, &tab8, &dst_tab);
                let mut got = d;
                let mut scratch = vec![0x7777_8888i32; 64];
                // SAFETY: `got` and `scratch` each hold 64 i32; nz counts are in
                // 1..=8; the table is the 8x8 DCT8.
                unsafe {
                    arm::idct8_neon(got.as_mut_ptr(), scratch.as_mut_ptr(), nz_w, nz_h, bd_shift, &DCT8);
                }
                assert_eq!(want, got, "direct idct8 nz=({nz_w},{nz_h}) bd={bd}");
            }
        }

        // Generic 16/32 butterfly block kernels.
        for &n in &[16usize, 32] {
            let hs: &[usize] = if n == 16 { &[1, 3, 8, 16] } else { &[1, 5, 16, 32] };
            for &(nz_w, nz_h) in &[(1usize, hs[0]), (n / 3, hs[1]), (n / 2, hs[2]), (n, hs[3])] {
                for &bd in &[8u8, 10, 12] {
                    let bd_shift = 20 - bd as u32;
                    let d: Vec<i32> = (0..n * n).map(|_| coef(&mut st)).collect();
                    let mut want = d.clone();
                    let mut tmp = vec![0x5555_6666i32; 32 * 32];
                    idct_block_ref(&mut want, &mut tmp, n, nz_w, nz_h, bd_shift, false, &tab, &dst_tab);
                    let mut got = d;
                    let mut scratch = vec![0x5555_6666i32; 32 * 32];
                    // SAFETY: `got` and `scratch` each hold n*n i32; nz counts
                    // are in 1..=n; the tables are the full 32x32/4x32 ones.
                    unsafe {
                        if n == 16 {
                            arm::idct_block_neon::<16, false>(got.as_mut_ptr(), scratch.as_mut_ptr(), nz_w, nz_h, bd_shift, tab.as_ptr(), dst_tab.as_ptr());
                        } else {
                            arm::idct_block_neon::<32, false>(got.as_mut_ptr(), scratch.as_mut_ptr(), nz_w, nz_h, bd_shift, tab.as_ptr(), dst_tab.as_ptr());
                        }
                    }
                    assert_eq!(want, got, "direct idct_block n={n} nz=({nz_w},{nz_h}) bd={bd}");
                }
            }
        }
    }
}
