//! Mode decisions for one CTU: a rate-distortion search over the coding
//! quadtree, merge and searched motion, and intra modes.
//!
//! Every comparison is `distortion + lambda * bits`, where the bits come from
//! running the real syntax writers on a counting CABAC encoder with the live
//! context states. The chosen leaves are recorded in coding order and replayed
//! by the pass that writes the stream.

use super::super::residual_enc::scan_index;
use super::super::{mc_enc, rdoq};
use super::*;

/// Full rate-distortion trials per inter leaf (merge and searched motion).
const INTER_TRIALS: usize = 3;
/// The same in pictures nothing refers to.
const INTER_TRIALS_DISPOSABLE: usize = 2;
/// Search range around zero in quarter samples.
const MV_LIMIT: i32 = 1024;

/// Bits per sample that a skipped block's error must be worth before a motion
/// search, or a split, is tried. Stopping at every empty residual instead
/// loses 6 % and 1.5 %.
const SEARCH_WORTH: f64 = 1.5 / 64.0;
const SPLIT_WORTH: f64 = 20.0 / 64.0;

/// Bits per sample that a 16x16 block must cost, everything included, before
/// 8x8 blocks are tried. B pictures gain next to nothing from them.
const SMALL_WORTH: f64 = 20.0 / 64.0;
const SMALL_WORTH_B: f64 = 200.0 / 64.0;

/// Intra is tried in P and B pictures only when its best prediction costs at
/// most this much more than the inter one.
const INTRA_GATE: f64 = 1.2;
/// The same in pictures nothing refers to.
const INTRA_GATE_DISPOSABLE: f64 = 1.0;
/// Distance to that gate at which the four most likely intra modes end the
/// search for a better one.
const INTRA_FAR: f64 = 1.3;
/// Four 4x4 blocks are tried when the 8x8 intra block costs at most this much
/// more than the inter one.
const NXN_GATE: f64 = 1.1;

const DIRS: [[i32; 2]; 8] = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]];

/// `1 / norm` of each forward basis vector for transform sizes 4, 8, 16, 32.
fn inverse_norms(log2: usize) -> &'static [f32; 32] {
    static TABLE: std::sync::OnceLock<[[f32; 32]; 4]> = std::sync::OnceLock::new();
    &TABLE.get_or_init(|| {
        let mut t = [[0f32; 32]; 4];
        for (i, row) in t.iter_mut().enumerate() {
            let n = 4usize << i;
            for (k, v) in row.iter_mut().enumerate().take(n) {
                let basis = &DCT32[k * (32 / n)];
                let norm: i64 = (0..n).map(|j| i64::from(basis[j]) * i64::from(basis[j])).sum();
                *v = (1.0 / norm as f64) as f32;
            }
        }
        t
    })[log2 - 2]
}

/// Unscaled 2-D forward transform (`T r T^T`).
fn forward(res: &[i32], n: usize, kind: TransformKind, coef: &mut [i32]) {
    if kind == TransformKind::Dst {
        let mut tmp = [0i32; 16];
        for k in 0..4 {
            for x in 0..4 {
                tmp[k * 4 + x] = (0..4).map(|y| i32::from(DST4[k][y]) * res[y * 4 + x]).sum();
            }
        }
        for k in 0..4 {
            for l in 0..4 {
                coef[k * 4 + l] = (0..4).map(|x| tmp[k * 4 + x] * i32::from(DST4[l][x])).sum();
            }
        }
        return;
    }
    if (n == 8 && accel::fdct::fdct8(res, coef)) || (n == 16 && accel::fdct::fdct16(res, coef)) || (n == 32 && accel::fdct::fdct32(res, coef)) {
        return;
    }
    let mut tmp = [0i32; 1024];
    let mut col = [0i32; 32];
    let mut out = [0i32; 32];
    for x in 0..n {
        for y in 0..n {
            col[y] = res[y * n + x];
        }
        forward_dct_1d(&col[..n], &mut out[..n], n);
        for k in 0..n {
            tmp[k * n + x] = out[k];
        }
    }
    for k in 0..n {
        forward_dct_1d(&tmp[k * n..k * n + n], &mut coef[k * n..k * n + n], n);
    }
}

/// Sum of absolute Hadamard-transformed differences on the scale of a SAD.
fn satd(src: &[u16], stride: usize, pred: &[u16], n: usize, bit_depth: u8) -> u32 {
    if n == 4 {
        let mut d = [0i32; 16];
        for y in 0..4 {
            for x in 0..4 {
                d[y * 4 + x] = i32::from(src[y * stride + x]) - i32::from(pred[y * 4 + x]);
            }
        }
        return (satd4(&d) + 1) >> 1;
    }
    accel::pixel::satd8_u16(src, stride, pred, n, n, n, bit_depth)
}

/// Approximate bits of one motion vector difference.
fn mvd_bits(mv: [i32; 2], mvp: [i32; 2]) -> u32 {
    let one = |d: i32| if d == 0 { 1 } else { 2 * d.unsigned_abs().ilog2() + 3 };
    one(mv[0] - mvp[0]) + one(mv[1] - mvp[1])
}

fn uni(l: usize, r: u8, mv: [i32; 2]) -> MotionEnc {
    let mut m = MotionEnc {
        flags: 1 << l,
        mv: [[0, 0]; 2],
        ref_idx: [0, 0],
    };
    m.mv[l] = mv;
    m.ref_idx[l] = r;
    m
}

/// One transform block to code: where its samples sit and how they are scanned.
#[derive(Clone, Copy)]
struct TuSpec {
    n: usize,
    c: usize,
    kind: TransformKind,
    mode: u8,
    cbf_ctx: usize,
}

impl Pic<'_> {
    /// Encode one CTU: replay recorded leaves, or decide them first.
    pub(super) fn encode_ctu(&mut self, x0: usize, y0: usize) -> crate::Result<()> {
        self.ref_mask = [u8::MAX; 2];
        if x0 == 0 {
            self.me_hint = [[[0; 2]; 4]; 2];
        }
        if self.replay.is_some() {
            return self.replay_quadtree(x0, y0, CTU_LOG2, 0);
        }
        if self.cab.is_counting() {
            self.decide_quadtree(x0, y0, CTU_LOG2, 0);
            if !self.record {
                self.cache.clear();
            }
            return Ok(());
        }
        // Decide on a counting copy, then write the chosen leaves for real.
        let counter = CabacEncoder::counter(self.cab.ctx.clone());
        let writer = std::mem::replace(&mut self.cab, counter);
        let qpt = self.qpt;
        let start = self.cache.len();
        self.decide_quadtree(x0, y0, CTU_LOG2, 0);
        self.cab = writer;
        self.qpt = qpt;
        let leaves = self.cache.split_off(start);
        let mut idx = 0;
        self.write_quadtree(x0, y0, CTU_LOG2, 0, &leaves, &mut idx);
        if self.record {
            self.cache.extend(leaves);
        }
        Ok(())
    }

    /// Start a quantisation group and take over its QP.
    fn enter_group(&mut self, x: usize, y: usize, n: usize) {
        self.qpt.enter(x, y, n);
        let qp = self.qpt.target;
        if qp != self.quant_qp {
            self.quant_qp = qp;
            self.qp_dequant_y = qp + 6 * (i32::from(self.bd_y) - 8);
            if self.chroma {
                self.qp_dequant_c = chroma_qp(qp.clamp(0, 57), self.h.chroma_format_idc) + 6 * (i32::from(self.bd_c) - 8);
            }
            self.rd_lambda = enc_lambda(qp, self.bd_y);
            self.chroma_weight = chroma_weight(self.qp_dequant_y, self.qp_dequant_c);
        }
    }

    fn replay_quadtree(&mut self, x0: usize, y0: usize, log2cb: usize, depth: u8) -> crate::Result<()> {
        let Some(leaves) = self.replay else {
            return Err(crate::Error::invalid("encoder: replay without decisions"));
        };
        let mut idx = self.replay_idx;
        self.write_quadtree(x0, y0, log2cb, depth, leaves, &mut idx);
        self.replay_idx = idx;
        Ok(())
    }

    fn write_quadtree(&mut self, x0: usize, y0: usize, log2cb: usize, depth: u8, leaves: &[CachedLeaf], idx: &mut usize) {
        let size = 1usize << log2cb;
        let fits = x0 + size <= self.w && y0 + size <= self.hgt;
        let mut split = !fits;
        if fits && log2cb > MIN_CB_LOG2 {
            split = matches!(leaves[*idx], CachedLeaf::Split);
            *idx += usize::from(split);
            self.write_split_flag(x0, y0, depth, split);
        }
        if log2cb == 4 || (log2cb > 4 && !split) {
            self.enter_group(x0, y0, size);
        }
        if split {
            let half = size / 2;
            for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
                if x0 + dx < self.w && y0 + dy < self.hgt {
                    self.write_quadtree(x0 + dx, y0 + dy, log2cb - 1, depth + 1, leaves, idx);
                }
            }
        } else {
            self.emit_leaf(x0, y0, log2cb, depth, &leaves[*idx]);
            *idx += 1;
        }
    }

    fn write_split_flag(&mut self, x0: usize, y0: usize, depth: u8, split: bool) {
        let cond_l = x0 > 0 && self.depth4[(y0 >> 2) * self.w4 + ((x0 - 1) >> 2)] > depth;
        let cond_a = y0 > 0 && self.depth4[((y0 - 1) >> 2) * self.w4 + (x0 >> 2)] > depth;
        self.cab.bin(CTX_SPLIT_CU + usize::from(cond_l) + usize::from(cond_a), u8::from(split));
    }

    fn emit_leaf(&mut self, x: usize, y: usize, log2cb: usize, depth: u8, leaf: &CachedLeaf) {
        match leaf {
            CachedLeaf::Intra {
                luma_mode,
                luma_levels,
                luma_recon,
                chroma,
            } => self.emit_intra(x, y, log2cb, depth, *luma_mode, luma_levels, luma_recon, chroma.as_ref()),
            CachedLeaf::NxN(best) => self.emit_intra_nxn(x, y, log2cb, depth, best),
            CachedLeaf::Inter(ev) => self.emit_inter(x, y, log2cb, depth, ev),
            CachedLeaf::Split => debug_assert!(false, "split marker is not a leaf"),
        }
    }

    /// Bits spent by `f`, leaving the contexts as they were.
    fn count(&mut self, f: impl FnOnce(&mut Self)) -> f64 {
        let ctx = self.cab.ctx.clone();
        let coded = self.qpt.coded;
        let before = self.cab.bits;
        f(self);
        let bits = self.cab.bits - before;
        self.cab.ctx = ctx;
        self.qpt.coded = coded;
        self.cab.bits = before;
        bits as f64 / 32768.0
    }

    /// Bits of a leaf's complete syntax, without committing it.
    fn leaf_bits(&mut self, x: usize, y: usize, log2cb: usize, depth: u8, leaf: &CachedLeaf) -> f64 {
        self.dry = true;
        let bits = self.count(|p| p.emit_leaf(x, y, log2cb, depth, leaf));
        self.dry = false;
        bits
    }

    /// Decide the quadtree below one node. The chosen state is committed to
    /// the picture maps, reconstruction and contexts, its leaves are appended
    /// to `cache`, and its distortion and bits are returned.
    fn decide_quadtree(&mut self, x0: usize, y0: usize, log2cb: usize, depth: u8) -> (f64, f64) {
        let size = 1usize << log2cb;
        let half = size / 2;
        let quarters = [(0, 0), (half, 0), (0, half), (half, half)];
        if x0 + size > self.w || y0 + size > self.hgt {
            if log2cb == 4 {
                self.enter_group(x0, y0, size);
            }
            let mut sum = (0.0, 0.0);
            for (dx, dy) in quarters {
                if x0 + dx < self.w && y0 + dy < self.hgt {
                    let (d, b) = self.decide_quadtree(x0 + dx, y0 + dy, log2cb - 1, depth + 1);
                    sum = (sum.0 + d, sum.1 + b);
                }
            }
            return sum;
        }
        let before = self.qpt;
        if log2cb >= 4 {
            self.enter_group(x0, y0, size);
        }
        let lambda = self.lambda();
        let (leaf, leaf_cost, leaf_bits) = self.best_leaf(x0, y0, log2cb, depth);
        let mask = self.ref_mask;
        if let CachedLeaf::Inter(ev) = &leaf {
            self.ref_mask = [0, 1].map(|l| if ev.motion.flags & (1 << l) != 0 { 1 | (1 << ev.motion.ref_idx[l]) } else { 1 });
        }
        let leaf_dist = lambda.mul_add(-leaf_bits, leaf_cost);
        if log2cb == MIN_CB_LOG2 {
            self.emit_leaf(x0, y0, log2cb, depth, &leaf);
            self.cache.push(leaf);
            self.ref_mask = mask;
            return (leaf_dist, leaf_bits);
        }
        let flag = |p: &mut Self, split: bool| p.write_split_flag(x0, y0, depth, split);
        let whole_bits = leaf_bits + self.count(|p| flag(p, false));
        let whole = lambda.mul_add(whole_bits, leaf_dist);
        let skipped = matches!(&leaf, CachedLeaf::Inter(ev) if ev.skip && ev.merge_idx.is_some());
        let mark = self.cache.len();
        let ctx = self.cab.ctx.clone();
        let area = (size * size) as f64;
        let small_worth = if self.slice_kind == SliceKind::B { SMALL_WORTH_B } else { SMALL_WORTH };
        let settled = (skipped && leaf_dist <= lambda * SPLIT_WORTH * area) || (log2cb == 4 && whole <= lambda * small_worth * area);
        if !settled {
            let mut sum = (0.0, self.count(|p| flag(p, true)));
            flag(self, true);
            if log2cb > 4 {
                self.qpt = before;
            }
            self.cache.push(CachedLeaf::Split);
            for (dx, dy) in quarters {
                let (d, b) = self.decide_quadtree(x0 + dx, y0 + dy, log2cb - 1, depth + 1);
                sum = (sum.0 + d, sum.1 + b);
                if lambda.mul_add(sum.1, sum.0) >= whole {
                    break;
                }
            }
            self.ref_mask = mask;
            if lambda.mul_add(sum.1, sum.0) < whole {
                return sum;
            }
        }
        self.ref_mask = mask;
        self.cache.truncate(mark);
        self.cab.ctx = ctx;
        self.qpt = before;
        if log2cb >= 4 {
            self.enter_group(x0, y0, size);
        }
        flag(self, false);
        self.emit_leaf(x0, y0, log2cb, depth, &leaf);
        self.cache.push(leaf);
        (leaf_dist, whole_bits)
    }

    /// The best unsplit coding of one block, its cost and its bits.
    fn best_leaf(&mut self, x: usize, y: usize, log2cb: usize, depth: u8) -> (CachedLeaf, f64, f64) {
        let inter = if self.slice_kind == SliceKind::I { None } else { Some(self.best_inter(x, y, log2cb, depth)) };
        if let Some((ev, cost)) = inter {
            if ev.skip {
                let bits = ev.bits;
                return (CachedLeaf::Inter(ev), cost, bits);
            }
            let gate = (f64::from(self.inter_satd) * if self.disposable { INTRA_GATE_DISPOSABLE } else { INTRA_GATE }) as u32;
            return match self.best_intra(x, y, log2cb, depth, gate, cost) {
                Some(intra) if intra.1 < cost => intra,
                _ => {
                    let bits = ev.bits;
                    (CachedLeaf::Inter(ev), cost, bits)
                }
            };
        }
        self.best_intra(x, y, log2cb, depth, u32::MAX, f64::INFINITY).expect("an ungated intra search always finds a mode")
    }

    // ---- transform blocks ----

    /// Transform, quantise and reconstruct one block. Returns the distortion
    /// and the number of non-zero levels.
    fn code_tu(&self, residual: &[i32], pred: &[u16], tu: TuSpec, levels: &mut [i32], recon: &mut [u16]) -> (u64, usize) {
        match tu.n {
            4 => self.code_tu_sized::<16>(residual, pred, tu, levels, recon),
            8 => self.code_tu_sized::<64>(residual, pred, tu, levels, recon),
            16 => self.code_tu_sized::<256>(residual, pred, tu, levels, recon),
            _ => self.code_tu_sized::<1024>(residual, pred, tu, levels, recon),
        }
    }

    /// [`code_tu`](Self::code_tu) for a block of `NN` samples, so that small
    /// blocks do not clear buffers made for large ones.
    fn code_tu_sized<const NN: usize>(&self, residual: &[i32], pred: &[u16], tu: TuSpec, levels: &mut [i32], recon: &mut [u16]) -> (u64, usize) {
        let n = tu.n;
        let log2 = n.trailing_zeros() as usize;
        let (residual, pred) = (&residual[..NN], &pred[..NN]);
        let (levels, recon) = (&mut levels[..NN], &mut recon[..NN]);
        let (qp, bd) = if tu.c == 0 { (self.qp_dequant_y, self.bd_y) } else { (self.qp_dequant_c, self.bd_c) };
        let scale = i64::from(LEVEL_SCALE[qp.rem_euclid(6) as usize]) << (qp / 6);
        let mut coef = [0i32; NN];
        forward(residual, n, tu.kind, &mut coef);
        // One level is `scale / 64` in an orthonormal transform domain, so in
        // units of levels squared errors shrink by its square.
        let step = scale as f32 / 64.0;
        let mult = (1u64 << (log2 + 18)) as f32 / scale as f32;
        let mut q = [0f32; NN];
        let dst_norms;
        let norms: &[f32] = if tu.kind == TransformKind::Dst {
            dst_norms = [0usize, 1, 2, 3].map(|k| 1.0 / DST4[k].iter().map(|&v| f32::from(v) * f32::from(v)).sum::<f32>());
            &dst_norms
        } else {
            &inverse_norms(log2)[..n]
        };
        let mut most = [0f32; 4];
        for ((q, coef), norm) in q.chunks_exact_mut(n).zip(coef.chunks_exact(n)).zip(norms) {
            let row = mult * norm;
            for ((q, coef), norms) in q.chunks_exact_mut(4).zip(coef.chunks_exact(4)).zip(norms.chunks_exact(4)) {
                for l in 0..4 {
                    let v = coef[l].wrapping_abs() as f32 * row * norms[l];
                    q[l] = v;
                    most[l] = if v > most[l] { v } else { most[l] };
                }
            }
        }
        let (mut nz, mut w, mut h) = (0, 0, 0);
        if most.iter().any(|&v| v >= 0.5) {
            let scan = scan_index(log2, tu.c, tu.mode, self.h.chroma_format_idc);
            let weight = if tu.c == 0 { 1.0 } else { self.chroma_weight };
            let lambda = (self.lambda() / weight) as f32 / (step * step);
            let cbf = [0u8, 1].map(|b| super::super::cabac_enc::ENTROPY_BITS[usize::from((self.cab.ctx.0[tu.cbf_ctx] ^ b) & 127)] as f32 / 32768.0);
            (nz, w, h) = rdoq::quantise(&self.cab.ctx, &q, &coef, log2, tu.c, scan, lambda, cbf, levels);
        } else {
            levels.fill(0);
        }
        // Residuals have at most `bd + 1` bits, so nothing below wraps: a row of
        // 32 squares needs 29 bits at 12-bit depth.
        let mut sse = 0u64;
        if nz == 0 {
            recon.copy_from_slice(pred);
            for row in residual.chunks_exact(n) {
                sse += u64::from(row.iter().fold(0u32, |sum, &r| sum.wrapping_add(r.wrapping_mul(r) as u32)));
            }
            return (sse, 0);
        }
        let max = (1i32 << bd) - 1;
        coef.copy_from_slice(levels);
        itx::dequant(&mut coef, n, w, h, qp, bd, None);
        let mut tmp = [0i32; NN];
        itx::inverse_transform(&mut coef, &mut tmp, n, w, h, bd, tu.kind);
        for (((coef, residual), pred), recon) in coef.chunks_exact(n).zip(residual.chunks_exact(n)).zip(pred.chunks_exact(n)).zip(recon.chunks_exact_mut(n)) {
            let mut row = 0u32;
            for i in 0..n {
                let p = i32::from(pred[i]);
                let v = p.wrapping_add(coef[i]).clamp(0, max);
                recon[i] = v as u16;
                let d = residual[i].wrapping_add(p).wrapping_sub(v);
                row = row.wrapping_add(d.wrapping_mul(d) as u32);
            }
            sse += u64::from(row);
        }
        (sse, nz)
    }

    /// Distortion of a chroma block on the luma lambda's scale.
    fn weigh_chroma(&self, sse: u64) -> f64 {
        sse as f64 * self.chroma_weight
    }

    fn residual_of(&self, c: usize, x: usize, y: usize, n: usize, pred: &[u16], out: &mut [i32]) -> u64 {
        let src = &self.src[c];
        let mut sse = 0u64;
        for yy in 0..n {
            let s = &src.data[(y + yy) * src.stride + x..][..n];
            let p = &pred[yy * n..][..n];
            let o = &mut out[yy * n..][..n];
            let mut row = 0u32;
            for xx in 0..n {
                let d = i32::from(s[xx]) - i32::from(p[xx]);
                o[xx] = d;
                row = row.wrapping_add(d.wrapping_mul(d) as u32);
            }
            sse += u64::from(row);
        }
        sse
    }

    // ---- inter ----

    fn predict_luma(&self, x: usize, y: usize, n: usize, motion: &MotionEnc, out: &mut [u16]) {
        let r0 = (motion.flags & 1 != 0).then(|| &self.refs_l0[usize::from(motion.ref_idx[0])].planes);
        let r1 = (motion.flags & 2 != 0).then(|| &self.refs_l1[usize::from(motion.ref_idx[1])].planes);
        let weights = self.mc_weights();
        mc_enc::predict_luma_into([r0, r1], motion, weights.as_ref(), self.gx0 + x, self.gy0 + y, n, self.bd_y, out);
    }

    fn satd_motion(&self, x: usize, y: usize, n: usize, motion: &MotionEnc) -> u32 {
        self.satd_motion_limit(x, y, n, motion, u32::MAX)
    }

    /// SATD of a motion candidate, or any value of at least `limit` once it is
    /// known to reach that.
    fn satd_motion_limit(&self, x: usize, y: usize, n: usize, motion: &MotionEnc, limit: u32) -> u32 {
        match n {
            8 => self.satd_motion_sized::<64>(x, y, n, motion, limit),
            16 => self.satd_motion_sized::<256>(x, y, n, motion, limit),
            _ => self.satd_motion_sized::<1024>(x, y, n, motion, limit),
        }
    }

    fn satd_motion_sized<const NN: usize>(&self, x: usize, y: usize, n: usize, motion: &MotionEnc, limit: u32) -> u32 {
        let mut pred = [0u16; NN];
        self.predict_luma(x, y, n, motion, &mut pred);
        let src = &self.src[0];
        let src_block = &src.data[y * src.stride + x..];
        let mut total = 0;
        for yy in (0..n).step_by(8) {
            total += accel::pixel::satd8_u16(&src_block[yy * src.stride..], src.stride, &pred[yy * n..], n, n, 8, self.bd_y);
            if total >= limit {
                break;
            }
        }
        total
    }

    /// Search one reference: integer positions by SAD, then half and quarter
    /// positions by SATD, all including the cost of the vector itself.
    /// Returns `(cost, mv, vector bits)`.
    fn search_ref(&self, l: usize, r: u8, x: usize, y: usize, n: usize, starts: &[[i32; 2]], lambda_sad: f64) -> (u32, [i32; 2], u32) {
        let mvps = self.amvp_mvps(x, y, n, l, usize::from(r));
        let bits = |mv: [i32; 2]| mvd_bits(mv, mvps[0]).min(mvd_bits(mv, mvps[1]));
        let rate = |mv: [i32; 2]| (lambda_sad * f64::from(bits(mv))) as u32;
        let mut best = (u32::MAX, [0i32; 2]);
        let mut seen = [[i32::MAX; 2]; 16];
        let mut len = 0;
        for &s in mvps.iter().chain(&[[0, 0]]).chain(starts) {
            let mv = [((s[0] + 2) & !3).clamp(-MV_LIMIT, MV_LIMIT), ((s[1] + 2) & !3).clamp(-MV_LIMIT, MV_LIMIT)];
            if seen[..len].contains(&mv) {
                continue;
            }
            if len < seen.len() {
                seen[len] = mv;
                len += 1;
            }
            let rt = rate(mv);
            if rt >= best.0 {
                continue;
            }
            let c = self.luma_sad_single_limit(l, r, x, y, n, mv, best.0 - rt).saturating_add(rt);
            if c < best.0 {
                best = (c, mv);
            }
        }
        // Smaller blocks start from the vector of the block they are part of.
        let steps: &[i32] = if n < 32 { &[8, 4] } else { &[32, 16, 8, 4] };
        for &step in steps {
            for _ in 0..if step == 4 { 8 } else { 3 } {
                let centre = best.1;
                for d in DIRS {
                    let mv = [(centre[0] + d[0] * step).clamp(-MV_LIMIT, MV_LIMIT), (centre[1] + d[1] * step).clamp(-MV_LIMIT, MV_LIMIT)];
                    let rt = rate(mv);
                    if rt >= best.0 {
                        continue;
                    }
                    let c = self.luma_sad_single_limit(l, r, x, y, n, mv, best.0 - rt).saturating_add(rt);
                    if c < best.0 {
                        best = (c, mv);
                    }
                }
                if best.1 == centre {
                    break;
                }
            }
        }
        best.0 = self.satd_motion(x, y, n, &uni(l, r, best.1)) + rate(best.1);
        for step in [2, 1] {
            let centre = best.1;
            for (i, d) in DIRS.into_iter().enumerate() {
                if i >= 4 {
                    // Diagonals only next to an axis neighbour that won.
                    let moved = [best.1[0] - centre[0], best.1[1] - centre[1]];
                    if moved == [0, 0] || (moved[0] != 0 && moved[0] != d[0] * step) || (moved[0] == 0 && moved[1] != d[1] * step) {
                        continue;
                    }
                }
                let mv = [centre[0] + d[0] * step, centre[1] + d[1] * step];
                let rt = rate(mv);
                if rt >= best.0 {
                    continue;
                }
                let c = self.satd_motion_limit(x, y, n, &uni(l, r, mv), best.0 - rt) + rt;
                if c < best.0 {
                    best = (c, mv);
                }
            }
        }
        (best.0, best.1, bits(best.1))
    }

    fn best_inter(&mut self, x: usize, y: usize, log2cb: usize, depth: u8) -> (InterEval, f64) {
        let n = 1usize << log2cb;
        let lambda_sad = self.lambda().sqrt();
        let price = |bits: u32| (lambda_sad * f64::from(bits)) as u32;
        let (merge, merge_len) = self.merge_candidates(x, y, n);
        // (estimated cost, motion, merge index)
        let mut cands: Vec<(u32, MotionEnc, Option<usize>)> = Vec::with_capacity(12);
        for i in 0..merge_len {
            if merge[..i].iter().any(|m| same_motion(m, &merge[i])) {
                continue;
            }
            let c = self.satd_motion(x, y, n, &merge[i]) + price(1 + i as u32);
            cands.push((c, merge[i], Some(i)));
        }
        let mut preds = PredSet::empty();
        // When the best merge candidate leaves nothing worth coding, a motion
        // search has little left to gain.
        let (_, motion, merge_idx) = cands.iter().copied().min_by_key(|c| c.0).unwrap_or((0, merge[0], Some(0)));
        let (ev, cost, empty) = self.rd_inter(x, y, log2cb, depth, motion, merge_idx, &mut preds);
        if empty && cost <= self.lambda() * SEARCH_WORTH * (n * n) as f64 {
            self.inter_satd = 0;
            return (ev, cost);
        }
        let mut best = (ev, cost);
        let mut uni_best = [(u32::MAX, 0u8, [0i32; 2], 0u32); 2];
        let lists = if self.slice_kind == SliceKind::B { 2 } else { 1 };
        for l in 0..lists {
            let refs = if l == 0 { self.refs_l0.len() } else { self.refs_l1.len() };
            for r in 0..refs {
                if r > 0 && self.disposable {
                    continue;
                }
                if r > 0 && self.ref_mask[l] & (1 << r) == 0 && !merge[..merge_len].iter().any(|m| m.flags & (1 << l) != 0 && usize::from(m.ref_idx[l]) == r) {
                    continue;
                }
                let mut starts = [[0i32; 2]; 7];
                let mut count = 0;
                for m in &merge[..merge_len] {
                    if m.flags & (1 << l) != 0 && usize::from(m.ref_idx[l]) == r {
                        starts[count] = m.mv[l];
                        count += 1;
                    }
                }
                starts[count] = self.me_hint[l][r];
                count += 1;
                if r > 0 {
                    starts[count] = uni_best[l].2;
                    count += 1;
                }
                let (c, mv, bits) = self.search_ref(l, r as u8, x, y, n, &starts[..count], lambda_sad);
                self.me_hint[l][r] = mv;
                let bits = bits + 3 + if refs > 1 { 1 + r as u32 } else { 0 };
                let c = c + price(3 + if refs > 1 { 1 + r as u32 } else { 0 });
                if c < uni_best[l].0 {
                    uni_best[l] = (c, r as u8, mv, bits);
                }
            }
            cands.push((uni_best[l].0, uni(l, uni_best[l].1, uni_best[l].2), None));
        }
        if lists == 2 {
            let mut m = MotionEnc {
                flags: 3,
                mv: [uni_best[0].2, uni_best[1].2],
                ref_idx: [uni_best[0].1, uni_best[1].1],
            };
            let rate = price(uni_best[0].3 + uni_best[1].3);
            let mut c = self.satd_motion(x, y, n, &m) + rate;
            // One round of joint refinement when bi-prediction is in play.
            if c < uni_best[0].0.min(uni_best[1].0) {
                for l in [1usize, 0] {
                    let centre = m.mv[l];
                    for d in &DIRS[..4] {
                        let mut t = m;
                        t.mv[l] = [centre[0] + d[0], centre[1] + d[1]];
                        let ct = self.satd_motion_limit(x, y, n, &t, c - rate) + rate;
                        if ct < c {
                            c = ct;
                            m = t;
                        }
                    }
                }
            }
            cands.push((c, m, None));
        }
        cands.sort_by_key(|c| c.0);
        let floor = cands[0].0;
        let trials = if self.disposable { INTER_TRIALS_DISPOSABLE } else { INTER_TRIALS };
        self.inter_satd = floor;
        for (i, &(c, motion, merge_idx)) in cands.iter().take(trials).enumerate() {
            if i > 0 && f64::from(c) > f64::from(floor) * 1.25 {
                break;
            }
            if merge_idx.is_none() && merge[..merge_len].iter().any(|m| same_motion(m, &motion)) {
                continue;
            }
            if best.0.merge_idx.is_some() && best.0.merge_idx == merge_idx {
                continue;
            }
            let (ev, cost, _) = self.rd_inter(x, y, log2cb, depth, motion, merge_idx, &mut preds);
            if cost < best.1 {
                best = (ev, cost);
            }
        }
        best
    }

    /// Full trial of one motion candidate, with and without a residual.
    /// Returns the better one, its cost, and whether nothing survived
    /// quantisation.
    #[allow(clippy::too_many_arguments)]
    fn rd_inter(&mut self, x: usize, y: usize, log2cb: usize, depth: u8, motion: MotionEnc, merge_idx: Option<usize>, preds: &mut PredSet) -> (InterEval, f64, bool) {
        let n = 1usize << log2cb;
        let lambda = self.lambda();
        self.motion_predict_into(x, y, n, &motion, preds);
        let mut residual = [0i32; 1024];
        let mut ev = InterEval {
            motion,
            merge_idx,
            ..InterEval::empty()
        };
        ev.luma_levels.resize(n * n, 0);
        ev.luma_recon.resize(n * n, 0);
        let pred_sse = self.residual_of(0, x, y, n, &preds.luma, &mut residual);
        let tu = TuSpec {
            n,
            c: 0,
            kind: TransformKind::Dct,
            mode: 1,
            cbf_ctx: CTX_CBF_LUMA + 1,
        };
        let (sse, mut nz) = self.code_tu(&residual, &preds.luma, tu, &mut ev.luma_levels, &mut ev.luma_recon);
        let (mut plain, mut coded) = (pred_sse as f64, sse as f64);
        if self.chroma {
            for (ci, list) in [&preds.cb, &preds.cr].into_iter().enumerate() {
                let mut blocks = Vec::with_capacity(list.len());
                for (bx, by, bn, pred) in list {
                    let (bx, by, bn) = (*bx, *by, *bn);
                    let p = self.residual_of(ci + 1, bx, by, bn, pred, &mut residual);
                    let mut blk = ChromaBlock {
                        x: bx,
                        y: by,
                        n: bn,
                        levels: vec![0; bn * bn],
                        recon: vec![0; bn * bn],
                    };
                    let tu = TuSpec {
                        n: bn,
                        c: ci + 1,
                        kind: TransformKind::Dct,
                        mode: 0,
                        cbf_ctx: CTX_CBF_CHROMA,
                    };
                    let (s, z) = self.code_tu(&residual, pred, tu, &mut blk.levels, &mut blk.recon);
                    nz += z;
                    plain += self.weigh_chroma(p);
                    coded += self.weigh_chroma(s);
                    blocks.push(blk);
                }
                ev.chroma.push(blocks);
            }
        }
        let mut none = InterEval {
            motion,
            merge_idx,
            skip: true,
            ..InterEval::empty()
        };
        none.bits = self.inter_bits(x, y, log2cb, depth, &none);
        let none_cost = lambda.mul_add(none.bits, plain);
        if nz > 0 {
            ev.bits = self.inter_bits(x, y, log2cb, depth, &ev);
            let cost = lambda.mul_add(ev.bits, coded);
            if cost < none_cost {
                ev.cost = cost;
                return (ev, cost, false);
            }
        }
        none.cost = none_cost;
        none.luma_recon = preds.luma.clone();
        if self.chroma {
            for list in [&preds.cb, &preds.cr] {
                none.chroma.push(
                    list.iter()
                        .map(|(bx, by, bn, pred)| ChromaBlock {
                            x: *bx,
                            y: *by,
                            n: *bn,
                            levels: vec![0; bn * bn],
                            recon: pred.clone(),
                        })
                        .collect(),
                );
            }
        }
        (none, none_cost, nz == 0)
    }

    fn inter_bits(&mut self, x: usize, y: usize, log2cb: usize, depth: u8, ev: &InterEval) -> f64 {
        self.dry = true;
        let bits = self.count(|p| p.emit_inter(x, y, log2cb, depth, ev));
        self.dry = false;
        bits
    }

    // ---- intra ----

    /// Best intra coding of one block, or `None` when even its best prediction
    /// costs more than `gate` in transformed differences, or it cannot cost
    /// less than `beat`.
    fn best_intra(&mut self, x: usize, y: usize, log2cb: usize, depth: u8, gate: u32, beat: f64) -> Option<(CachedLeaf, f64, f64)> {
        let n = 1usize << log2cb;
        let lambda = self.lambda();
        let mut refs = RefSamples::new();
        let (luma_mode, luma_levels, luma_recon, sse) = self.choose_luma(x, y, n, TransformKind::Dct, &mut refs, gate)?;
        if sse as f64 > beat {
            return None;
        }
        let chroma = self.choose_chroma(x, y, n, luma_mode, &mut refs);
        let dist = sse as f64 + chroma.as_ref().map_or(0.0, |c| self.weigh_chroma(c.sse));
        let leaf = CachedLeaf::Intra {
            luma_mode,
            luma_levels,
            luma_recon,
            chroma,
        };
        let bits = self.leaf_bits(x, y, log2cb, depth, &leaf);
        let cost = lambda.mul_add(bits, dist);
        if log2cb == MIN_CB_LOG2 && self.h.chroma_format_idc <= 1 && cost < beat * NXN_GATE {
            let (nxn, dist) = self.choose_intra_nxn(x, y, &mut refs);
            let nxn = CachedLeaf::NxN(nxn);
            let nxn_bits = self.leaf_bits(x, y, log2cb, depth, &nxn);
            let nxn_cost = lambda.mul_add(nxn_bits, dist);
            if nxn_cost < cost {
                return Some((nxn, nxn_cost, nxn_bits));
            }
        }
        Some((leaf, cost, bits))
    }

    /// Best luma mode of one prediction block: all modes by SATD plus mode
    /// bits, then full trials of the most promising ones.
    fn choose_luma(&self, x: usize, y: usize, n: usize, kind: TransformKind, refs: &mut RefSamples, gate: u32) -> Option<(u8, Vec<i32>, Vec<u16>, u64)> {
        let avail = self.ref_avail(x, y, n, n, self.zs(x, y));
        let src = &self.src[0];
        let lambda = self.lambda();
        let lambda_sad = lambda.sqrt();
        let mpm = self.mpm_candidates(x, y);
        let mode_bits = |mode: u8| match mpm.iter().position(|&m| m == mode) {
            Some(i) => 1.5 + i.min(1) as f64,
            None => 6.0,
        };
        Self::gather_refs(&self.recon[0], x, y, n, self.bd_y, avail, refs);
        // `intra::predict` smooths the reference samples in place, so each
        // trial starts from the untouched ones.
        let (left, top, corner) = (refs.left, refs.top, refs.corner);
        let mut pred = [0u16; 1024];
        let pred = &mut pred[..n * n];
        let mut predict = |mode: u8, pred: &mut [u16]| {
            refs.left[..2 * n].copy_from_slice(&left[..2 * n]);
            refs.top[..2 * n].copy_from_slice(&top[..2 * n]);
            refs.corner = corner;
            let _ = intra::predict(refs, n, mode, 0, self.bd_y, true, pred, n, false);
        };
        let mut ranked: Vec<(f64, u8)> = Vec::with_capacity(35);
        let mut rank = |mode: u8, ranked: &mut Vec<(f64, u8)>, pred: &mut [u16]| {
            if ranked.iter().any(|r| r.1 == mode) {
                return;
            }
            predict(mode, pred);
            let d = satd(&src.data[y * src.stride + x..], src.stride, pred, n, self.bd_y);
            ranked.push((lambda_sad.mul_add(mode_bits(mode), f64::from(d)), mode));
        };
        if gate != u32::MAX {
            for mode in [0u8, 1, 10, 26] {
                rank(mode, &mut ranked, pred);
            }
            if ranked.iter().all(|r| r.0 > INTRA_FAR * f64::from(gate)) {
                return None;
            }
        }
        for mode in [0u8, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34] {
            rank(mode, &mut ranked, pred);
        }
        for m in mpm {
            rank(m, &mut ranked, pred);
        }
        if ranked.iter().all(|r| r.0 > 1.3 * f64::from(gate)) {
            return None;
        }
        for step in [2i32, 1] {
            ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
            let centres = [ranked[0].1, ranked[1].1];
            for c in centres {
                if c < 2 {
                    continue;
                }
                for m in [i32::from(c) - step, i32::from(c) + step] {
                    if (2..=34).contains(&m) {
                        rank(m as u8, &mut ranked, pred);
                    }
                }
            }
        }
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        if ranked[0].0 > f64::from(gate) {
            return None;
        }
        let trials = if self.slice_kind == SliceKind::I { 3 } else { 2 };
        let mut best: Option<LumaBest> = None;
        let mut residual = [0i32; 1024];
        for &(est, mode) in ranked.iter().take(trials) {
            if est > ranked[0].0 * 1.2 {
                break;
            }
            predict(mode, pred);
            let _ = self.residual_of(0, x, y, n, pred, &mut residual);
            let mut levels = vec![0i32; n * n];
            let mut recon = vec![0u16; n * n];
            let tu = TuSpec {
                n,
                c: 0,
                kind,
                mode,
                cbf_ctx: CTX_CBF_LUMA + usize::from(n > 4),
            };
            let (sse, nz) = self.code_tu(&residual, pred, tu, &mut levels, &mut recon);
            let bits = mode_bits(mode) + self.tu_bits(&levels, tu, nz);
            let cost = lambda.mul_add(bits, sse as f64);
            if best.as_ref().is_none_or(|b| cost < b.0) {
                best = Some((cost, mode, levels, recon, sse));
            }
        }
        best.map(|(_, mode, levels, recon, sse)| (mode, levels, recon, sse))
    }

    /// Bits of one block's coded-block flag and residual.
    fn tu_bits(&self, levels: &[i32], tu: TuSpec, nz: usize) -> f64 {
        let mut cab = CabacEncoder::counter(self.cab.ctx.clone());
        cab.bin(tu.cbf_ctx, u8::from(nz > 0));
        if nz > 0 {
            encode_residual_block(&mut cab, levels, tu.n.trailing_zeros() as usize, tu.c, tu.mode, self.h.chroma_format_idc);
        }
        cab.bits as f64 / 32768.0
    }

    /// Choose the chroma prediction mode and code its blocks.
    fn choose_chroma(&mut self, x: usize, y: usize, n_luma: usize, luma: u8, refs: &mut RefSamples) -> Option<ChromaChoice> {
        if !self.chroma {
            return None;
        }
        let (sx, sy, subs) = self.chroma_geo(n_luma);
        let nc = n_luma >> sx;
        let xb = x >> sx;
        let lambda = self.lambda();
        let fmt = self.h.chroma_format_idc;
        // 4:2:2 applies Table 8-3 to the derived chroma mode before both
        // prediction and residual scan.
        let effective = |icpm: u8| {
            let raw = Self::chroma_effective(luma, icpm);
            if fmt == 2 {
                INTRA_MODE_422[raw as usize]
            } else {
                raw
            }
        };
        let mut pred_buf = [0u16; 1024];
        let pred = &mut pred_buf[..nc * nc];
        let mut residual = [0i32; 1024];
        let mut ranked = [(0u32, 0u8); 5];
        for (icpm, slot) in ranked.iter_mut().enumerate() {
            let mut cost = if icpm == 4 { 0 } else { (2.0 * lambda.sqrt()) as u32 };
            for c in 1..3usize {
                for sub in 0..subs {
                    let yc = (y >> sy) + sub * nc;
                    self.chroma_predict(&self.recon[c], xb, yc, nc, effective(icpm as u8), refs, pred);
                    let sp = &self.src[c];
                    cost += satd(&sp.data[yc * sp.stride + xb..], sp.stride, pred, nc, self.bd_c);
                }
            }
            *slot = (cost, icpm as u8);
        }
        ranked.sort_unstable();
        let mut best: Option<(f64, ChromaChoice)> = None;
        for &(_, icpm) in ranked.iter().take(2) {
            let mode = effective(icpm);
            let mut sse = 0u64;
            let mut bits = if icpm == 4 { 0.5 } else { 3.5 };
            let mut comps: Vec<Vec<ChromaBlock>> = Vec::with_capacity(2);
            for c in 1..3usize {
                let mut blocks: Vec<ChromaBlock> = Vec::with_capacity(subs);
                let mut upper: Option<Vec<u16>> = None;
                for sub in 0..subs {
                    let yc = (y >> sy) + sub * nc;
                    self.chroma_predict(&self.recon[c], xb, yc, nc, mode, refs, pred);
                    let _ = self.residual_of(c, xb, yc, nc, pred, &mut residual);
                    let mut blk = ChromaBlock {
                        x: xb,
                        y: yc,
                        n: nc,
                        levels: vec![0; nc * nc],
                        recon: vec![0; nc * nc],
                    };
                    let tu = TuSpec {
                        n: nc,
                        c,
                        kind: TransformKind::Dct,
                        mode,
                        cbf_ctx: CTX_CBF_CHROMA,
                    };
                    let (s, nz) = self.code_tu(&residual, pred, tu, &mut blk.levels, &mut blk.recon);
                    sse += s;
                    bits += self.tu_bits(&blk.levels, tu, nz);
                    if subs == 2 && sub == 0 {
                        // The lower 4:2:2 block predicts from the upper one:
                        // stage it, and put the plane back after the trial.
                        let pl = &mut self.recon[c];
                        let mut old = Vec::with_capacity(nc * nc);
                        for yy in 0..nc {
                            let row = &mut pl.data[(yc + yy) * pl.stride + xb..][..nc];
                            old.extend_from_slice(row);
                            row.copy_from_slice(&blk.recon[yy * nc..][..nc]);
                        }
                        upper = Some(old);
                    }
                    blocks.push(blk);
                }
                if let Some(old) = upper {
                    let pl = &mut self.recon[c];
                    for yy in 0..nc {
                        pl.data[((y >> sy) + yy) * pl.stride + xb..][..nc].copy_from_slice(&old[yy * nc..][..nc]);
                    }
                }
                comps.push(blocks);
            }
            let cost = lambda.mul_add(bits, self.weigh_chroma(sse));
            if best.as_ref().is_none_or(|b| cost < b.0) {
                best = Some((cost, ChromaChoice { icpm, mode, comps, sse }));
            }
        }
        best.map(|b| b.1)
    }

    /// Four 4x4 luma blocks with their own modes, and one chroma mode.
    /// Returns the candidate and its distortion.
    fn choose_intra_nxn(&mut self, x: usize, y: usize, refs: &mut RefSamples) -> (NxNBest, f64) {
        let w4 = self.w4;
        let mut old_recon = [0u16; 64];
        let mut old_modes = [0u8; 4];
        for yy in 0..8 {
            let pl = &self.recon[0];
            old_recon[yy * 8..][..8].copy_from_slice(&pl.data[(y + yy) * pl.stride + x..][..8]);
        }
        let mut out = NxNBest {
            modes: [0; 4],
            mpm: [[0; 3]; 4],
            mpm_idx: [None; 4],
            luma_levels: Vec::with_capacity(4),
            luma_recon: Vec::with_capacity(4),
            chroma: None,
        };
        let mut sse = 0u64;
        for p in 0..4usize {
            let (xp, yp) = (x + (p & 1) * 4, y + (p >> 1) * 4);
            let cell = (yp >> 2) * w4 + (xp >> 2);
            old_modes[p] = self.mode4[cell];
            let mpm = self.mpm_candidates(xp, yp);
            let (mode, levels, recon, s) = self.choose_luma(xp, yp, 4, TransformKind::Dst, refs, u32::MAX).expect("an ungated search always finds a mode");
            sse += s;
            let pl = &mut self.recon[0];
            for yy in 0..4 {
                pl.data[(yp + yy) * pl.stride + xp..][..4].copy_from_slice(&recon[yy * 4..][..4]);
            }
            self.mode4[cell] = mode;
            out.modes[p] = mode;
            out.mpm[p] = mpm;
            out.mpm_idx[p] = mpm.iter().position(|&m| m == mode).map(|i| i as u8);
            out.luma_levels.push(levels);
            out.luma_recon.push(recon);
        }
        // Put the footprint back: the candidate is only written if it wins.
        for yy in 0..8 {
            let pl = &mut self.recon[0];
            pl.data[(y + yy) * pl.stride + x..][..8].copy_from_slice(&old_recon[yy * 8..][..8]);
        }
        for (p, &m) in old_modes.iter().enumerate() {
            self.mode4[((y >> 2) + (p >> 1)) * w4 + (x >> 2) + (p & 1)] = m;
        }
        out.chroma = self.choose_chroma(x, y, 8, out.modes[0], refs);
        let dist = sse as f64 + out.chroma.as_ref().map_or(0.0, |c| self.weigh_chroma(c.sse));
        (out, dist)
    }
}
