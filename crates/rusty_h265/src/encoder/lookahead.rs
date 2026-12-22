//! Per-block quantiser choice for one GOP.
//!
//! A block that later pictures are predicted from is worth more bits than one
//! that is seen once. The analysis estimates, on half-size pictures, how much
//! of every 16x16 block each planned picture will take from its references,
//! then walks the GOP backwards in coding order accumulating how much later
//! content depends on each block. The more depends on it, the finer it is
//! quantised.

// Fused multiply-add is a library call on baseline x86-64.
#![allow(clippy::suboptimal_flops)]

use super::{EncoderHeaders, FramePlan};
use rusty_h265_accel as accel;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// QP lowered per doubling of the content that depends on a block. Measured
/// optimum on ten clips; 1.2 and 2 are both worse.
const DEPENDENCE: f32 = 1.5;

/// QP raised per doubling of a block's variance relative to its picture. Error
/// is least visible in busy blocks: 0 gives the best PSNR, 0.4 costs 0.4 % of
/// it and gains 10 % in SSIM.
const ACTIVITY: f32 = 0.4;

/// Block size in half-size samples; 16 luma samples.
const B: usize = 8;

/// A half-size luma picture, edge-extended to whole blocks.
struct Half {
    data: Vec<u16>,
    w: usize,
    h: usize,
}

impl Half {
    fn new(h: &EncoderHeaders, yuv: &[u8]) -> Self {
        let wide = h.bit_depth_luma > 8;
        let at = |x: usize, y: usize| {
            let i = y.min(h.height - 1) * h.width + x.min(h.width - 1);
            if wide {
                u32::from(u16::from_le_bytes([yuv[2 * i], yuv[2 * i + 1]]))
            } else {
                u32::from(yuv[i])
            }
        };
        let (w, hgt) = (h.coded_width.div_ceil(16) * B, h.coded_height.div_ceil(16) * B);
        let mut data = Vec::with_capacity(w * hgt);
        for y in 0..hgt {
            for x in 0..w {
                let sum = at(2 * x, 2 * y) + at(2 * x + 1, 2 * y) + at(2 * x, 2 * y + 1) + at(2 * x + 1, 2 * y + 1);
                data.push(((sum + 2) >> 2) as u16);
            }
        }
        Self { data, w, h: hgt }
    }

    /// The block at `(x, y)` in half samples of this picture, edges extended.
    fn fetch(&self, x: i32, y: i32, out: &mut [u16; B * B]) {
        let (fx, fy) = (x & 1, y & 1);
        let (x, y) = (x >> 1, y >> 1);
        let (w, h) = (self.w as i32, self.h as i32);
        if x >= 0 && y >= 0 && x + 8 < w && y + 8 < h {
            for (r, row) in out.chunks_exact_mut(B).enumerate() {
                let a = &self.data[(y as usize + r) * self.w + x as usize..][..B + 1];
                let b = &self.data[(y as usize + r + fy as usize) * self.w + x as usize..][..B + 1];
                for i in 0..B {
                    let (i2, sum) = (i + fx as usize, u32::from(a[i]) + u32::from(b[i]));
                    row[i] = ((sum + u32::from(a[i2]) + u32::from(b[i2]) + 2) >> 2) as u16;
                }
            }
            return;
        }
        let at = |x: i32, y: i32| u32::from(self.data[y.clamp(0, h - 1) as usize * self.w + x.clamp(0, w - 1) as usize]);
        for r in 0..B as i32 {
            for c in 0..B as i32 {
                let sum = at(x + c, y + r) + at(x + c + fx, y + r) + at(x + c, y + r + fy) + at(x + c + fx, y + r + fy);
                out[(r * B as i32 + c) as usize] = ((sum + 2) >> 2) as u16;
            }
        }
    }
}

/// What one block takes from one reference.
#[derive(Clone, Copy, Default)]
struct Link {
    /// Display index of the reference.
    from: usize,
    /// Vector in half samples of the half-size picture.
    mv: [i32; 2],
    weight: f32,
}

#[derive(Clone, Copy, Default)]
struct Block {
    intra: f32,
    /// Share of the block's content that comes from its references.
    share: f32,
    links: [Link; 2],
    /// log2 of the block's variance.
    activity: f32,
}

fn intra_cost(p: &Half, x: usize, y: usize, depth: u8) -> u32 {
    let src = &p.data[y * p.w + x..];
    let mut pred = [0u16; B * B];
    let mid = 1u16 << (depth - 1);
    let left: [u16; B] = std::array::from_fn(|i| {
        if x > 0 {
            p.data[(y + i) * p.w + x - 1]
        } else if y > 0 {
            p.data[(y - 1) * p.w + x]
        } else {
            mid
        }
    });
    let top: [u16; B] = std::array::from_fn(|i| if y > 0 { p.data[(y - 1) * p.w + x + i] } else { left[0] });
    let mut best = u32::MAX;
    let mut consider = |pred: &[u16; B * B]| best = best.min(accel::pixel::satd8_u16(src, p.w, pred, B, B, B, depth));
    let dc = (left.iter().chain(&top).map(|&v| u32::from(v)).sum::<u32>() + 8) >> 4;
    pred.fill(dc as u16);
    consider(&pred);
    for (i, v) in pred.iter_mut().enumerate() {
        *v = top[i % B];
    }
    consider(&pred);
    for (i, v) in pred.iter_mut().enumerate() {
        *v = left[i / B];
    }
    consider(&pred);
    for (i, v) in pred.iter_mut().enumerate() {
        let (r, c) = (i / B, i % B);
        let hor = (B - 1 - c) as u32 * u32::from(left[r]) + (c + 1) as u32 * u32::from(top[B - 1]);
        let ver = (B - 1 - r) as u32 * u32::from(top[c]) + (r + 1) as u32 * u32::from(left[B - 1]);
        *v = ((hor + ver + 8) >> 4) as u16;
    }
    consider(&pred);
    best
}

/// Cost, vector and prediction of a match.
type Match = (u32, [i32; 2], [u16; B * B]);

/// Best match of one block: whole samples by SAD, half samples by SATD.
fn search(cur: &Half, r: &Half, x: usize, y: usize, starts: &[[i32; 2]], depth: u8) -> Match {
    let src = &cur.data[y * cur.w + x..];
    let (px, py) = (2 * x as i32, 2 * y as i32);
    let mut buf = [0u16; B * B];
    let mut best = (u32::MAX, [0i32; 2]);
    let unit = 1u32 << (depth - 8);
    let rate = |mv: [i32; 2]| 2 * unit * ((mv[0].unsigned_abs() + 1).ilog2() + (mv[1].unsigned_abs() + 1).ilog2());
    let mut sad = |mv: [i32; 2], best: &mut (u32, [i32; 2])| {
        r.fetch(px + mv[0], py + mv[1], &mut buf);
        let c = accel::pixel::sad_u16(src, cur.w, &buf, B, B, B) + rate(mv);
        if c < best.0 {
            *best = (c, mv);
        }
    };
    for &s in std::iter::once(&[0, 0]).chain(starts) {
        let s = [s[0] & !1, s[1] & !1];
        sad(s, &mut best);
    }
    for step in [16, 8, 4, 2] {
        for _ in 0..if step == 2 { 6 } else { 2 } {
            let c = best.1;
            for d in [[1, 0], [-1, 0], [0, 1], [0, -1]] {
                let mv = [c[0] + d[0] * step, c[1] + d[1] * step];
                if mv[0].abs() <= 128 && mv[1].abs() <= 128 {
                    sad(mv, &mut best);
                }
            }
            if best.1 == c {
                break;
            }
        }
    }
    let centre = best.1;
    let mut out = [0u16; B * B];
    let mut best = u32::MAX;
    let mut mv = centre;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let t = [centre[0] + dx, centre[1] + dy];
            r.fetch(px + t[0], py + t[1], &mut buf);
            let c = accel::pixel::satd8_u16(src, cur.w, &buf, B, B, B, depth) + rate(t);
            if c < best {
                best = c;
                mv = t;
                out = buf;
            }
        }
    }
    (best, mv, out)
}

fn analyse(halves: &[Half], job: &FramePlan, depth: u8) -> Vec<Block> {
    let cur = &halves[job.display];
    let (bw, bh) = (cur.w / B, cur.h / B);
    let unit = 1u32 << (depth - 8);
    let mut out = vec![Block::default(); bw * bh];
    let mut field = [vec![[0i32; 2]; bw * bh], vec![[0i32; 2]; bw * bh]];
    for by in 0..bh {
        for bx in 0..bw {
            let (x, y, i) = (bx * B, by * B, by * bw + bx);
            let rows = cur.data[y * cur.w..].chunks(cur.w).take(B).map(|r| &r[x..x + B]);
            let (mut sum, mut sq) = (0u64, 0u64);
            for &v in rows.flatten() {
                sum += u64::from(v);
                sq += u64::from(v) * u64::from(v);
            }
            let var = (sq - sum * sum / 64) as f32 / (unit * unit) as f32;
            let intra = intra_cost(cur, x, y, depth) + 8 * unit;
            let mut block = Block {
                intra: intra as f32,
                activity: (var + 1.0).log2(),
                ..Block::default()
            };
            let mut found: [Option<Match>; 2] = [None, None];
            for (l, list) in [&job.l0, &job.l1].into_iter().enumerate() {
                let Some(&d) = list.first() else { continue };
                let mut starts = [[0i32; 2]; 3];
                if bx > 0 {
                    starts[0] = field[l][i - 1];
                }
                if by > 0 {
                    starts[1] = field[l][i - bw];
                    if bx + 1 < bw {
                        starts[2] = field[l][i - bw + 1];
                    }
                }
                let hit = search(cur, &halves[d], x, y, &starts, depth);
                field[l][i] = hit.1;
                found[l] = Some(hit);
            }
            let mut inter = u32::MAX;
            let link = |l: usize, mv: [i32; 2], weight: f32| Link {
                from: if l == 0 { job.l0[0] } else { job.l1[0] },
                mv,
                weight,
            };
            for (l, hit) in found.iter().enumerate() {
                if let Some((c, mv, _)) = hit {
                    if *c < inter {
                        inter = *c;
                        block.links = [link(l, *mv, 1.0), Link::default()];
                    }
                }
            }
            if let [Some(a), Some(b)] = &found {
                let mut avg = [0u16; B * B];
                for (o, (p, q)) in avg.iter_mut().zip(a.2.iter().zip(&b.2)) {
                    *o = (p + q + 1) >> 1;
                }
                let c = accel::pixel::satd8_u16(&cur.data[y * cur.w + x..], cur.w, &avg, B, B, B, depth) + 2 * unit;
                if c < inter {
                    inter = c;
                    block.links = [link(0, a.1, 0.5), link(1, b.1, 0.5)];
                }
            }
            if inter < intra {
                block.share = 1.0 - inter as f32 / intra as f32;
            }
            out[i] = block;
        }
    }
    out
}

/// QP offsets of every 16x16 block of every frame, indexed by display order
/// then raster position.
pub(super) fn qp_offsets(h: &EncoderHeaders, frames: &[&[u8]], jobs: &[FramePlan]) -> Vec<Vec<f32>> {
    let threads = h.threads.max(1) as usize;
    let halves = parallel(threads, frames.len(), |i| Half::new(h, frames[i]));
    let blocks = parallel(threads, jobs.len(), |i| analyse(&halves, &jobs[i], h.bit_depth_luma));
    let (bw, bh) = (halves[0].w / B, halves[0].h / B);
    let mut depends = vec![vec![0f32; bw * bh]; frames.len()];
    let mut out = vec![Vec::new(); frames.len()];
    for (job, blocks) in jobs.iter().zip(&blocks).rev() {
        let mine = std::mem::take(&mut depends[job.display]);
        let mean = blocks.iter().map(|b| b.activity).sum::<f32>() / blocks.len() as f32;
        out[job.display] = blocks
            .iter()
            .zip(&mine)
            .map(|(b, d)| ACTIVITY * (b.activity - mean) - DEPENDENCE * ((b.intra + d) / b.intra).log2())
            .collect();
        for (i, (b, d)) in blocks.iter().zip(&mine).enumerate() {
            let amount = (b.intra + d) * b.share;
            for l in &b.links {
                if l.weight == 0.0 || amount <= 0.0 {
                    continue;
                }
                // The matched area straddles up to four blocks.
                let x = ((i % bw) * 2 * B) as i32 + l.mv[0];
                let y = ((i / bw) * 2 * B) as i32 + l.mv[1];
                let (cx, cy) = (x.div_euclid(16), y.div_euclid(16));
                let (fx, fy) = (x.rem_euclid(16) as f32 / 16.0, y.rem_euclid(16) as f32 / 16.0);
                for (dx, dy, part) in [(0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)] {
                    let (px, py) = (cx + dx, cy + dy);
                    if px >= 0 && py >= 0 && (px as usize) < bw && (py as usize) < bh {
                        depends[l.from][py as usize * bw + px as usize] += amount * l.weight * part;
                    }
                }
            }
        }
    }
    out
}

/// `f(0..n)` on up to `threads` workers, results in order.
fn parallel<T: Send>(threads: usize, n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let done = Mutex::new(Vec::with_capacity(n));
    let work = || loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            break;
        }
        let v = f(i);
        done.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push((i, v));
    };
    std::thread::scope(|scope| {
        for _ in 1..threads.min(n) {
            scope.spawn(work);
        }
        work();
    });
    let mut all = done.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
    all.sort_unstable_by_key(|v| v.0);
    all.into_iter().map(|v| v.1).collect()
}
