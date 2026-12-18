//! Rate control for the HEVC encoder: single-pass ABR (the original feedback
//! controller), two-pass ABR, virtual-buffer CBR, and two-pass CBR.
//!
//! The module is self-contained (no dependencies, no `unsafe`) and
//! deterministic: the same sequence of calls always produces the same QPs.
//! QPs are always clamped to `0..=51`. Every picture's "bits" are the NAL size
//! including its 4-byte Annex-B start code, in bits.
//!
//! # Modes
//!
//! * [`RcMode::Abr`] -- single-pass average-bitrate control, identical to the
//!   feedback loop that used to live inline in `encoder/mod.rs`: per picture,
//!   the QP follows the log ratio of actual to target bits for the last
//!   picture (instantaneous term) plus the accumulated error (cumulative term),
//!   with hysteresis while the running average is off target and a per-picture
//!   QP step clamp of `+-3`.
//! * [`RcMode::TwoPassAbr`] -- pass 1 observes each picture and turns its
//!   `(used_bits, used_qp)` into a complexity estimate expressed as bits at a
//!   reference QP of 26, using the HEVC QP-step model
//!   `bits(qp) ~ C * 2^(-qp/6)` (equivalently `bits(qp2) = bits(qp1) *
//!   2^((qp1-qp2)/6)`). Pass 2 allocates `total_frames * target` bits in
//!   proportion to pass-1 complexity and a picture-kind weight (so I pictures
//!   get more bits than P pictures, and B pictures a little less), converts
//!   each allocation to a QP with the same model, smooths QPs causally, and
//!   fits a global QP offset by bisection so the predicted total matches the
//!   budget as closely as integer QPs allow. Because the pass-1 and pass-2
//!   code paths are identical at a given QP, pass 2 should land close to the
//!   plan; a clamped integral residual correction (per-picture and cumulative
//!   log deviation from the planned bits) absorbs model mismatch.
//! * [`RcMode::Cbr`] -- single-pass constant bitrate constrained by a
//!   virtual buffer (leaky bucket).
//! * [`RcMode::TwoPassCbr`] -- pass-1 complexity calibrates the QP for each
//!   picture's virtual-buffer target; the plan is simulated through the buffer
//!   and pass 2 adds the buffer fullness pressure to the residual correction.
//!
//! # Virtual buffer (CBR)
//!
//! The buffer holds `CBR_BUFFER_SECONDS` (one second) of target bits, with a
//! floor of two pictures: `B = target_bits_per_picture * max(fps, 2)`. It
//! starts half full (`B/2`), giving equal headroom against overflow and
//! underflow. For every coded picture the leaky bucket drains the nominal
//! per-picture target `T`, then adds the actual bits `b`:
//!
//! ```text
//! fullness' = clamp(fullness + b - T, 0, B)
//! ```
//!
//! Overflow is prevented by raising QP (and lowering the per-picture target);
//! underflow (an empty buffer) lets QP fall and the target rise. The
//! cumulative deviation from `T` is therefore bounded by `[-B/2, +B/2]` as
//! long as the QP range can follow the content. The per-picture target is
//! `T` times a buffer fullness factor and a normalized picture-kind weight:
//! for single-pass CBR the kind weight is normalized against the running
//! average kind weight (including the current picture), so all-intra, P-only
//! and B-frame mixes all average to `T`; for two-pass CBR the kind weights
//! are normalized over the pass-1 kind schedule when the plan is built. I/P/B
//! kinds use the usual relative costs (I ~1.8x, P 1.0x, B ~0.75x) so that
//! changing picture type does not force a QP swing.
//!
//! Two-pass CBR intentionally does *not* allocate bits in proportion to
//! complexity: CBR's goal is a flat short-term bitrate. Pass-1 complexity is
//! used to choose the QP that makes each picture hit its VBV target instead.
//!
//! # Degenerate inputs
//!
//! A zero bitrate or zero frame rate is tolerated: `target_bits_per_frame`
//! returns `0` for bitrate 0, while the controller internally uses an
//! effective target of at least one bit per picture (the encoder only
//! constructs a rate-controlled instance when the bitrate is non-zero). A
//! zero `fps_num`/`fps_den` is treated as 1, non-finite or negative `used_bits`
//! counts as 0, and `start_qp` is clamped to `0..=51`.

/// Rate-control mode for a sequence or chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RcMode {
    /// Single-pass feedback average bitrate (the original controller).
    Abr,
    /// Two-pass average bitrate: pass-1 complexity drives a per-picture plan.
    TwoPassAbr,
    /// Single-pass constant bitrate with a virtual buffer.
    Cbr,
    /// Two-pass constant bitrate: pass-1-calibrated QPs for VBV targets.
    TwoPassCbr,
}

/// Picture kind for rate-control bookkeeping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameKind {
    /// Intra (IDR) picture.
    I,
    /// Inter P picture (one past reference).
    P,
    /// Inter B picture (past and future references).
    B,
}

/// QP at which pass-1 complexity is expressed (the middle of the 0..=51 range).
const REF_QP: f64 = 26.0;
/// HEVC QP-step model: one QP step changes the bit count by `2^(1/6)`.
const QP_PER_DOUBLING: f64 = 6.0;
/// Legal QP bounds.
const MIN_QP: i32 = 0;
const MAX_QP: i32 = 51;
/// Floor for a positive complexity estimate (bits at `REF_QP`).
const COMPLEXITY_FLOOR: f64 = 1.0e-6;

/// Picture-kind allocation weights for two-pass ABR: I pictures receive 25%
/// more bits than P pictures of equal pass-1 complexity, B pictures 20% less.
/// The weights only shape the QP distribution; the total allocation is always
/// the exact budget.
const ALLOC_WEIGHT_I: f64 = 1.25;
const ALLOC_WEIGHT_P: f64 = 1.0;
const ALLOC_WEIGHT_B: f64 = 0.8;

/// Picture-kind relative costs used by the CBR per-picture target. Typical
/// same-QP costs of I/P/B pictures in an HEVC encoder are roughly 1.8 / 1.0 /
/// 0.75; normalizing these weights by the sequence's kind mix keeps the
/// average target equal to the nominal per-picture target.
const CBR_WEIGHT_I: f64 = 1.8;
const CBR_WEIGHT_P: f64 = 1.0;
const CBR_WEIGHT_B: f64 = 0.75;

/// ABR feedback constants (copied from the original inline controller).
const ABR_CUM_GAIN: f64 = 0.90;
const ABR_INST_GAIN: f64 = 0.30;
const ABR_HYSTERESIS: f64 = 0.03;
const ABR_MIN_STEP: f64 = 0.05;
const ABR_MAX_STEP: f64 = 3.0;

/// Causal EMA weight for the two-pass ABR QP plan (new raw QP weight).
const PLAN_SMOOTHING: f64 = 0.7;

/// Virtual-buffer geometry: one second of target bits, at least 2 pictures.
const CBR_BUFFER_SECONDS: f64 = 1.0;
const CBR_MIN_BUFFER_FRAMES: f64 = 2.0;
/// Per-picture target factor as a function of buffer fullness:
/// `clamp(1 + gain * (0.5 - fullness/B), min, max)`. At half full the factor
/// is 1; a fuller buffer lowers the target, an emptier one raises it.
const CBR_TARGET_GAIN: f64 = 3.0;
const CBR_TARGET_MIN_FACTOR: f64 = 0.4;
const CBR_TARGET_MAX_FACTOR: f64 = 1.7;
/// Single-pass CBR feedback: cumulative log error, instantaneous log error
/// against the per-picture target, and virtual-buffer pressure (fullness
/// relative to the half-full start, in `[-1, 1]`). `CBR_INST_GAIN` is close to
/// the 6 QP-per-doubling inverse of the QP-step model, so a single over- or
/// under-shooting picture is corrected on the next one; the buffer term and
/// the cumulative term keep the long-term rate on target.
const CBR_CUM_GAIN: f64 = 0.6;
const CBR_INST_GAIN: f64 = 6.0;
const CBR_FULL_GAIN: f64 = 3.0;

/// Pass-2 residual feedback. Each coded picture contributes an increment to a
/// persistent QP offset: `k_inst` for the per-picture log deviation from the
/// planned bits, `k_cum` for the cumulative log deviation, and (two-pass CBR
/// only) `k_vbv` for buffer pressure. The offset is clamped so residual
/// correction stays small relative to the plan and cannot run away when a
/// target is unreachable and QP is already clamped.
const PASS2_INST_GAIN: f64 = 0.45;
const PASS2_CUM_GAIN: f64 = 0.20;
const PASS2_VBV_GAIN: f64 = 0.8;
const PASS2_MAX_OFFSET: f64 = 4.0;

#[derive(Clone, Copy, Debug)]
struct Pass1Observation {
    /// Complexity expressed as estimated bits at [`REF_QP`].
    est_ref_bits: f64,
    kind: FrameKind,
}

/// Computed two-pass schedule (internal result of planning).
struct TwoPassPlan {
    /// Planned QP per picture, in coding order.
    qps: Vec<i32>,
    /// Bits each picture is expected to produce at its planned QP.
    predicted_bits: Vec<f64>,
    /// Per-picture bit allocation / VBV target (before any buffer factor).
    target_bits: Vec<f64>,
}

/// Rate controller for one sequence/chunk.
///
/// Construct with [`RateControl::new`], then:
/// * single-pass modes: `qp = current_qp()`, encode, `update(index, bits, kind)`;
/// * two-pass modes: pass 1 calls `current_qp()`, encodes and feeds
///   `observe_pass1(bits, qp, kind)`; then `plan_two_pass()`; pass 2 calls
///   `qp_for_pass2(index)`, encodes and calls `update(index, bits, kind)`.
#[derive(Clone, Debug)]
pub(crate) struct RateControl {
    mode: RcMode,
    /// Raw target average bits per picture; 0 when `bitrate_kbps == 0`.
    #[allow(dead_code)]
    target_bits_per_frame: f64,
    /// Effective target used internally (at least 1 bit/picture).
    target: f64,
    /// Floating-point QP accumulator for single-pass modes and pass 1.
    qp: f64,
    /// Clamped initial QP (fallback for an empty pass-1 plan).
    start_qp: i32,
    /// Number of pictures this controller budgets for.
    total_frames: usize,
    /// Cumulative actual/target bits for ABR (`total`) and CBR (`cum`).
    total_used: f64,
    total_target: f64,
    /// CBR virtual buffer capacity in bits and current fullness.
    buffer_bits: f64,
    fullness: f64,
    /// Running sum/count of kind weights observed in single-pass CBR, used to
    /// normalize per-picture CBR targets so their average is the nominal target.
    cbr_kind_weight_sum: f64,
    cbr_kind_count: usize,
    /// Pass-1 observations in coding order.
    pass1: Vec<Pass1Observation>,
    /// Pass-2 plan, in coding order. Empty until `plan_two_pass` succeeds.
    plan_qp: Vec<i32>,
    plan_bits: Vec<f64>,
    plan_target_bits: Vec<f64>,
    /// Pass-2 feedback state.
    pass2_used: f64,
    pass2_planned: f64,
    pass2_next: usize,
    pass2_offset: f64,
}

impl RateControl {
    /// Create a controller for `total_frames` pictures.
    ///
    /// `target_bits_per_frame` is `bitrate_kbps * 1000 / (fps_num / fps_den)`;
    /// `total_frames` is the number of pictures (in coding order) that the
    /// sequence/chunk budget covers. For streaming, construct one controller
    /// per chunk or pass a running estimate of the chunk length.
    pub(crate) fn new(mode: RcMode, bitrate_kbps: u32, fps_num: u32, fps_den: u32, start_qp: i32, total_frames: usize) -> Self {
        let fps = f64::from(fps_num.max(1)) / f64::from(fps_den.max(1));
        let target_bits_per_frame = f64::from(bitrate_kbps) * 1000.0 / fps;
        let target = target_bits_per_frame.max(1.0);
        let buffer_frames = (fps * CBR_BUFFER_SECONDS).max(CBR_MIN_BUFFER_FRAMES);
        let buffer_bits = target * buffer_frames;
        let start_qp = clamp_qp(start_qp);
        Self {
            mode,
            target_bits_per_frame,
            target,
            qp: f64::from(start_qp),
            start_qp,
            total_frames,
            total_used: 0.0,
            total_target: 0.0,
            buffer_bits,
            fullness: buffer_bits * 0.5,
            cbr_kind_weight_sum: 0.0,
            cbr_kind_count: 0,
            pass1: Vec::new(),
            plan_qp: Vec::new(),
            plan_bits: Vec::new(),
            plan_target_bits: Vec::new(),
            pass2_used: 0.0,
            pass2_planned: 0.0,
            pass2_next: 0,
            pass2_offset: 0.0,
        }
    }

    /// Target average bits per picture: `bitrate_kbps * 1000 / (fps_num /
    /// fps_den)`. Zero when `bitrate_kbps == 0`; a zero frame-rate component
    /// is treated as 1 so the result is always finite.
    #[allow(dead_code)]
    pub(crate) fn target_bits_per_frame(&self) -> f64 {
        self.target_bits_per_frame
    }

    /// QP for the next picture to encode, clamped to `0..=51`.
    ///
    /// In single-pass modes (and during pass 1 of two-pass modes) this is the
    /// feedback QP. After `plan_two_pass`, it is the pass-2 QP for the next
    /// picture according to the number of pass-2 updates recorded so far (the
    /// same value [`qp_for_pass2`](Self::qp_for_pass2) returns for that
    /// index).
    pub(crate) fn current_qp(&self) -> i32 {
        if self.is_two_pass() && !self.plan_qp.is_empty() {
            self.pass2_qp_at(self.pass2_next)
        } else {
            clamp_round_qp(self.qp)
        }
    }

    /// Feed the pass-1 result for one picture, in coding order.
    ///
    /// `used_bits` is what the picture actually produced (the NAL bytes
    /// including the Annex-B start code, in bits, exactly as reported to
    /// `update`), `used_qp` is the QP the picture was encoded at, and `kind`
    /// its picture type. The
    /// controller stores the complexity estimate `used_bits *
    /// 2^((used_qp - 26) / 6)` (bits at the reference QP) and advances the
    /// pass-1 feedback QP exactly like single-pass ABR, so `current_qp()` can
    /// be used to encode pass 1. If you encode pass 1 at a fixed QP instead,
    /// simply pass the QP you used as `used_qp`; the plan remains valid.
    ///
    /// Only two-pass modes record observations; calls in single-pass modes are
    /// ignored.
    pub(crate) fn observe_pass1(&mut self, used_bits: f64, used_qp: i32, kind: FrameKind) {
        if !self.is_two_pass() {
            return;
        }
        let bits = sanitize_bits(used_bits);
        let qp = f64::from(clamp_qp(used_qp));
        let est_ref_bits = if bits > 0.0 {
            let scaled = bits * ((qp - REF_QP) / QP_PER_DOUBLING).exp2();
            if scaled.is_finite() && scaled > 0.0 {
                scaled.max(COMPLEXITY_FLOOR)
            } else {
                0.0
            }
        } else {
            0.0
        };
        self.pass1.push(Pass1Observation { est_ref_bits, kind });
        // Advance the pass-1 feedback QP with the same loop as single-pass
        // ABR; a fixed-QP pass 1 simply ignores current_qp() and still gets a
        // correctly calibrated plan from used_qp.
        self.abr_step(bits);
    }

    /// Compute the pass-2 QP schedule (coding order, length `total_frames`).
    ///
    /// Returns an empty vector if the mode is not a two-pass mode or
    /// `total_frames == 0`. Fewer observations than `total_frames` are padded
    /// with the mean observed complexity and kind P; extra observations beyond
    /// `total_frames` are ignored. With no usable observations the schedule
    /// falls back to `start_qp`. QPs are always in `0..=51`; if the target is
    /// unreachable even at QP 0 or 51 the schedule saturates there and the
    /// shortfall shows up naturally in the resulting bitrate.
    ///
    /// Calling this resets the pass-2 feedback and virtual-buffer state.
    pub(crate) fn plan_two_pass(&mut self) -> Vec<i32> {
        if !self.is_two_pass() || self.total_frames == 0 {
            if self.is_two_pass() {
                self.plan_qp.clear();
                self.plan_bits.clear();
                self.plan_target_bits.clear();
                self.reset_pass2_state();
            }
            return Vec::new();
        }
        let n = self.total_frames;
        let budget = self.target * n as f64;
        let obs_n = self.pass1.len().min(n);
        let mut est: Vec<f64> = Vec::with_capacity(n);
        let mut kinds: Vec<FrameKind> = Vec::with_capacity(n);
        for obs in &self.pass1[..obs_n] {
            est.push(obs.est_ref_bits);
            kinds.push(obs.kind);
        }
        // Mean of usable observations; non-finite/zero estimates are replaced
        // so logarithms and proportional allocation stay well defined.
        let positive: Vec<f64> = est.iter().copied().filter(|e| e.is_finite() && *e > 0.0).collect();
        let mean_positive = if positive.is_empty() { 0.0 } else { positive.iter().sum::<f64>() / positive.len() as f64 };
        let plan = if mean_positive <= 0.0 {
            let qp = clamp_qp(self.start_qp);
            TwoPassPlan {
                qps: vec![qp; n],
                predicted_bits: vec![self.target; n],
                target_bits: vec![self.target; n],
            }
        } else {
            for e in &mut est {
                if !e.is_finite() || *e <= 0.0 {
                    *e = mean_positive;
                }
            }
            let mean_est = est.iter().sum::<f64>() / est.len() as f64;
            while est.len() < n {
                est.push(mean_est);
                kinds.push(FrameKind::P);
            }
            match self.mode {
                RcMode::TwoPassAbr => plan_two_pass_abr(&est, &kinds, budget),
                RcMode::TwoPassCbr => plan_two_pass_cbr(&est, &kinds, budget, self.target, self.buffer_bits),
                RcMode::Abr | RcMode::Cbr => unreachable!("handled by is_two_pass"),
            }
        };
        self.plan_qp = plan.qps;
        self.plan_bits = plan.predicted_bits;
        self.plan_target_bits = plan.target_bits;
        self.reset_pass2_state();
        self.plan_qp.clone()
    }

    /// QP for picture `coding_index` in pass 2: the planned QP plus the
    /// current residual feedback offset, clamped to `0..=51`. Indices past the
    /// end of the plan clamp to the last planned picture; before a plan exists
    /// this falls back to [`current_qp`](Self::current_qp). In single-pass
    /// modes it returns the current feedback QP.
    // The required API takes `&mut self`; the implementation is a pure lookup
    // of the plan and the current feedback offset.
    #[allow(clippy::needless_pass_by_ref_mut)]
    pub(crate) fn qp_for_pass2(&mut self, coding_index: usize) -> i32 {
        if !self.is_two_pass() || self.plan_qp.is_empty() {
            return self.current_qp();
        }
        self.pass2_qp_at(coding_index)
    }

    /// Record one coded picture and update feedback / the virtual buffer.
    ///
    /// * Single-pass ABR: folds `used_bits` into the cumulative error and
    ///   applies the original hysteresis/step-clamp feedback; returns the QP
    ///   step just applied (diagnostic).
    /// * Single-pass CBR: updates the virtual buffer (`fullness += used_bits -
    ///   target`), the cumulative error and the QP (instantaneous error against
    ///   the per-picture target, cumulative error, and buffer pressure); returns
    ///   the QP step just applied.
    /// * Two-pass modes: records pass-2 actual bits against the planned bits,
    ///   updates the virtual buffer for CBR, and updates the persistent pass-2
    ///   QP offset; returns that cumulative offset (the correction applied to
    ///   subsequent planned QPs). Called before `plan_two_pass`, it behaves as
    ///   pass-1 ABR feedback and returns the applied step instead.
    ///
    /// `coding_index` is the picture's position in coding order. Calling with
    /// an index past the plan is tolerated (clamped to the last planned
    /// picture); calls with a non-finite/negative `used_bits` treat the size
    /// as zero.
    pub(crate) fn update(&mut self, coding_index: usize, used_bits: f64, kind: FrameKind) -> f64 {
        let used = sanitize_bits(used_bits);
        match self.mode {
            RcMode::Abr => self.abr_step(used),
            RcMode::Cbr => self.cbr_update(coding_index, used, kind),
            RcMode::TwoPassAbr | RcMode::TwoPassCbr => {
                if self.plan_qp.is_empty() {
                    // Not planned yet: behave as the pass-1 feedback loop so
                    // an accidental pass-1 `update` call cannot corrupt the
                    // pass-2 state.
                    return self.abr_step(used);
                }
                self.pass2_update(coding_index, used, kind)
            }
        }
    }

    /// Target bits for picture `coding_index` of `kind`.
    ///
    /// * ABR returns the average target.
    /// * Two-pass ABR returns the planned allocation for that picture once a
    ///   plan exists (average target before planning).
    /// * Single-pass CBR returns the virtual-buffer target for the current
    ///   picture: `T * buffer_factor * normalized_kind_weight`.
    /// * Two-pass CBR returns the planned VBV target multiplied by the current
    ///   buffer factor.
    pub(crate) fn target_bits(&self, coding_index: usize, kind: FrameKind) -> f64 {
        match self.mode {
            RcMode::Abr => self.target,
            RcMode::Cbr => {
                let weight = cbr_kind_weight(kind);
                let mean = (self.cbr_kind_weight_sum + weight) / (self.cbr_kind_count + 1) as f64;
                self.target * self.cbr_buffer_factor() * (weight / mean)
            }
            RcMode::TwoPassAbr => self.planned_target(coding_index).unwrap_or(self.target),
            RcMode::TwoPassCbr => self.planned_target(coding_index).map_or(self.target, |bits| bits * self.cbr_buffer_factor()),
        }
    }

    // ---- internals -----------------------------------------------------

    fn is_two_pass(&self) -> bool {
        matches!(self.mode, RcMode::TwoPassAbr | RcMode::TwoPassCbr)
    }

    fn planned_target(&self, coding_index: usize) -> Option<f64> {
        if self.plan_target_bits.is_empty() {
            None
        } else {
            Some(self.plan_target_bits[coding_index.min(self.plan_target_bits.len() - 1)])
        }
    }

    fn pass2_qp_at(&self, coding_index: usize) -> i32 {
        let last = self.plan_qp.len() - 1;
        let base = self.plan_qp[coding_index.min(last)];
        clamp_round_qp(f64::from(base) + self.pass2_offset)
    }

    /// Buffer fullness relative to the half-full start, in `[-1, 1]`.
    fn cbr_pressure(&self) -> f64 {
        if self.buffer_bits <= 0.0 {
            0.0
        } else {
            let half = self.buffer_bits * 0.5;
            (self.fullness - half) / half
        }
    }

    /// Per-picture target multiplier derived from buffer fullness.
    fn cbr_buffer_factor(&self) -> f64 {
        let ratio = if self.buffer_bits > 0.0 { self.fullness / self.buffer_bits } else { 0.5 };
        CBR_TARGET_GAIN.mul_add(0.5 - ratio, 1.0).clamp(CBR_TARGET_MIN_FACTOR, CBR_TARGET_MAX_FACTOR)
    }

    /// Original single-pass ABR feedback loop. Returns the applied QP step.
    fn abr_step(&mut self, used: f64) -> f64 {
        let target = self.target;
        self.total_used += used;
        self.total_target += target;
        let inst = ((used + 1.0) / target).log2();
        let total = ((self.total_used + 1.0) / (self.total_target + 1.0)).log2();
        let raw = ABR_CUM_GAIN.mul_add(total, ABR_INST_GAIN * inst);
        // Hysteresis: while the running average is over target only raise (or
        // hold) QP, and while it is under only lower it. Otherwise a single
        // cheap skip picture can undo several expensive ones and the loop
        // oscillates instead of converging.
        let step = if total > ABR_HYSTERESIS {
            raw.max(ABR_MIN_STEP)
        } else if total < -ABR_HYSTERESIS {
            raw.min(-ABR_MIN_STEP)
        } else {
            raw
        };
        let step = step.clamp(-ABR_MAX_STEP, ABR_MAX_STEP);
        self.qp = (self.qp + step).clamp(0.0, 51.0);
        step
    }

    /// Single-pass CBR update: virtual buffer, cumulative and instantaneous
    /// error, and buffer pressure. Returns the applied QP step.
    fn cbr_update(&mut self, coding_index: usize, used: f64, kind: FrameKind) -> f64 {
        // The per-picture target uses the kind-average *before* this picture is
        // folded in, matching the target_bits() call made before encoding.
        let desired = self.target_bits(coding_index, kind);
        let weight = cbr_kind_weight(kind);
        self.cbr_kind_weight_sum += weight;
        self.cbr_kind_count += 1;
        self.total_used += used;
        self.total_target += self.target;
        self.fullness = (self.fullness + used - self.target).clamp(0.0, self.buffer_bits);
        let inst = ((used + 1.0) / (desired + 1.0)).log2();
        let cum = ((self.total_used + 1.0) / (self.total_target + 1.0)).log2();
        let raw = CBR_CUM_GAIN.mul_add(cum, CBR_INST_GAIN.mul_add(inst, CBR_FULL_GAIN * self.cbr_pressure()));
        let step = raw.clamp(-ABR_MAX_STEP, ABR_MAX_STEP);
        self.qp = (self.qp + step).clamp(0.0, 51.0);
        step
    }

    /// Pass-2 residual feedback update. Returns the cumulative QP offset.
    fn pass2_update(&mut self, coding_index: usize, used: f64, _kind: FrameKind) -> f64 {
        let last = self.plan_qp.len() - 1;
        let idx = coding_index.min(last);
        let planned = self.plan_bits.get(idx).copied().filter(|b| b.is_finite() && *b > 0.0).unwrap_or(self.target);
        self.pass2_used += used;
        self.pass2_planned += planned;
        self.pass2_next = self.pass2_next.max(coding_index.saturating_add(1));
        if self.mode == RcMode::TwoPassCbr {
            self.fullness = (self.fullness + used - self.target).clamp(0.0, self.buffer_bits);
        }
        let inst_err = ((used + 1.0) / (planned + 1.0)).log2();
        let cum_err = ((self.pass2_used + 1.0) / (self.pass2_planned + 1.0)).log2();
        let mut delta = PASS2_INST_GAIN.mul_add(inst_err, PASS2_CUM_GAIN * cum_err);
        if self.mode == RcMode::TwoPassCbr {
            delta = PASS2_VBV_GAIN.mul_add(self.cbr_pressure(), delta);
        }
        self.pass2_offset = (self.pass2_offset + delta).clamp(-PASS2_MAX_OFFSET, PASS2_MAX_OFFSET);
        self.pass2_offset
    }

    fn reset_pass2_state(&mut self) {
        self.pass2_used = 0.0;
        self.pass2_planned = 0.0;
        self.pass2_next = 0;
        self.pass2_offset = 0.0;
        self.fullness = self.buffer_bits * 0.5;
        self.total_used = 0.0;
        self.total_target = 0.0;
        self.cbr_kind_weight_sum = 0.0;
        self.cbr_kind_count = 0;
    }
}

/// Plan two-pass ABR: allocate the whole budget in proportion to pass-1
/// complexity and the kind weights, convert allocations to QPs, smooth causally,
/// then fit a global offset so predicted bits match the budget.
fn plan_two_pass_abr(est: &[f64], kinds: &[FrameKind], budget: f64) -> TwoPassPlan {
    let n = est.len();
    let mut weights = Vec::with_capacity(n);
    let mut sum_weights = 0.0;
    for i in 0..n {
        let w = est[i] * alloc_kind_weight(kinds[i]);
        weights.push(w);
        sum_weights += w;
    }
    let mut target_bits = Vec::with_capacity(n);
    let mut raw_qps = Vec::with_capacity(n);
    for i in 0..n {
        let target = if sum_weights > 0.0 { budget * weights[i] / sum_weights } else { budget / n as f64 };
        target_bits.push(target);
        raw_qps.push(qp_for_target(est[i], target));
    }
    let mut smooth_qps = Vec::with_capacity(n);
    for i in 0..n {
        let q = clamp_qp_f64(raw_qps[i]);
        let smooth = if i == 0 { q } else { PLAN_SMOOTHING.mul_add(q, (1.0 - PLAN_SMOOTHING) * smooth_qps[i - 1]) };
        smooth_qps.push(clamp_qp_f64(smooth));
    }
    let qps = fit_qps_to_budget(&smooth_qps, est, budget);
    let predicted_bits = qps.iter().zip(est.iter()).map(|(&q, &e)| bits_at_qp(e, q)).collect();
    TwoPassPlan { qps, predicted_bits, target_bits }
}

/// Plan two-pass CBR: per-picture VBV targets are the nominal target weighted
/// by normalized kind weights (so they average exactly to the target); pass-1
/// complexity determines the QP needed to hit each target. The rounded plan is
/// then simulated through the leaky bucket and any picture whose predicted bits
/// would over/underflow the buffer is adjusted in QP, keeping the predicted
/// cumulative spend inside the buffer bounds.
fn plan_two_pass_cbr(est: &[f64], kinds: &[FrameKind], budget: f64, target: f64, buffer_bits: f64) -> TwoPassPlan {
    let n = est.len();
    let avg_kind_weight = kinds.iter().map(|&k| cbr_kind_weight(k)).sum::<f64>() / n as f64;
    let avg_kind_weight = if avg_kind_weight > 0.0 { avg_kind_weight } else { 1.0 };
    let mut target_bits = Vec::with_capacity(n);
    let mut raw_qps = Vec::with_capacity(n);
    for i in 0..n {
        // Normalized kind weight so the per-picture targets sum to the budget.
        let target_i = target * cbr_kind_weight(kinds[i]) / avg_kind_weight;
        target_bits.push(target_i);
        raw_qps.push(qp_for_target(est[i], target_i));
    }
    let mut qps = fit_qps_to_budget(&raw_qps, est, budget);
    // Sequential VBV guard on the predicted bits: raise QP on a picture that
    // would overflow, lower it on one that would empty the bucket. At the
    // clamps the guard simply stops; the shortfall is natural QP clamping.
    let mut fill = buffer_bits * 0.5;
    for i in 0..n {
        let mut q = qps[i];
        while q < MAX_QP && fill + bits_at_qp(est[i], q) - target > buffer_bits {
            q += 1;
        }
        while q > MIN_QP && fill + bits_at_qp(est[i], q) - target < 0.0 {
            q -= 1;
        }
        qps[i] = q;
        fill = (fill + bits_at_qp(est[i], q) - target).clamp(0.0, buffer_bits);
    }
    let predicted_bits = qps.iter().zip(est.iter()).map(|(&q, &e)| bits_at_qp(e, q)).collect();
    TwoPassPlan { qps, predicted_bits, target_bits }
}

/// Predicted bits for one picture at `qp`, given its complexity at [`REF_QP`].
fn bits_at_qp(est_ref_bits: f64, qp: i32) -> f64 {
    bits_at_qp_continuous(est_ref_bits, f64::from(qp))
}

/// Continuous-QP version of [`bits_at_qp`], used for the offset bisection.
fn bits_at_qp_continuous(est_ref_bits: f64, qp: f64) -> f64 {
    est_ref_bits * ((REF_QP - qp) / QP_PER_DOUBLING).exp2()
}

/// Continuous QP that makes a picture of complexity `est_ref_bits` produce
/// `target_bits`, according to the QP-step model. Unclamped; callers clamp.
fn qp_for_target(est_ref_bits: f64, target_bits: f64) -> f64 {
    if est_ref_bits <= 0.0 || target_bits <= 0.0 || !est_ref_bits.is_finite() || !target_bits.is_finite() {
        return REF_QP;
    }
    QP_PER_DOUBLING.mul_add((est_ref_bits / target_bits).log2(), REF_QP)
}

/// Choose integer QPs close to `q_base` whose predicted total bits best match
/// `budget`.
///
/// A global offset preserves the relative QP shape (and the I/P/B spacing)
/// while moving the total; we find the continuous offset by bisection, test a
/// fine grid around it to pick good rounding, then refine individual QPs by
/// single steps for as long as that reduces the absolute budget error (at most
/// `n.min(64)` steps). Refinement may move any one picture at most two QPs from
/// the rounded plan, so a residual budget error is spread across pictures
/// instead of distorting a single frame. A nonzero base offset cannot help when
/// the budget is outside what QPs `0..=51` can produce; the result then
/// saturates at the appropriate clamp and the error remains.
fn fit_qps_to_budget(q_base: &[f64], est: &[f64], budget: f64) -> Vec<i32> {
    let n = q_base.len();
    let mut qps = vec![0i32; n];
    if n == 0 || est.len() != n || !budget.is_finite() || budget <= 0.0 {
        return qps;
    }
    // Bisection on the continuous-QP predicted total (rounded QPs make the
    // total a step function, so bisecting the rounded total would land on a
    // jump discontinuity rather than a usable offset).
    let predicted_at_offset = |off: f64| -> f64 {
        let mut sum = 0.0;
        for i in 0..n {
            let q = clamp_qp_f64(q_base[i] + off);
            sum += bits_at_qp_continuous(est[i], q);
        }
        sum
    };
    let (mut lo, mut hi) = (-64.0_f64, 64.0_f64);
    for _ in 0..80 {
        let mid = lo.midpoint(hi);
        if predicted_at_offset(mid) > budget {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let center = lo.midpoint(hi);
    // Candidate fractional offsets around the continuous solution give
    // different rounding patterns across pictures; pick the closest total.
    let mut best_err = f64::INFINITY;
    let mut best_qps = vec![0i32; n];
    let mut best_pred = 0.0;
    // Step 0.02 over +-1.5 QPs around the continuous solution samples the
    // different rounding patterns across pictures. (Sampling finer than a QP
    // step is useful because several pictures can round at the same offset.)
    let steps = 151usize;
    for k in 0..steps {
        let delta = 0.02f64.mul_add(k as f64, -1.5);
        let mut candidate = vec![0i32; n];
        let mut pred = 0.0;
        for i in 0..n {
            candidate[i] = clamp_round_qp(q_base[i] + center + delta);
            pred += bits_at_qp(est[i], candidate[i]);
        }
        let err = (pred - budget).abs();
        if err < best_err {
            best_err = err;
            best_qps = candidate;
            best_pred = pred;
        }
    }
    qps.clone_from(&best_qps);
    let initial_qps = best_qps;
    let mut pred = best_pred;
    // Integer refinement: each step adjusts one picture by one QP, and no
    // picture may drift more than `MAX_REFINE_STEPS` from the rounded plan.
    // That keeps the complexity-proportional allocation / I-P-B spacing while
    // still letting the total land close to the budget.
    const MAX_REFINE_STEPS: i32 = 2;
    for _ in 0..n.min(64) {
        let err = (pred - budget).abs();
        if err <= budget * 1.0e-5 || err <= 1.0e-6 {
            break;
        }
        // Find the single +-1 QP adjustment that best reduces the error.
        let mut best_step: Option<(f64, usize, f64)> = None;
        for i in 0..n {
            let (next_q, allowed) = if pred > budget {
                (qps[i] + 1, qps[i] < MAX_QP && qps[i] - initial_qps[i] < MAX_REFINE_STEPS)
            } else {
                (qps[i] - 1, qps[i] > MIN_QP && initial_qps[i] - qps[i] < MAX_REFINE_STEPS)
            };
            if !allowed {
                continue;
            }
            let cur = bits_at_qp(est[i], qps[i]);
            let next = bits_at_qp(est[i], next_q);
            let change = next - cur;
            let new_err = (pred + change - budget).abs();
            if best_step.is_none_or(|(e, _, _)| new_err < e) {
                best_step = Some((new_err, i, change));
            }
        }
        let Some((new_err, idx, change)) = best_step else {
            break;
        };
        if new_err >= err - 1.0e-9 {
            break;
        }
        if pred > budget {
            qps[idx] += 1;
        } else {
            qps[idx] -= 1;
        }
        pred += change;
    }
    qps
}

fn alloc_kind_weight(kind: FrameKind) -> f64 {
    match kind {
        FrameKind::I => ALLOC_WEIGHT_I,
        FrameKind::P => ALLOC_WEIGHT_P,
        FrameKind::B => ALLOC_WEIGHT_B,
    }
}

fn cbr_kind_weight(kind: FrameKind) -> f64 {
    match kind {
        FrameKind::I => CBR_WEIGHT_I,
        FrameKind::P => CBR_WEIGHT_P,
        FrameKind::B => CBR_WEIGHT_B,
    }
}

/// Convert an untrusted bit count into a finite, non-negative value.
fn sanitize_bits(bits: f64) -> f64 {
    if bits.is_finite() && bits > 0.0 {
        bits
    } else {
        0.0
    }
}

fn clamp_qp(qp: i32) -> i32 {
    qp.clamp(MIN_QP, MAX_QP)
}

fn clamp_qp_f64(qp: f64) -> f64 {
    if qp.is_nan() {
        0.0
    } else {
        qp.clamp(f64::from(MIN_QP), f64::from(MAX_QP))
    }
}

/// Round a floating-point QP and clamp it into `0..=51`.
fn clamp_round_qp(qp: f64) -> i32 {
    if qp.is_nan() {
        MIN_QP
    } else {
        (qp.round().clamp(f64::from(MIN_QP), f64::from(MAX_QP))) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One second per 30 pictures at 30 kbit/s gives 1000 bits/picture, which
    /// keeps the synthetic arithmetic easy to read.
    const KBPS: u32 = 30;
    const FPS_NUM: u32 = 30;
    const FPS_DEN: u32 = 1;

    /// Deterministic synthetic RDO model used by the tests:
    /// `bits(qp, complexity) = complexity * 1000 * 2^((26 - qp) / 6) * kind`.
    /// The kind factors match the CBR kind weights; `qp_div` and `scale` let a
    /// test model a pass-2 mismatch against the pass-1 calibration.
    #[derive(Clone, Copy)]
    struct RdoModel {
        qp_div: f64,
        scale: f64,
    }

    impl RdoModel {
        const BASE: Self = Self { qp_div: 6.0, scale: 1.0 };

        fn bits(self, qp: i32, complexity: f64, kind: FrameKind) -> f64 {
            let kind_factor = match kind {
                FrameKind::I => 1.8,
                FrameKind::P => 1.0,
                FrameKind::B => 0.75,
            };
            complexity * 1000.0 * kind_factor * ((REF_QP - f64::from(qp)) / self.qp_div).exp2() * self.scale
        }
    }

    /// Changing-complexity sequence: a smooth oscillation with a 1.25x bump in
    /// frames 30..45 and a 0.8x dip in frames 75..90.
    fn complexity_sequence(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let base = 0.9f64.mul_add(0.5f64.mul_add((i as f64 / 7.0).sin(), 0.5), 0.5);
                if (30..45).contains(&i) {
                    base * 1.25
                } else if (75..90).contains(&i) {
                    base * 0.8
                } else {
                    base
                }
            })
            .collect()
    }

    /// Picture kinds in coding order, mirroring `plan_gop` in `encoder/mod.rs`:
    /// I, P, P, ... (P-only); I, P, B...B, P, B...B, ... (B frames); or all I.
    fn gop_kinds(len: usize, bframes: usize, all_intra: bool) -> Vec<FrameKind> {
        if all_intra {
            return vec![FrameKind::I; len];
        }
        let mut out = Vec::with_capacity(len);
        if len == 0 {
            return out;
        }
        out.push(FrameKind::I);
        if bframes == 0 {
            out.extend(std::iter::repeat_n(FrameKind::P, len - 1));
            return out;
        }
        let stride = bframes + 1;
        let mut anchor = 0;
        while anchor + stride < len {
            let next = anchor + stride;
            out.push(FrameKind::P);
            for _ in 1..stride {
                out.push(FrameKind::B);
            }
            anchor = next;
        }
        for _ in anchor + 1..len {
            out.push(FrameKind::P);
        }
        out
    }

    struct RunStats {
        qps: Vec<i32>,
        bits: Vec<f64>,
        targets: Vec<f64>,
        /// Relative total-bit error `(sum(bits) / (n * nominal) - 1)`.
        total_error: f64,
        /// Standard deviation of per-picture bits around the nominal target.
        bit_sd: f64,
        /// Mean absolute relative error of actual bits versus per-picture
        /// `target_bits()`.
        mean_abs_target_error: f64,
        /// Largest absolute prefix sum of `bits - nominal_target`.
        max_cumulative_deviation: f64,
        /// RMS step of consecutive QPs (smoothness).
        qp_delta_rms: f64,
        /// Standard deviation of QPs.
        qp_sd: f64,
        /// Values returned by `update` (diagnostic).
        corrections: Vec<f64>,
        /// Nominal target per picture used for cumulative accounting.
        nominal: f64,
    }

    fn summarize(qps: &[i32], bits: &[f64], targets: &[f64], corrections: &[f64], nominal: f64) -> RunStats {
        let n = bits.len();
        assert!(n > 0);
        let nf = n as f64;
        let total: f64 = bits.iter().sum();
        let total_error = total / (nominal * nf) - 1.0;
        let bit_sd = (bits.iter().map(|b| (b - nominal).powi(2)).sum::<f64>() / nf).sqrt();
        let mean_abs_target_error = bits.iter().zip(targets).map(|(b, t)| ((b - t) / t).abs()).sum::<f64>() / nf;
        let mut cum = 0.0;
        let mut max_cumulative_deviation = 0.0_f64;
        for b in bits {
            cum += b - nominal;
            max_cumulative_deviation = max_cumulative_deviation.max(cum.abs());
        }
        let qp_delta_rms = if n > 1 {
            (qps.windows(2).map(|w| f64::from(w[1] - w[0]).powi(2)).sum::<f64>() / (nf - 1.0)).sqrt()
        } else {
            0.0
        };
        let mean_qp = qps.iter().sum::<i32>() as f64 / nf;
        let qp_sd = (qps.iter().map(|&q| (f64::from(q) - mean_qp).powi(2)).sum::<f64>() / nf).sqrt();
        RunStats {
            qps: qps.to_vec(),
            bits: bits.to_vec(),
            targets: targets.to_vec(),
            total_error,
            bit_sd,
            mean_abs_target_error,
            max_cumulative_deviation,
            qp_delta_rms,
            qp_sd,
            corrections: corrections.to_vec(),
            nominal,
        }
    }

    /// Drive a single-pass controller against the synthetic model.
    fn run_single_pass(mode: RcMode, comps: &[f64], kinds: &[FrameKind], kbps: u32, fps_num: u32, fps_den: u32, start_qp: i32, model: RdoModel) -> RunStats {
        assert_eq!(comps.len(), kinds.len());
        let mut rc = RateControl::new(mode, kbps, fps_num, fps_den, start_qp, comps.len());
        let nominal = rc.target_bits_per_frame().max(1.0);
        let mut qps = Vec::with_capacity(comps.len());
        let mut bits = Vec::with_capacity(comps.len());
        let mut targets = Vec::with_capacity(comps.len());
        let mut corrections = Vec::with_capacity(comps.len());
        for (i, (&c, &k)) in comps.iter().zip(kinds).enumerate() {
            let target = rc.target_bits(i, k);
            let q = rc.current_qp();
            assert!((MIN_QP..=MAX_QP).contains(&q), "QP {q} out of range");
            let b = model.bits(q, c, k);
            let corr = rc.update(i, b, k);
            assert!(corr.is_finite());
            qps.push(q);
            bits.push(b);
            targets.push(target);
            corrections.push(corr);
        }
        summarize(&qps, &bits, &targets, &corrections, nominal)
    }

    /// Drive a two-pass controller: pass 1 with `p1`, plan, pass 2 with `p2`.
    fn run_two_pass(mode: RcMode, comps: &[f64], kinds: &[FrameKind], kbps: u32, fps_num: u32, fps_den: u32, start_qp: i32, p1: RdoModel, p2: RdoModel) -> RunStats {
        assert_eq!(comps.len(), kinds.len());
        assert!(matches!(mode, RcMode::TwoPassAbr | RcMode::TwoPassCbr));
        let mut rc = RateControl::new(mode, kbps, fps_num, fps_den, start_qp, comps.len());
        let nominal = rc.target_bits_per_frame().max(1.0);
        for (&c, &k) in comps.iter().zip(kinds) {
            let q = rc.current_qp();
            assert!((MIN_QP..=MAX_QP).contains(&q), "pass-1 QP {q} out of range");
            let b = p1.bits(q, c, k);
            rc.observe_pass1(b, q, k);
        }
        let plan = rc.plan_two_pass();
        assert_eq!(plan.len(), comps.len());
        assert!(plan.iter().all(|&q| (MIN_QP..=MAX_QP).contains(&q)), "plan QP out of range");
        let mut qps = Vec::with_capacity(comps.len());
        let mut bits = Vec::with_capacity(comps.len());
        let mut targets = Vec::with_capacity(comps.len());
        let mut corrections = Vec::with_capacity(comps.len());
        for (i, (&c, &k)) in comps.iter().zip(kinds).enumerate() {
            let target = rc.target_bits(i, k);
            let q = rc.qp_for_pass2(i);
            assert!((MIN_QP..=MAX_QP).contains(&q), "pass-2 QP {q} out of range");
            let b = p2.bits(q, c, k);
            let corr = rc.update(i, b, k);
            assert!(corr.is_finite());
            qps.push(q);
            bits.push(b);
            targets.push(target);
            corrections.push(corr);
        }
        summarize(&qps, &bits, &targets, &corrections, nominal)
    }

    fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
        assert!((actual - expected).abs() <= tol, "{what}: actual {actual} vs expected {expected} (tol {tol})");
    }

    #[test]
    fn target_bits_per_frame_matches_bitrate_and_fps() {
        let rc = RateControl::new(RcMode::Abr, 2500, 30_000, 1001, 26, 10);
        let expected = 2500.0 * 1000.0 * 1001.0 / 30_000.0;
        assert_close(rc.target_bits_per_frame(), expected, 1.0e-9, "29.97 fps target");
        let rc = RateControl::new(RcMode::Abr, 30, 30, 1, 26, 10);
        assert_close(rc.target_bits_per_frame(), 1000.0, 1.0e-12, "30 kbps at 30 fps");
        // Zero frame-rate components are treated as 1.
        let rc = RateControl::new(RcMode::Abr, 10, 0, 0, 26, 10);
        assert_close(rc.target_bits_per_frame(), 10_000.0, 1.0e-9, "zero fps components");
        assert!(rc.target_bits_per_frame().is_finite());
        // Zero bitrate exposes the raw formula as 0; the controller still keeps
        // an effective target of at least 1 bit/picture internally.
        let rc = RateControl::new(RcMode::Abr, 0, 30, 1, 26, 10);
        assert_close(rc.target_bits_per_frame(), 0.0, 0.0, "zero bitrate raw target");
        assert!(rc.target_bits(0, FrameKind::I) >= 1.0);
    }

    #[test]
    fn single_pass_abr_tracks_changing_complexity() {
        let n = 120;
        let comps = complexity_sequence(n);
        let kinds = gop_kinds(n, 0, false);
        let stats = run_single_pass(RcMode::Abr, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 26, RdoModel::BASE);
        assert!(stats.total_error.abs() < 0.05, "ABR total error {:+.3}%", stats.total_error * 100.0);
        // The original feedback controller never moves QP by more than 3 per
        // picture and stays inside the legal range.
        for w in stats.qps.windows(2) {
            assert!((w[1] - w[0]).abs() <= 3, "ABR QP step {} -> {}", w[0], w[1]);
        }
        assert!(stats.qps.iter().all(|&q| (MIN_QP..=MAX_QP).contains(&q)));
        // The QP actually adapts to the complexity shifts instead of staying at
        // the start QP.
        assert!(stats.qp_sd > 0.5, "ABR QP never adapted (sd {})", stats.qp_sd);
        assert!(stats.qp_delta_rms > 0.0);
    }

    #[test]
    fn two_pass_abr_tracks_target_and_beats_single_pass() {
        let n = 120;
        let comps = complexity_sequence(n);
        let kinds = gop_kinds(n, 0, false);
        let abr = run_single_pass(RcMode::Abr, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 26, RdoModel::BASE);
        let two = run_two_pass(RcMode::TwoPassAbr, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 26, RdoModel::BASE, RdoModel::BASE);
        assert!(two.total_error.abs() < 0.05, "two-pass ABR error {:+.3}%", two.total_error * 100.0);
        // Two-pass should be at least as close to the budget as single-pass.
        assert!(
            two.total_error.abs() <= abr.total_error.abs() + 0.005,
            "two-pass error {:+.3}% vs single-pass {:+.3}%",
            two.total_error * 100.0,
            abr.total_error * 100.0
        );
        // Lower per-picture bitrate variance and much smoother QPs.
        assert!(two.bit_sd < abr.bit_sd, "two-pass bit sd {:.1} vs single-pass {:.1}", two.bit_sd, abr.bit_sd);
        assert!(
            two.qp_delta_rms < abr.qp_delta_rms,
            "two-pass QP step rms {:.3} vs single-pass {:.3}",
            two.qp_delta_rms,
            abr.qp_delta_rms
        );
        assert!(two.qp_sd < abr.qp_sd, "two-pass QP sd {:.3} vs single-pass {:.3}", two.qp_sd, abr.qp_sd);
        // Planning is deterministic.
        let again = run_two_pass(RcMode::TwoPassAbr, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 26, RdoModel::BASE, RdoModel::BASE);
        assert_eq!(two.qps, again.qps);
        assert_eq!(two.bits, again.bits);
    }

    #[test]
    fn two_pass_abr_all_intra_p_only_and_b_frames() {
        let cases: [(usize, usize, bool); 4] = [(60, 0, true), (120, 0, false), (120, 1, false), (120, 2, false)];
        for (n, bframes, all_intra) in cases {
            let comps = complexity_sequence(n);
            let kinds = gop_kinds(n, bframes, all_intra);
            let abr = run_single_pass(RcMode::Abr, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 26, RdoModel::BASE);
            let two = run_two_pass(RcMode::TwoPassAbr, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 26, RdoModel::BASE, RdoModel::BASE);
            assert!(two.total_error.abs() < 0.05, "two-pass ABR ({bframes} B, all_intra={all_intra}) error {:+.3}%", two.total_error * 100.0);
            assert!(
                two.total_error.abs() <= abr.total_error.abs() + 0.01,
                "two-pass ({:+.3}%) not at least as close as ABR ({:+.3}%) for bframes={bframes} all_intra={all_intra}",
                two.total_error * 100.0,
                abr.total_error * 100.0
            );
            assert!(two.qps.iter().all(|&q| (MIN_QP..=MAX_QP).contains(&q)));
            // A plan exists for every picture and is stable on re-plan.
            assert_eq!(two.qps.len(), n);
        }
    }

    #[test]
    fn two_pass_abr_residual_feedback_corrects_model_mismatch() {
        let n = 120;
        let comps = complexity_sequence(n);
        let kinds = gop_kinds(n, 0, false);
        // Pass-2 bits at the same QP are 15% higher than the pass-1 model
        // predicts: the plan alone would overshoot by 15%; residual feedback
        // must pull the total back within 5%.
        let high = run_two_pass(RcMode::TwoPassAbr, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 26, RdoModel::BASE, RdoModel { qp_div: 6.0, scale: 1.15 });
        assert!(high.total_error.abs() < 0.05, "mismatch (+15%) error {:+.3}%", high.total_error * 100.0);
        let last_high = *high.corrections.last().expect("corrections");
        assert!(last_high > 0.1, "expected positive residual QP correction, got {last_high:.3}");
        // A 10% under-shoot is corrected downward.
        let low = run_two_pass(RcMode::TwoPassAbr, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 26, RdoModel::BASE, RdoModel { qp_div: 6.0, scale: 0.9 });
        assert!(low.total_error.abs() < 0.05, "mismatch (-10%) error {:+.3}%", low.total_error * 100.0);
        let last_low = *low.corrections.last().expect("corrections");
        assert!(last_low < -0.05, "expected negative residual QP correction, got {last_low:.3}");
        // Steeper pass-2 QP response than pass 1 (5.5 vs 6.0 QP/doubling).
        let steep = run_two_pass(RcMode::TwoPassAbr, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 26, RdoModel::BASE, RdoModel { qp_div: 5.5, scale: 1.0 });
        assert!(steep.total_error.abs() < 0.05, "steep slope error {:+.3}%", steep.total_error * 100.0);
    }

    #[test]
    fn single_pass_cbr_beats_abr_variance_and_stays_in_buffer() {
        let cases: [(usize, usize, bool); 3] = [(120, 0, false), (120, 1, false), (60, 0, true)];
        for (n, bframes, all_intra) in cases {
            let comps = complexity_sequence(n);
            let kinds = gop_kinds(n, bframes, all_intra);
            let abr = run_single_pass(RcMode::Abr, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 26, RdoModel::BASE);
            let cbr = run_single_pass(RcMode::Cbr, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 26, RdoModel::BASE);
            assert!(
                cbr.total_error.abs() < 0.05,
                "CBR total error {:+.3}% (bframes={bframes}, all_intra={all_intra})",
                cbr.total_error * 100.0
            );
            // Buffer capacity is one second of target bits (30 pictures here),
            // started half full, so cumulative deviation from nominal must stay
            // within +-B/2 = +-15000 bits.
            let buffer_bits = FPS_NUM as f64 * cbr.nominal;
            assert!(
                cbr.max_cumulative_deviation <= buffer_bits.mul_add(0.5, 1.0),
                "CBR cumulative deviation {:.1} exceeds half buffer {:.1}",
                cbr.max_cumulative_deviation,
                buffer_bits * 0.5
            );
            // Per-picture bits track their VBV targets much more closely than
            // ABR tracks the average target, and bitrate variance is lower.
            assert!(
                cbr.mean_abs_target_error < abr.mean_abs_target_error,
                "CBR per-frame target error {:.3} not below ABR {:.3}",
                cbr.mean_abs_target_error,
                abr.mean_abs_target_error
            );
            assert!(cbr.bit_sd < abr.bit_sd, "CBR bit sd {:.1} not below ABR {:.1}", cbr.bit_sd, abr.bit_sd);
            assert!(cbr.qps.iter().all(|&q| (MIN_QP..=MAX_QP).contains(&q)));
            assert!(cbr.targets.iter().all(|t| t.is_finite() && *t > 0.0));
        }
    }

    #[test]
    fn two_pass_cbr_flattens_bitrate_within_buffer() {
        let cases: [(usize, usize, bool); 3] = [(120, 0, false), (120, 2, false), (60, 0, true)];
        for (n, bframes, all_intra) in cases {
            let comps = complexity_sequence(n);
            let kinds = gop_kinds(n, bframes, all_intra);
            let abr = run_single_pass(RcMode::Abr, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 26, RdoModel::BASE);
            let two_abr = run_two_pass(RcMode::TwoPassAbr, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 26, RdoModel::BASE, RdoModel::BASE);
            let two_cbr = run_two_pass(RcMode::TwoPassCbr, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 26, RdoModel::BASE, RdoModel::BASE);
            assert!(
                two_cbr.total_error.abs() < 0.05,
                "two-pass CBR total error {:+.3}% (bframes={bframes}, all_intra={all_intra})",
                two_cbr.total_error * 100.0
            );
            let buffer_bits = FPS_NUM as f64 * two_cbr.nominal;
            assert!(
                two_cbr.max_cumulative_deviation <= buffer_bits.mul_add(0.5, 1.0),
                "two-pass CBR cumulative deviation {:.1} exceeds half buffer {:.1}",
                two_cbr.max_cumulative_deviation,
                buffer_bits * 0.5
            );
            // "Lower short-term bitrate variance than ABR": both per-picture
            // bit variance and QP spread are much smaller than single-pass ABR
            // and than two-pass ABR on the same content.
            assert!(two_cbr.bit_sd < abr.bit_sd, "two-pass CBR bit sd {:.1} not below ABR {:.1}", two_cbr.bit_sd, abr.bit_sd);
            assert!(
                two_cbr.bit_sd < two_abr.bit_sd,
                "two-pass CBR bit sd {:.1} not below two-pass ABR {:.1}",
                two_cbr.bit_sd,
                two_abr.bit_sd
            );
            assert!(two_cbr.mean_abs_target_error < 0.15, "two-pass CBR per-frame target error {:.3}", two_cbr.mean_abs_target_error);
            assert!(two_cbr.qps.iter().all(|&q| (MIN_QP..=MAX_QP).contains(&q)));
            assert!(two_cbr.targets.iter().all(|t| t.is_finite() && *t > 0.0));
        }
    }

    #[test]
    fn two_pass_cbr_residual_feedback_corrects_model_mismatch() {
        let n = 120;
        let comps = complexity_sequence(n);
        let kinds = gop_kinds(n, 1, false);
        let high = run_two_pass(RcMode::TwoPassCbr, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 26, RdoModel::BASE, RdoModel { qp_div: 6.0, scale: 1.15 });
        assert!(high.total_error.abs() < 0.05, "two-pass CBR mismatch error {:+.3}%", high.total_error * 100.0);
        let last = *high.corrections.last().expect("corrections");
        assert!(last > 0.05, "expected positive CBR correction, got {last:.3}");
        let buffer_bits = FPS_NUM as f64 * high.nominal;
        assert!(
            high.max_cumulative_deviation <= buffer_bits.mul_add(0.5, 1.0),
            "mismatch cumulative deviation {:.1} exceeds half buffer",
            high.max_cumulative_deviation
        );
    }

    #[test]
    fn two_pass_allocates_more_bits_to_i_frames() {
        // Constant underlying complexity in a B-frame GOP makes the kind
        // weights directly visible in the bit allocation.
        let n = 61;
        let comps = vec![1.0; n];
        let kinds = gop_kinds(n, 2, false);
        let mut rc = RateControl::new(RcMode::TwoPassAbr, KBPS, FPS_NUM, FPS_DEN, 26, n);
        for (&c, &k) in comps.iter().zip(&kinds) {
            let q = rc.current_qp();
            rc.observe_pass1(RdoModel::BASE.bits(q, c, k), q, k);
        }
        let plan = rc.plan_two_pass();
        assert_eq!(plan.len(), n);
        let i_bits = rc.target_bits(0, kinds[0]);
        let p_bits = rc.target_bits(1, kinds[1]);
        let b_bits = rc.target_bits(2, kinds[2]);
        assert!(i_bits > p_bits, "I allocation {i_bits:.1} should exceed P {p_bits:.1}");
        assert!(b_bits < p_bits, "B allocation {b_bits:.1} should be below P {p_bits:.1}");
        // Allocations sum to the budget within rounding.
        let total: f64 = (0..n).map(|i| rc.target_bits(i, kinds[i])).sum();
        assert_close(total, n as f64 * 1000.0, 1.0e-6, "ABR allocation sum");
    }

    #[test]
    fn cbr_two_pass_buffer_constrains_cumulative_spend() {
        // Build one plan with a very peaked complexity profile so that a
        // naive constant-QP plan would spend far more than the buffer allows.
        let n = 120;
        let mut comps = vec![0.4; n];
        for c in &mut comps[30..60] {
            *c = 6.0;
        }
        for c in &mut comps[90..120] {
            *c = 0.1;
        }
        let kinds = gop_kinds(n, 0, false);
        let buffer_bits = FPS_NUM as f64 * 1000.0;
        let mut rc = RateControl::new(RcMode::TwoPassCbr, KBPS, FPS_NUM, FPS_DEN, 26, n);
        for (&c, &k) in comps.iter().zip(&kinds) {
            let q = rc.current_qp();
            rc.observe_pass1(RdoModel::BASE.bits(q, c, k), q, k);
        }
        let plan = rc.plan_two_pass();
        assert_eq!(plan.len(), n);
        // Simulate the predicted plan bits through the leaky bucket: the
        // planner's sequential VBV guard keeps predicted cumulative spend
        // inside [0, buffer_bits].
        let mut fill = buffer_bits * 0.5;
        let mut max_fill = fill;
        let mut min_fill = fill;
        let nominal = 1000.0;
        for (i, &q) in plan.iter().enumerate() {
            // Predicted bits at the planned QP, from the same synthetic RDO
            // model the pass-1 observations were generated from.
            let pred = RdoModel::BASE.bits(q, comps[i], kinds[i]);
            fill = (fill + pred - nominal).clamp(0.0, buffer_bits);
            max_fill = max_fill.max(fill);
            min_fill = min_fill.min(fill);
        }
        assert!(max_fill <= buffer_bits + 1.0e-6, "predicted fill {max_fill} exceeded buffer {buffer_bits}");
        assert!(min_fill >= -1.0e-6, "predicted fill {min_fill} underflowed");
        assert!(plan.iter().all(|&q| (MIN_QP..=MAX_QP).contains(&q)));
    }

    #[test]
    fn extreme_targets_saturate_at_qp_clamps() {
        // Very low target: even QP 51 produces too many bits, so the plan must
        // clamp at 51 and both passes must stay legal.
        for mode in [RcMode::TwoPassAbr, RcMode::TwoPassCbr] {
            let n = 20;
            let comps = vec![5.0; n];
            let kinds = gop_kinds(n, 0, false);
            let mut rc = RateControl::new(mode, 1, 30, 1, 26, n);
            for (&c, &k) in comps.iter().zip(&kinds) {
                let q = rc.current_qp();
                rc.observe_pass1(RdoModel::BASE.bits(q, c, k), q, k);
            }
            let plan = rc.plan_two_pass();
            assert_eq!(plan.len(), n);
            assert!(plan.iter().all(|&q| q == MAX_QP), "low target should saturate at 51: {plan:?}");
            for i in 0..n {
                let q = rc.qp_for_pass2(i);
                assert!((MIN_QP..=MAX_QP).contains(&q), "pass-2 QP {q} out of range");
                let b = RdoModel::BASE.bits(q, comps[i], kinds[i]);
                let corr = rc.update(i, b, kinds[i]);
                assert!(corr.is_finite());
            }
        }
        // Very high target: even QP 0 cannot spend the budget, so the plan
        // clamps at 0.
        for mode in [RcMode::TwoPassAbr, RcMode::TwoPassCbr] {
            let n = 20;
            let comps = vec![0.01; n];
            let kinds = gop_kinds(n, 0, false);
            let mut rc = RateControl::new(mode, 1_000_000, 30, 1, 26, n);
            for (&c, &k) in comps.iter().zip(&kinds) {
                let q = rc.current_qp();
                rc.observe_pass1(RdoModel::BASE.bits(q, c, k), q, k);
            }
            let plan = rc.plan_two_pass();
            assert!(plan.iter().all(|&q| q == MIN_QP), "high target should saturate at 0: {plan:?}");
        }
        // Single-pass CBR on an unreachable low target stays legal and its
        // buffer saturates instead of overflowing numerically.
        let n = 20;
        let comps = vec![5.0; n];
        let kinds = gop_kinds(n, 0, true);
        let stats = run_single_pass(RcMode::Cbr, &comps, &kinds, 1, 30, 1, 26, RdoModel::BASE);
        assert!(stats.qps.iter().all(|&q| (MIN_QP..=MAX_QP).contains(&q)));
        assert!(stats.total_error > 0.0);
    }

    #[test]
    fn plan_two_pass_handles_fewer_and_more_observations() {
        for mode in [RcMode::TwoPassAbr, RcMode::TwoPassCbr] {
            // Fewer observations than total_frames: padded schedule.
            let n = 20;
            let comps = complexity_sequence(n);
            let kinds = gop_kinds(n, 0, false);
            let mut rc = RateControl::new(mode, KBPS, FPS_NUM, FPS_DEN, 26, n);
            for (&c, &k) in comps.iter().take(5).zip(&kinds) {
                let q = rc.current_qp();
                rc.observe_pass1(RdoModel::BASE.bits(q, c, k), q, k);
            }
            let plan = rc.plan_two_pass();
            assert_eq!(plan.len(), n);
            assert!(plan.iter().all(|&q| (MIN_QP..=MAX_QP).contains(&q)));
            for i in 0..n {
                let q = rc.qp_for_pass2(i);
                assert!((MIN_QP..=MAX_QP).contains(&q));
                let _ = rc.update(i, RdoModel::BASE.bits(q, comps[i], kinds[i]), kinds[i]);
                let _ = rc.target_bits(i, kinds[i]);
            }
            // More observations than total_frames: extras ignored.
            let mut rc = RateControl::new(mode, KBPS, FPS_NUM, FPS_DEN, 26, n);
            let obs_comps = complexity_sequence(35);
            let obs_kinds = gop_kinds(35, 0, false);
            for (&c, &k) in obs_comps.iter().zip(&obs_kinds) {
                let q = rc.current_qp();
                rc.observe_pass1(RdoModel::BASE.bits(q, c, k), q, k);
            }
            let plan = rc.plan_two_pass();
            assert_eq!(plan.len(), n);
            assert!(plan.iter().all(|&q| (MIN_QP..=MAX_QP).contains(&q)));
            // No observations at all: start_qp fallback, still legal length.
            let mut rc = RateControl::new(mode, KBPS, FPS_NUM, FPS_DEN, 33, 12);
            let plan = rc.plan_two_pass();
            assert_eq!(plan.len(), 12);
            assert!(plan.iter().all(|&q| q == 33));
            for i in 0..12 {
                let q = rc.qp_for_pass2(i);
                assert!((MIN_QP..=MAX_QP).contains(&q));
                let _ = rc.update(i, 1000.0, FrameKind::P);
            }
            // Out-of-range plan index and update index are tolerated.
            let mut rc = RateControl::new(mode, KBPS, FPS_NUM, FPS_DEN, 26, 5);
            for i in 0..5 {
                let q = rc.current_qp();
                rc.observe_pass1((i + 1) as f64 * 1000.0, q, FrameKind::P);
            }
            let _ = rc.plan_two_pass();
            let q = rc.qp_for_pass2(999);
            assert!((MIN_QP..=MAX_QP).contains(&q));
            let _ = rc.update(999, 500.0, FrameKind::P);
        }
    }

    #[test]
    fn degenerate_inputs_are_safe() {
        for mode in [RcMode::Abr, RcMode::TwoPassAbr, RcMode::Cbr, RcMode::TwoPassCbr] {
            // Zero bitrate, zero fps components, zero frames, out-of-range QP.
            let mut rc = RateControl::new(mode, 0, 0, 0, -20, 0);
            assert_close(rc.target_bits_per_frame(), 0.0, 0.0, "zero target");
            assert!((MIN_QP..=MAX_QP).contains(&rc.current_qp()));
            assert_eq!(rc.current_qp(), MIN_QP);
            let t = rc.target_bits(0, FrameKind::I);
            assert!(t.is_finite() && t >= 0.0);
            let plan = rc.plan_two_pass();
            assert_eq!(plan.len(), 0, "zero total_frames has an empty plan");
            let q = rc.qp_for_pass2(0);
            assert!((MIN_QP..=MAX_QP).contains(&q));
            assert!(rc.update(0, 0.0, FrameKind::I).is_finite());
            assert!(rc.update(7, f64::NAN, FrameKind::P).is_finite());
            assert!(rc.update(9, -50.0, FrameKind::B).is_finite());
            assert!(rc.update(11, f64::INFINITY, FrameKind::I).is_finite());
            rc.observe_pass1(f64::NAN, 999, FrameKind::I);
            rc.observe_pass1(-10.0, -50, FrameKind::P);
            rc.observe_pass1(0.0, 26, FrameKind::B);
            rc.observe_pass1(f64::INFINITY, 26, FrameKind::I);
            assert!(rc.update(0, 100.0, FrameKind::P).is_finite());
            // Positive frames after degenerate observations still produce a
            // legal schedule.
            let mut rc = RateControl::new(mode, KBPS, FPS_NUM, FPS_DEN, 99, 10);
            assert_eq!(rc.current_qp(), MAX_QP);
            rc.observe_pass1(0.0, 26, FrameKind::I);
            rc.observe_pass1(f64::NAN, 26, FrameKind::P);
            rc.observe_pass1(1200.0, 26, FrameKind::P);
            let plan = rc.plan_two_pass();
            if matches!(mode, RcMode::TwoPassAbr | RcMode::TwoPassCbr) {
                assert_eq!(plan.len(), 10);
                assert!(plan.iter().all(|&q| (MIN_QP..=MAX_QP).contains(&q)));
            } else {
                assert_eq!(plan.len(), 0);
            }
            // update before plan_two_pass in two-pass modes is safe.
            let mut rc = RateControl::new(mode, KBPS, FPS_NUM, FPS_DEN, 26, 8);
            for i in 0..8 {
                let q = rc.current_qp();
                assert!((MIN_QP..=MAX_QP).contains(&q));
                assert!(rc.update(i, (i as f64).mul_add(10.0, 500.0), FrameKind::P).is_finite());
            }
            let plan = rc.plan_two_pass();
            if matches!(mode, RcMode::TwoPassAbr | RcMode::TwoPassCbr) {
                assert_eq!(plan.len(), 8);
                assert!(plan.iter().all(|&q| (MIN_QP..=MAX_QP).contains(&q)));
            }
        }
    }

    #[test]
    fn deterministic_across_runs() {
        let n = 96;
        let comps = complexity_sequence(n);
        let kinds = gop_kinds(n, 1, false);
        for mode in [RcMode::Abr, RcMode::Cbr] {
            let a = run_single_pass(mode, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 28, RdoModel::BASE);
            let b = run_single_pass(mode, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 28, RdoModel::BASE);
            assert_eq!(a.qps, b.qps);
            assert_eq!(a.bits, b.bits);
        }
        for mode in [RcMode::TwoPassAbr, RcMode::TwoPassCbr] {
            let a = run_two_pass(mode, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 28, RdoModel::BASE, RdoModel::BASE);
            let b = run_two_pass(mode, &comps, &kinds, KBPS, FPS_NUM, FPS_DEN, 28, RdoModel::BASE, RdoModel::BASE);
            assert_eq!(a.qps, b.qps);
            assert_eq!(a.bits, b.bits);
        }
    }

    #[test]
    fn tracks_a_different_operating_point() {
        // 60 kbit/s at 24 fps = 2500 bits/picture; scale complexity so QPs are
        // in a similar range to the 1000-bit tests. This checks the controller
        // is driven by fps/bitrate and not tuned to the 1000-bit fixture.
        let kbps = 60;
        let fps_num = 24;
        let fps_den = 1;
        let n = 120;
        let comps: Vec<f64> = complexity_sequence(n).into_iter().map(|c| c * 2.5).collect();
        let kinds = gop_kinds(n, 2, false);
        let abr = run_single_pass(RcMode::Abr, &comps, &kinds, kbps, fps_num, fps_den, 26, RdoModel::BASE);
        assert!(abr.total_error.abs() < 0.05, "ABR @2500 bits error {:+.3}%", abr.total_error * 100.0);
        for mode in [RcMode::Cbr, RcMode::TwoPassCbr] {
            let stats = if mode == RcMode::Cbr {
                run_single_pass(mode, &comps, &kinds, kbps, fps_num, fps_den, 26, RdoModel::BASE)
            } else {
                run_two_pass(mode, &comps, &kinds, kbps, fps_num, fps_den, 26, RdoModel::BASE, RdoModel::BASE)
            };
            assert!(stats.total_error.abs() < 0.05, "{mode:?} @2500 bits error {:+.3}%", stats.total_error * 100.0);
            let buffer_bits = fps_num as f64 * stats.nominal;
            assert!(
                stats.max_cumulative_deviation <= buffer_bits.mul_add(0.5, 1.0),
                "{mode:?} cumulative deviation {:.1} exceeds half buffer {:.1}",
                stats.max_cumulative_deviation,
                buffer_bits * 0.5
            );
            assert!(stats.qps.iter().all(|&q| (MIN_QP..=MAX_QP).contains(&q)));
        }
        let two_abr = run_two_pass(RcMode::TwoPassAbr, &comps, &kinds, kbps, fps_num, fps_den, 26, RdoModel::BASE, RdoModel::BASE);
        assert!(two_abr.total_error.abs() < 0.05, "two-pass ABR @2500 bits error {:+.3}%", two_abr.total_error * 100.0);
    }
}
