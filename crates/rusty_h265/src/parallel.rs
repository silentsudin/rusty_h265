//! Frame-level worker pool for the threaded decoder (`Decoder::threads > 1`).
//!
//! HEVC pictures are decoded in a fixed decode order, but a picture only
//! depends on the reference pictures named by its RPS — never on the picture
//! that happens to precede it. That is exactly the structure `FFmpeg`'s frame
//! threading exploits: the main thread parses slice headers, owns the DPB's
//! metadata and ordering rules, and hands a fully self-contained
//! [`PictureWork`] to a worker. A worker owns its `Picture`, its `PicState`
//! and its CABAC state; the only things it shares are reference pictures,
//! which are immutable `Arc<Picture>`s.
//!
//! # What lives here
//!
//! * [`Pool`] — a small, dependency-free fixed worker pool. The queue is
//!   bounded by the number of workers: submitting blocks when every worker is
//!   already busy, which is what keeps a long stream of all-intra pictures
//!   from spawning unbounded work or buffering unbounded pictures.
//! * [`Job`] / [`JobHandle`] — one picture's result slot. `JobHandle` is a
//!   cheap `Arc` clone so the DPB and the output queue can both refer to the
//!   same in-flight picture; [`JobHandle::wait`] is idempotent and caches the
//!   `Arc<Picture>` built from the worker's result.
//! * [`dispatch`] — submit a [`PictureWork`] and return its handle.
//! * [`run_picture`] — the worker side: decode every slice of the picture in
//!   decoding order, then run the in-loop filters and motion-field packing.
//!
//! The decoder core stays `#![forbid(unsafe_code)]`: nothing here uses unsafe,
//! and the only shared mutable state is behind `Mutex`/`Condvar`.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::JoinHandle;

use crate::ctu::Ablate;
use crate::decoder::{decode_slice_work, finish_picture_work, CurrentPicture, FilterScratch, RefLists};
use crate::error::Error;
use crate::frame::Picture;
use crate::nal::Rbsp;
use crate::pic::PicState;
use crate::slice::SliceHeader;

/// One slice's owned decode inputs, prepared on the main thread.
pub(crate) struct SliceWork {
    pub sh: SliceHeader,
    pub rbsp: Rbsp,
    pub refs: RefLists,
    pub slice_addr_rs: i32,
    pub slice_idx: u16,
}

/// Everything a worker needs for one picture. Self-contained: no borrow of
/// the `Decoder` crosses the thread boundary.
pub(crate) struct PictureWork {
    pub cur: CurrentPicture,
    pub slices: Vec<SliceWork>,
    pub headers_only: bool,
    pub verify_sei: bool,
    pub trace: bool,
    pub ablate: Ablate,
    /// Within-picture (WPP/tile) parallelism for this picture's slices, when
    /// this decoder has more than one thread and idle thread capacity exists.
    pub row: Option<crate::ctu::row_parallel::RowRuntime>,
    /// Where the finished `PicState` goes, so the main thread can recycle its
    /// per-4x4 maps on the next picture instead of reallocating and zeroing
    /// them for every frame.
    pub state_free: Arc<Mutex<Vec<PicState>>>,
}

/// What a worker hands back. `picture` is always present — a slice error still
/// leaves the partially reconstructed picture in the DPB, exactly as the
/// sequential decoder does — while `error` carries the first decode failure.
pub(crate) struct JobOutput {
    pub picture: Picture,
    pub sei: Option<bool>,
    pub error: Option<Error>,
}

// Per-worker scratch for the in-loop filters. A SAO scratch buffer is a
// whole luma plane; allocating it per picture would put back the allocation
// the decoder's own scratch pool removed.
thread_local! {
    static FILTER_SCRATCH: std::cell::RefCell<FilterScratch> = std::cell::RefCell::new(FilterScratch::default());
}

/// Decode one picture on a worker thread. Mirrors `Decoder::push_slice` for
/// every slice in order (a slice error stops that slice but not the picture,
/// matching the sequential state machine) and then `Decoder::finish_picture`
/// without the DPB half.
pub(crate) fn run_picture(work: PictureWork) -> JobOutput {
    let PictureWork {
        mut cur,
        slices,
        headers_only,
        verify_sei,
        trace,
        ablate,
        row,
        state_free,
    } = work;
    let mut first_err: Option<Error> = None;
    if !headers_only {
        for sw in &slices {
            let r = decode_slice_work(&mut cur, &sw.sh, &sw.rbsp, &sw.refs, ablate, sw.slice_addr_rs, sw.slice_idx, row.as_ref());
            if let Err(e) = r {
                cur.errored = true;
                first_err.get_or_insert(e);
            }
        }
    }
    let fin = FILTER_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        finish_picture_work(cur, &mut scratch, headers_only, verify_sei, trace)
    });
    // Return the state maps before building the result: they are not part of
    // a decoded picture and the worker is done with them.
    if let Ok(mut free) = state_free.lock() {
        free.push(fin.state);
    }
    JobOutput {
        picture: fin.picture,
        sei: fin.sei,
        error: first_err,
    }
}

// ---------------------------------------------------------------------------
// Worker pool
// ---------------------------------------------------------------------------

type Task = Box<dyn FnOnce() + Send + 'static>;

struct PoolState {
    jobs: VecDeque<Task>,
    /// Queued plus running. Bounded by `limit` so the main thread cannot run
    /// unboundedly ahead of the workers.
    outstanding: usize,
    /// Helper threads currently granted to running pictures for within-picture
    /// (WPP/tile) parallelism. Counted against `limit` so frame-level and
    /// within-picture workers together never exceed the requested thread count.
    helpers_reserved: usize,
    shutdown: bool,
}

struct PoolShared {
    state: Mutex<PoolState>,
    work: Condvar,
    /// Signalled whenever a job finishes (or a submit slot frees up).
    freed: Condvar,
    limit: usize,
}

pub(crate) struct Pool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl Pool {
    pub(crate) fn new(threads: usize) -> Self {
        let threads = threads.max(1);
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                jobs: VecDeque::new(),
                outstanding: 0,
                helpers_reserved: 0,
                shutdown: false,
            }),
            work: Condvar::new(),
            freed: Condvar::new(),
            limit: threads,
        });
        let mut workers = Vec::with_capacity(threads);
        for i in 0..threads {
            let sh = Arc::clone(&shared);
            let handle = std::thread::Builder::new()
                .name(format!("rusty_h265-decode-{i}"))
                .spawn(move || worker_loop(&sh))
                .expect("spawn decoder worker thread");
            workers.push(handle);
        }
        Self { shared, workers }
    }

    /// Queue a task. Blocks while every worker is already occupied, so the
    /// number of in-flight pictures is bounded by the worker count.
    fn submit(&self, task: Task) {
        let mut st = self.shared.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        while st.outstanding >= self.shared.limit && !st.shutdown {
            st = self.shared.freed.wait(st).unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        if st.shutdown {
            // The pool is being dropped; run the task on this thread so the
            // caller still gets a result instead of losing the picture.
            drop(st);
            task();
            return;
        }
        st.outstanding += 1;
        st.jobs.push_back(task);
        drop(st);
        self.shared.work.notify_one();
    }

    /// Wait until no job is queued or running.
    pub(crate) fn wait_idle(&self) {
        let mut st = self.shared.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        while st.outstanding > 0 {
            st = self.shared.freed.wait(st).unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// A handle a running picture uses to borrow idle thread capacity for
    /// within-picture (WPP/tile) row parallelism.
    pub(crate) fn helpers(&self) -> HelperGate {
        HelperGate { shared: Arc::clone(&self.shared) }
    }
}

/// Grants within-picture helper threads out of the pool's thread budget.
///
/// Frame-level jobs already running count against the budget, and a picture's
/// helpers are capped at its fair share (`limit / outstanding` threads total
/// for that picture) so several concurrent pictures share idle capacity
/// instead of the first one taking all of it. With every worker busy the grant
/// is zero and decoding stays exactly on the existing frame-level path.
#[derive(Clone)]
pub(crate) struct HelperGate {
    shared: Arc<PoolShared>,
}

/// RAII reservation of helper thread slots. Released on drop.
pub(crate) struct HelperPermit {
    gate: HelperGate,
    count: usize,
}

impl HelperPermit {
    pub(crate) fn count(&self) -> usize {
        self.count
    }
}

impl Drop for HelperPermit {
    fn drop(&mut self) {
        if self.count > 0 {
            let mut st = self.gate.shared.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            st.helpers_reserved = st.helpers_reserved.saturating_sub(self.count);
        }
    }
}

impl HelperGate {
    pub(crate) fn reserve(&self, want: usize) -> HelperPermit {
        let mut st = self.shared.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let fair = self.shared.limit / st.outstanding.max(1);
        let fair_helpers = fair.saturating_sub(1);
        let free = self.shared.limit.saturating_sub(st.outstanding + st.helpers_reserved);
        let count = want.min(fair_helpers).min(free);
        st.helpers_reserved += count;
        drop(st);
        HelperPermit { gate: self.clone(), count }
    }
}

fn worker_loop(shared: &Arc<PoolShared>) {
    loop {
        let task = {
            let mut st = shared.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if let Some(t) = st.jobs.pop_front() {
                    break Some(t);
                }
                if st.shutdown {
                    break None;
                }
                st = shared.work.wait(st).unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        };
        let Some(task) = task else { return };
        task();
        let mut st = shared.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        st.outstanding -= 1;
        drop(st);
        shared.freed.notify_all();
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            st.shutdown = true;
        }
        self.shared.work.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

// ---------------------------------------------------------------------------
// One picture's job / result slot
// ---------------------------------------------------------------------------

struct JobState {
    done: bool,
    /// True once the job is queued on the pool or has run inline.
    started: bool,
    /// The picture's work, held here until the job is dispatched. A job can
    /// be *deferred*: created at the picture boundary (so the DPB metadata is
    /// exact) but not yet submitted, letting the main thread decide whether
    /// running it is worth a worker. When a second deferred picture appears,
    /// the older one is submitted to the pool so independent pictures overlap;
    /// a picture that is immediately needed as a reference runs inline on the
    /// main thread instead (zero hand-off latency for a P-only chain).
    work: Option<PictureWork>,
    outcome: Option<JobOutput>,
    /// Cached `Arc<Picture>` built from the outcome on the first wait, so a
    /// second handle to the same job gets the same allocation.
    picture: Option<Arc<Picture>>,
    sei: Option<bool>,
    error: Option<Error>,
    reported: bool,
}

/// The result of waiting on a job.
pub(crate) struct Realized {
    pub picture: Arc<Picture>,
    /// `Some(ok)` only on the first wait, when a hash was checked.
    pub sei: Option<bool>,
    /// The decode failure (if any), on every wait.
    pub error: Option<Error>,
    /// True only for the first wait: the caller is the one that charges the
    /// picture's SEI/error to the shared stats.
    pub first: bool,
}

pub(crate) struct Job {
    state: Mutex<JobState>,
    cv: Condvar,
    /// Submission order, used to keep `Decoder::sei_results` deterministic
    /// even when workers finish out of order.
    pub(crate) seq: u64,
    pub(crate) poc: i32,
}

/// Cheap clonable handle to one picture's job.
#[derive(Clone)]
pub(crate) struct JobHandle(Arc<Job>);

/// Decode `work` on the current thread, containing a debug-build panic as a
/// decode error and a blank picture of the right geometry. Release builds
/// abort on panic (`panic = "abort"`), so this is for tests/fuzzers and for
/// hostile streams that trip a debug assertion.
fn execute(work: PictureWork, poc: i32) -> JobOutput {
    let fallback = {
        let sps = &work.cur.sps;
        (
            sps.width as usize,
            sps.height as usize,
            sps.chroma_format_idc,
            sps.bit_depth_luma,
            sps.bit_depth_chroma,
            work.cur.pic.crop,
        )
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_picture(work))) {
        Ok(o) => o,
        Err(_) => {
            let (w, h, cf, bdl, bdc, crop) = fallback;
            let mut picture = Picture::new(w, h, cf, bdl, bdc);
            picture.crop = crop;
            picture.poc = poc;
            JobOutput {
                picture,
                sei: None,
                error: Some(Error::invalid("decoder worker panicked")),
            }
        }
    }
}

fn finish(job: &Arc<Job>, out: JobOutput) {
    let mut st = job.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    st.outcome = Some(out);
    st.done = true;
    drop(st);
    job.cv.notify_all();
}

impl JobHandle {
    /// Create a job holding `work` but not yet dispatched. Registering a weak
    /// handle lets `Decoder::flush` charge the SEI/error stats of a job that
    /// was dropped from the DPB before anyone realized it.
    pub(crate) fn new(work: PictureWork, seq: u64, poc: i32, jobs: &mut Vec<Weak<Job>>) -> Self {
        let job = Arc::new(Job {
            state: Mutex::new(JobState {
                done: false,
                started: false,
                work: Some(work),
                outcome: None,
                picture: None,
                sei: None,
                error: None,
                reported: false,
            }),
            cv: Condvar::new(),
            seq,
            poc,
        });
        jobs.push(Arc::downgrade(&job));
        Self(job)
    }

    pub(crate) fn seq(&self) -> u64 {
        self.0.seq
    }

    pub(crate) fn poc(&self) -> i32 {
        self.0.poc
    }

    pub(crate) fn is_done(&self) -> bool {
        self.0.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).done
    }

    pub(crate) fn is_started(&self) -> bool {
        self.0.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).started
    }

    pub(crate) fn from_arc(job: Arc<Job>) -> Self {
        Self(job)
    }

    /// Queue the job on the pool if it has not started yet. Idempotent.
    pub(crate) fn submit(&self, pool: &Pool) {
        let work = {
            let mut st = self.0.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if st.started || st.done {
                return;
            }
            st.started = true;
            st.work.take()
        };
        let Some(work) = work else { return };
        let fin = Arc::clone(&self.0);
        let poc = self.0.poc;
        pool.submit(Box::new(move || {
            let out = execute(work, poc);
            finish(&fin, out);
        }));
    }

    /// Run the job on the calling thread if it has not started yet. Used when
    /// the main thread is about to wait on a deferred reference picture: doing
    /// the work here costs no hand-off, and for a P-only chain it means the
    /// frame-threading machinery adds no per-frame latency at all.
    pub(crate) fn run_inline(&self) {
        let work = {
            let mut st = self.0.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if st.started || st.done {
                return;
            }
            st.started = true;
            st.work.take()
        };
        if let Some(work) = work {
            let out = execute(work, self.0.poc);
            finish(&self.0, out);
        }
    }

    /// Wait for completion and return the picture. Idempotent: the picture is
    /// built once and shared; SEI/`first` reporting only comes from the first
    /// call. A deferred job that was never dispatched is run inline here.
    pub(crate) fn wait(&self) -> Realized {
        // If the job is still deferred (neither submitted nor started), run
        // it on this thread rather than wait forever.
        if !self.is_started() {
            self.run_inline();
        }
        let mut st = self.0.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        while !st.done {
            st = self.0.cv.wait(st).unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        if let Some(out) = st.outcome.take() {
            st.picture = Some(Arc::new(out.picture));
            st.sei = out.sei;
            st.error = out.error;
        }
        let first = !st.reported;
        st.reported = true;
        Realized {
            // `picture` is populated either by this call or an earlier one.
            picture: Arc::clone(st.picture.as_ref().expect("a completed job always has a picture")),
            sei: if first { st.sei } else { None },
            error: st.error.clone(),
            first,
        }
    }
}

#[allow(dead_code)]
fn _assert_send_sync() {
    fn is_send<T: Send>() {}
    fn is_sync<T: Sync>() {}
    is_send::<Pool>();
    is_sync::<Pool>();
    is_send::<JobHandle>();
    is_sync::<JobHandle>();
}
