//! Streaming encoder that works on several GOPs at once.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

use super::{Encoder, EncoderConfig, RcPhase};
use crate::error::Result;

/// Raw input the encoder may hold in GOPs that are being encoded. Large pictures reach this
/// before they run out of workers.
const MAX_BUFFERED_BYTES: usize = 4 << 30;

/// Workers one GOP can use well: beyond this a GOP's own parallelism (its B pictures, the
/// next anchor, CTB rows) is exhausted and another GOP is the better use of a core.
const WORKERS_PER_GOP: usize = 8;

/// GOPs worth running side by side, whatever the worker count.
const MAX_GOPS: usize = 8;

/// Streaming HEVC encoder that encodes in the background.
///
/// It takes frames and returns bytes exactly like [`Encoder`], and the bytes are identical.
/// The difference is when the work happens: a complete GOP is handed to its own thread and
/// [`encode_frame`](Self::encode_frame) returns at once, so the caller can keep reading its
/// source while several GOPs are encoded together. It blocks only when enough GOPs are
/// already in flight.
///
/// Every GOP starts with an IDR picture and refers to nothing outside itself, which is what
/// makes this safe. Configurations without independent GOPs to share out (rate control,
/// all-intra) are passed to a plain [`Encoder`].
///
/// Memory: up to one GOP of raw frames is collected while others are encoded; the raw
/// frames being encoded are kept under 4 GiB (one GOP always runs).
#[derive(Debug)]
pub struct StreamEncoder {
    /// Writes the parameter sets, and encodes the configurations that stay sequential.
    encoder: Encoder,
    parallel: bool,
    max_gops: usize,
    gop: Vec<Vec<u8>>,
    /// GOPs being encoded, in stream order.
    running: VecDeque<JoinHandle<Result<Vec<u8>>>>,
    abandon: Arc<AtomicBool>,
}

impl StreamEncoder {
    /// A streaming encoder for `config`; `config.threads` is the budget all GOPs share.
    ///
    /// # Errors
    /// When the configuration is invalid.
    pub fn new(config: EncoderConfig) -> Result<Self> {
        let encoder = Encoder::new(config)?;
        let parallel = config.intra_period > 1 && config.bitrate_kbps == 0;
        let gop_bytes = encoder.frame_bytes_len().saturating_mul(config.intra_period as usize);
        let max_gops = (config.threads as usize / WORKERS_PER_GOP).min(MAX_BUFFERED_BYTES / gop_bytes.max(1)).clamp(1, MAX_GOPS);
        Ok(Self {
            encoder,
            parallel,
            max_gops,
            gop: Vec::new(),
            running: VecDeque::new(),
            abandon: Arc::new(AtomicBool::new(false)),
        })
    }

    /// The configuration in use.
    pub fn config(&self) -> EncoderConfig {
        self.encoder.config()
    }

    /// Size in bytes of one raw input frame; see [`Encoder::frame_bytes_len`].
    pub fn frame_bytes_len(&self) -> usize {
        self.encoder.frame_bytes_len()
    }

    /// Queue one planar picture and append whatever output is ready to `out`. The bytes for
    /// a picture usually arrive during a later call, or in [`finish`](Self::finish).
    ///
    /// # Errors
    /// When the frame has the wrong size, or a GOP failed to encode.
    pub fn encode_frame(&mut self, yuv: &[u8], pts: Option<i64>, out: &mut Vec<u8>) -> Result<()> {
        if !self.parallel {
            return self.encoder.encode_frame(yuv, pts, out);
        }
        self.encoder.check_frame_len(yuv)?;
        self.gop.push(yuv.to_vec());
        if self.gop.len() >= self.encoder.config.intra_period as usize {
            self.start_gop(out)?;
        }
        while self.running.front().is_some_and(JoinHandle::is_finished) {
            self.collect(out)?;
        }
        Ok(())
    }

    /// Encode what is still queued, wait for every GOP and append the rest of the stream.
    ///
    /// # Errors
    /// When a GOP failed to encode.
    pub fn finish(&mut self, out: &mut Vec<u8>) -> Result<()> {
        if !self.gop.is_empty() {
            self.start_gop(out)?;
        }
        while !self.running.is_empty() {
            self.collect(out)?;
        }
        // Nothing is pending in it here unless it did the encoding.
        self.encoder.finish(out)
    }

    /// Hand the collected GOP to a thread, first waiting for the oldest one if all slots
    /// are taken.
    fn start_gop(&mut self, out: &mut Vec<u8>) -> Result<()> {
        while self.running.len() >= self.max_gops {
            self.collect(out)?;
        }
        let config = self.encoder.config;
        let threads = (config.threads as usize / self.max_gops).max(1) as u32;
        let mut worker = Encoder::new(EncoderConfig { threads, ..config })?;
        worker.headers.scratch = Arc::clone(&self.encoder.headers.scratch);
        worker.abandon = Some(Arc::clone(&self.abandon));
        let frames = std::mem::take(&mut self.gop);
        self.gop.reserve(frames.len());
        self.running.push_back(std::thread::spawn(move || {
            let borrowed: Vec<_> = frames.iter().map(Vec::as_slice).collect();
            let mut bytes = Vec::new();
            worker.encode_inter_chunk(&borrowed, &mut bytes, RcPhase::Single)?;
            Ok(bytes)
        }));
        Ok(())
    }

    /// Wait for the oldest GOP and append its bytes.
    fn collect(&mut self, out: &mut Vec<u8>) -> Result<()> {
        let Some(gop) = self.running.pop_front() else {
            return Ok(());
        };
        let bytes = gop.join().map_err(|_| crate::Error::invalid("encoder GOP worker panicked"))??;
        self.encoder.emit_headers_once(out);
        out.extend_from_slice(&bytes);
        Ok(())
    }
}

impl Drop for StreamEncoder {
    /// Stop GOPs nobody will collect, so a cancelled encode releases the machine within a
    /// few pictures.
    fn drop(&mut self) {
        self.abandon.store(true, Ordering::Relaxed);
        for gop in self.running.drain(..) {
            let _ = gop.join();
        }
    }
}
