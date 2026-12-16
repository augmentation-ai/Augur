// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust zero-dependency Gemma-4 MoE inference engine (`google/gemma-4-26B-A4B-it`)
//! loading shared dense weights/liquid spine and mmap-streaming ONLY top-k active expert
//! packs from `augur-pack-builder` `moe-3d` bundles (`O(top_k)` RAM per token).

pub mod liquid;
pub mod mmap;
pub mod model;
pub mod safetensors;
pub mod security;
pub mod tokenizer;

use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

pub const SCHEMA_LIQUID_BASE_GROUPS: &str = "augur.liquid-ffn-base-groups/1";
pub const SCHEMA_LIQUID_BLOCK: &str = "augur.liquid-ffn-block/1";
pub const SCHEMA_MOE_SHARD_MANIFEST_HASH: (usize, u64) = (28, 0x06a9_b94a_c000_0c07);
pub const SCHEMA_MOE_EXPERT_PACK: &str = "augur.moe-expert-pack/1";
pub const RECALL_K: usize = 50;

#[derive(Debug, Clone)]
pub struct InferError {
    pub code: &'static str,
    pub message: String,
    pub exit_code: i32,
}

impl InferError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            exit_code: 1,
        }
    }

    pub fn readonly_gated(message: impl Into<String>) -> Self {
        Self {
            code: "readonly_gated",
            message: message.into(),
            exit_code: 64,
        }
    }

    pub fn policy(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            exit_code: 65,
        }
    }

    pub fn usage(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            exit_code: 2,
        }
    }
}

impl fmt::Display for InferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for InferError {}

pub type Result<T> = std::result::Result<T, InferError>;

#[derive(Clone, Copy)]
struct ErasedJob {
    fn_ptr: unsafe fn(*const ()),
    data: *const (),
}

// SAFETY: `WorkerPool::dispatch` only accepts `F: Fn() + Sync` and waits until all
// background workers finish executing the job before `dispatch` returns or unwinds.
unsafe impl Send for ErasedJob {}
unsafe impl Sync for ErasedJob {}

struct PoolState {
    epoch: u64,
    shutdown: bool,
    pending: usize,
    job: Option<ErasedJob>,
}

struct PoolShared {
    job_lock: Mutex<()>,
    state: Mutex<PoolState>,
    cv_job: Condvar,
    cv_done: Condvar,
    worker_panicked: AtomicBool,
}

/// Persistent zero-dependency `Condvar + Mutex` worker thread pool.
pub struct WorkerPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
    dispatches: AtomicUsize,
}

impl WorkerPool {
    /// Creates a persistent pool for `threads.clamp(1, 64)` total workers
    /// (`threads - 1` background threads + caller). Falls back cleanly to
    /// inline 1-thread execution if `thread::Builder::spawn` fails (`EAGAIN`/error).
    pub fn new(threads: usize) -> Self {
        Self::new_with_spawn_limit(threads, usize::MAX)
    }

    /// Creates a pool spawning at most `max_spawned_workers` background threads.
    /// On ANY worker spawn failure (including late failure after earlier threads started),
    /// shuts down and joins all already-spawned workers and falls back cleanly to inline 1-thread mode.
    pub fn new_with_spawn_limit(threads: usize, max_spawned_workers: usize) -> Self {
        let target_bg = threads.clamp(1, 64).saturating_sub(1);
        let shared = Arc::new(PoolShared {
            job_lock: Mutex::new(()),
            state: Mutex::new(PoolState {
                epoch: 0,
                shutdown: false,
                pending: 0,
                job: None,
            }),
            cv_job: Condvar::new(),
            cv_done: Condvar::new(),
            worker_panicked: AtomicBool::new(false),
        });
        let mut workers = Vec::with_capacity(target_bg);
        for idx in 0..target_bg {
            let shared_w = Arc::clone(&shared);
            let spawn_res = if idx < max_spawned_workers {
                std::thread::Builder::new()
                    .name(format!("augur-w{idx}"))
                    .spawn(move || worker_loop(shared_w))
            } else {
                Err(std::io::Error::new(
                    std::io::ErrorKind::WouldBlock,
                    "simulated spawn limit",
                ))
            };
            match spawn_res {
                Ok(handle) => workers.push(handle),
                Err(_) => {
                    if !workers.is_empty() {
                        {
                            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                            st.shutdown = true;
                            shared.cv_job.notify_all();
                        }
                        for h in workers.drain(..) {
                            let _ = h.join();
                        }
                    }
                    break;
                }
            }
        }
        Self {
            shared,
            workers,
            dispatches: AtomicUsize::new(0),
        }
    }

    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    pub fn effective_threads(&self) -> usize {
        self.workers.len() + 1
    }

    pub fn dispatch_count(&self) -> usize {
        self.dispatches.load(Ordering::Relaxed)
    }

    /// Dispatches `work` across all persistent worker threads plus the calling thread.
    pub fn dispatch<F>(&self, work: F)
    where
        F: Fn() + Sync,
    {
        let bg = self.workers.len();
        if bg == 0 {
            work();
            return;
        }
        self.dispatches.fetch_add(1, Ordering::Relaxed);
        let _job_guard = self
            .shared
            .job_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        unsafe fn invoke<F: Fn() + Sync>(ptr: *const ()) {
            // SAFETY: Caller waits for `pending == 0` before releasing stack frame containing `work`.
            let f = unsafe { &*(ptr as *const F) };
            f();
        }

        struct WaitGuard<'a> {
            shared: &'a PoolShared,
            active: bool,
        }
        impl Drop for WaitGuard<'_> {
            fn drop(&mut self) {
                if !self.active {
                    return;
                }
                let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                while st.pending > 0 {
                    st = self
                        .shared
                        .cv_done
                        .wait(st)
                        .unwrap_or_else(|e| e.into_inner());
                }
                st.job = None;
            }
        }

        let mut wait_guard = WaitGuard {
            shared: &self.shared,
            active: true,
        };

        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.epoch = st.epoch.wrapping_add(1);
            st.pending = bg;
            st.job = Some(ErasedJob {
                fn_ptr: invoke::<F>,
                data: (&work as *const F).cast::<()>(),
            });
            self.shared.worker_panicked.store(false, Ordering::Release);
            self.shared.cv_job.notify_all();
        }

        let main_res = catch_unwind(AssertUnwindSafe(&work));

        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            while st.pending > 0 {
                st = self
                    .shared
                    .cv_done
                    .wait(st)
                    .unwrap_or_else(|e| e.into_inner());
            }
            st.job = None;
        }
        wait_guard.active = false;

        if let Err(payload) = main_res {
            std::panic::resume_unwind(payload);
        }
        assert!(
            !self.shared.worker_panicked.swap(false, Ordering::AcqRel),
            "persistent worker thread panicked"
        );
    }
}

fn worker_loop(shared: Arc<PoolShared>) {
    let mut seen_epoch = 0u64;
    loop {
        let job = {
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            while !st.shutdown && st.epoch == seen_epoch {
                st = shared.cv_job.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            if st.shutdown {
                return;
            }
            seen_epoch = st.epoch;
            st.job
        };

        if let Some(j) = job {
            let r = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: `j.data` remains valid while `st.pending > 0`.
                unsafe { (j.fn_ptr)(j.data) }
            }));
            if r.is_err() {
                shared.worker_panicked.store(true, Ordering::Release);
            }
        }

        let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        st.pending = st.pending.saturating_sub(1);
        if st.pending == 0 {
            shared.cv_done.notify_one();
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            self.shared.cv_job.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Non-overlapping mutable `f32` buffer view for lock-free disjoint row partitioning across threads.
#[derive(Clone, Copy)]
pub struct SyncMutF32Ptr {
    ptr: *mut f32,
    len: usize,
}

// SAFETY: Callers guarantee each worker writes strictly disjoint index ranges `[start..end)`.
unsafe impl Send for SyncMutF32Ptr {}
unsafe impl Sync for SyncMutF32Ptr {}

impl SyncMutF32Ptr {
    pub fn from_slice(slice: &mut [f32]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
        }
    }

    /// Returns a mutable sub-slice for `[start..end)`.
    ///
    /// # Safety
    /// Caller must ensure `start <= end <= self.len` and no other thread concurrently accesses
    /// any element in `[start..end)`.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice_mut(&self, start: usize, end: usize) -> &mut [f32] {
        assert!(start <= end && end <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), end - start) }
    }
}

/// Partitions `[0, total_rows)` into lock-free `AtomicUsize`-claimed chunks of size `chunk_rows`
/// across `pool` (or scoped threads if `pool` is `None`), eliminating per-chunk `Mutex` contention.
pub fn parallel_for_row_chunks<F>(
    total_rows: usize,
    chunk_rows: usize,
    pool: Option<&WorkerPool>,
    threads: usize,
    f: F,
) -> Result<()>
where
    F: Fn(usize, usize) -> Result<()> + Sync,
{
    if total_rows == 0 {
        return Ok(());
    }
    let eff_threads = pool
        .map(|p| p.effective_threads())
        .unwrap_or(threads)
        .clamp(1, 64)
        .min(total_rows);
    if eff_threads <= 1 || total_rows < 32 {
        return f(0, total_rows);
    }
    let step = chunk_rows
        .max(1)
        .min(total_rows.div_ceil(eff_threads))
        .max(1);
    let next_start = AtomicUsize::new(0);
    let has_err = AtomicBool::new(false);
    let first_err: Mutex<Option<InferError>> = Mutex::new(None);
    let worker_fn = || loop {
        if has_err.load(Ordering::Acquire) {
            break;
        }
        let start = next_start.fetch_add(step, Ordering::Relaxed);
        if start >= total_rows {
            break;
        }
        let end = (start + step).min(total_rows);
        if let Err(err) = f(start, end) {
            has_err.store(true, Ordering::Release);
            let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
            if g.is_none() {
                *g = Some(err);
            }
            break;
        }
    };
    if let Some(p) = pool {
        p.dispatch(worker_fn);
    } else {
        let first_panic: Option<Box<dyn std::any::Any + Send>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(eff_threads.saturating_sub(1));
            for _ in 1..eff_threads {
                if let Ok(h) = std::thread::Builder::new().spawn_scoped(s, || {
                    worker_fn();
                }) {
                    handles.push(h);
                }
            }
            let mut first_panic = catch_unwind(AssertUnwindSafe(worker_fn)).err();
            for h in handles {
                if let Err(payload) = h.join() {
                    if first_panic.is_none() {
                        first_panic = Some(payload);
                    }
                }
            }
            first_panic
        });
        if let Some(payload) = first_panic {
            std::panic::resume_unwind(payload);
        }
    }
    if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }
    Ok(())
}
