use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

type JobCallFn = fn(usize, usize, usize);

struct PoolShared {
    mu: Mutex<()>,
    cv_work: Condvar,
    mu_done: Mutex<()>,
    cv_done: Condvar,
    epoch: AtomicU64,
    stop: AtomicBool,
    total_rows: AtomicUsize,
    job_data: AtomicUsize,
    job_call: AtomicUsize,
    done_workers: AtomicUsize,
    sleepers: AtomicUsize,
    n_workers: usize,
}

pub struct RowThreadPool {
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
    total_threads: usize,
}

#[inline]
fn align4_chunk_range(total_rows: usize, tid: usize, total_threads: usize) -> (usize, usize) {
    let groups = total_rows.div_ceil(4);
    let g_start = groups * tid / total_threads;
    let g_end = groups * (tid + 1) / total_threads;
    let start = (g_start * 4).min(total_rows);
    let end = (g_end * 4).min(total_rows);
    (start, end)
}

impl RowThreadPool {
    pub fn new(total_threads: usize) -> Self {
        let total = total_threads.max(1);
        let n_workers = total.saturating_sub(1);
        let shared = Arc::new(PoolShared {
            mu: Mutex::new(()),
            cv_work: Condvar::new(),
            mu_done: Mutex::new(()),
            cv_done: Condvar::new(),
            epoch: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            total_rows: AtomicUsize::new(0),
            job_data: AtomicUsize::new(0),
            job_call: AtomicUsize::new(0),
            done_workers: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            n_workers,
        });

        let mut handles = Vec::with_capacity(n_workers);
        for worker_idx in 0..n_workers {
            let tid = worker_idx + 1;
            let sh = Arc::clone(&shared);
            handles.push(thread::spawn(move || {
                let mut seen_epoch = 0u64;
                loop {
                    let mut woke = false;
                    for _ in 0..256 {
                        let cur = sh.epoch.load(Ordering::Acquire);
                        if cur != seen_epoch || sh.stop.load(Ordering::Acquire) {
                            woke = true;
                            break;
                        }
                        core::hint::spin_loop();
                    }

                    if !woke {
                        let mut g = sh.mu.lock().expect("pool mutex poisoned");
                        sh.sleepers.fetch_add(1, Ordering::SeqCst);
                        while sh.epoch.load(Ordering::Acquire) == seen_epoch
                            && !sh.stop.load(Ordering::Acquire)
                        {
                            g = sh.cv_work.wait(g).expect("pool condvar wait");
                        }
                        sh.sleepers.fetch_sub(1, Ordering::Release);
                    }

                    if sh.stop.load(Ordering::Acquire) {
                        return;
                    }
                    seen_epoch = sh.epoch.load(Ordering::Acquire);

                    let total_rows = sh.total_rows.load(Ordering::Relaxed);
                    let data = sh.job_data.load(Ordering::Relaxed);
                    let call_addr = sh.job_call.load(Ordering::Relaxed);
                    let call: JobCallFn = unsafe { core::mem::transmute(call_addr) };

                    let (start, end) = align4_chunk_range(total_rows, tid, total);
                    if start < end {
                        call(data, start, end);
                    }

                    if sh.done_workers.fetch_add(1, Ordering::Release) + 1 == sh.n_workers {
                        let _d = sh.mu_done.lock().expect("pool done mutex poisoned");
                        sh.cv_done.notify_one();
                    }
                }
            }));
        }

        Self {
            shared,
            handles,
            total_threads: total,
        }
    }

    pub fn thread_count(&self) -> usize {
        self.total_threads
    }

    pub fn parallel_rows<F: Fn(usize, usize) + Sync>(&self, total_rows: usize, f: &F) {
        if total_rows == 0 {
            return;
        }
        if self.total_threads <= 1 || total_rows < 8 {
            f(0, total_rows);
            return;
        }

        fn call_erased<F: Fn(usize, usize) + Sync>(data: usize, s: usize, e: usize) {
            let func = unsafe { &*(data as *const F) };
            func(s, e);
        }

        let call_ptr: JobCallFn = call_erased::<F>;
        self.shared.total_rows.store(total_rows, Ordering::Relaxed);
        self.shared
            .job_data
            .store((f as *const F) as usize, Ordering::Relaxed);
        self.shared
            .job_call
            .store(call_ptr as usize, Ordering::Relaxed);
        self.shared.done_workers.store(0, Ordering::Release);

        let next_epoch = self.shared.epoch.load(Ordering::Relaxed).wrapping_add(1);
        self.shared.epoch.store(next_epoch, Ordering::SeqCst);
        if self.shared.sleepers.load(Ordering::SeqCst) > 0 {
            let _g = self.shared.mu.lock().expect("pool mutex poisoned");
            self.shared.cv_work.notify_all();
        }

        let (s0, e0) = align4_chunk_range(total_rows, 0, self.total_threads);
        if s0 < e0 {
            f(s0, e0);
        }

        for _ in 0..256 {
            if self.shared.done_workers.load(Ordering::Acquire) >= self.shared.n_workers {
                return;
            }
            core::hint::spin_loop();
        }

        let mut d = self
            .shared
            .mu_done
            .lock()
            .expect("pool done mutex poisoned");
        while self.shared.done_workers.load(Ordering::Acquire) < self.shared.n_workers {
            d = self.shared.cv_done.wait(d).expect("pool done wait");
        }
    }
}

impl Drop for RowThreadPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        if self.shared.sleepers.load(Ordering::SeqCst) > 0 {
            let _g = self.shared.mu.lock().expect("pool mutex poisoned");
            self.shared.cv_work.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
