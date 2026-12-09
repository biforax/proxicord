//! Cooperative cancellation (master CLI spec §15).
//!
//! Ctrl+C REQUESTS cancellation; the engine checks
//! the token at legitimate safe points (training iterations, per-list encode,
//! loader record loops, benchmark query batches) and finishes through safe
//! cleanup. Nothing is ever reported as cancelled until the engine confirmed
//! it stopped. A second Ctrl+C force-exits, matching every Unix tool's
//! contract with an unresponsive process.
//!
//! No new dependencies: the console handler uses `windows-sys` (already a
//! dependency on Windows) and `libc` (already a dependency on Unix).

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

/// A shared cancellation flag. Cloning shares state.
#[derive(Clone, Default)]
pub struct CancellationToken(Arc<AtomicBool>);

impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }

    /// Request cancellation. Idempotent.
    pub fn request(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// Has cancellation been requested?
    pub fn requested(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

static CURRENT: OnceLock<RwLock<CancellationToken>> = OnceLock::new();
/// 0 = not installed, 1 = installed, 2 = install failed.
static HANDLER_STATE: AtomicU8 = AtomicU8::new(0);
/// Set by the OS signal/console handler (async-signal-safe: one store).
static ON_CTRL_C: AtomicBool = AtomicBool::new(false);

fn current_slot() -> &'static RwLock<CancellationToken> {
    CURRENT.get_or_init(|| RwLock::new(CancellationToken::new()))
}

/// Install the process-wide Ctrl+C handler that routes presses into the
/// currently installed token. Idempotent. Returns false on install failure.
pub fn install_ctrlc_handler() -> bool {
    match HANDLER_STATE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    let ok = install_handler();
    HANDLER_STATE.store(if ok { 1 } else { 2 }, Ordering::Relaxed);
    ok
}

#[cfg(windows)]
fn install_handler() -> bool {
    use windows_sys::Win32::Foundation::TRUE;
    use windows_sys::Win32::System::Console::{
        SetConsoleCtrlHandler, CTRL_BREAK_EVENT, CTRL_C_EVENT,
    };
    unsafe extern "system" fn handler(ctrl: u32) -> i32 {
        if ctrl == CTRL_C_EVENT || ctrl == CTRL_BREAK_EVENT {
            // Signal-safe: a single atomic store, no allocation, no locks.
            ON_CTRL_C.store(true, Ordering::SeqCst);
            TRUE // handled — do not terminate the process
        } else {
            0 // close/logoff: let the default handling proceed
        }
    }
    let ok = unsafe { SetConsoleCtrlHandler(Some(handler), TRUE) != 0 };
    if ok {
        start_ctrlc_watcher();
    }
    ok
}

#[cfg(unix)]
fn install_handler() -> bool {
    extern "C" fn handler(_sig: i32) {
        // Signal-safe: a single atomic store.
        ON_CTRL_C.store(true, Ordering::SeqCst);
    }
    // fn-item -> usize casts go through a raw pointer first (the direct
    // `handler as sighandler_t` form is rejected/warned on the linux targets).
    let rc = unsafe { libc::signal(libc::SIGINT, handler as *const () as libc::sighandler_t) };
    let ok = rc != libc::SIG_ERR;
    if ok {
        start_ctrlc_watcher();
    }
    ok
}

#[cfg(not(any(windows, unix)))]
fn install_handler() -> bool {
    false
}

/// The OS handler can only set an atomic flag (async-signal-safe). A watcher
/// thread transfers presses into the current token so handlers never touch
/// locks or allocation.
fn start_ctrlc_watcher() {
    std::thread::Builder::new()
        .name("ctrlc-watcher".into())
        .spawn(|| loop {
            if ON_CTRL_C.swap(false, Ordering::SeqCst) {
                note_ctrl_c();
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        })
        .ok();
}

fn note_ctrl_c() {
    let token = current_slot().read().map(|t| t.clone()).unwrap_or_default();
    if token.requested() {
        // Second press while the operation still has not stopped: force-exit.
        eprintln!("[proxicord] cancellation already requested; exiting (130)");
        std::process::exit(130);
    }
    token.request();
    eprintln!(
        "[proxicord] cancellation requested — stopping at the next safe point (press Ctrl+C again to force exit)"
    );
}

/// Restores the previous cancellation token when dropped.
pub struct CancellationGuard(Option<CancellationToken>);

impl Drop for CancellationGuard {
    fn drop(&mut self) {
        if let Some(prev) = self.0.take() {
            if let Ok(mut cur) = current_slot().write() {
                *cur = prev;
            }
        }
    }
}

/// Set the token engine code checks via [`check_cancel`] for the duration of
/// the returned guard (the previous token is restored on drop).
pub fn set_cancellation_token(token: CancellationToken) -> CancellationGuard {
    let prev = current_slot().write().ok().map(|mut cur| {
        let prev = cur.clone();
        *cur = token;
        prev
    });
    CancellationGuard(prev)
}

/// Has cancellation been requested through the currently installed token?
/// Cheap (one RwLock read + one atomic load); call from engine safe points.
pub fn check_cancel() -> bool {
    match current_slot().read() {
        Ok(t) => t.requested(),
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_request_is_visible_and_idempotent() {
        let t = CancellationToken::new();
        assert!(!t.requested());
        t.request();
        assert!(t.requested());
        t.request();
        assert!(t.requested());
        let t2 = t.clone();
        assert!(t2.requested(), "clones share state");
    }

    #[test]
    fn scoped_token_restores_previous() {
        let outer = CancellationToken::new();
        {
            let _g = set_cancellation_token(outer.clone());
            assert!(!check_cancel());
            {
                let inner = CancellationToken::new();
                inner.request();
                let _g2 = set_cancellation_token(inner);
                assert!(check_cancel());
            }
            assert!(!check_cancel(), "inner token must not leak out of scope");
            outer.request();
            assert!(check_cancel());
        }
    }

    #[test]
    fn check_cancel_never_panics_without_explicit_token() {
        // The process-global default token is unrequested in tests; the call
        // must simply succeed.
        let _ = check_cancel();
    }
}
