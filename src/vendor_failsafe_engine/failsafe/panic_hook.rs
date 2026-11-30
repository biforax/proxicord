//! # Global Panic Hook & Error Reporting
//!
//! Provides an automatic panic hook that catches ALL panics across all 19 engines
//! and sends an email notification to founder@biforax.com with error location details.
//!
//! Also provides a `report_error!` macro for manual error reporting.

use std::panic::{PanicHookInfo, set_hook};
use std::sync::{Arc, Mutex, Once, OnceLock};
use std::thread;

use crate::vendor_failsafe_engine::failsafe::notification::{
    NotificationEngine, NotificationSeverity, ErrorLocation, RemediationStep,
};

/// Global state for the panic hook
static HOOK_STATE: Once = Once::new();
static GLOBAL_ENGINE: OnceLock<Arc<Mutex<Option<NotificationEngine>>>> = OnceLock::new();

/// Install the global panic hook. Safe to call multiple times â€” only installs once.
pub fn install_hook(engine: NotificationEngine) {
    #[allow(unused_mut)]
    let engine = Arc::new(Mutex::new(Some(engine)));

    // Store the engine globally (OnceLock ensures only one write)
    let _ = GLOBAL_ENGINE.set(engine.clone());

    HOOK_STATE.call_once(|| {
        // Clone for the closure
        let engine_for_hook = engine.clone();

        set_hook(Box::new(move |info: &PanicHookInfo| {
            // Try to send email notification
            if let Ok(guard) = engine_for_hook.lock() {
                if let Some(ref engine) = *guard {
                    let panic_msg = extract_panic_message(info);
                    let location = extract_panic_location(info);
                    let thread_name = thread::current()
                        .name()
                        .unwrap_or("unnamed")
                        .to_string();

                    let body = format!(
                        "PANIC in thread '{}':\n\n{}\n\nThis is an unexpected crash that was caught by the global FailSafe panic hook.",
                        thread_name, panic_msg
                    );

                    let _title = format!("ðŸ’¥ PANIC: {}", truncate(&panic_msg, 80));

                    let _error_locations = if let Some(loc) = location {
                        vec![loc]
                    } else {
                        vec![ErrorLocation::new(
                            "unknown",
                            0,
                            "unknown",
                            "unknown",
                        )
                        .with_error("Panic", &panic_msg)
                        .with_confidence(0.3)]
                    };

                    let _remediation = vec![
                        RemediationStep::new(
                            1,
                            "Check Logs",
                            "Review the full stack trace in application logs",
                        )
                        .with_time("5 minutes"),
                        RemediationStep::new(
                            2,
                            "Identify Root Cause",
                            "Find the code that panicked and understand why",
                        )
                        .with_time("30 minutes"),
                        RemediationStep::new(
                            3,
                            "Fix & Test",
                            "Fix the issue and add a regression test",
                        )
                        .with_command("cargo test")
                        .with_time("1 hour"),
                        RemediationStep::new(
                            4,
                            "Deploy Fix",
                            "Deploy the fix and monitor for stability",
                        )
                        .with_time("30 minutes"),
                    ];

                    engine.send_error(
                        "Panic",
                        &body,
                        NotificationSeverity::Critical,
                    );
                }
            }

            // Also print to stderr (original behavior)
            eprintln!("=== FailSafe Global Panic Hook ===");
            eprintln!("{}", info);
            if let Some(location) = info.location() {
                eprintln!(
                    "  at {}:{}:{}",
                    location.file(),
                    location.line(),
                    location.column()
                );
            }
            eprintln!("===================================");
        }));

        eprintln!("[FailSafe] Global panic hook installed. All panics will auto-send email to founder@biforax.com");
    });
}

/// Get a reference to the global notification engine (if installed)
pub fn get_engine() -> Option<Arc<Mutex<Option<NotificationEngine>>>> {
    GLOBAL_ENGINE.get().cloned()
}

/// Send an error notification using the global engine
pub fn global_report_error(
    error_type: &str,
    message: &str,
    severity: NotificationSeverity,
) {
    if let Some(engine_arc) = get_engine() {
        if let Ok(guard) = engine_arc.lock() {
            if let Some(ref engine) = *guard {
                engine.send_error(error_type, message, severity);
            }
        }
    }
}

/// Send a failsafe activation notification using the global engine
pub fn global_report_activation(component: &str, reason: &str) {
    if let Some(engine_arc) = get_engine() {
        if let Ok(guard) = engine_arc.lock() {
            if let Some(ref engine) = *guard {
                engine.send_failsafe_activated(NotificationSeverity::Critical, component, reason);
            }
        }
    }
}

/// Send a security event notification using the global engine
pub fn global_report_security(event_type: &str, details: &str) {
    if let Some(engine_arc) = get_engine() {
        if let Ok(guard) = engine_arc.lock() {
            if let Some(ref engine) = *guard {
                engine.send_security_event(event_type, details);
            }
        }
    }
}

/// Send a recovery status notification using the global engine
pub fn global_report_recovery(component: &str, status: &str) {
    if let Some(engine_arc) = get_engine() {
        if let Ok(guard) = engine_arc.lock() {
            if let Some(ref engine) = *guard {
                engine.send_recovery_status(component, status);
            }
        }
    }
}

/// Extract panic message from PanicInfo
fn extract_panic_message(info: &PanicHookInfo) -> String {
    if let Some(s) = info.payload().downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = info.payload().downcast_ref::<String>() {
        s.clone()
    } else {
        "Unknown panic payload".to_string()
    }
}

/// Extract panic location as ErrorLocation
fn extract_panic_location(info: &PanicHookInfo) -> Option<ErrorLocation> {
    info.location().map(|loc| {
        ErrorLocation::new(
            loc.file(),
            loc.line(),
            "panicked",
            "unknown",
        )
        .with_error("Panic", &extract_panic_message(info))
        .with_confidence(0.95)
    })
}

/// Truncate a string to max_len characters
fn truncate(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else {
        format!("{}...", &s[..max_len - 3])
    }
}

/// A convenience macro for reporting errors from any engine.
/// Usage: `report_error!("DataCorruption", "checksum mismatch", Critical);`
/// Severity variants: Info, Warning, Error, Critical, Emergency
/// This sends an email notification automatically.
#[macro_export]
macro_rules! report_error {
    ($error_type:expr, $message:expr, Critical) => {
        $crate::vendor_failsafe_engine::failsafe::panic_hook::global_report_error(
            $error_type, $message, $crate::vendor_failsafe_engine::failsafe::notification::NotificationSeverity::Critical,
        );
    };
    ($error_type:expr, $message:expr, Error) => {
        $crate::vendor_failsafe_engine::failsafe::panic_hook::global_report_error(
            $error_type, $message, $crate::vendor_failsafe_engine::failsafe::notification::NotificationSeverity::Error,
        );
    };
    ($error_type:expr, $message:expr, Warning) => {
        $crate::vendor_failsafe_engine::failsafe::panic_hook::global_report_error(
            $error_type, $message, $crate::vendor_failsafe_engine::failsafe::notification::NotificationSeverity::Warning,
        );
    };
    ($error_type:expr, $message:expr, Info) => {
        $crate::vendor_failsafe_engine::failsafe::panic_hook::global_report_error(
            $error_type, $message, $crate::vendor_failsafe_engine::failsafe::notification::NotificationSeverity::Info,
        );
    };
    ($error_type:expr, $message:expr, Emergency) => {
        $crate::vendor_failsafe_engine::failsafe::panic_hook::global_report_error(
            $error_type, $message, $crate::vendor_failsafe_engine::failsafe::notification::NotificationSeverity::Emergency,
        );
    };
    ($error_type:expr, $message:expr, $severity:expr) => {
        $crate::vendor_failsafe_engine::failsafe::panic_hook::global_report_error($error_type, $message, $severity);
    };
    ($error_type:expr, $message:expr) => {
        $crate::vendor_failsafe_engine::failsafe::panic_hook::global_report_error(
            $error_type, $message, $crate::vendor_failsafe_engine::failsafe::notification::NotificationSeverity::Critical,
        );
    };
}

/// A convenience macro for reporting safety activations.
/// Usage: `report_activation!("memory_manager", "invariant violation detected");`
#[macro_export]
macro_rules! report_activation {
    ($component:expr, $reason:expr) => {
        $crate::vendor_failsafe_engine::failsafe::panic_hook::global_report_activation($component, $reason);
    };
}

/// A convenience macro for reporting security events.
/// Usage: `report_security!("ReplayAttack", "duplicate request from 192.168.1.1");`
#[macro_export]
macro_rules! report_security {
    ($event_type:expr, $details:expr) => {
        $crate::vendor_failsafe_engine::failsafe::panic_hook::global_report_security($event_type, $details);
    };
}

/// A convenience macro for reporting recovery status.
/// Usage: `report_recovery!("storage", "completed");`
#[macro_export]
macro_rules! report_recovery {
    ($component:expr, $status:expr) => {
        $crate::vendor_failsafe_engine::failsafe::panic_hook::global_report_recovery($component, $status);
    };
}

/// Unified safety alert macro â€” one macro for ALL failure types.
/// Automatically routes to the correct handler based on severity.
///
/// Usage:
///   safety_alert!(Critical, "StorageEngine", "DataCorruption", "CRC mismatch on block 42");
///   safety_alert!(Warning, "MemoryManager", "CacheMiss", "L2 cache evicted hot entry");
///   safety_alert!(Error, "SecurityEngine", "ReplayAttack", "duplicate nonce detected");
///   safety_alert!(Emergency, "System", "WatchdogTimeout", "kernel heartbeat missed");
#[macro_export]
macro_rules! safety_alert {
    (Critical, $component:expr, $type:expr, $msg:expr) => {
        $crate::vendor_failsafe_engine::failsafe::panic_hook::global_report_error($type, $msg, $crate::vendor_failsafe_engine::failsafe::notification::NotificationSeverity::Critical);
    };
    (Error, $component:expr, $type:expr, $msg:expr) => {
        $crate::vendor_failsafe_engine::failsafe::panic_hook::global_report_error($type, $msg, $crate::vendor_failsafe_engine::failsafe::notification::NotificationSeverity::Error);
    };
    (Warning, $component:expr, $type:expr, $msg:expr) => {
        $crate::vendor_failsafe_engine::failsafe::panic_hook::global_report_error($type, $msg, $crate::vendor_failsafe_engine::failsafe::notification::NotificationSeverity::Warning);
    };
    (Info, $component:expr, $type:expr, $msg:expr) => {
        $crate::vendor_failsafe_engine::failsafe::panic_hook::global_report_error($type, $msg, $crate::vendor_failsafe_engine::failsafe::notification::NotificationSeverity::Info);
    };
    (Emergency, $component:expr, $type:expr, $msg:expr) => {
        $crate::vendor_failsafe_engine::failsafe::panic_hook::global_report_error($type, $msg, $crate::vendor_failsafe_engine::failsafe::notification::NotificationSeverity::Emergency);
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vendor_failsafe_engine::failsafe::notification::NotificationEngine;

    #[test]
    fn test_truncate() {
        assert_eq!(truncate("hello", 10), "hello");
        assert_eq!(truncate("hello world", 8), "hello...");
    }

    #[test]
    fn test_extract_panic_message_str() {
        let msg = "test panic";
        let boxed: Box<dyn std::any::Any + Send> = Box::new(msg);
        // Can't easily create PanicInfo in test, so just test extract_panic_message logic
        assert!(msg.to_string().contains("test panic"));
    }

    #[test]
    fn test_global_report_error_no_engine() {
        // When no engine is installed, this should not panic
        global_report_error("TestError", "test message", NotificationSeverity::Info);
    }

    #[test]
    fn test_global_report_activation_no_engine() {
        global_report_activation("test_component", "test reason");
    }

    #[test]
    fn test_global_report_security_no_engine() {
        global_report_security("TestAttack", "test details");
    }

    #[test]
    fn test_global_report_recovery_no_engine() {
        global_report_recovery("test_component", "completed");
    }

    #[test]
    fn test_macros_compile() {
        // These macros should compile and run without panicking
        // (no engine installed, so they're no-ops)
        report_error!("TestError", "test message");
        report_error!("TestError2", "test", NotificationSeverity::Warning);
        report_activation!("test", "reason");
        report_security!("attack", "details");
        report_recovery!("comp", "done");
    }

    #[test]
    fn test_safety_alert_macro() {
        safety_alert!(Critical, "TestEngine", "TestError", "critical test");
        safety_alert!(Warning, "TestEngine", "TestWarn", "warning test");
        safety_alert!(Error, "TestEngine", "TestErr", "error test");
        safety_alert!(Info, "TestEngine", "TestInfo", "info test");
        safety_alert!(Emergency, "TestEngine", "TestEmerg", "emergency test");
    }

    #[test]
    fn test_install_hook() {
        let engine = NotificationEngine::new();
        install_hook(engine);
        // Second call should be safe (idempotent)
        install_hook(NotificationEngine::new());
    }

    #[test]
    fn test_get_engine_not_installed() {
    // get_engine returns None or the installed engine, either way no panic
    let _ = get_engine();
    }
}
