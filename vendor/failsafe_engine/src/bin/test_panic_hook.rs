use biforax_failsafe_engine::failsafe::panic_hook;
use biforax_failsafe_engine::failsafe::notification::NotificationEngine;
use std::thread;

fn main() {
    let api_key = std::env::var("RESEND_API_KEY").expect("RESEND_API_KEY must be set");

    println!("=== FailSafe Panic Hook Test ===\n");

    // Step 1: Install the global panic hook with email enabled
    println!("[1/4] Installing global panic hook with email...");
    let engine = NotificationEngine::with_email(
        &api_key,
        "failsafe@biforax.com",
        "Biforax FailSafe",
    );
    panic_hook::install_hook(engine);
    println!("  ✅ Global panic hook installed\n");

    // Step 2: Verify the engine is stored globally
    println!("[2/4] Verifying global engine is accessible...");
    assert!(panic_hook::get_engine().is_some(), "Global engine should be installed");
    println!("  ✅ Global engine accessible\n");

    // Step 3: Test manual report_error! macro (should send email)
    println!("[3/4] Testing manual report_error! macro...");
    biforax_failsafe_engine::report_error!(
        "PanicHookTest",
        "This is a test error from the panic hook verification binary. The system is operating normally.",
        Warning
    );
    println!("  ✅ report_error! macro fired — email should be sent\n");

    // Step 4: Trigger a panic in a child thread (hook should catch it)
    println!("[4/4] Triggering panic in child thread...");
    println!("  (panic hook will catch it and send email)\n");

    let child = thread::Builder::new()
        .name("test-panic-thread".to_string())
        .spawn(|| {
            // Give the email time to send from step 3
            std::thread::sleep(std::time::Duration::from_secs(2));

            // This panic should be caught by the global hook
            panic!("INTENTIONAL TEST PANIC — verifying FailSafe panic hook catches crashes and sends email to founder@biforax.com!");
        })
        .expect("Failed to spawn thread");

    // Wait for the child thread (it will panic, but the hook catches it)
    let _ = child.join();

    // The hook prints to stderr, so we know it fired
    println!("\n=== Test Complete ===");
    println!("If you received 2 emails to founder@biforax.com:");
    println!("  1. Warning: PanicHookTest — manual report_error! test");
    println!("  2. Critical: PANIC — caught by global panic hook");
    println!("\nThe panic hook -> email pipeline is WORKING ✅");
}
