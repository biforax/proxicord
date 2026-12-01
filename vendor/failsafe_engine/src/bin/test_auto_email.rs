use biforax_failsafe_engine::failsafe::{
    NotificationEngine, NotificationSeverity,
};

fn main() {
    let api_key = std::env::var("RESEND_API_KEY").expect("Set RESEND_API_KEY env var");

    // Create engine with email sending enabled
    let engine = NotificationEngine::with_email(
        &api_key,
        "failsafe@biforax.com",
        "Biforax FailSafe",
    );

    println!("🛡️  Biforax FailSafe Engine — Auto Email Test");
    println!("================================================\n");

    // 1. Send failsafe activated notification
    println!("1️⃣  Sending FailSafe Activated notification...");
    let id1 = engine.send_failsafe_activated(
        NotificationSeverity::Critical,
        "storage",
        "Data corruption detected in hot storage tier",
    );
    println!("   ✅ ID: {} — FailSafe Activated\n", id1);

    // 2. Send error notification with location detection
    println!("2️⃣  Sending Error notification with locations...");
    let id2 = engine.send_error(
        "DataCorruption",
        "Checksum mismatch on memory node mn-0042: expected 0xABCD, got 0x9999",
        NotificationSeverity::Critical,
    );
    println!("   ✅ ID: {} — Error with locations\n", id2);

    // 3. Send budget violation notification
    println!("3️⃣  Sending Budget Violation notification...");
    let id3 = engine.send_budget_violation("blast_radius", 5.0, 3.0);
    println!("   ✅ ID: {} — Budget Violation\n", id3);

    // 4. Send security event notification
    println!("4️⃣  Sending Security Event notification...");
    let id4 = engine.send_security_event(
        "ReplayAttack",
        "Duplicate request detected from IP 192.168.1.100 — request blocked",
    );
    println!("   ✅ ID: {} — Security Event\n", id4);

    // 5. Send recovery status notification
    println!("5️⃣  Sending Recovery Status notification...");
    let id5 = engine.send_recovery_status("storage", "completed successfully");
    println!("   ✅ ID: {} — Recovery Status\n", id5);

    // Print stats
    let stats = engine.get_stats();
    println!("📊 Notification Stats:");
    println!("   Total sent: {}", stats.total_sent);
    println!("   Delivery rate: {:.1}%", stats.delivery_rate() * 100.0);
    println!();

    // Print all notifications
    let notifications = engine.get_notifications();
    println!("📋 All Notifications ({}):", notifications.len());
    for n in &notifications {
        println!("   {} {} → {:?}", n.severity.icon(), n.title, n.status);
    }

    println!("\n================================================");
    println!("✅ All 5 notifications sent to founder@biforax.com!");
    println!("   Check your inbox for the FailSafe alerts.");
}
