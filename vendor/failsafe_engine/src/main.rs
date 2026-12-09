//! BIFORAX Fail-Safe Engine - Main Entry Point

use biforax_failsafe_engine::failsafe::{
    InvariantRegistry, SafetyState, SafetyStateMachine, SystemState, TransitionEvent,
};

fn main() {
    println!("🛡️  BIFORAX Fail-Safe Engine v5.1+");
    println!("==================================\n");

    // Initialize the safety state machine
    let mut sm = SafetyStateMachine::new();
    println!("✅ State machine initialized: {}", sm.current_state());

    // Initialize invariant registry
    let registry = InvariantRegistry::standard();
    println!(
        "✅ Invariant registry loaded: {} invariants",
        registry.count()
    );

    // Check invariants with clean state
    let state = SystemState::default();
    let results = registry.check_all(&state);
    let all_pass = results.iter().all(|r| r.is_passed());
    println!("✅ All invariants pass: {}", all_pass);

    // Demonstrate state transitions
    println!("\n--- State Transition Demo ---");

    // Normal → Degraded
    let result = sm.transition(TransitionEvent::WarningDetected {
        component: "memory_manager".to_string(),
        message: "High memory usage detected".to_string(),
    });
    println!(
        "Transition: {} → {} (result: {:?})",
        SafetyState::Normal,
        sm.current_state(),
        result
    );

    // Degraded → Suspected
    let result = sm.transition(TransitionEvent::AnomalyDetected {
        component: "memory_manager".to_string(),
        message: "Memory leak suspected".to_string(),
    });
    println!(
        "Transition: DEGRADED → {} (result: {:?})",
        sm.current_state(),
        result
    );

    // Show transition history
    println!("\n--- Transition History ---");
    for (i, transition) in sm.history().iter().enumerate() {
        println!("{}. {}", i + 1, transition);
    }

    println!("\n✅ Phase 0: Safety Charter & Failure Philosophy - Complete");
}
