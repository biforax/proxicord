//! Foundation overhead benchmarks for bmp-common.
//!
//! Measures the cost of canonical BMP operations to ensure Core Orchestrator
//! routing does not introduce unacceptable overhead.
//!
//! Run with: `cargo bench --bench foundation_benchmarks`

use std::hint::black_box;
use std::time::Instant;

use bmp_common::error::BmpError;
use bmp_common::identity::{EngineCapabilities, EngineId, EngineIdentity, EngineVersion};
use bmp_common::lifecycle::LifecycleState;
use bmp_common::lifecycle_manager::LifecycleManager;
use bmp_common::observability::{new_correlation_context, OperationTimer};
use bmp_common::operation::{OperationMeta, OperationRegistryBuilder};
use bmp_common::request::EngineRequest;
use bmp_common::security::{SecurityContext, TenantContext};

fn main() {
    println!("=== BMP Foundation Overhead Benchmarks ===\n");

    // 1. Operation Lookup
    bench_operation_lookup();

    // 2. Registry Lookup
    bench_registry_lookup();

    // 3. Capability Lookup
    bench_capability_lookup();

    // 4. Request Construction
    bench_request_construction();

    // 5. Lifecycle Transition
    bench_lifecycle_transition();

    // 6. Error Conversion
    bench_error_conversion();

    // 7. BMP Dispatch (simulated)
    bench_bmp_dispatch();

    // 8. Security Context Propagation
    bench_security_context();

    // 9. Correlation Context
    bench_correlation_context();

    println!("\n=== Foundation Benchmarks Complete ===");
}

fn build_registry() -> bmp_common::operation::OperationRegistry {
    let mut builder = OperationRegistryBuilder::new();
    // Register a sample of operations for lookup benchmarks
    for i in 0..100 {
        let code = 0x1000 + i;
        builder
            .register(OperationMeta::simple(
                "test_engine",
                &format!("op_{}", i),
                code,
            ))
            .unwrap();
    }
    builder.build()
}

fn bench_operation_lookup() {
    let iterations = 1_000_000;
    let registry = build_registry();

    let start = Instant::now();
    for i in 0..iterations {
        let op = 0x1000 + (i % 100) as u16;
        black_box(registry.get_by_code(op));
    }
    let elapsed = start.elapsed();
    let ops_per_sec = iterations as f64 / elapsed.as_secs_f64();
    let ns_per_op = elapsed.as_nanos() as f64 / iterations as f64;

    println!("Operation Lookup:");
    println!(
        "  {} iterations: {:.0} ops/s, {:.1} ns/op",
        iterations, ops_per_sec, ns_per_op
    );
}

fn bench_registry_lookup() {
    let iterations = 1_000_000;
    let registry = build_registry();

    let start = Instant::now();
    for i in 0..iterations {
        let op = 0x1000 + (i % 100) as u16;
        let meta = registry.get_by_code(op);
        black_box(meta.map(|m| &m.id.engine_name));
    }
    let elapsed = start.elapsed();
    let ops_per_sec = iterations as f64 / elapsed.as_secs_f64();
    let ns_per_op = elapsed.as_nanos() as f64 / iterations as f64;

    println!("\nRegistry Lookup:");
    println!(
        "  {} iterations: {:.0} ops/s, {:.1} ns/op",
        iterations, ops_per_sec, ns_per_op
    );
}

fn bench_capability_lookup() {
    let iterations = 1_000_000;
    let identity = EngineIdentity::new(
        EngineId::new("test-engine").unwrap(),
        "test_engine",
        "Test engine",
        EngineVersion::new("1.0.0"),
        EngineCapabilities::new(vec![
            "memory_graph".to_string(),
            "vector_search".to_string(),
        ]),
        vec![0x1000, 0x1001],
        "domain",
    );

    let start = Instant::now();
    for _ in 0..iterations {
        black_box(identity.capabilities.has("memory_graph"));
    }
    let elapsed = start.elapsed();
    let ops_per_sec = iterations as f64 / elapsed.as_secs_f64();
    let ns_per_op = elapsed.as_nanos() as f64 / iterations as f64;

    println!("\nCapability Lookup:");
    println!(
        "  {} iterations: {:.0} ops/s, {:.1} ns/op",
        iterations, ops_per_sec, ns_per_op
    );
}

fn bench_request_construction() {
    let iterations = 1_000_000;

    let start = Instant::now();
    for i in 0..iterations {
        let mut request = EngineRequest::with_payload(0x1000, "test payload");
        request.namespace_id = format!("tenant_{}", i % 100);
        request.identity_id = format!("user_{}", i % 1000);
        black_box(request);
    }
    let elapsed = start.elapsed();
    let ops_per_sec = iterations as f64 / elapsed.as_secs_f64();
    let ns_per_op = elapsed.as_nanos() as f64 / iterations as f64;

    println!("\nRequest Construction:");
    println!(
        "  {} iterations: {:.0} ops/s, {:.1} ns/op",
        iterations, ops_per_sec, ns_per_op
    );
}

fn bench_lifecycle_transition() {
    let iterations = 1_000_000;
    let manager = LifecycleManager::new("test_engine");

    // Transition through all states once to warm up
    manager
        .transition(LifecycleState::Registered, "warmup")
        .unwrap();
    manager
        .transition(LifecycleState::Validating, "warmup")
        .unwrap();
    manager
        .transition(LifecycleState::Initializing, "warmup")
        .unwrap();
    manager.transition(LifecycleState::Ready, "warmup").unwrap();

    let start = Instant::now();
    for _ in 0..iterations {
        // Simulate a degraded -> ready -> degraded cycle
        let _ = manager.transition(LifecycleState::Degraded, "bench");
        let _ = manager.transition(LifecycleState::Ready, "bench");
    }
    let elapsed = start.elapsed();
    let ops_per_sec = iterations as f64 / elapsed.as_secs_f64();
    let ns_per_op = elapsed.as_nanos() as f64 / iterations as f64;

    println!("\nLifecycle Transition:");
    println!(
        "  {} iterations: {:.0} ops/s, {:.1} ns/op",
        iterations, ops_per_sec, ns_per_op
    );
}

fn bench_error_conversion() {
    let iterations = 1_000_000;

    let start = Instant::now();
    for i in 0..iterations {
        let error = BmpError::InternalError {
            message: format!("error {}", i),
        };
        black_box(error);
    }
    let elapsed = start.elapsed();
    let ops_per_sec = iterations as f64 / elapsed.as_secs_f64();
    let ns_per_op = elapsed.as_nanos() as f64 / iterations as f64;

    println!("\nError Conversion:");
    println!(
        "  {} iterations: {:.0} ops/s, {:.1} ns/op",
        iterations, ops_per_sec, ns_per_op
    );
}

fn bench_bmp_dispatch() {
    let iterations = 1_000_000;
    let registry = build_registry();

    let start = Instant::now();
    for i in 0..iterations {
        let op = 0x1000 + (i % 100) as u16;
        let owner = registry.get_by_code(op).map(|m| &m.id.engine_name);
        black_box(owner);
    }
    let elapsed = start.elapsed();
    let ops_per_sec = iterations as f64 / elapsed.as_secs_f64();
    let ns_per_op = elapsed.as_nanos() as f64 / iterations as f64;

    println!("\nBMP Dispatch (simulated):");
    println!(
        "  {} iterations: {:.0} ops/s, {:.1} ns/op",
        iterations, ops_per_sec, ns_per_op
    );
}

fn bench_security_context() {
    let iterations = 1_000_000;

    let start = Instant::now();
    for i in 0..iterations {
        let tenant = TenantContext::new(format!("tenant_{}", i % 100));
        let ctx = SecurityContext::new(tenant, format!("user_{}", i % 1000), "jwt");
        black_box(ctx);
    }
    let elapsed = start.elapsed();
    let ops_per_sec = iterations as f64 / elapsed.as_secs_f64();
    let ns_per_op = elapsed.as_nanos() as f64 / iterations as f64;

    println!("\nSecurity Context Propagation:");
    println!(
        "  {} iterations: {:.0} ops/s, {:.1} ns/op",
        iterations, ops_per_sec, ns_per_op
    );
}

fn bench_correlation_context() {
    let iterations = 1_000_000;

    let start = Instant::now();
    for i in 0..iterations {
        let ctx = new_correlation_context(
            format!("req_{}", i),
            format!("trace_{}", i % 100),
            "test_engine",
            0x1000,
            format!("tenant_{}", i % 10),
        );
        black_box(ctx);
    }
    let elapsed = start.elapsed();
    let ops_per_sec = iterations as f64 / elapsed.as_secs_f64();
    let ns_per_op = elapsed.as_nanos() as f64 / iterations as f64;

    println!("\nCorrelation Context:");
    println!(
        "  {} iterations: {:.0} ops/s, {:.1} ns/op",
        iterations, ops_per_sec, ns_per_op
    );
}
