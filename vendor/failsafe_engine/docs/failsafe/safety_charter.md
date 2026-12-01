# BIFORAX Fail-Safe Engine — Safety Charter

## Version: 1.0.0
## Status: Phase 0 — Foundation

---

## 1. Executive Summary

The Fail-Safe Engine is the autonomous safety guardian for rhoX v5.1+. Its sole purpose is to detect, contain, and recover from any failure that could compromise safety boundaries, corrupt state, or propagate unbounded. This charter establishes the non-negotiable principles that govern all implementation.

---

## 2. Core Safety Invariant

```
┌──────────────────────────────────────────────────────────────┐
│                    FAIL-SAFE INVARIANT                        │
│                                                              │
│ No detected, inferred, unknown, compound, or recovery-time   │
│ failure may cause an uncontrolled safety-boundary crossing,   │
│ unauthorized permanent mutation, silent critical corruption, │
│ or unbounded propagation of failure.                         │
│                                                              │
│ When safety cannot be proven:                                │
│                         STOP                                  │
│                         ↓                                     │
│                      CONTAIN                                  │
│                         ↓                                     │
│                    PRESERVE STATE                             │
│                         ↓                                     │
│                     FALLBACK                                  │
│                         ↓                                     │
│                     VERIFY                                   │
│                         ↓                                     │
│                    RECOVER                                   │
└──────────────────────────────────────────────────────────────┘
```

---

## 3. Non-Negotiable Principles

### 3.1 Principle of Proven Safety
Every state transition in the system must be provably safe. When a proof cannot be constructed, the system must halt the transition and enter a protective state.

### 3.2 Principle of Minimal Trust
No component is trusted by default. Trust is earned through verification and revoked upon anomaly detection.

### 3.3 Principle of Containment First
When a failure is detected, containment takes priority over recovery. A contained failure cannot propagate. An uncontained failure can cause cascading collapse.

### 3.4 Principle of State Preservation
Before any corrective action, the current state must be preserved. This ensures recovery is always possible.

### 3.5 Principle of Observable Safety
All safety-relevant decisions, transitions, and anomalies must be observable through the telemetry fabric. Silent failure is a critical safety violation.

### 3.6 Principle of Idempotent Recovery
Recovery operations must be idempotent. Repeated application of a recovery action must not cause harm.

### 3.7 Principle of Degraded Operation
The system must have defined degraded modes. Partial operation is preferred over total failure.

---

## 4. Safety Classification

| Level | Classification | Response Time | Examples |
|-------|---------------|---------------|----------|
| 0 | Catastrophic | Immediate halt | Uncontrolled safety-boundary crossing, data loss |
| 1 | Critical | < 100ms | Invariant violation, corruption detected |
| 2 | Error | < 1s | Component failure, timeout exceeded |
| 3 | Warning | < 10s | Degraded performance, near-miss |
| 4 | Info | Best-effort | Normal operation telemetry |

---

## 5. Safety Guarantees

### 5.1 Liveness Guarantees
- The system will always progress toward a safe state.
- Recovery will eventually complete or escalate to human intervention.
- The watchdog will always be operational.

### 5.2 Safety Guarantees
- No write will execute against a quarantined subsystem.
- No unverified snapshot will become canonical.
- No partial transaction will report success.
- No corrupted data will reach authoritative storage.

### 5.3 Timeliness Guarantees
- Safety invariants are checked within the specified latency budget.
- Containment actions execute within the response time for their severity level.
- Telemetry is flushed within the configured interval.

---

## 6. Charter Governance

- This charter cannot be modified without explicit safety review.
- All implementation code must reference the applicable charter principle.
- Any deviation from this charter requires a formal safety waiver.

---

## 7. Acceptance Criteria (Phase 0 Gate)

- [ ] All safety states defined and documented
- [ ] All invariants specified with check functions
- [ ] Failure taxonomy complete
- [ ] Threat model reviewed
- [ ] Recovery policies documented
- [ ] No implementation proceeds until charter is stable
