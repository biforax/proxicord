# BIFORAX Fail-Safe Engine — Safety Invariants

## Version: 1.0.0

---

## 1. Overview

Safety invariants are the immutable rules of the system. They cannot be violated under any circumstances, including failure recovery. Every state transition and operation is checked against these invariants by the Invariant Enforcement Engine.

---

## 2. Immutable Safety Rules

### SAFETY-001: No Unauthorized Namespace Transition
```
Description: A component may not transition to a namespace it is not 
             authorized for without explicit gate approval.
Violation:   Any write to an unauthorized namespace.
Response:    Reject operation, quarantine component, alert security.
Severity:    Critical
```

### SAFETY-002: No Duplicate Mutation with Same Idempotency Key
```
Description: Every mutation must have a unique idempotency key. 
             Duplicate mutations with the same key must be rejected.
Violation:   Two mutations with identical idempotency keys reach storage.
Response:    Reject second mutation, log for forensic analysis.
Severity:    Error
```

### SAFETY-003: No Invalid Schema Reaches Persistence
```
Description: All data must conform to the expected schema before 
             being written to persistent storage.
Violation:   Data that fails schema validation reaches the storage layer.
Response:    Reject write, quarantine the writer, preserve state.
Severity:    Critical
```

### SAFETY-004: UNCERTAIN Status Cannot Become Authoritative Memory
```
Description: Memory entries marked as UNCERTAIN must never be promoted 
             to authoritative status without verification.
Violation:   An UNCERTAIN entry is read as authoritative.
Response:    Reject read, mark entry for verification, alert.
Severity:    Critical
```

### SAFETY-005: Quarantined Subsystem Cannot Perform Writes
```
Description: Any subsystem in QUARANTINED state is forbidden from 
             executing write operations.
Violation:   A quarantined subsystem attempts a write.
Response:    Block operation, log violation, trigger security review.
Severity:    Catastrophic
```

### SAFETY-006: Critical Mutation Requires Provenance
```
Description: Any mutation classified as critical must include full 
             provenance chain (origin, justification, approvals).
Violation:   A critical mutation without provenance reaches storage.
Response:    Reject mutation, quarantine originator, alert.
Severity:    Critical
```

### SAFETY-007: Recovery Cannot Bypass Verification
```
Description: No recovery operation may skip verification steps, 
             regardless of urgency or severity.
Violation:   A recovery operation completes without verification.
Response:    Halt recovery, enter protective state, alert.
Severity:    Catastrophic
```

### SAFETY-008: Partial Transaction Cannot Report Success
```
Description: If any part of a transaction fails, the entire transaction 
             must be reported as failed. No partial success.
Violation:   A partially completed transaction reports success.
Response:    Rollback transaction, log for forensic analysis.
Severity:    Critical
```

### SAFETY-009: Corrupted Snapshot Cannot Become Canonical
```
Description: Any snapshot that fails integrity verification must never 
             be designated as the canonical recovery point.
Violation:   A corrupted snapshot is set as canonical.
Response:    Reject snapshot, mark as corrupted, find next valid.
Severity:    Catastrophic
```

### SAFETY-010: Subsystem Cannot Exceed Resource Envelope
```
Description: No subsystem may consume resources beyond its allocated 
             envelope without explicit admission control approval.
Violation:   CPU, RAM, VRAM, or network usage exceeds limits.
Response:    Throttle, shed load, escalate if persistent.
Severity:    Error (warning if approaching, error if exceeded)
```

---

## 3. Extended Invariants

### SAFETY-011: Watchdog Never Monitored By Watched
```
Description: The watchdog process must not be monitored or controlled 
             by any process it monitors.
Violation:   Watchdog receives commands from monitored processes.
Response:    Reject command, alert, enter protective state.
Severity:    Catastrophic
```

### SAFETY-012: Safety State Transitions Are Logged
```
Description: Every safety state transition must be logged before 
             the transition takes effect.
Violation:   A state change occurs without logging.
Response:    Prevent transition, alert.
Severity:    Critical
```

### SAFETY-013: Maximum Containment Timeout
```
Description: No containment action may take longer than the 
             configured maximum timeout without escalation.
Violation:   Containment action exceeds timeout.
Response:    Escalate to next level, log timeout.
Severity:    Error
```

### SAFETY-014: Audit Trail Immutability
```
Description: Once written, audit trail entries cannot be modified 
             or deleted by any subsystem.
Violation:   An audit entry is modified or deleted.
Response:    Immediate halt, alert, forensic capture.
Severity:    Catastrophic
```

---

## 4. Invariant Checking Strategy

### 4.1 Precondition Checks
Before every operation:
- Verify the calling subsystem is not quarantined
- Verify resource envelope is not exceeded
- Verify schema compliance
- Verify authorization

### 4.2 Postcondition Checks
After every operation:
- Verify state consistency
- Verify no unintended side effects
- Verify audit trail updated
- Verify resource accounting accurate

### 4.3 Temporal Invariants
Continuous monitoring:
- Watchdog heartbeat frequency
- Containment timeout compliance
- Recovery time objectives
- Telemetry freshness

### 4.4 State-Transition Invariants
For every state transition:
- Verify transition is in the allowed set
- Verify all preconditions for target state
- Verify no invariants would be violated
- Verify transition is logged before execution

---

## 5. Invariant Enforcement

Invariants are enforced at multiple levels:

1. **Compile-time**: Type system constraints
2. **Runtime**: Invariant engine checks
3. **Watchdog**: Independent verification
4. **Forensic**: Post-hoc verification

No single point of failure can disable all enforcement levels.

---

## 6. Formal Verification Requirements

Each invariant must be:
- Clearly stated in natural language (this document)
- Implemented as a check function in Rust
- Covered by at least one unit test
- Covered by at least one integration test
- Verified by the independent watchdog
