# BIFORAX Fail-Safe Engine — State Machine

## Version: 1.0.0

---

## 1. Safety States

The Fail-Safe Engine operates with the following safety states:

```
NORMAL → DEGRADED → SUSPECTED → PROTECTIVE → CONTAINING → QUARANTINED
                                                    ↓
                                            EMERGENCY_READ_ONLY
                                                    ↓
                                              RECOVERING
                                                    ↓
                                              PROBATION
                                                    ↓
                                              VERIFIED → NORMAL
```

---

## 2. State Definitions

### NORMAL
```
Description: System operating at full capacity.
Capabilities: All operations permitted.
Transitions: 
  → DEGRADED (warning detected)
  → SUSPECTED (anomaly detected)
  → EMERGENCY_READ_ONLY (catastrophic threat)
Monitoring: Standard telemetry
```

### DEGRADED
```
Description: Some features disabled or reduced.
Capabilities: Reduced operation set.
Transitions:
  → NORMAL (issue resolved)
  → SUSPECTED (anomaly detected)
  → PROTECTIVE (multiple issues)
Monitoring: Enhanced telemetry
```

### SUSPECTED
```
Description: Under investigation for potential failure.
Capabilities: Restricted operations.
Transitions:
  → NORMAL (investigation clears)
  → DEGRADED (investigation finds minor issues)
  → PROTECTIVE (investigation confirms problems)
  → CONTAINING (immediate threat identified)
Monitoring: Maximum telemetry
```

### PROTECTIVE
```
Description: Preventive measures active.
Capabilities: Safety-critical operations only.
Transitions:
  → DEGRADED (preventive measures successful)
  → CONTAINING (failure confirmed)
  → EMERGENCY_READ_ONLY (imminent threat)
Monitoring: Maximum telemetry + forensic capture
```

### CONTAINING
```
Description: Failure is being isolated.
Capabilities: Only containment operations.
Transitions:
  → QUARANTINED (isolation complete)
  → RECOVERING (isolation successful)
  → EMERGENCY_READ_ONLY (containment failing)
Monitoring: Maximum telemetry + forensic capture + watchdog override
```

### QUARANTINED
```
Description: Component fully isolated.
Capabilities: None (component cannot operate).
Transitions:
  → RECOVERING (recovery initiated)
  → DEGRADED (partial recovery)
Monitoring: Independent verification only
```

### EMERGENCY_READ_ONLY
```
Description: No writes allowed. Emergency state.
Capabilities: Read-only operations only.
Transitions:
  → RECOVERING (emergency resolved)
  → CONTAINING (emergency stabilized)
Monitoring: All systems maximum + external alert
```

### RECOVERING
```
Description: Restoration in progress.
Capabilities: Recovery operations only.
Transitions:
  → PROBATION (recovery complete)
  → CONTAINING (recovery failed)
  → EMERGENCY_READ_ONLY (recovery critical failure)
Monitoring: Recovery verification + state preservation
```

### PROBATION
```
Description: Restored but under close monitoring.
Capabilities: Full operation with enhanced monitoring.
Transitions:
  → VERIFIED (probation passed)
  → NORMAL (probation passed, extended period)
  → DEGRADED (issues detected during probation)
  → SUSPECTED (anomaly during probation)
Monitoring: Enhanced telemetry + anomaly detection
```

### VERIFIED
```
Description: Full trust restored after successful recovery.
Capabilities: Full operation.
Transitions:
  → NORMAL (verification complete)
  → PROBATION (periodic re-verification)
Monitoring: Standard telemetry
```

---

## 3. Forbidden Transitions

The following transitions are explicitly forbidden:

| From | To | Reason |
|------|-----|--------|
| QUARANTINED | NORMAL | Must go through recovery |
| QUARANTINED | VERIFIED | Must go through recovery |
| EMERGENCY_READ_ONLY | NORMAL | Must go through recovery |
| RECOVERING | NORMAL | Must go through verification |
| PROBATION | NORMAL | Must go through verification |

---

## 4. State Machine Properties

### 4.1 Deterministic
For any given state and event, there is exactly one target state.

### 4.2 Safe
Every reachable state is a valid safety state.

### 4.3 Liveness
From any state, it is eventually possible to reach NORMAL.

### 4.4 Monitored
Every state transition is logged and verified.

---

## 5. Transition Events

| Event | Trigger | Source States | Target State |
|-------|---------|---------------|--------------|
| WARNING_DETECTED | Anomaly detector | NORMAL | DEGRADED |
| ANOMALY_DETECTED | Anomaly detector | NORMAL, DEGRADED | SUSPECTED |
| FAILURE_CONFIRMED | Invariant engine | SUSPECTED | CONTAINING |
| CONTAINMENT_COMPLETE | Containment fabric | CONTAINING | QUARANTINED |
| RECOVERY_INITIATED | Recovery controller | QUARANTINED | RECOVERING |
| RECOVERY_COMPLETE | Recovery controller | RECOVERING | PROBATION |
| VERIFICATION_PASSED | Watchdog | PROBATION | VERIFIED |
| VERIFICATION_COMPLETE | Watchdog | VERIFIED | NORMAL |
| ISSUE_RESOLVED | Anomaly detector | DEGRADED, SUSPECTED | NORMAL |
| THREAT_RESOLVED | Security monitor | EMERGENCY_READ_ONLY | RECOVERING |
| CATASTROPHIC_THREAT | Security monitor | Any | EMERGENCY_READ_ONLY |

---

## 6. Implementation Notes

- State transitions are atomic and logged before execution.
- The watchdog can force transitions to EMERGENCY_READ_ONLY from any state.
- The safety kernel can block any transition that violates invariants.
- All transitions must be idempotent.
