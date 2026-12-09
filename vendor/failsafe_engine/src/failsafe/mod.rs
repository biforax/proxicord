//! BIFORAX Fail-Safe Engine
//!
//! This module implements the production-grade, self-protecting, failure-containment system
//! that ensures rhoX remains safe even when components fail.
//!
//! # Safety Invariant
//!
//! No detected, inferred, unknown, compound, or recovery-time failure may cause an
//! uncontrolled safety-boundary crossing, unauthorized permanent mutation, silent
//! critical corruption, or unbounded propagation of failure.

pub mod adversarial_sequencing;
pub mod amplification_analyzer;
pub mod anomaly_detection;
pub mod audit;
pub mod authorization;
pub mod blast_radius_governor;
pub mod byzantine_defense;
pub mod cache_safety;
pub mod canary_restoration;
pub mod capability_engine;
pub mod chaos_laboratory;
pub mod charter;
pub mod clock_defense;
pub mod concurrency_protection;
pub mod correlation_engine;
pub mod coverage_matrix;
pub mod dependency_graph;
pub mod deployment_safety;
pub mod deterministic_testing;
pub mod differential_testing;
pub mod distributed_engine;
pub mod evidence_engine;
pub mod failure_taxonomy;
pub mod forensics;
pub mod human_protection;
pub mod independent_verifier;
pub mod independent_watchdog;
pub mod integrity_defense;
pub mod invariant_engine;
pub mod invariants;
pub mod kernel;
pub mod memory_safety;
pub mod metamorphic_testing;
pub mod model_testing;
pub mod near_miss_learning;
pub mod notification;
pub mod panic_hook;
pub mod prediction_engine;
pub mod production_readiness;
pub mod property_testing;
pub mod quarantine;
pub mod rare_event_simulator;
pub mod recovery;
pub mod recovery_controller;
pub mod recovery_integrity;
pub mod recovery_on_recovery;
pub mod resource_governor;
pub mod retry_storm_protection;
pub mod safety_budget;
pub mod security_containment;
pub mod self_protection;
pub mod shadow_recovery;
pub mod snapshot;
pub mod state_machine;
pub mod taxonomy;
pub mod telemetry;
pub mod transaction_safety;
pub mod unknown_protocol;

// Re-exports for convenience
pub use adversarial_sequencing::{
    AdvFailureEvent, AdvFailureType, AdvSafetyOutcome, AdversarialSequence,
    AdversarialSequenceGenerator, ConcurrencyAmplifier, DepthAmplifier, PressureAmplifier,
    SequenceBuilder, SequenceCategory, SequenceResponse, SequenceSimulator, SequenceStats,
    SequenceTestResult,
};
pub use amplification_analyzer::{
    AmplificationCertification, AmplificationConfig, AmplificationMeasurement, AmplificationStats,
    ContainmentEffectivenessCalculator, FailureAmplificationAnalyzer, Impact, ImpactTracker,
};
pub use anomaly_detection::{
    AnomalyDetectorEnsemble, AnomalyScore, ChangePointDetector, CusumDetector, DetectionResult,
    Detector, EnsembleConfig, EwmaDetector, MadDetector, RateOfChangeDetector,
    TailAnalysisDetector,
};
pub use audit::{AuditEmitter, AuditEntry, AuditEvent, AuditSeverity, AuditStats};
pub use authorization::{
    AccessPermission, AuthorizationBoundary, AuthorizationResult, Component, Namespace,
};
pub use blast_radius_governor::{
    AffectedOperation, BlastRadiusGovernor, BlastRadiusInfo, ContainmentPlan, DataScope,
    FailureEvent, GovernorStats, MutationScope, QuarantineAction,
};
pub use byzantine_defense::{
    ByzantineDefense, ByzantineStats, ByzantineValidationResult, ChecksumValidator,
    ConfidenceLevel, ConsistencyChecker, ConsistencyRule, CriticalOutput, Invariant,
    InvariantChecker, Provenance, ProvenanceVerifier, RangeValidator, SchemaValidator,
    SuggestedAction, ValidationStatus, Validator, Value, VerificationResult,
};
pub use cache_safety::{
    CacheEntry, CacheError, CacheLayer, CacheLayerType, CacheResult, CacheSafety,
    CacheSafetyConfig, CacheSafetyStats, CacheSource, InvalidationEngine, InvalidationResult,
    InvalidationStrategy, NoNullBytesValidator, NonEmptyValidator, PoisoningPrevention,
    SizeValidator, StaleDetector, StalenessResult, StampedeLockResult, StampedePrevention,
    ValueValidator,
};
pub use canary_restoration::{
    CanaryCheckType, CanaryConfig, CanaryError, CanaryObserver, CanaryOutcome, CanaryRestoration,
    CanaryRestorationResult, CanaryStats, CanaryStepResult, CanaryStepStatus, CheckResult,
    DefaultCanaryObserver,
};
pub use capability_engine::{
    CapabilityDegradationEngine, CapabilityEngineStats, CapabilityLevel, CapabilityState,
    DegradationError, DegradationEvent, DegradationRule, Feature,
};
pub use chaos_laboratory::{
    BadConfigurationInjector, CacheCorruptionInjector, ChaosLaboratory, ChaosReport, ChaosResult,
    ChaosSeverity, ChaosStats, ChaosSystemState, ChaosVerificationResult, ClockSkewInjector,
    ComponentHealth, CorruptResponseInjector, CoverageSummary as ChaosCoverageSummary,
    CoverageTracker as ChaosCoverageTracker, CpuStarvationInjector, DeadlockInjector,
    DependencyCrashInjector, DiskFullInjector, DuplicateRequestInjector, ExpectedOutcome,
    FailureInjector, InjectorCategory, NetworkPartitionInjector, PacketLossInjector,
    PartialCommitInjector, ProcessCrashInjector, RamExhaustionInjector,
    ResultVerifier as ChaosResultVerifier, SchemaMismatchInjector, SnapshotCorruptionInjector,
    StaleResponseInjector,
};
pub use charter::{RecoveryAction, SafetyCharter, SafetyInvariant, SafetySeverity, SafetyState};
pub use clock_defense::{
    BoundsCheckResult, CausalOrdering, CausalRule, CausalViolation, ClockDefense,
    ClockDefenseConfig, ClockDefenseStats, ClockError, ClockSanityBounds, ClockValidationResult,
    EventValidationResult, LogicalClock, MonotonicClock, Timestamp, TimestampValidator,
    ValidationViolation,
};
pub use concurrency_protection::{
    ConcurrencyError, ConcurrencyProtection, ConcurrencyStats, ConcurrencyTransaction,
    DeadlockDetector, DeadlockReport, DeadlockResolution, FencingToken, FencingTokenGenerator,
    Lease, LeaseError, LeaseManager, LockError, OptimisticLock, OptimisticLockManager,
    VersionChecker, VersionError,
};
pub use correlation_engine::{
    CascadeInfo, CausalLink, CorrelatedIncident, CorrelationConfig, CorrelationMethod,
    CorrelationResult, CorrelationStats, CorrelationStrength, FailureCorrelationEngine, Incident,
    IncidentFingerprint, IncidentId, Symptom,
};
pub use coverage_matrix::{
    CoverageCell, CoverageConfig, CoverageKey, CoverageMatrix, CoverageSnapshot, CoverageStats,
    CoverageStatus, CoverageTracker, DependencyType as CoverageDependencyType,
    FailureSeverity as CoverageFailureSeverity, FailureType as CoverageFailureType,
    FaultCoverageEngine, Operation as CoverageOperation, RecoveryPath as CoverageRecoveryPath,
    SafetyState as CoverageSafetyState, Subsystem as CoverageSubsystem, TestCase,
    TestCaseGenerator,
};
pub use dependency_graph::{
    BlastRadius as GraphBlastRadius, ComponentType, Criticality, DependencyGraph,
    DependencyGraphBuilder, DependencyNode, EdgeType, FailureMode, GraphEdge, GraphError,
    GraphStats, HealthAggregator, HealthStatus, ResourceBudget, TrustLevel,
};
pub use deployment_safety::{
    AutomaticRollback, CanaryDeployer, CanaryDeployment, CanaryHealthResult, CompatibilityChecker,
    CompatibilityResult, CompatibilityRule, DeployRollbackRecord, DeploymentError,
    DeploymentRecord, DeploymentSafety, DeploymentSafetyConfig, DeploymentSafetyStats,
    DeploymentStatus, FeatureInfo, FeatureNegotiationResult, FeatureNegotiator, MigrationInfo,
    MigrationPreflight, MigrationPreflightResult, RollbackResult, SchemaChange, SchemaGate,
    SchemaGateResult, Version, VersionGate, VersionGateResult,
};
pub use deterministic_testing::{
    DeterminismCertification, DeterminismCertifier, DeterminismConfig, DeterminismStats,
    DeterminismTestCase, DeterminismTestEngine, DeterminismTestResult, Deviation, DeviationKind,
    NondeterminismMarker, OutputHasher, ResultCompactor, SingleRunResult,
};
pub use differential_testing::{
    BehaviorComparator, BehaviorComparison, DiffCertification, DiffFailure, DiffFailureType,
    DiffSafetyResponse, DiffStats, DiffSystemState, DiffTestConfig, DiffTestResult,
    DifferentialTestEngine, ReferenceImplementation, SafetySystem, StepMismatch,
    TestImplementation,
};
pub use distributed_engine::{
    Conflict, ConflictResolutionStrategy, ConflictResolver, DistributedFailureEngine,
    DistributedStats, FencingManager, NodeHealth, NodeId, PartitionDetector, PartitionStatus,
    QuorumPolicy, ReconciliationEngine, ResolutionResult, SafetyAction, StaleReport,
    StaleStateDetector, VectorClock, VersionedState,
};
pub use evidence_engine::{
    BatchVerificationResult, EvidenceBlastRadius, EvidenceEngineConfig, EvidenceEngineStats,
    EvidenceFailureClass, EvidenceFallbackAction, EvidenceHasher, EvidenceSeverity, EvidenceStore,
    EvidenceSystemState, EvidenceVerificationResult, EvidenceVerifier, RecoveryStep,
    SafetyEvidence, SafetyEvidenceEngine,
};
pub use failure_taxonomy::{
    FailureCategory as OldFailureCategory, FailureClassification as OldFailureClassification,
    FailureSeverity as OldFailureSeverity, FailureType,
};
pub use forensics::{
    FingerprintGenerator, ForensicIncidentAction, ForensicIncidentSystem, ForensicStateTransition,
    ForensicStats, IncidentOutcome, IncidentSeverity, IncidentStore, IncidentTrace,
};
pub use human_protection::{
    ActionSeverity, ActionStatus, ApprovalGates, ApprovalRecord, ApprovalRequestResult,
    CheckResult as DeploymentCheckItem, ConfigChange, ConfigValue, ConfigurationValidator,
    DeploymentCheckResult, DeploymentChecker, DeploymentInfo, DestructiveOperation, DryRunResult,
    HumanError, HumanFailureProtection, HumanProtectionConfig, HumanProtectionStats, Migration,
    MigrationVerifier, MigrationVerifyResult, TwoPhaseDestructiveOps, ValueConstraint,
};
pub use independent_verifier::{
    AuthorityRecord, DimensionResult, IndepVerificationEngine, IndepVerificationResult,
    IndependentAuthorityRestorer, IndependentSafetyVerifier, KernelVerification, RecoveryClaim,
    SafetyKernelConnector, VerificationDimension, VerifierStats,
};
pub use independent_watchdog::{
    EmergencyAction, EmergencyEvent, HeartbeatStatus, IndependentWatchdog,
    IndependentWatchdogConfig, ResourceSnapshot, WatchdogStatus,
};
pub use integrity_defense::{
    Checksum, ChecksumVerifier, DataRecord, FieldType, FieldValue, HashAlgorithm,
    IntegrityCheckResult, IntegrityDefense, IntegrityError, IntegrityStats,
    MutationIntegrityChecker, MutationPolicy, MutationRecord, PolicyVerifier, SchemaDefinition,
    SchemaVerifier, Signature, SignatureVerifier,
};
pub use invariant_engine::{
    ContainmentAction, DependencyType, EngineStats, InvariantDependencyGraph, InvariantEdge,
    InvariantEngine, MonotonicCheck, Operation, OperationType, Postcondition, Precondition,
    StateValidator, TemporalValidator, ValidationResult, ViolationRecord,
};
pub use invariants::{
    InvariantCheck, InvariantRegistry, InvariantResult, Mutation, ResourceUsage, SystemState,
    Transaction,
};
pub use kernel::{KernelConfig, KernelError, KernelState, QuarantineStatus, SafetyKernel};
pub use memory_safety::{
    ConsolidationGuard, ContradictionCheckResult, ContradictionDetector, EntropyCheckResult,
    EntropyMonitor, InjectionDetectionResult, InjectionMatch, InjectionPattern,
    MaliciousContentDetector, MaliciousDetectionResult, MaliciousFinding, MemoryError, MemoryNode,
    MemorySafetyConfig, MemorySafetyStats, MemorySystemSafety, NamespaceCheckResult,
    NamespaceController, PromptInjectionDetector, RetrievalFilter, RetrievalFilterResult,
    RetrievalFilteredNode,
};
pub use metamorphic_testing::{
    LoadLevel, MetamorphicConfig, MetamorphicInput, MetamorphicRelation,
    MetamorphicRelationWithChecker, MetamorphicResult, MetamorphicStats, MetamorphicTestEngine,
    MetamorphicTestGenerator, MetamorphicTestReport, MetamorphicTestResult, RelationReport,
    RelationType,
};
pub use model_testing::{
    ComprehensiveTestResult, DivergenceIssue, DivergenceReport, ImplState, ModelBasedTester,
    ModelTestConfig, ModelTestResult, ModelTestStats, SafetyAction as ModelSafetyAction,
    SafetyState as ModelSafetyState, SafetyStateMachine as ModelSafetyStateMachine,
    SequenceGenerator, StateComparator, TransitionResult,
};
pub use near_miss_learning::{
    NearMiss, NearMissChaosScenario, NearMissLearning, NearMissSeverity, NearMissStats,
};
pub use notification::{
    EmailNotification, ErrorLocation, ErrorLocationDetector, EscalationManager, EscalationRecord,
    NotificationCategory, NotificationEngine, NotificationSeverity, NotificationStats,
    NotificationStatus, RemediationStep, RemediationSuggester, ResendConfig, SeverityRouter,
};
pub use panic_hook::{
    global_report_activation, global_report_error, global_report_recovery, global_report_security,
    install_hook,
};
pub use prediction_engine::{
    ErrorRates, FailurePredictionEngine, HealthScore, LatencyProfile, MemoryMetrics,
    PredictionDetail, PredictionResult, PredictionStats, PredictionWeights, ResourcePressure,
    RiskFactor, RiskThresholds, SystemState as PredictionSystemState,
};
pub use production_readiness::{
    CertItem, CertItemStatus, Certification, ProductionReadiness, TestCategory, TestGate,
    TestGateResult, TrinityResult, TrinityRole, TrinityStep, TrinityWorkflow,
};
pub use property_testing::{
    property_no_duplicate_idempotent, property_no_invariant_violation, property_no_panic,
    property_quarantine_cannot_escape, CoverageReport, FuzzResult, FuzzStats, FuzzTestConfig,
    FuzzTestRunner, MalformedInput, PropertyResult, PropertyStats, PropertySystemState,
    PropertyTestConfig, PropertyTestRunner, TestCoverageTracker, TestMutation, XorShift64,
};
pub use quarantine::{
    FabricStats, Quarantine, QuarantineEntry, QuarantineError, QuarantineEvent,
    QuarantineEventType, QuarantineFabric, QuarantineItem, QuarantineLevel, QuarantineStats,
    QuarantineType, SimpleQuarantineItem,
};
pub use rare_event_simulator::{
    CompoundCategory, CompoundFailure, CompoundFailureGenerator, ContainmentExpectation,
    DataIntegrityStatus, EventSequenceGenerator, EventSeverity as RareEventSeverity,
    EventTiming as RareEventTiming, EventType as RareEventType, FailureEvent as RareFailureEvent,
    InvariantViolation as RareInvariantViolation, RareEventConfig, RareEventSimulator,
    ResultAnalyzer, SafetyAction as RareSafetyAction, SafetyResponse, SimulationResult,
    SimulationStats, SystemState as RareSystemState, VerificationResult as RareVerificationResult,
};
pub use recovery::{RecoveryLevel, RecoveryOperation, RecoveryPolicy};
pub use recovery_controller::{
    ActionResult, CanaryTestResults, FailureContext, HealthChecker, RecoveryActionHandler,
    RecoveryConfig, RecoveryContext, RecoveryController, RecoveryError, RecoveryFailureEvent,
    RecoveryFailureSeverity, RecoveryRecord, RecoveryState, RecoveryStats, ShadowTestResults,
    VerificationEngine,
};
pub use recovery_integrity::{
    AuthorityDecision, AuthorityRestorer, Dimension, RecoveryInput, RecoveryIntegrityScore,
    RecoveryIntegrityScorer, RecoveryScorerConfig, RecoveryScorerStats, ZeroToleranceCheck,
};
pub use recovery_on_recovery::{
    ChecksumAlgorithm, FallbackAction, PreservedState as RecoveryPreservedState, RecoveryAttempt,
    RecoveryChain, RecoveryFailure, RecoveryFailureClass, RecoveryFallbackChain,
    RecoveryLevel as DoubleRecoveryLevel, RecoveryLoopDetector, RecoveryOnRecoveryConfig,
    RecoveryOnRecoveryEngine, RecoveryOnRecoveryStats, RecoveryStatus, StatePreserver,
};
pub use resource_governor::{
    AdmissionController, AdmissionRequest, AdmissionResult, AdmissionStats, ExecutionTimer,
    LoadShedder, MemoryAction, MemoryPressureLevel, PriorityQueues, ResourceGovernor,
    ResourceLimits, ResourcePriority, ResourceType,
};
pub use retry_storm_protection::{
    CircuitBreaker, CircuitBreakerState, CircuitBreakerStats, Deduplicator, ExponentialBackoff,
    FullJitter, IdempotencyStore, RetryBudget, RetryDecision, RetryOperationType, RetryRequest,
    RetryStormProtection, StormProtectionStats,
};
pub use safety_budget::{
    BudgetCategory, BudgetCertification, BudgetCheckResult, BudgetStats, BudgetUnit,
    BudgetViolation, SafetyBudget, SafetyBudgetEnforcer,
};
pub use security_containment::{
    AuthAnomalyDetector, AuthAnomalyResult, AuthorizationEnforcer, ContainmentResult,
    ContainmentSafetyAction, NamespaceBoundaryEnforcer, NamespaceTransitionResult, RateLimitResult,
    RateLimiter, ReplayCheckResult, ReplayProtection, SecurityAuthorizationResult,
    SecurityContainmentConfig, SecurityContainmentStats, SecurityFailure,
    SecurityFailureContainment, SecurityFailureType, SecuritySeverity, SecuritySignatureVerifier,
    SignatureVerifyResult,
};
pub use self_protection::{
    FailSafeSelfProtection, FailSafeSubsystem, HealthMonitor, Heartbeat, HeartbeatConfig,
    RepairAction, RepairRecord, SelfHealer, SelfHealth, SelfProtectionConfig, SelfProtectionStats,
    SubsystemHealth, Watchdog,
};
pub use shadow_recovery::{
    ComparisonConfig, ComparisonEngine, ComparisonResult, HealthMetrics, InvariantViolation,
    MirrorConfig, MirroredTraffic, RequestMismatch, RequestResult, ShadowConfig, ShadowError,
    ShadowInvariantChecker, ShadowRecovery, ShadowResult, ShadowRun, ShadowStats, TrafficMirror,
    ViolationSeverity,
};
pub use snapshot::{
    AtomicPublisher, IntegrityStatus, IntegrityVerifier, Snapshot, SnapshotError, SnapshotMetadata,
    SnapshotStats, SnapshotStore, SnapshotStoreConfig, SnapshotSystem, SnapshotVersion,
};
pub use state_machine::{SafetyStateMachine, StateTransition, TransitionEvent};
pub use taxonomy::{
    BlastRadius, ContainmentStrategy, FailureCategory, FailureClass, FailureClassRisk,
    FailureClassification, FailureClassifier, FailureRisk, FailureSeverity, FallbackType,
    RiskLevel,
};
pub use telemetry::{
    AppMetrics, Counter, Gauge, HashChain, Histogram, IntegrityChecker, MemorySignals, PerfMetrics,
    ResourceMetrics, RingBuffer, TelemetryAggregation, TelemetryConfig, TelemetryFabric,
    TelemetryPoint, TelemetrySource, TelemetryStats,
};
pub use transaction_safety::{
    CommitResult, CompensatingTransaction, CompensatingTransactionStore, CompensationStats,
    PrepareResult, RollbackHandler, RollbackRecord, RollbackStats, TransactionError,
    TransactionManager, TransactionPhase, TransactionRecord, TransactionSafety,
    TransactionSafetyStats, TransactionStatus, TxManagerStats, TxValidationResult, VerifyResult,
};
pub use unknown_protocol::{
    FailureScope, FallbackMode, ForensicCapturer, ForensicTrace, PreservedState, QuarantineHandler,
    SafeStatePreserver, UnknownDetector, UnknownFailure, UnknownFailureProtocol,
    UnknownHandlingResult, UnknownProtocolConfig, UnknownProtocolStats,
};
