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

pub mod charter;
pub mod state_machine;
pub mod invariants;
pub mod recovery;
pub mod failure_taxonomy;
pub mod kernel;
pub mod audit;
pub mod authorization;
pub mod resource_governor;
pub mod invariant_engine;
pub mod taxonomy;
pub mod telemetry;
pub mod anomaly_detection;
pub mod prediction_engine;
pub mod correlation_engine;
pub mod dependency_graph;
pub mod blast_radius_governor;
pub mod capability_engine;
pub mod retry_storm_protection;
pub mod concurrency_protection;
pub mod distributed_engine;
pub mod integrity_defense;
pub mod quarantine;
pub mod byzantine_defense;
pub mod transaction_safety;
pub mod snapshot;
pub mod recovery_controller;
pub mod shadow_recovery;
pub mod canary_restoration;
pub mod unknown_protocol;
pub mod human_protection;
pub mod deployment_safety;
pub mod clock_defense;
pub mod cache_safety;
pub mod memory_safety;
pub mod security_containment;
pub mod chaos_laboratory;
pub mod property_testing;
pub mod model_testing;
pub mod coverage_matrix;
pub mod rare_event_simulator;
pub mod recovery_on_recovery;
pub mod self_protection;
pub mod independent_watchdog;
pub mod forensics;
pub mod near_miss_learning;
pub mod production_readiness;
pub mod evidence_engine;
pub mod metamorphic_testing;
pub mod differential_testing;
pub mod deterministic_testing;
pub mod adversarial_sequencing;
pub mod safety_budget;
pub mod amplification_analyzer;
pub mod recovery_integrity;
pub mod independent_verifier;
pub mod notification;
pub mod panic_hook;

// Re-exports for convenience
pub use charter::{SafetyState, SafetySeverity, SafetyInvariant, SafetyCharter, RecoveryAction};
pub use state_machine::{SafetyStateMachine, StateTransition, TransitionEvent};
pub use invariants::{InvariantCheck, InvariantResult, InvariantRegistry, SystemState, ResourceUsage, Mutation, Transaction};
pub use recovery::{RecoveryPolicy, RecoveryLevel, RecoveryOperation};
pub use failure_taxonomy::{FailureCategory as OldFailureCategory, FailureSeverity as OldFailureSeverity, FailureType, FailureClassification as OldFailureClassification};
pub use kernel::{SafetyKernel, KernelConfig, KernelError, KernelState, QuarantineStatus};
pub use audit::{AuditEmitter, AuditEntry, AuditEvent, AuditSeverity, AuditStats};
pub use authorization::{AuthorizationBoundary, AuthorizationResult, AccessPermission, Component, Namespace};
pub use resource_governor::{
    ResourceGovernor, ResourceLimits, ExecutionTimer,
    ResourceType, ResourcePriority,
    AdmissionResult, AdmissionRequest, AdmissionStats, AdmissionController,
    PriorityQueues, LoadShedder, MemoryPressureLevel, MemoryAction,
};
pub use invariant_engine::{
    InvariantEngine, ValidationResult, ContainmentAction,
    Precondition, Postcondition, StateValidator, TemporalValidator,
    MonotonicCheck, InvariantDependencyGraph, InvariantEdge, DependencyType,
    Operation, OperationType, ViolationRecord, EngineStats,
};
pub use taxonomy::{
    FailureClass, FailureCategory, FailureSeverity, BlastRadius,
    FailureRisk, RiskLevel, ContainmentStrategy, FallbackType,
    FailureClassification, FailureClassifier, FailureClassRisk,
};
pub use telemetry::{
    TelemetryFabric, TelemetryPoint, TelemetryConfig, TelemetryStats,
    TelemetrySource, TelemetryAggregation, IntegrityChecker,
    AppMetrics, PerfMetrics, ResourceMetrics, MemorySignals,
    Gauge, Counter, Histogram, RingBuffer, HashChain,
};
pub use anomaly_detection::{
    AnomalyDetectorEnsemble, AnomalyScore, DetectionResult,
    Detector, EnsembleConfig,
    EwmaDetector, CusumDetector, MadDetector, ChangePointDetector,
    TailAnalysisDetector, RateOfChangeDetector,
};
pub use prediction_engine::{
    FailurePredictionEngine, PredictionResult, PredictionDetail,
    PredictionWeights, PredictionStats, RiskThresholds, RiskFactor,
    SystemState as PredictionSystemState, HealthScore, ResourcePressure,
    ErrorRates, LatencyProfile, MemoryMetrics,
};
pub use correlation_engine::{
    FailureCorrelationEngine, CorrelationResult, CascadeInfo,
    CorrelationConfig, CorrelationStats, CorrelationMethod, CorrelationStrength,
    Incident, IncidentId, Symptom, IncidentFingerprint,
    CausalLink, CorrelatedIncident,
};
pub use dependency_graph::{
    DependencyGraph, DependencyNode, GraphEdge, DependencyGraphBuilder,
    ComponentType, Criticality, TrustLevel, BlastRadius as GraphBlastRadius,
    EdgeType, FailureMode, HealthStatus, ResourceBudget,
    GraphStats, GraphError, HealthAggregator,
};
pub use blast_radius_governor::{
    BlastRadiusGovernor, BlastRadiusInfo, FailureEvent, ContainmentPlan,
    QuarantineAction, GovernorStats, DataScope, MutationScope, AffectedOperation,
};
pub use capability_engine::{
    CapabilityDegradationEngine, CapabilityLevel, CapabilityState,
    Feature, DegradationRule, DegradationEvent, DegradationError, CapabilityEngineStats,
};
pub use retry_storm_protection::{
    RetryStormProtection, ExponentialBackoff, FullJitter, RetryBudget,
    CircuitBreaker, CircuitBreakerState, CircuitBreakerStats,
    IdempotencyStore, Deduplicator, RetryOperationType,
    RetryDecision, RetryRequest, StormProtectionStats,
};
pub use distributed_engine::{
    DistributedFailureEngine, DistributedStats, PartitionStatus,
    SafetyAction, VectorClock, NodeId, NodeHealth,
    PartitionDetector, StaleStateDetector, StaleReport,
    QuorumPolicy, ConflictResolver, ConflictResolutionStrategy,
    Conflict, VersionedState, ResolutionResult,
    FencingManager, ReconciliationEngine,
};
pub use integrity_defense::{
    IntegrityDefense, IntegrityError, IntegrityStats, IntegrityCheckResult,
    ChecksumVerifier, Checksum, HashAlgorithm,
    SignatureVerifier, Signature,
    SchemaVerifier, SchemaDefinition, FieldType, DataRecord, FieldValue,
    PolicyVerifier, MutationPolicy, MutationRecord, MutationIntegrityChecker,
};
pub use quarantine::{
    QuarantineFabric, Quarantine, QuarantineItem, SimpleQuarantineItem,
    QuarantineEntry, QuarantineLevel, QuarantineType,
    QuarantineEvent, QuarantineEventType, QuarantineError, QuarantineStats,
    FabricStats,
};
pub use byzantine_defense::{
    ByzantineDefense, ByzantineStats, CriticalOutput, VerificationResult,
    SuggestedAction, Value, Provenance, ValidationStatus, ConfidenceLevel,
    Validator, RangeValidator, SchemaValidator, ChecksumValidator,
    ConsistencyChecker, ConsistencyRule, ProvenanceVerifier,
    InvariantChecker, Invariant, ByzantineValidationResult,
};
pub use concurrency_protection::{
    ConcurrencyProtection, ConcurrencyStats, ConcurrencyError,
    VersionChecker, VersionError,
    FencingToken, FencingTokenGenerator, OptimisticLock, OptimisticLockManager,
    LockError, DeadlockDetector, DeadlockReport, DeadlockResolution,
    LeaseManager, Lease, LeaseError, ConcurrencyTransaction,
};
pub use transaction_safety::{
    TransactionSafety, TransactionManager, RollbackHandler,
    CompensatingTransactionStore, CompensatingTransaction,
    TransactionPhase, TransactionStatus, TransactionError,
    PrepareResult, CommitResult, TxValidationResult, VerifyResult,
    TransactionRecord, RollbackRecord, TxManagerStats, RollbackStats,
    CompensationStats, TransactionSafetyStats,
};
pub use snapshot::{
    SnapshotSystem, Snapshot, SnapshotStore, SnapshotStoreConfig,
    IntegrityVerifier, AtomicPublisher, SnapshotMetadata,
    SnapshotVersion, SnapshotError, SnapshotStats, IntegrityStatus,
};
pub use recovery_controller::{
    RecoveryController, RecoveryState, RecoveryConfig, RecoveryStats,
    RecoveryFailureEvent, RecoveryFailureSeverity, FailureContext, ActionResult,
    RecoveryError, RecoveryRecord, RecoveryContext, ShadowTestResults,
    CanaryTestResults, RecoveryActionHandler, HealthChecker, VerificationEngine,
};
pub use shadow_recovery::{
    ShadowRecovery, ShadowResult, ShadowError, ShadowConfig, ShadowStats,
    ShadowRun, TrafficMirror, MirrorConfig, ComparisonEngine, ComparisonConfig,
    ComparisonResult, ShadowInvariantChecker, InvariantViolation, ViolationSeverity,
    HealthMetrics, MirroredTraffic, RequestResult, RequestMismatch,
};
pub use canary_restoration::{
    CanaryRestoration, CanaryConfig, CanaryRestorationResult, CanaryStepResult,
    CanaryStepStatus, CanaryOutcome, CanaryCheckType, CanaryError,
    CheckResult, CanaryStats, CanaryObserver, DefaultCanaryObserver,
};
pub use unknown_protocol::{
    UnknownFailureProtocol, UnknownProtocolConfig, UnknownProtocolStats,
    UnknownFailure, UnknownHandlingResult, UnknownDetector,
    SafeStatePreserver, QuarantineHandler, ForensicCapturer,
    ForensicTrace, FailureScope, FallbackMode, PreservedState,
};
pub use human_protection::{
    HumanFailureProtection, HumanProtectionConfig, HumanProtectionStats,
    HumanError, ConfigChange, ConfigValue, DestructiveOperation,
    ActionSeverity, ActionStatus, DryRunResult, DeploymentInfo,
    DeploymentCheckResult, CheckResult as DeploymentCheckItem, Migration, MigrationVerifyResult,
    ApprovalGates, ApprovalRequestResult, ApprovalRecord,
    ConfigurationValidator, DeploymentChecker, MigrationVerifier,
    TwoPhaseDestructiveOps, ValueConstraint,
};
pub use deployment_safety::{
    DeploymentSafety, DeploymentSafetyConfig, DeploymentSafetyStats,
    Version, DeploymentStatus, DeploymentError, DeploymentRecord,
    CompatibilityChecker, CompatibilityResult, CompatibilityRule,
    FeatureNegotiator, FeatureInfo, FeatureNegotiationResult,
    MigrationPreflight, MigrationInfo, MigrationPreflightResult,
    CanaryDeployer, CanaryDeployment, CanaryHealthResult,
    AutomaticRollback, DeployRollbackRecord, RollbackResult,
    SchemaGate, SchemaChange, SchemaGateResult,
    VersionGate, VersionGateResult,
};
pub use clock_defense::{
    ClockDefense, ClockDefenseConfig, ClockDefenseStats,
    ClockError, Timestamp, MonotonicClock, LogicalClock,
    TimestampValidator, ClockValidationResult, ValidationViolation,
    ClockSanityBounds, BoundsCheckResult,
    CausalOrdering, CausalRule, CausalViolation,
    EventValidationResult,
};
pub use cache_safety::{
    CacheSafety, CacheSafetyConfig, CacheSafetyStats,
    CacheEntry, CacheSource, CacheLayerType, CacheLayer,
    CacheResult, CacheError, StaleDetector, StalenessResult,
    PoisoningPrevention, InvalidationEngine, InvalidationStrategy,
    InvalidationResult, StampedePrevention, StampedeLockResult,
    ValueValidator, NonEmptyValidator, SizeValidator, NoNullBytesValidator,
};
pub use memory_safety::{
    MemorySystemSafety, MemorySafetyConfig, MemorySafetyStats,
    MemoryNode, MemoryError,
    NamespaceController, NamespaceCheckResult,
    ConsolidationGuard,
    PromptInjectionDetector, InjectionPattern, InjectionDetectionResult, InjectionMatch,
    MaliciousContentDetector, MaliciousDetectionResult, MaliciousFinding,
    ContradictionDetector, ContradictionCheckResult,
    RetrievalFilter, RetrievalFilterResult, RetrievalFilteredNode,
    EntropyMonitor, EntropyCheckResult,
};
pub use security_containment::{
    SecurityFailureContainment, SecurityContainmentConfig, SecurityContainmentStats,
    SecurityFailure, SecurityFailureType, SecuritySeverity, ContainmentSafetyAction,
    ContainmentResult,
    AuthAnomalyDetector, AuthAnomalyResult,
    AuthorizationEnforcer, SecurityAuthorizationResult,
    ReplayProtection, ReplayCheckResult,
    SecuritySignatureVerifier, SignatureVerifyResult,
    NamespaceBoundaryEnforcer, NamespaceTransitionResult,
    RateLimiter, RateLimitResult,
};
pub use chaos_laboratory::{
    ChaosLaboratory, ChaosReport, ChaosResult, ChaosStats,
    ChaosSeverity, ExpectedOutcome, ChaosSystemState, ComponentHealth,
    FailureInjector, InjectorCategory,
    CoverageTracker as ChaosCoverageTracker, CoverageSummary as ChaosCoverageSummary, ResultVerifier as ChaosResultVerifier, ChaosVerificationResult,
    CpuStarvationInjector, RamExhaustionInjector, DiskFullInjector,
    NetworkPartitionInjector, PacketLossInjector, ProcessCrashInjector,
    DependencyCrashInjector, CorruptResponseInjector, StaleResponseInjector,
    DuplicateRequestInjector, PartialCommitInjector, DeadlockInjector,
    ClockSkewInjector, BadConfigurationInjector, SchemaMismatchInjector,
    CacheCorruptionInjector, SnapshotCorruptionInjector,
};
pub use property_testing::{
    PropertyTestRunner, PropertyTestConfig, PropertyStats, PropertyResult,
    FuzzTestRunner, FuzzTestConfig, FuzzResult, FuzzStats,
    MalformedInput, TestMutation, PropertySystemState,
    TestCoverageTracker, CoverageReport,
    XorShift64,
    property_no_panic, property_no_invariant_violation,
    property_no_duplicate_idempotent, property_quarantine_cannot_escape,
};
pub use model_testing::{
    SafetyStateMachine as ModelSafetyStateMachine,
    ModelBasedTester, SequenceGenerator,
    SafetyState as ModelSafetyState, SafetyAction as ModelSafetyAction,
    ModelTestConfig, ModelTestStats, ModelTestResult,
    ComprehensiveTestResult, ImplState,
    StateComparator, TransitionResult,
    DivergenceReport, DivergenceIssue,
};
pub use coverage_matrix::{
    FaultCoverageEngine, CoverageMatrix, CoverageTracker,
    CoverageCell, CoverageKey, CoverageConfig, CoverageStats,
    CoverageStatus, CoverageSnapshot, TestCaseGenerator, TestCase,
    FailureType as CoverageFailureType, FailureSeverity as CoverageFailureSeverity,
    Subsystem as CoverageSubsystem, Operation as CoverageOperation,
    SafetyState as CoverageSafetyState, DependencyType as CoverageDependencyType,
    RecoveryPath as CoverageRecoveryPath,
};
pub use rare_event_simulator::{
    RareEventSimulator, RareEventConfig, SimulationResult, SimulationStats,
    CompoundFailure, CompoundFailureGenerator, CompoundCategory,
    FailureEvent as RareFailureEvent, EventType as RareEventType,
    EventSeverity as RareEventSeverity, EventTiming as RareEventTiming,
    EventSequenceGenerator, ResultAnalyzer,
    SafetyResponse, SafetyAction as RareSafetyAction,
    SystemState as RareSystemState, DataIntegrityStatus,
    VerificationResult as RareVerificationResult, InvariantViolation as RareInvariantViolation,
    ContainmentExpectation,
};
pub use recovery_on_recovery::{
    RecoveryOnRecoveryEngine, RecoveryOnRecoveryConfig, RecoveryOnRecoveryStats,
    RecoveryFailureClass, RecoveryLevel as DoubleRecoveryLevel, RecoveryStatus,
    RecoveryFailure, RecoveryAttempt, RecoveryChain,
    RecoveryFallbackChain, FallbackAction,
    StatePreserver, PreservedState as RecoveryPreservedState, ChecksumAlgorithm,
    RecoveryLoopDetector,
};
pub use self_protection::{
    FailSafeSelfProtection, SelfProtectionConfig, SelfProtectionStats,
    SelfHealth, FailSafeSubsystem, SubsystemHealth,
    Heartbeat, HeartbeatConfig, HealthMonitor,
    SelfHealer, RepairAction, RepairRecord,
    Watchdog,
};
pub use independent_watchdog::{
    IndependentWatchdog, IndependentWatchdogConfig, WatchdogStatus,
    ResourceSnapshot, HeartbeatStatus, EmergencyAction,    EmergencyEvent,
};
pub use forensics::{
    ForensicIncidentSystem, ForensicStats, FingerprintGenerator, IncidentStore,
    IncidentTrace, IncidentSeverity, IncidentOutcome, ForensicStateTransition, ForensicIncidentAction,
};
pub use near_miss_learning::{
    NearMissLearning, NearMiss, NearMissSeverity, NearMissStats, NearMissChaosScenario,
};
pub use production_readiness::{
    ProductionReadiness, Certification, CertItem, CertItemStatus,
    TestGate, TestGateResult, TestCategory,
    TrinityWorkflow, TrinityRole, TrinityResult, TrinityStep,
};
pub use evidence_engine::{
    SafetyEvidenceEngine, EvidenceEngineConfig, EvidenceEngineStats,
    SafetyEvidence, EvidenceSeverity, EvidenceFailureClass, EvidenceSystemState,
    EvidenceFallbackAction, EvidenceBlastRadius, RecoveryStep,
    EvidenceHasher, EvidenceStore, EvidenceVerifier,
    EvidenceVerificationResult, BatchVerificationResult,
};
pub use metamorphic_testing::{
    MetamorphicTestEngine, MetamorphicConfig, MetamorphicStats,
    MetamorphicRelation, MetamorphicRelationWithChecker, RelationType,
    MetamorphicInput, LoadLevel, MetamorphicResult,
    MetamorphicTestResult, MetamorphicTestReport, RelationReport,
    MetamorphicTestGenerator,
};
pub use differential_testing::{
    DifferentialTestEngine, DiffTestConfig, DiffTestResult, DiffStats,
    DiffFailureType, DiffFailure, DiffSafetyResponse, DiffSystemState,
    BehaviorComparator, BehaviorComparison, StepMismatch,
    DiffCertification, SafetySystem, ReferenceImplementation, TestImplementation,
};
pub use deterministic_testing::{
    DeterminismTestEngine, DeterminismConfig, DeterminismTestResult, DeterminismStats,
    DeterminismTestCase, Deviation, DeviationKind, SingleRunResult,
    NondeterminismMarker, OutputHasher, ResultCompactor,
    DeterminismCertification, DeterminismCertifier,
};
pub use adversarial_sequencing::{
    AdversarialSequenceGenerator, AdversarialSequence, AdvFailureEvent, AdvFailureType,
    AdvSafetyOutcome, SequenceCategory, SequenceBuilder, SequenceSimulator,
    SequenceResponse, SequenceTestResult, SequenceStats,
    ConcurrencyAmplifier, DepthAmplifier, PressureAmplifier,
};
pub use safety_budget::{
    SafetyBudgetEnforcer, SafetyBudget, BudgetCategory, BudgetUnit,
    BudgetCheckResult, BudgetViolation, BudgetCertification, BudgetStats,
};
pub use amplification_analyzer::{
    FailureAmplificationAnalyzer, AmplificationConfig, Impact,
    AmplificationMeasurement, AmplificationStats, AmplificationCertification,
    ContainmentEffectivenessCalculator, ImpactTracker,
};
pub use recovery_integrity::{
    RecoveryIntegrityScorer, RecoveryScorerConfig, RecoveryScorerStats,
    RecoveryInput, RecoveryIntegrityScore, Dimension,
    ZeroToleranceCheck, AuthorityRestorer, AuthorityDecision,
};
pub use independent_verifier::{
    IndependentSafetyVerifier, IndepVerificationEngine, SafetyKernelConnector,
    IndependentAuthorityRestorer, RecoveryClaim, IndepVerificationResult,
    VerificationDimension, DimensionResult, VerifierStats, AuthorityRecord,
    KernelVerification,
};
pub use notification::{
    NotificationEngine, NotificationSeverity, NotificationCategory,
    ErrorLocation, RemediationStep, EmailNotification, NotificationStatus,
    ErrorLocationDetector, RemediationSuggester, SeverityRouter,
    EscalationManager, EscalationRecord, NotificationStats, ResendConfig,
};
pub use panic_hook::{install_hook, global_report_error, global_report_activation, global_report_security, global_report_recovery};

