//! # Phase 48: Safety Budget Enforcer
//!
//! Defines and enforces measurable safety budgets for containment latency,
//! recovery uncertainty, blast radius, retry amplification, and resource usage.
//! Budgets are atomic counters that can be checked and certified.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

// ─── Core Types ───────────────────────────────────────────────────

/// Category of safety budget
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BudgetCategory {
    Latency,
    Reliability,
    Containment,
    Recovery,
    Resource,
    Security,
}

impl fmt::Display for BudgetCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BudgetCategory::Latency => write!(f, "Latency"),
            BudgetCategory::Reliability => write!(f, "Reliability"),
            BudgetCategory::Containment => write!(f, "Containment"),
            BudgetCategory::Recovery => write!(f, "Recovery"),
            BudgetCategory::Resource => write!(f, "Resource"),
            BudgetCategory::Security => write!(f, "Security"),
        }
    }
}

/// Unit of measurement for a budget
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BudgetUnit {
    Milliseconds,
    Percent,
    Count,
    Ratio,
    Namespaces,
    Memories,
}

impl fmt::Display for BudgetUnit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BudgetUnit::Milliseconds => write!(f, "ms"),
            BudgetUnit::Percent => write!(f, "%"),
            BudgetUnit::Count => write!(f, "count"),
            BudgetUnit::Ratio => write!(f, "ratio"),
            BudgetUnit::Namespaces => write!(f, "namespaces"),
            BudgetUnit::Memories => write!(f, "memories"),
        }
    }
}

/// Result of checking a budget
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetCheckResult {
    WithinBudget,
    Warning,
    Violation,
    CriticalViolation,
}

impl fmt::Display for BudgetCheckResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BudgetCheckResult::WithinBudget => write!(f, "✅ Within Budget"),
            BudgetCheckResult::Warning => write!(f, "⚠️ Warning"),
            BudgetCheckResult::Violation => write!(f, "❌ Violation"),
            BudgetCheckResult::CriticalViolation => write!(f, "🚨 CRITICAL VIOLATION"),
        }
    }
}

// ─── Safety Budget ────────────────────────────────────────────────

/// A single safety budget with limit and current value
pub struct SafetyBudget {
    pub id: String,
    pub name: String,
    pub category: BudgetCategory,
    pub limit: f64,
    pub current: AtomicU64, // stored as bits of f64
    pub unit: BudgetUnit,
    pub critical: bool,
    pub warning_threshold: f64, // fraction of limit that triggers warning (e.g. 0.8 = 80%)
    pub violation_count: AtomicU64,
}

impl SafetyBudget {
    pub fn new(
        id: &str,
        name: &str,
        category: BudgetCategory,
        limit: f64,
        unit: BudgetUnit,
        critical: bool,
    ) -> Self {
        Self {
            id: id.to_string(),
            name: name.to_string(),
            category,
            limit,
            current: AtomicU64::new(f64::to_bits(0.0)),
            unit,
            critical,
            warning_threshold: 0.8,
            violation_count: AtomicU64::new(0),
        }
    }

    pub fn with_warning_threshold(mut self, threshold: f64) -> Self {
        self.warning_threshold = threshold;
        self
    }

    /// Get the current value
    pub fn get_current(&self) -> f64 {
        f64::from_bits(self.current.load(Ordering::Relaxed))
    }

    /// Set the current value
    pub fn set_current(&self, value: f64) {
        self.current.store(f64::to_bits(value), Ordering::Relaxed);
    }

    /// Get the limit
    pub fn get_limit(&self) -> f64 {
        self.limit
    }

    /// Get the utilization (current / limit)
    pub fn utilization(&self) -> f64 {
        if self.limit == 0.0 {
            return if self.get_current() > 0.0 { 1.0 } else { 0.0 };
        }
        self.get_current() / self.limit
    }

    /// Check if the budget is within limits
    pub fn check(&self) -> BudgetCheckResult {
        let current = self.get_current();
        let util = self.utilization();

        if current <= self.limit {
            if util >= self.warning_threshold {
                BudgetCheckResult::Warning
            } else {
                BudgetCheckResult::WithinBudget
            }
        } else if self.critical {
            self.violation_count.fetch_add(1, Ordering::Relaxed);
            BudgetCheckResult::CriticalViolation
        } else {
            self.violation_count.fetch_add(1, Ordering::Relaxed);
            BudgetCheckResult::Violation
        }
    }

    /// Get the violation count
    pub fn violation_count(&self) -> u64 {
        self.violation_count.load(Ordering::Relaxed)
    }

    /// Reset the current value and violation count
    pub fn reset(&self) {
        self.set_current(0.0);
        self.violation_count.store(0, Ordering::Relaxed);
    }

    /// Remaining budget
    pub fn remaining(&self) -> f64 {
        (self.limit - self.get_current()).max(0.0)
    }

    /// Whether the budget has been exceeded
    pub fn is_exceeded(&self) -> bool {
        self.get_current() > self.limit
    }
}

impl fmt::Debug for SafetyBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SafetyBudget")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("category", &self.category)
            .field("limit", &self.limit)
            .field("current", &self.get_current())
            .field("unit", &self.unit)
            .field("critical", &self.critical)
            .field("violations", &self.violation_count())
            .finish()
    }
}

// ─── Budget Violation ─────────────────────────────────────────────

/// Record of a budget violation
#[derive(Debug, Clone)]
pub struct BudgetViolation {
    pub budget_id: String,
    pub budget_name: String,
    pub limit: f64,
    pub actual: f64,
    pub overshoot: f64,
    pub critical: bool,
    pub timestamp: u64, // monotonic counter
}

impl fmt::Display for BudgetViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let severity = if self.critical { "CRITICAL" } else { "WARNING" };
        write!(
            f,
            "[{}] {} exceeded: {:.2} / {:.2} (overshoot: {:.2}, {}%)",
            severity,
            self.budget_name,
            self.actual,
            self.limit,
            self.overshoot,
            (self.overshoot / self.limit * 100.0) as u64,
        )
    }
}

// ─── Budget Certification ─────────────────────────────────────────

/// Result of budget certification
#[derive(Debug, Clone)]
pub enum BudgetCertification {
    Passed {
        total: usize,
        within: usize,
        warnings: usize,
    },
    Warning {
        total: usize,
        within: usize,
        warnings: usize,
        warning_budgets: Vec<String>,
    },
    Failed {
        total: usize,
        within: usize,
        violations: usize,
        critical_violations: usize,
        failed_budgets: Vec<String>,
    },
}

impl BudgetCertification {
    pub fn is_passed(&self) -> bool {
        matches!(self, BudgetCertification::Passed { .. })
    }

    pub fn is_ok(&self) -> bool {
        matches!(
            self,
            BudgetCertification::Passed { .. } | BudgetCertification::Warning { .. }
        )
    }
}

impl fmt::Display for BudgetCertification {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BudgetCertification::Passed {
                total,
                within,
                warnings,
            } => {
                write!(
                    f,
                    "✅ BUDGET CERTIFIED: {}/{} within budget, {} warnings",
                    within, total, warnings
                )
            }
            BudgetCertification::Warning {
                total,
                within,
                warnings,
                warning_budgets,
            } => {
                write!(
                    f,
                    "⚠️ BUDGET WARNING: {}/{} within budget, {} warnings ({})",
                    within,
                    total,
                    warnings,
                    warning_budgets.join(", ")
                )
            }
            BudgetCertification::Failed {
                total,
                within,
                violations,
                critical_violations,
                failed_budgets,
            } => {
                write!(
                    f,
                    "❌ BUDGET FAILED: {}/{} within budget, {} violations ({} critical), failed: [{}]",
                    within, total, violations, critical_violations, failed_budgets.join(", ")
                )
            }
        }
    }
}

// ─── Budget Stats ─────────────────────────────────────────────────

/// Statistics for budget monitoring
#[derive(Debug, Clone, Default)]
pub struct BudgetStats {
    pub total_checks: u64,
    pub within_budget: u64,
    pub warnings: u64,
    pub violations: u64,
    pub critical_violations: u64,
}

impl BudgetStats {
    pub fn compliance_rate(&self) -> f64 {
        if self.total_checks == 0 {
            1.0
        } else {
            self.within_budget as f64 / self.total_checks as f64
        }
    }

    pub fn violation_rate(&self) -> f64 {
        if self.total_checks == 0 {
            0.0
        } else {
            self.violations as f64 / self.total_checks as f64
        }
    }
}

impl fmt::Display for BudgetStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "BudgetStats: {} checks, {:.1}% compliance, {} violations ({} critical)",
            self.total_checks,
            self.compliance_rate() * 100.0,
            self.violations,
            self.critical_violations,
        )
    }
}

// ─── Safety Budget Enforcer ───────────────────────────────────────

/// Main budget enforcer engine
pub struct SafetyBudgetEnforcer {
    budgets: HashMap<String, Arc<SafetyBudget>>,
    violations: Arc<Mutex<Vec<BudgetViolation>>>,
    stats: Arc<Mutex<BudgetStats>>,
    violation_counter: AtomicU64,
    warning_handler: Option<Arc<dyn Fn(&BudgetViolation) + Send + Sync>>,
    critical_handler: Option<Arc<dyn Fn(&BudgetViolation) + Send + Sync>>,
}

impl SafetyBudgetEnforcer {
    pub fn new() -> Self {
        Self {
            budgets: HashMap::new(),
            violations: Arc::new(Mutex::new(Vec::new())),
            stats: Arc::new(Mutex::new(BudgetStats::default())),
            violation_counter: AtomicU64::new(0),
            warning_handler: None,
            critical_handler: None,
        }
    }

    /// Define all standard safety budgets
    pub fn define_standard_budgets(&mut self) {
        // B1: Containment Latency
        self.add_budget(SafetyBudget::new(
            "B1",
            "Containment Latency",
            BudgetCategory::Latency,
            5000.0,
            BudgetUnit::Milliseconds,
            true,
        ));

        // B2: Recovery Uncertainty
        self.add_budget(
            SafetyBudget::new(
                "B2",
                "Recovery Uncertainty",
                BudgetCategory::Reliability,
                0.1,
                BudgetUnit::Percent,
                true,
            )
            .with_warning_threshold(0.7),
        );

        // B3: Affected Namespaces
        self.add_budget(SafetyBudget::new(
            "B3",
            "Affected Namespaces",
            BudgetCategory::Containment,
            1.0,
            BudgetUnit::Namespaces,
            true,
        ));

        // B4: Retry Amplification
        self.add_budget(SafetyBudget::new(
            "B4",
            "Retry Amplification",
            BudgetCategory::Recovery,
            2.0,
            BudgetUnit::Ratio,
            false,
        ));

        // B5: Blast Radius
        self.add_budget(SafetyBudget::new(
            "B5",
            "Blast Radius",
            BudgetCategory::Containment,
            3.0,
            BudgetUnit::Count,
            true,
        ));

        // B6: Detection Latency
        self.add_budget(SafetyBudget::new(
            "B6",
            "Detection Latency",
            BudgetCategory::Latency,
            1000.0,
            BudgetUnit::Milliseconds,
            true,
        ));

        // B7: Data Integrity Score
        self.add_budget(
            SafetyBudget::new(
                "B7",
                "Data Integrity Score",
                BudgetCategory::Reliability,
                0.99,
                BudgetUnit::Ratio,
                true,
            )
            .with_warning_threshold(0.95),
        );

        // B8: Resource Utilization
        self.add_budget(
            SafetyBudget::new(
                "B8",
                "Resource Utilization",
                BudgetCategory::Resource,
                0.9,
                BudgetUnit::Percent,
                false,
            )
            .with_warning_threshold(0.75),
        );
    }

    /// Add a budget
    pub fn add_budget(&mut self, budget: SafetyBudget) {
        self.budgets.insert(budget.id.clone(), Arc::new(budget));
    }

    /// Add a budget with Arc
    pub fn add_budget_arc(&mut self, budget: Arc<SafetyBudget>) {
        self.budgets.insert(budget.id.clone(), budget);
    }

    /// Set warning handler
    pub fn set_warning_handler(&mut self, handler: Arc<dyn Fn(&BudgetViolation) + Send + Sync>) {
        self.warning_handler = Some(handler);
    }

    /// Set critical handler
    pub fn set_critical_handler(&mut self, handler: Arc<dyn Fn(&BudgetViolation) + Send + Sync>) {
        self.critical_handler = Some(handler);
    }

    /// Get a budget by ID
    pub fn get_budget(&self, id: &str) -> Option<Arc<SafetyBudget>> {
        self.budgets.get(id).cloned()
    }

    /// Update a budget's current value
    pub fn update_budget(&self, id: &str, value: f64) -> BudgetCheckResult {
        let budget = match self.budgets.get(id) {
            Some(b) => b,
            None => return BudgetCheckResult::WithinBudget,
        };

        budget.set_current(value);
        let result = budget.check();

        // Record stats
        if let Ok(mut stats) = self.stats.lock() {
            stats.total_checks += 1;
            match result {
                BudgetCheckResult::WithinBudget => stats.within_budget += 1,
                BudgetCheckResult::Warning => stats.warnings += 1,
                BudgetCheckResult::Violation => stats.violations += 1,
                BudgetCheckResult::CriticalViolation => stats.critical_violations += 1,
            }
        }

        // Record violation if needed
        if result == BudgetCheckResult::Violation || result == BudgetCheckResult::CriticalViolation
        {
            let violation = BudgetViolation {
                budget_id: budget.id.clone(),
                budget_name: budget.name.clone(),
                limit: budget.limit,
                actual: value,
                overshoot: value - budget.limit,
                critical: budget.critical,
                timestamp: self.violation_counter.fetch_add(1, Ordering::Relaxed),
            };

            if let Ok(mut violations) = self.violations.lock() {
                violations.push(violation.clone());
            }

            // Call handler
            if result == BudgetCheckResult::CriticalViolation {
                if let Some(ref handler) = self.critical_handler {
                    let violation = BudgetViolation {
                        budget_id: budget.id.clone(),
                        budget_name: budget.name.clone(),
                        limit: budget.limit,
                        actual: value,
                        overshoot: value - budget.limit,
                        critical: true,
                        timestamp: 0,
                    };
                    handler(&violation);
                }
            } else if let Some(ref handler) = self.warning_handler {
                let violation = BudgetViolation {
                    budget_id: budget.id.clone(),
                    budget_name: budget.name.clone(),
                    limit: budget.limit,
                    actual: value,
                    overshoot: value - budget.limit,
                    critical: false,
                    timestamp: 0,
                };
                handler(&violation);
            }
        } else if result == BudgetCheckResult::Warning {
            let violation = BudgetViolation {
                budget_id: budget.id.clone(),
                budget_name: budget.name.clone(),
                limit: budget.limit,
                actual: value,
                overshoot: 0.0,
                critical: false,
                timestamp: self.violation_counter.fetch_add(1, Ordering::Relaxed),
            };
            if let Some(ref handler) = self.warning_handler {
                handler(&violation);
            }
        }

        result
    }

    /// Check a budget by ID (read current value)
    pub fn check_budget(&self, id: &str) -> BudgetCheckResult {
        let budget = match self.budgets.get(id) {
            Some(b) => b,
            None => return BudgetCheckResult::WithinBudget,
        };

        let result = budget.check();

        if let Ok(mut stats) = self.stats.lock() {
            stats.total_checks += 1;
            match result {
                BudgetCheckResult::WithinBudget => stats.within_budget += 1,
                BudgetCheckResult::Warning => stats.warnings += 1,
                BudgetCheckResult::Violation => stats.violations += 1,
                BudgetCheckResult::CriticalViolation => stats.critical_violations += 1,
            }
        }

        result
    }

    /// Get all budget statuses
    pub fn get_all_statuses(&self) -> Vec<(String, BudgetCheckResult, f64, f64)> {
        self.budgets
            .values()
            .map(|b| {
                let result = b.check();
                (b.id.clone(), result, b.get_current(), b.limit)
            })
            .collect()
    }

    /// Get all violations
    pub fn get_violations(&self) -> Vec<BudgetViolation> {
        self.violations
            .lock()
            .map(|v| v.clone())
            .unwrap_or_default()
    }

    /// Get budget statistics
    pub fn get_stats(&self) -> BudgetStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Get number of budgets defined
    pub fn budget_count(&self) -> usize {
        self.budgets.len()
    }

    /// Get all budget IDs
    pub fn budget_ids(&self) -> Vec<String> {
        self.budgets.keys().cloned().collect()
    }

    /// Reset all budgets
    pub fn reset_all(&self) {
        for budget in self.budgets.values() {
            budget.reset();
        }
        if let Ok(mut violations) = self.violations.lock() {
            violations.clear();
        }
        if let Ok(mut stats) = self.stats.lock() {
            *stats = BudgetStats::default();
        }
    }

    /// Certify all budgets
    pub fn certify(&self) -> BudgetCertification {
        let mut within = 0;
        let mut warnings = 0;
        let mut violations = 0;
        let mut critical_violations = 0;
        let mut failed_budgets = Vec::new();
        let mut warning_budgets = Vec::new();

        for budget in self.budgets.values() {
            let result = budget.check();
            match result {
                BudgetCheckResult::WithinBudget => within += 1,
                BudgetCheckResult::Warning => {
                    within += 1; // warnings are still "within"
                    warnings += 1;
                    warning_budgets.push(budget.name.clone());
                }
                BudgetCheckResult::Violation => {
                    violations += 1;
                    failed_budgets.push(budget.name.clone());
                }
                BudgetCheckResult::CriticalViolation => {
                    critical_violations += 1;
                    failed_budgets.push(format!("{} (CRITICAL)", budget.name));
                }
            }
        }

        let total = self.budgets.len();

        if critical_violations > 0 || violations > 0 {
            BudgetCertification::Failed {
                total,
                within,
                violations: violations + critical_violations,
                critical_violations,
                failed_budgets,
            }
        } else if warnings > 0 {
            BudgetCertification::Warning {
                total,
                within,
                warnings,
                warning_budgets,
            }
        } else {
            BudgetCertification::Passed {
                total,
                within,
                warnings: 0,
            }
        }
    }
}

impl Default for SafetyBudgetEnforcer {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    // ---- BudgetCategory ----

    #[test]
    fn test_budget_category_display() {
        assert_eq!(format!("{}", BudgetCategory::Latency), "Latency");
        assert_eq!(format!("{}", BudgetCategory::Reliability), "Reliability");
        assert_eq!(format!("{}", BudgetCategory::Containment), "Containment");
        assert_eq!(format!("{}", BudgetCategory::Recovery), "Recovery");
        assert_eq!(format!("{}", BudgetCategory::Resource), "Resource");
        assert_eq!(format!("{}", BudgetCategory::Security), "Security");
    }

    // ---- BudgetUnit ----

    #[test]
    fn test_budget_unit_display() {
        assert_eq!(format!("{}", BudgetUnit::Milliseconds), "ms");
        assert_eq!(format!("{}", BudgetUnit::Percent), "%");
        assert_eq!(format!("{}", BudgetUnit::Count), "count");
        assert_eq!(format!("{}", BudgetUnit::Ratio), "ratio");
        assert_eq!(format!("{}", BudgetUnit::Namespaces), "namespaces");
        assert_eq!(format!("{}", BudgetUnit::Memories), "memories");
    }

    // ---- BudgetCheckResult ----

    #[test]
    fn test_check_result_display() {
        assert!(format!("{}", BudgetCheckResult::WithinBudget).contains("Within Budget"));
        assert!(format!("{}", BudgetCheckResult::Warning).contains("Warning"));
        assert!(format!("{}", BudgetCheckResult::Violation).contains("Violation"));
        assert!(format!("{}", BudgetCheckResult::CriticalViolation).contains("CRITICAL"));
    }

    // ---- SafetyBudget ----

    #[test]
    fn test_budget_new() {
        let b = SafetyBudget::new(
            "B1",
            "Test",
            BudgetCategory::Latency,
            100.0,
            BudgetUnit::Milliseconds,
            true,
        );
        assert_eq!(b.id, "B1");
        assert_eq!(b.name, "Test");
        assert_eq!(b.limit, 100.0);
        assert!(b.critical);
        assert_eq!(b.get_current(), 0.0);
    }

    #[test]
    fn test_budget_set_get_current() {
        let b = SafetyBudget::new(
            "B1",
            "Test",
            BudgetCategory::Latency,
            100.0,
            BudgetUnit::Milliseconds,
            true,
        );
        b.set_current(50.0);
        assert_eq!(b.get_current(), 50.0);
    }

    #[test]
    fn test_budget_utilization() {
        let b = SafetyBudget::new(
            "B1",
            "Test",
            BudgetCategory::Latency,
            100.0,
            BudgetUnit::Milliseconds,
            true,
        );
        b.set_current(50.0);
        assert_eq!(b.utilization(), 0.5);
    }

    #[test]
    fn test_budget_utilization_zero_limit() {
        let b = SafetyBudget::new(
            "B1",
            "Test",
            BudgetCategory::Latency,
            0.0,
            BudgetUnit::Milliseconds,
            true,
        );
        b.set_current(0.0);
        assert_eq!(b.utilization(), 0.0);
        b.set_current(1.0);
        assert_eq!(b.utilization(), 1.0);
    }

    #[test]
    fn test_budget_check_within() {
        let b = SafetyBudget::new(
            "B1",
            "Test",
            BudgetCategory::Latency,
            100.0,
            BudgetUnit::Milliseconds,
            true,
        );
        b.set_current(50.0);
        assert_eq!(b.check(), BudgetCheckResult::WithinBudget);
    }

    #[test]
    fn test_budget_check_warning() {
        let b = SafetyBudget::new(
            "B1",
            "Test",
            BudgetCategory::Latency,
            100.0,
            BudgetUnit::Milliseconds,
            true,
        )
        .with_warning_threshold(0.8);
        b.set_current(85.0);
        assert_eq!(b.check(), BudgetCheckResult::Warning);
    }

    #[test]
    fn test_budget_check_violation() {
        let b = SafetyBudget::new(
            "B1",
            "Test",
            BudgetCategory::Latency,
            100.0,
            BudgetUnit::Milliseconds,
            false,
        );
        b.set_current(120.0);
        assert_eq!(b.check(), BudgetCheckResult::Violation);
        assert_eq!(b.violation_count(), 1);
    }

    #[test]
    fn test_budget_check_critical_violation() {
        let b = SafetyBudget::new(
            "B1",
            "Test",
            BudgetCategory::Latency,
            100.0,
            BudgetUnit::Milliseconds,
            true,
        );
        b.set_current(150.0);
        assert_eq!(b.check(), BudgetCheckResult::CriticalViolation);
        assert_eq!(b.violation_count(), 1);
    }

    #[test]
    fn test_budget_remaining() {
        let b = SafetyBudget::new(
            "B1",
            "Test",
            BudgetCategory::Latency,
            100.0,
            BudgetUnit::Milliseconds,
            true,
        );
        b.set_current(30.0);
        assert_eq!(b.remaining(), 70.0);
    }

    #[test]
    fn test_budget_remaining_clamped() {
        let b = SafetyBudget::new(
            "B1",
            "Test",
            BudgetCategory::Latency,
            100.0,
            BudgetUnit::Milliseconds,
            true,
        );
        b.set_current(150.0);
        assert_eq!(b.remaining(), 0.0);
    }

    #[test]
    fn test_budget_is_exceeded() {
        let b = SafetyBudget::new(
            "B1",
            "Test",
            BudgetCategory::Latency,
            100.0,
            BudgetUnit::Milliseconds,
            true,
        );
        b.set_current(90.0);
        assert!(!b.is_exceeded());
        b.set_current(110.0);
        assert!(b.is_exceeded());
    }

    #[test]
    fn test_budget_reset() {
        let b = SafetyBudget::new(
            "B1",
            "Test",
            BudgetCategory::Latency,
            100.0,
            BudgetUnit::Milliseconds,
            true,
        );
        b.set_current(50.0);
        b.check(); // trigger a violation check
        b.reset();
        assert_eq!(b.get_current(), 0.0);
        assert_eq!(b.violation_count(), 0);
    }

    #[test]
    fn test_budget_violation_count() {
        let b = SafetyBudget::new(
            "B1",
            "Test",
            BudgetCategory::Latency,
            100.0,
            BudgetUnit::Milliseconds,
            false,
        );
        b.set_current(120.0);
        b.check();
        b.check();
        b.check();
        assert_eq!(b.violation_count(), 3);
    }

    #[test]
    fn test_budget_debug() {
        let b = SafetyBudget::new(
            "B1",
            "Test",
            BudgetCategory::Latency,
            100.0,
            BudgetUnit::Milliseconds,
            true,
        );
        let debug = format!("{:?}", b);
        assert!(debug.contains("B1"));
        assert!(debug.contains("Test"));
    }

    #[test]
    fn test_budget_with_warning_threshold() {
        let b = SafetyBudget::new(
            "B1",
            "Test",
            BudgetCategory::Latency,
            100.0,
            BudgetUnit::Milliseconds,
            true,
        )
        .with_warning_threshold(0.5);
        b.set_current(55.0);
        assert_eq!(b.check(), BudgetCheckResult::Warning);
    }

    // ---- BudgetViolation ----

    #[test]
    fn test_violation_display() {
        let v = BudgetViolation {
            budget_id: "B1".to_string(),
            budget_name: "Test".to_string(),
            limit: 100.0,
            actual: 120.0,
            overshoot: 20.0,
            critical: true,
            timestamp: 1,
        };
        let display = format!("{}", v);
        assert!(display.contains("CRITICAL"));
        assert!(display.contains("Test"));
        assert!(display.contains("120.00"));
    }

    #[test]
    fn test_violation_display_non_critical() {
        let v = BudgetViolation {
            budget_id: "B4".to_string(),
            budget_name: "Retry".to_string(),
            limit: 2.0,
            actual: 3.0,
            overshoot: 1.0,
            critical: false,
            timestamp: 1,
        };
        let display = format!("{}", v);
        assert!(display.contains("WARNING"));
    }

    // ---- BudgetCertification ----

    #[test]
    fn test_certification_passed() {
        let cert = BudgetCertification::Passed {
            total: 5,
            within: 5,
            warnings: 0,
        };
        assert!(cert.is_passed());
        assert!(cert.is_ok());
        let display = format!("{}", cert);
        assert!(display.contains("CERTIFIED"));
    }

    #[test]
    fn test_certification_warning() {
        let cert = BudgetCertification::Warning {
            total: 5,
            within: 4,
            warnings: 1,
            warning_budgets: vec!["Test".to_string()],
        };
        assert!(!cert.is_passed());
        assert!(cert.is_ok());
        let display = format!("{}", cert);
        assert!(display.contains("WARNING"));
    }

    #[test]
    fn test_certification_failed() {
        let cert = BudgetCertification::Failed {
            total: 5,
            within: 3,
            violations: 1,
            critical_violations: 1,
            failed_budgets: vec!["B1".to_string(), "B5 (CRITICAL)".to_string()],
        };
        assert!(!cert.is_passed());
        assert!(!cert.is_ok());
        let display = format!("{}", cert);
        assert!(display.contains("FAILED"));
    }

    // ---- BudgetStats ----

    #[test]
    fn test_stats_compliance_rate_empty() {
        let stats = BudgetStats::default();
        assert_eq!(stats.compliance_rate(), 1.0);
    }

    #[test]
    fn test_stats_compliance_rate() {
        let stats = BudgetStats {
            total_checks: 100,
            within_budget: 90,
            warnings: 5,
            violations: 5,
            critical_violations: 2,
        };
        assert_eq!(stats.compliance_rate(), 0.9);
        assert_eq!(stats.violation_rate(), 0.05);
    }

    #[test]
    fn test_stats_display() {
        let stats = BudgetStats {
            total_checks: 50,
            within_budget: 45,
            violations: 5,
            critical_violations: 1,
            ..Default::default()
        };
        let display = format!("{}", stats);
        assert!(display.contains("50 checks"));
        assert!(display.contains("5 violations"));
    }

    // ---- SafetyBudgetEnforcer ----

    #[test]
    fn test_enforcer_new() {
        let enforcer = SafetyBudgetEnforcer::new();
        assert_eq!(enforcer.budget_count(), 0);
    }

    #[test]
    fn test_enforcer_define_standard() {
        let mut enforcer = SafetyBudgetEnforcer::new();
        enforcer.define_standard_budgets();
        assert_eq!(enforcer.budget_count(), 8);
        assert!(enforcer.get_budget("B1").is_some());
        assert!(enforcer.get_budget("B5").is_some());
    }

    #[test]
    fn test_enforcer_add_budget() {
        let mut enforcer = SafetyBudgetEnforcer::new();
        let b = SafetyBudget::new(
            "custom",
            "Custom",
            BudgetCategory::Security,
            1.0,
            BudgetUnit::Ratio,
            true,
        );
        enforcer.add_budget(b);
        assert_eq!(enforcer.budget_count(), 1);
        assert!(enforcer.get_budget("custom").is_some());
    }

    #[test]
    fn test_enforcer_update_budget_within() {
        let mut enforcer = SafetyBudgetEnforcer::new();
        enforcer.define_standard_budgets();

        let result = enforcer.update_budget("B1", 2000.0);
        assert_eq!(result, BudgetCheckResult::WithinBudget);
    }

    #[test]
    fn test_enforcer_update_budget_critical() {
        let mut enforcer = SafetyBudgetEnforcer::new();
        enforcer.define_standard_budgets();

        let result = enforcer.update_budget("B1", 8000.0);
        assert_eq!(result, BudgetCheckResult::CriticalViolation);
    }

    #[test]
    fn test_enforcer_update_budget_violation() {
        let mut enforcer = SafetyBudgetEnforcer::new();
        enforcer.define_standard_budgets();

        let result = enforcer.update_budget("B4", 5.0);
        assert_eq!(result, BudgetCheckResult::Violation);
    }

    #[test]
    fn test_enforcer_check_budget() {
        let mut enforcer = SafetyBudgetEnforcer::new();
        enforcer.define_standard_budgets();

        // Default is 0, within budget
        let result = enforcer.check_budget("B1");
        assert_eq!(result, BudgetCheckResult::WithinBudget);
    }

    #[test]
    fn test_enforcer_get_all_statuses() {
        let mut enforcer = SafetyBudgetEnforcer::new();
        enforcer.define_standard_budgets();

        let statuses = enforcer.get_all_statuses();
        assert_eq!(statuses.len(), 8);
    }

    #[test]
    fn test_enforcer_violations_stored() {
        let mut enforcer = SafetyBudgetEnforcer::new();
        enforcer.define_standard_budgets();

        enforcer.update_budget("B1", 8000.0);
        let violations = enforcer.get_violations();
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].budget_id, "B1");
    }

    #[test]
    fn test_enforcer_stats_updated() {
        let mut enforcer = SafetyBudgetEnforcer::new();
        enforcer.define_standard_budgets();

        enforcer.update_budget("B1", 2000.0); // within
        enforcer.update_budget("B1", 8000.0); // critical
        let stats = enforcer.get_stats();
        assert_eq!(stats.total_checks, 2);
        assert_eq!(stats.within_budget, 1);
        assert_eq!(stats.critical_violations, 1);
    }

    #[test]
    fn test_enforcer_budget_ids() {
        let mut enforcer = SafetyBudgetEnforcer::new();
        enforcer.define_standard_budgets();
        let ids = enforcer.budget_ids();
        assert!(ids.contains(&"B1".to_string()));
        assert!(ids.contains(&"B5".to_string()));
    }

    #[test]
    fn test_enforcer_reset_all() {
        let mut enforcer = SafetyBudgetEnforcer::new();
        enforcer.define_standard_budgets();
        enforcer.update_budget("B1", 8000.0);
        enforcer.reset_all();
        assert_eq!(enforcer.get_violations().len(), 0);
        assert_eq!(enforcer.get_stats().total_checks, 0);
    }

    #[test]
    fn test_enforcer_certify_all_within() {
        let mut enforcer = SafetyBudgetEnforcer::new();
        enforcer.define_standard_budgets();
        // All budgets default to 0, within limits
        let cert = enforcer.certify();
        assert!(cert.is_passed());
    }

    #[test]
    fn test_enforcer_certify_with_warning() {
        let mut enforcer = SafetyBudgetEnforcer::new();
        // Add a budget with low limit
        enforcer.add_budget(
            SafetyBudget::new(
                "test",
                "Test Budget",
                BudgetCategory::Resource,
                100.0,
                BudgetUnit::Count,
                false,
            )
            .with_warning_threshold(0.8),
        );
        enforcer.update_budget("test", 90.0);
        let cert = enforcer.certify();
        assert!(!cert.is_passed());
        assert!(cert.is_ok()); // warning is OK
    }

    #[test]
    fn test_enforcer_certify_with_violation() {
        let mut enforcer = SafetyBudgetEnforcer::new();
        enforcer.define_standard_budgets();
        enforcer.update_budget("B4", 5.0); // non-critical violation
        let cert = enforcer.certify();
        assert!(!cert.is_passed());
        assert!(!cert.is_ok());
    }

    #[test]
    fn test_enforcer_certify_critical() {
        let mut enforcer = SafetyBudgetEnforcer::new();
        enforcer.define_standard_budgets();
        enforcer.update_budget("B1", 10000.0); // critical violation
        let cert = enforcer.certify();
        assert!(!cert.is_passed());
        assert!(!cert.is_ok());
    }

    // ---- Integration ----

    #[test]
    fn test_integration_all_budgets_check() {
        let mut enforcer = SafetyBudgetEnforcer::new();
        enforcer.define_standard_budgets();

        // Set all to within limits
        enforcer.update_budget("B1", 1000.0);
        enforcer.update_budget("B2", 0.05);
        enforcer.update_budget("B3", 0.5);
        enforcer.update_budget("B4", 1.5);
        enforcer.update_budget("B5", 2.0);
        enforcer.update_budget("B6", 200.0);
        enforcer.update_budget("B7", 0.5);
        enforcer.update_budget("B8", 0.5);

        let cert = enforcer.certify();
        assert!(cert.is_passed());
    }

    #[test]
    fn test_integration_mixed_results() {
        let mut enforcer = SafetyBudgetEnforcer::new();
        enforcer.define_standard_budgets();

        // B1 within, B4 violation, B5 critical
        enforcer.update_budget("B1", 1000.0);
        enforcer.update_budget("B4", 5.0);
        enforcer.update_budget("B5", 5.0);

        let cert = enforcer.certify();
        assert!(!cert.is_passed());
        assert!(!cert.is_ok());
    }

    #[test]
    fn test_integration_warning_handler() {
        use std::sync::atomic::AtomicBool;
        let fired = Arc::new(AtomicBool::new(false));
        let fired_clone = fired.clone();

        let mut enforcer = SafetyBudgetEnforcer::new();
        enforcer.set_warning_handler(Arc::new(move |_v| {
            fired_clone.store(true, Ordering::Relaxed);
        }));

        enforcer.add_budget(
            SafetyBudget::new(
                "B1",
                "Test",
                BudgetCategory::Latency,
                100.0,
                BudgetUnit::Milliseconds,
                true,
            )
            .with_warning_threshold(0.8),
        );

        enforcer.update_budget("B1", 85.0);
        assert!(fired.load(Ordering::Relaxed));
    }

    #[test]
    fn test_integration_category_coverage() {
        let mut enforcer = SafetyBudgetEnforcer::new();
        enforcer.define_standard_budgets();

        let statuses = enforcer.get_all_statuses();
        let categories: std::collections::HashSet<BudgetCategory> =
            enforcer.budgets.values().map(|b| b.category).collect();
        assert!(categories.contains(&BudgetCategory::Latency));
        assert!(categories.contains(&BudgetCategory::Reliability));
        assert!(categories.contains(&BudgetCategory::Containment));
        assert!(categories.contains(&BudgetCategory::Recovery));
        assert!(categories.contains(&BudgetCategory::Resource));
    }
}
