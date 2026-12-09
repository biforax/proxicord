//! # Phase 52: Email Notification System
//!
//! Proactively alerts operators about safety events, failure locations,
//! and remediation actions. Includes error location detection, file/line
//! mapping, severity routing, and escalation management.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};

// ─── Notification Severity ────────────────────────────────────────

/// Severity level for notifications
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NotificationSeverity {
    Info,
    Warning,
    Error,
    Critical,
    Emergency,
}

impl NotificationSeverity {
    pub fn label(&self) -> &'static str {
        match self {
            NotificationSeverity::Info => "INFO",
            NotificationSeverity::Warning => "WARNING",
            NotificationSeverity::Error => "ERROR",
            NotificationSeverity::Critical => "CRITICAL",
            NotificationSeverity::Emergency => "EMERGENCY",
        }
    }

    pub fn color(&self) -> &'static str {
        match self {
            NotificationSeverity::Info => "#00d4ff",
            NotificationSeverity::Warning => "#ffd93d",
            NotificationSeverity::Error => "#ff6b6b",
            NotificationSeverity::Critical => "#ff4444",
            NotificationSeverity::Emergency => "#ff0000",
        }
    }

    pub fn icon(&self) -> &'static str {
        match self {
            NotificationSeverity::Info => "ℹ️",
            NotificationSeverity::Warning => "⚠️",
            NotificationSeverity::Error => "❌",
            NotificationSeverity::Critical => "🚨",
            NotificationSeverity::Emergency => "🔥",
        }
    }
}

impl fmt::Display for NotificationSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.label())
    }
}

// ─── Notification Category ────────────────────────────────────────

/// Category of notification
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NotificationCategory {
    FailsafeActivated,
    FailsafeDeactivated,
    SafetyViolation,
    RecoveryEvent,
    BudgetViolation,
    AmplificationDetected,
    IntegrityFailure,
    SecurityEvent,
    SystemError,
    CertificationEvent,
    WatchdogTrigger,
    OperatorAction,
    RemediationSuggestion,
}

impl fmt::Display for NotificationCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NotificationCategory::FailsafeActivated => write!(f, "FailSafe Activated"),
            NotificationCategory::FailsafeDeactivated => write!(f, "FailSafe Deactivated"),
            NotificationCategory::SafetyViolation => write!(f, "Safety Violation"),
            NotificationCategory::RecoveryEvent => write!(f, "Recovery Event"),
            NotificationCategory::BudgetViolation => write!(f, "Budget Violation"),
            NotificationCategory::AmplificationDetected => write!(f, "Amplification Detected"),
            NotificationCategory::IntegrityFailure => write!(f, "Integrity Failure"),
            NotificationCategory::SecurityEvent => write!(f, "Security Event"),
            NotificationCategory::SystemError => write!(f, "System Error"),
            NotificationCategory::CertificationEvent => write!(f, "Certification Event"),
            NotificationCategory::WatchdogTrigger => write!(f, "Watchdog Trigger"),
            NotificationCategory::OperatorAction => write!(f, "Operator Action"),
            NotificationCategory::RemediationSuggestion => write!(f, "Remediation Suggestion"),
        }
    }
}

// ─── Error Location ───────────────────────────────────────────────

/// Detected location of an error
#[derive(Debug, Clone, PartialEq)]
pub struct ErrorLocation {
    pub file_path: String,
    pub line_number: u32,
    pub function_name: String,
    pub module_name: String,
    pub error_type: String,
    pub error_message: String,
    pub confidence: f64,
}

impl ErrorLocation {
    pub fn new(file_path: &str, line_number: u32, function_name: &str, module_name: &str) -> Self {
        Self {
            file_path: file_path.to_string(),
            line_number,
            function_name: function_name.to_string(),
            module_name: module_name.to_string(),
            error_type: String::new(),
            error_message: String::new(),
            confidence: 0.8,
        }
    }

    pub fn with_error(mut self, error_type: &str, message: &str) -> Self {
        self.error_type = error_type.to_string();
        self.error_message = message.to_string();
        self
    }

    pub fn with_confidence(mut self, confidence: f64) -> Self {
        self.confidence = confidence;
        self
    }
}

impl fmt::Display for ErrorLocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{} in {}() [{}] (confidence: {:.0}%)",
            self.file_path,
            self.line_number,
            self.function_name,
            self.module_name,
            self.confidence * 100.0,
        )
    }
}

// ─── Remediation Step ─────────────────────────────────────────────

/// A step to remediate an error
#[derive(Debug, Clone, PartialEq)]
pub struct RemediationStep {
    pub step_number: u32,
    pub action: String,
    pub description: String,
    pub command: Option<String>,
    pub files_to_check: Vec<String>,
    pub estimated_time: String,
}

impl RemediationStep {
    pub fn new(step_number: u32, action: &str, description: &str) -> Self {
        Self {
            step_number,
            action: action.to_string(),
            description: description.to_string(),
            command: None,
            files_to_check: Vec::new(),
            estimated_time: "Unknown".to_string(),
        }
    }

    pub fn with_command(mut self, command: &str) -> Self {
        self.command = Some(command.to_string());
        self
    }

    pub fn with_files(mut self, files: Vec<&str>) -> Self {
        self.files_to_check = files.into_iter().map(String::from).collect();
        self
    }

    pub fn with_time(mut self, time: &str) -> Self {
        self.estimated_time = time.to_string();
        self
    }
}

impl fmt::Display for RemediationStep {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Step {}: {} - {}",
            self.step_number, self.action, self.description
        )
    }
}

// ─── Email Notification ───────────────────────────────────────────

/// Status of a notification
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotificationStatus {
    Pending,
    Sent,
    Failed,
    Escalated,
    Acknowledged,
    Resolved,
}

impl fmt::Display for NotificationStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NotificationStatus::Pending => write!(f, "Pending"),
            NotificationStatus::Sent => write!(f, "Sent"),
            NotificationStatus::Failed => write!(f, "Failed"),
            NotificationStatus::Escalated => write!(f, "Escalated"),
            NotificationStatus::Acknowledged => write!(f, "Acknowledged"),
            NotificationStatus::Resolved => write!(f, "Resolved"),
        }
    }
}

/// An email notification record
#[derive(Debug, Clone)]
pub struct EmailNotification {
    pub id: u64,
    pub severity: NotificationSeverity,
    pub category: NotificationCategory,
    pub title: String,
    pub body: String,
    pub error_locations: Vec<ErrorLocation>,
    pub remediation_steps: Vec<RemediationStep>,
    pub recipients: Vec<String>,
    pub status: NotificationStatus,
    pub delivery_attempts: u32,
    pub escalation_level: u32,
}

impl EmailNotification {
    pub fn new(
        id: u64,
        severity: NotificationSeverity,
        category: NotificationCategory,
        title: &str,
    ) -> Self {
        Self {
            id,
            severity,
            category,
            title: title.to_string(),
            body: String::new(),
            error_locations: Vec::new(),
            remediation_steps: Vec::new(),
            recipients: Vec::new(),
            status: NotificationStatus::Pending,
            delivery_attempts: 0,
            escalation_level: 0,
        }
    }

    pub fn with_body(mut self, body: &str) -> Self {
        self.body = body.to_string();
        self
    }

    pub fn with_locations(mut self, locations: Vec<ErrorLocation>) -> Self {
        self.error_locations = locations;
        self
    }

    pub fn with_remediation(mut self, steps: Vec<RemediationStep>) -> Self {
        self.remediation_steps = steps;
        self
    }

    pub fn with_recipients(mut self, recipients: Vec<&str>) -> Self {
        self.recipients = recipients.into_iter().map(String::from).collect();
        self
    }

    /// Render as plain text email
    pub fn render_text(&self) -> String {
        let mut output = String::new();
        output.push_str(&format!(
            "=== {} {} ===\n",
            self.severity.icon(),
            self.title
        ));
        output.push_str(&format!("Severity: {}\n", self.severity));
        output.push_str(&format!("Category: {}\n", self.category));
        output.push_str(&format!("Status: {}\n\n", self.status));

        if !self.body.is_empty() {
            output.push_str("DESCRIPTION\n");
            output.push_str(&"-".repeat(40));
            output.push('\n');
            output.push_str(&self.body);
            output.push_str("\n\n");
        }

        if !self.error_locations.is_empty() {
            output.push_str(&format!(
                "ERROR LOCATIONS ({})\n",
                self.error_locations.len()
            ));
            output.push_str(&"-".repeat(40));
            output.push('\n');
            for loc in &self.error_locations {
                output.push_str(&format!(
                    "  {}:{} in {}() [{}]\n",
                    loc.file_path, loc.line_number, loc.function_name, loc.module_name
                ));
                output.push_str(&format!(
                    "    Type: {} | Message: {}\n",
                    loc.error_type, loc.error_message
                ));
                output.push_str(&format!(
                    "    Confidence: {:.0}%\n\n",
                    loc.confidence * 100.0
                ));
            }
        }

        if !self.remediation_steps.is_empty() {
            output.push_str("REMEDIATION STEPS\n");
            output.push_str(&"-".repeat(40));
            output.push('\n');
            for step in &self.remediation_steps {
                output.push_str(&format!(
                    "  {}. {} — {}\n",
                    step.step_number, step.action, step.description
                ));
                if let Some(cmd) = &step.command {
                    output.push_str(&format!("     Command: {}\n", cmd));
                }
                if !step.files_to_check.is_empty() {
                    output.push_str(&format!("     Files: {}\n", step.files_to_check.join(", ")));
                }
                output.push_str(&format!("     Est. Time: {}\n\n", step.estimated_time));
            }
        }

        output.push_str(&format!("Recipients: {}\n", self.recipients.join(", ")));
        output
    }

    /// Render as HTML email
    pub fn render_html(&self) -> String {
        let color = self.severity.color();
        let mut html = format!(
            r#"<!DOCTYPE html>
<html><head><style>
body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #0a0a1a; color: #ffffff; padding: 20px; margin: 0; }}
* {{ box-sizing: border-box; }}
.container {{ max-width: 900px; margin: 0 auto; background: #1a1a2e; border-radius: 16px; padding: 30px; border: 1px solid #2a2a4e; color: #ffffff; }}
.header {{ background: {color}; padding: 24px; border-radius: 12px; margin-bottom: 25px; }}
.header h1 {{ color: #ffffff !important; margin: 0; font-size: 26px; }}
.header p {{ color: #ffffff !important; margin: 8px 0 0 0; }}
.section {{ background: #252540; border-radius: 10px; padding: 20px; margin-bottom: 20px; border-left: 4px solid {color}; color: #ffffff !important; }}
.section-title {{ color: {color} !important; font-weight: bold; font-size: 17px; margin-bottom: 12px; }}
.section p {{ color: #ffffff !important; margin: 6px 0; font-size: 15px; }}
.section p strong {{ color: #ffffff !important; }}
.section ul {{ color: #ffffff !important; padding-left: 20px; margin: 8px 0; }}
.section li {{ color: #ffffff !important; margin: 6px 0; font-size: 15px; }}
.section li strong {{ color: #ffffff !important; }}
.section div {{ color: #ffffff !important; }}
.section span {{ color: #ffffff !important; }}
.section code {{ background: #0a0a1a; padding: 2px 8px; border-radius: 4px; font-family: Consolas, monospace; color: #ffd93d !important; }}
.error-location {{ background: #1a1a3e; border-radius: 8px; padding: 15px; margin: 10px 0; font-family: Consolas, monospace; border: 1px solid #3a3a5e; color: #ffffff !important; }}
.file-path {{ color: #ff6b6b !important; font-size: 15px; }}
.line-number {{ color: #ffd93d !important; font-size: 15px; }}
.function-name {{ color: #6bcbff !important; font-size: 15px; }}
.meta {{ color: #c0c0d0 !important; margin-top: 8px; font-size: 13px; }}
.meta strong {{ color: #ffffff !important; }}
.remediation {{ background: #1a2a1a; border-left: 4px solid #00ff88; }}
.remediation .section-title {{ color: #00ff88 !important; }}
.step {{ padding: 12px; margin: 8px 0; background: #0a1a0a; border-radius: 6px; color: #ffffff !important; }}
.step strong {{ color: #ffffff !important; }}
.step br + * {{ color: #c0d0c0 !important; }}
.step-desc {{ color: #c0d0c0 !important; margin: 4px 0; font-size: 14px; }}
.step-command {{ background: #0a0a1a; padding: 10px; border-radius: 6px; font-family: Consolas, monospace; color: #ffd93d !important; margin-top: 8px; font-size: 13px; }}
.step-files {{ color: #a0b0a0 !important; margin-top: 5px; font-size: 13px; }}
.footer {{ margin-top: 30px; padding-top: 20px; border-top: 1px solid #2a2a4e; text-align: center; color: #888899 !important; font-size: 12px; }}
.footer strong {{ color: #a0a0b0 !important; }}
</style></head><body>
<div class="container">
  <div class="header"><h1>{icon} {title}</h1>
    <p style="color: #ffffff !important;">{severity} | Category: {category}</p>
  </div>"#,
            color = color,
            icon = self.severity.icon(),
            title = html_escape(&self.title),
            severity = self.severity,
            category = self.category,
        );

        if !self.body.is_empty() {
            html.push_str(&format!(
                r#"<div class="section"><div class="section-title">📋 Description</div><p style="color: #ffffff !important;">{}</p></div>"#,
                html_escape(&self.body),
            ));
        }

        if !self.error_locations.is_empty() {
            html.push_str(&format!(
                r#"<div class="section"><div class="section-title">📍 Error Locations ({})</div>"#,
                self.error_locations.len(),
            ));
            for loc in &self.error_locations {
                html.push_str(&format!(
                    r#"<div class="error-location">
  <div class="file-path">📄 {}</div>
  <div class="line-number">📍 Line {}</div>
  <div class="function-name">⚙️ {}</div>
  <div class="meta"><strong>Module:</strong> {} &nbsp;|&nbsp; <strong>Confidence:</strong> {:.0}%</div>
</div>"#,
                    html_escape(&loc.file_path), loc.line_number,
                    html_escape(&loc.function_name), html_escape(&loc.module_name),
                    loc.confidence * 100.0,
                ));
            }
            html.push_str("</div>");
        }

        if !self.remediation_steps.is_empty() {
            html.push_str(r#"<div class="section remediation"><div class="section-title">🔨 Remediation Steps</div>"#);
            for step in &self.remediation_steps {
                html.push_str(&format!(
                    r#"<div class="step"><strong style="color: #00ff88 !important;">Step {}:</strong> <strong style="color: #ffffff !important;">{}</strong><div class="step-desc">{}</div></div>"#,
                    step.step_number, html_escape(&step.action), html_escape(&step.description),
                ));
                if let Some(cmd) = &step.command {
                    html.push_str(&format!(
                        r#"<div class="step-command">{}</div>"#,
                        html_escape(cmd),
                    ));
                }
            }
            html.push_str("</div>");
        }

        html.push_str(&format!(
            r#"<div class="footer"><p>🛡️ Automated notification from <strong>Biforax FailSafe Engine</strong></p></div></div></body></html>"#,
        ));

        html
    }
}

impl fmt::Display for EmailNotification {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {} — {} ({})",
            self.severity, self.title, self.category, self.status,
        )
    }
}

/// Escape HTML special characters
fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#x27;")
}

/// Escape a string for JSON embedding

// ─── Error Location Detector ──────────────────────────────────────

/// Pattern-based error location detection
#[derive(Debug, Clone)]
pub struct ErrorLocationDetector {
    /// Known error patterns → locations
    patterns: HashMap<String, Vec<ErrorLocation>>,
}

impl ErrorLocationDetector {
    pub fn new() -> Self {
        let mut patterns = HashMap::new();

        // Register known failure patterns
        patterns.insert(
            "DataCorruption".to_string(),
            vec![
                ErrorLocation::new(
                    "src/failsafe/integrity_defense.rs",
                    42,
                    "validate_critical_mutation",
                    "integrity_defense",
                )
                .with_confidence(0.9),
                ErrorLocation::new(
                    "src/failsafe/snapshot.rs",
                    85,
                    "verify_snapshot",
                    "snapshot",
                )
                .with_confidence(0.7),
            ],
        );

        patterns.insert(
            "Timeout".to_string(),
            vec![
                ErrorLocation::new(
                    "src/failsafe/retry_storm_protection.rs",
                    35,
                    "handle_retry",
                    "retry_storm_protection",
                )
                .with_confidence(0.8),
                ErrorLocation::new(
                    "src/failsafe/resource_governor.rs",
                    60,
                    "admit",
                    "resource_governor",
                )
                .with_confidence(0.6),
            ],
        );

        patterns.insert(
            "Deadlock".to_string(),
            vec![ErrorLocation::new(
                "src/failsafe/concurrency_protection.rs",
                28,
                "detect_deadlocks",
                "concurrency_protection",
            )
            .with_confidence(0.85)],
        );

        patterns.insert(
            "InvariantViolation".to_string(),
            vec![ErrorLocation::new(
                "src/failsafe/invariant_engine.rs",
                15,
                "validate_operation",
                "invariant_engine",
            )
            .with_confidence(0.95)],
        );

        patterns.insert(
            "NetworkPartition".to_string(),
            vec![ErrorLocation::new(
                "src/failsafe/distributed_engine.rs",
                20,
                "handle_partition",
                "distributed_engine",
            )
            .with_confidence(0.8)],
        );

        patterns.insert(
            "MemoryExhaustion".to_string(),
            vec![
                ErrorLocation::new(
                    "src/failsafe/resource_governor.rs",
                    90,
                    "handle_memory_pressure",
                    "resource_governor",
                )
                .with_confidence(0.85),
                ErrorLocation::new(
                    "src/failsafe/capability_engine.rs",
                    50,
                    "degrade",
                    "capability_engine",
                )
                .with_confidence(0.7),
            ],
        );

        Self { patterns }
    }

    /// Detect error locations from error type
    pub fn detect(&self, error_type: &str, message: &str) -> Vec<ErrorLocation> {
        if let Some(locations) = self.patterns.get(error_type) {
            locations
                .iter()
                .map(|loc| {
                    let mut loc = loc.clone();
                    loc.error_type = error_type.to_string();
                    loc.error_message = message.to_string();
                    loc
                })
                .collect()
        } else {
            // Generic location
            vec![
                ErrorLocation::new("src/failsafe/kernel.rs", 0, "handle_error", "kernel")
                    .with_error(error_type, message)
                    .with_confidence(0.3),
            ]
        }
    }

    /// Add a custom pattern
    pub fn add_pattern(&mut self, error_type: &str, locations: Vec<ErrorLocation>) {
        self.patterns.insert(error_type.to_string(), locations);
    }

    /// Get all registered error types
    pub fn registered_types(&self) -> Vec<&str> {
        self.patterns.keys().map(|s| s.as_str()).collect()
    }
}

impl Default for ErrorLocationDetector {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Remediation Suggester ────────────────────────────────────────

/// Suggests remediation steps based on error patterns
#[derive(Debug, Clone)]
pub struct RemediationSuggester {
    /// Known remediation patterns
    patterns: HashMap<String, Vec<RemediationStep>>,
}

impl RemediationSuggester {
    pub fn new() -> Self {
        let mut patterns = HashMap::new();

        patterns.insert(
            "DataCorruption".to_string(),
            vec![
                RemediationStep::new(
                    1,
                    "Stop Writes",
                    "Immediately stop all write operations to affected storage",
                )
                .with_command("echo 'Emergency read-only mode' > /tmp/failsafe_lock")
                .with_time("Immediate"),
                RemediationStep::new(
                    2,
                    "Verify Integrity",
                    "Run integrity check on affected data",
                )
                .with_command("cargo test integrity_defense")
                .with_files(vec![
                    "src/failsafe/integrity_defense.rs",
                    "src/failsafe/snapshot.rs",
                ])
                .with_time("10 minutes"),
                RemediationStep::new(
                    3,
                    "Restore from Snapshot",
                    "Restore from last known good snapshot",
                )
                .with_time("15 minutes"),
            ],
        );

        patterns.insert(
            "Timeout".to_string(),
            vec![
                RemediationStep::new(
                    1,
                    "Check Dependencies",
                    "Verify all dependent services are healthy",
                )
                .with_command("curl -s http://localhost:8080/health")
                .with_time("5 minutes"),
                RemediationStep::new(
                    2,
                    "Review Logs",
                    "Check for resource exhaustion or network issues",
                )
                .with_command("grep -i 'timeout\\|error' logs/system.log | tail -50")
                .with_time("5 minutes"),
            ],
        );

        patterns.insert(
            "Deadlock".to_string(),
            vec![
                RemediationStep::new(1, "Identify Threads", "Identify deadlocked threads")
                    .with_command("jstack $(pgrep -f biforax) | grep -A 5 BLOCKED")
                    .with_time("5 minutes"),
                RemediationStep::new(2, "Kill Stuck Thread", "Kill the oldest stuck thread")
                    .with_time("2 minutes"),
            ],
        );

        patterns.insert(
            "InvariantViolation".to_string(),
            vec![
                RemediationStep::new(
                    1,
                    "Capture State",
                    "Capture current system state for analysis",
                )
                .with_command("cargo test invariant_engine -- --nocapture")
                .with_time("5 minutes"),
                RemediationStep::new(
                    2,
                    "Identify Invariant",
                    "Determine which invariant was violated",
                )
                .with_files(vec![
                    "src/failsafe/invariants.rs",
                    "src/failsafe/invariant_engine.rs",
                ])
                .with_time("10 minutes"),
            ],
        );

        patterns.insert(
            "MemoryExhaustion".to_string(),
            vec![
                RemediationStep::new(1, "Clear Caches", "Clear all in-memory caches")
                    .with_time("Immediate"),
                RemediationStep::new(2, "Trigger Consolidation", "Force memory consolidation")
                    .with_time("5 minutes"),
                RemediationStep::new(
                    3,
                    "Archive Cold Data",
                    "Archive cold data to persistent storage",
                )
                .with_time("15 minutes"),
            ],
        );

        patterns.insert(
            "NetworkPartition".to_string(),
            vec![
                RemediationStep::new(
                    1,
                    "Check Network",
                    "Verify network connectivity to all peers",
                )
                .with_command("ping -c 3 peer-node")
                .with_time("2 minutes"),
                RemediationStep::new(
                    2,
                    "Activate Fallback",
                    "Activate fallback communication path",
                )
                .with_time("1 minute"),
            ],
        );

        Self { patterns }
    }

    /// Suggest remediation for an error
    pub fn suggest(&self, error_type: &str) -> Vec<RemediationStep> {
        self.patterns.get(error_type).cloned().unwrap_or_else(|| {
            vec![
                RemediationStep::new(1, "Investigate", "Investigate the error manually")
                    .with_time("30 minutes"),
                RemediationStep::new(2, "Check Logs", "Review system logs for details")
                    .with_command("grep -i 'error\\|panic' logs/*.log | tail -100")
                    .with_time("10 minutes"),
                RemediationStep::new(3, "Escalate", "Escalate to engineering team if unresolved")
                    .with_time("As needed"),
            ]
        })
    }

    /// Add a custom pattern
    pub fn add_pattern(&mut self, error_type: &str, steps: Vec<RemediationStep>) {
        self.patterns.insert(error_type.to_string(), steps);
    }

    /// Get all registered error types
    pub fn registered_types(&self) -> Vec<&str> {
        self.patterns.keys().map(|s| s.as_str()).collect()
    }
}

impl Default for RemediationSuggester {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Severity Router ──────────────────────────────────────────────

/// Routes notifications to appropriate recipients based on severity
#[derive(Debug, Clone)]
pub struct SeverityRouter {
    /// Recipients per severity level
    routing_table: HashMap<NotificationSeverity, Vec<String>>,
}

impl SeverityRouter {
    pub fn new() -> Self {
        let mut routing_table = HashMap::new();
        // All severity levels route to founder@biforax.com
        routing_table.insert(
            NotificationSeverity::Info,
            vec!["founder@biforax.com".to_string()],
        );
        routing_table.insert(
            NotificationSeverity::Warning,
            vec!["founder@biforax.com".to_string()],
        );
        routing_table.insert(
            NotificationSeverity::Error,
            vec!["founder@biforax.com".to_string()],
        );
        routing_table.insert(
            NotificationSeverity::Critical,
            vec!["founder@biforax.com".to_string()],
        );
        routing_table.insert(
            NotificationSeverity::Emergency,
            vec!["founder@biforax.com".to_string()],
        );
        Self { routing_table }
    }

    /// Set recipients for a severity level
    pub fn set_recipients(&mut self, severity: NotificationSeverity, recipients: Vec<&str>) {
        self.routing_table
            .insert(severity, recipients.into_iter().map(String::from).collect());
    }

    /// Route a notification to appropriate recipients
    pub fn route(&self, severity: NotificationSeverity) -> Vec<String> {
        self.routing_table
            .get(&severity)
            .cloned()
            .unwrap_or_default()
    }

    /// Get total number of recipients for a severity level
    pub fn recipient_count(&self, severity: NotificationSeverity) -> usize {
        self.route(severity).len()
    }
}

impl Default for SeverityRouter {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Escalation Manager ───────────────────────────────────────────

/// Manages notification escalation
#[derive(Debug, Clone)]
pub struct EscalationManager {
    /// Escalation timeout (attempts before escalation)
    escalation_threshold: u32,
    /// Max escalation level
    max_level: u32,
    /// Escalation history
    history: Arc<Mutex<Vec<EscalationRecord>>>,
}

impl EscalationManager {
    pub fn new() -> Self {
        Self {
            escalation_threshold: 3,
            max_level: 4,
            history: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn with_threshold(threshold: u32) -> Self {
        Self {
            escalation_threshold: threshold,
            max_level: 4,
            history: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Determine if escalation is needed
    pub fn should_escalate(&self, notification: &EmailNotification) -> bool {
        notification.delivery_attempts >= self.escalation_threshold
    }

    /// Calculate escalation level
    pub fn calculate_level(&self, notification: &EmailNotification) -> u32 {
        let base_level = match notification.severity {
            NotificationSeverity::Info => 0,
            NotificationSeverity::Warning => 0,
            NotificationSeverity::Error => 1,
            NotificationSeverity::Critical => 2,
            NotificationSeverity::Emergency => 4,
        };

        let attempt_bonus = notification.delivery_attempts as u32 / self.escalation_threshold;
        (base_level + attempt_bonus).min(self.max_level)
    }

    /// Record an escalation
    pub fn record_escalation(&self, notification_id: u64, level: u32, reason: &str) {
        if let Ok(mut history) = self.history.lock() {
            history.push(EscalationRecord {
                notification_id,
                level,
                reason: reason.to_string(),
            });
        }
    }

    /// Get escalation history
    pub fn get_history(&self) -> Vec<EscalationRecord> {
        self.history.lock().map(|h| h.clone()).unwrap_or_default()
    }

    /// Clear history
    pub fn clear_history(&self) {
        if let Ok(mut history) = self.history.lock() {
            history.clear();
        }
    }
}

impl Default for EscalationManager {
    fn default() -> Self {
        Self::new()
    }
}

/// Record of an escalation event
#[derive(Debug, Clone)]
pub struct EscalationRecord {
    pub notification_id: u64,
    pub level: u32,
    pub reason: String,
}

impl fmt::Display for EscalationRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Notification #{} escalated to level {}: {}",
            self.notification_id, self.level, self.reason
        )
    }
}

// ─── Notification Stats ───────────────────────────────────────────

/// Statistics for the notification system
#[derive(Debug, Clone, Default)]
pub struct NotificationStats {
    pub total_sent: u64,
    pub total_failed: u64,
    pub total_escalated: u64,
    pub by_severity: HashMap<String, u64>,
    pub by_category: HashMap<String, u64>,
}

impl NotificationStats {
    pub fn delivery_rate(&self) -> f64 {
        let total = self.total_sent + self.total_failed;
        if total == 0 {
            1.0
        } else {
            self.total_sent as f64 / total as f64
        }
    }
}

impl fmt::Display for NotificationStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "NotificationStats: {} sent, {} failed, {} escalated, {:.1}% delivery",
            self.total_sent,
            self.total_failed,
            self.total_escalated,
            self.delivery_rate() * 100.0,
        )
    }
}

// ─── Notification Engine ──────────────────────────────────────────

/// Main notification engine
/// Configuration for Resend email sending
#[derive(Debug, Clone)]
pub struct ResendConfig {
    pub api_key: String,
    pub from_email: String,
    pub from_name: String,
}

impl ResendConfig {
    pub fn new(api_key: &str, from_email: &str, from_name: &str) -> Self {
        Self {
            api_key: api_key.to_string(),
            from_email: from_email.to_string(),
            from_name: from_name.to_string(),
        }
    }
}

pub struct NotificationEngine {
    location_detector: ErrorLocationDetector,
    remediation_suggester: RemediationSuggester,
    severity_router: SeverityRouter,
    escalation_manager: EscalationManager,
    notifications: Arc<Mutex<Vec<EmailNotification>>>,
    stats: Arc<Mutex<NotificationStats>>,
    counter: Arc<Mutex<u64>>,
    resend_config: Option<ResendConfig>,
}

impl NotificationEngine {
    pub fn new() -> Self {
        Self {
            location_detector: ErrorLocationDetector::new(),
            remediation_suggester: RemediationSuggester::new(),
            severity_router: SeverityRouter::new(),
            escalation_manager: EscalationManager::new(),
            notifications: Arc::new(Mutex::new(Vec::new())),
            stats: Arc::new(Mutex::new(NotificationStats::default())),
            counter: Arc::new(Mutex::new(0)),
            resend_config: None,
        }
    }

    /// Create engine with email sending enabled via Resend API
    pub fn with_email(api_key: &str, from_email: &str, from_name: &str) -> Self {
        Self {
            location_detector: ErrorLocationDetector::new(),
            remediation_suggester: RemediationSuggester::new(),
            severity_router: SeverityRouter::new(),
            escalation_manager: EscalationManager::new(),
            notifications: Arc::new(Mutex::new(Vec::new())),
            stats: Arc::new(Mutex::new(NotificationStats::default())),
            counter: Arc::new(Mutex::new(0)),
            resend_config: Some(ResendConfig::new(api_key, from_email, from_name)),
        }
    }

    fn next_id(&self) -> u64 {
        self.counter
            .lock()
            .map(|mut c| {
                *c += 1;
                *c
            })
            .unwrap_or(0)
    }

    /// Send a failsafe activated notification
    pub fn send_failsafe_activated(
        &self,
        severity: NotificationSeverity,
        component: &str,
        reason: &str,
    ) -> u64 {
        let id = self.next_id();
        let recipients = self.severity_router.route(severity);
        let title = format!("FailSafe Activated: {}", component);
        let body = format!(
            "FailSafe has been activated for component '{}'.\n\nReason: {}\n\nThis is a protective measure to prevent system damage.",
            component, reason
        );

        let notification = EmailNotification::new(
            id,
            severity,
            NotificationCategory::FailsafeActivated,
            &title,
        )
        .with_body(&body)
        .with_recipients(recipients.iter().map(|s| s.as_str()).collect());

        self.record(notification);
        id
    }

    /// Send an error notification with location detection
    pub fn send_error(
        &self,
        error_type: &str,
        message: &str,
        severity: NotificationSeverity,
    ) -> u64 {
        let id = self.next_id();
        let locations = self.location_detector.detect(error_type, message);
        let steps = self.remediation_suggester.suggest(error_type);
        let recipients = self.severity_router.route(severity);
        let title = format!("System Error: {}", error_type);
        let escalation_level = self
            .escalation_manager
            .calculate_level(&EmailNotification::new(
                id,
                severity,
                NotificationCategory::SystemError,
                &title,
            ));

        let notification =
            EmailNotification::new(id, severity, NotificationCategory::SystemError, &title)
                .with_body(message)
                .with_locations(locations)
                .with_remediation(steps)
                .with_recipients(recipients.iter().map(|s| s.as_str()).collect());

        let mut n = notification.clone();
        n.escalation_level = escalation_level;

        self.record(n);
        id
    }

    /// Send a recovery status notification
    pub fn send_recovery_status(&self, component: &str, status: &str) -> u64 {
        let id = self.next_id();
        let recipients = self.severity_router.route(NotificationSeverity::Info);
        let title = format!("Recovery Status: {} — {}", component, status);
        let body = format!(
            "Recovery for component '{}' is '{}'.\n\nMonitor recovery progress.",
            component, status
        );

        let notification = EmailNotification::new(
            id,
            NotificationSeverity::Info,
            NotificationCategory::RecoveryEvent,
            &title,
        )
        .with_body(&body)
        .with_recipients(recipients.iter().map(|s| s.as_str()).collect());

        self.record(notification);
        id
    }

    /// Send a budget violation notification
    pub fn send_budget_violation(&self, budget_name: &str, current: f64, limit: f64) -> u64 {
        let id = self.next_id();
        let severity = if current > limit * 1.5 {
            NotificationSeverity::Critical
        } else if current > limit {
            NotificationSeverity::Error
        } else {
            NotificationSeverity::Warning
        };
        let recipients = self.severity_router.route(severity);
        let title = format!("Budget Violation: {}", budget_name);
        let body = format!(
            "Safety budget '{}' has been violated.\n\nCurrent: {:.2}\nLimit: {:.2}\nOvershoot: {:.2}%",
            budget_name, current, limit, (current - limit) / limit * 100.0,
        );

        let notification =
            EmailNotification::new(id, severity, NotificationCategory::BudgetViolation, &title)
                .with_body(&body)
                .with_recipients(recipients.iter().map(|s| s.as_str()).collect());

        self.record(notification);
        id
    }

    /// Send a security event notification
    pub fn send_security_event(&self, event_type: &str, details: &str) -> u64 {
        let id = self.next_id();
        let recipients = self.severity_router.route(NotificationSeverity::Critical);
        let title = format!("Security Event: {}", event_type);
        let body = format!("Security event detected: {}\n\n{}", event_type, details);

        let notification = EmailNotification::new(
            id,
            NotificationSeverity::Critical,
            NotificationCategory::SecurityEvent,
            &title,
        )
        .with_body(&body)
        .with_recipients(recipients.iter().map(|s| s.as_str()).collect());

        self.record(notification);
        id
    }

    /// Record a notification
    fn record(&self, mut notification: EmailNotification) {
        // Try to send email via Resend if configured
        if let Some(ref config) = self.resend_config {
            match self.send_via_resend(config, &notification) {
                Ok(_) => {
                    notification.status = NotificationStatus::Sent;
                }
                Err(e) => {
                    eprintln!("Failed to send email: {}", e);
                    notification.status = NotificationStatus::Failed;
                    notification.delivery_attempts += 1;
                }
            }
        } else {
            notification.status = NotificationStatus::Sent;
        }

        // Check for escalation
        if self.escalation_manager.should_escalate(&notification) {
            let level = self.escalation_manager.calculate_level(&notification);
            self.escalation_manager
                .record_escalation(notification.id, level, "Delivery failed");
            notification.status = NotificationStatus::Escalated;
            notification.escalation_level = level;
        }

        // Update stats
        if let Ok(mut stats) = self.stats.lock() {
            if notification.status == NotificationStatus::Sent {
                stats.total_sent += 1;
            } else if notification.status == NotificationStatus::Failed {
                stats.total_failed += 1;
            } else if notification.status == NotificationStatus::Escalated {
                stats.total_escalated += 1;
            }
            let sev = format!("{}", notification.severity);
            *stats.by_severity.entry(sev).or_insert(0) += 1;
            let cat = format!("{}", notification.category);
            *stats.by_category.entry(cat).or_insert(0) += 1;
        }

        if let Ok(mut notifications) = self.notifications.lock() {
            notifications.push(notification);
        }
    }

    /// Send email via Resend REST API (blocking)
    fn send_via_resend(
        &self,
        config: &ResendConfig,
        notification: &EmailNotification,
    ) -> Result<(), String> {
        let html = notification.render_html();
        let text = notification.render_text();

        // Build JSON payload using serde_json
        let payload = serde_json::json!({
            "from": format!("{} <{}>", config.from_name, config.from_email),
            "to": notification.recipients,
            "subject": notification.title,
            "html": html,
            "text": text,
        });

        let client = reqwest::blocking::Client::new();
        let response = client
            .post("https://api.resend.com/emails")
            .header("Authorization", format!("Bearer {}", config.api_key))
            .header("Content-Type", "application/json")
            .json(&payload)
            .send()
            .map_err(|e| format!("HTTP request failed: {}", e))?;

        if response.status().is_success() {
            Ok(())
        } else {
            let status = response.status();
            let body = response.text().unwrap_or_default();
            Err(format!("Resend API error {}: {}", status, body))
        }
    }

    /// Get all notifications
    pub fn get_notifications(&self) -> Vec<EmailNotification> {
        self.notifications
            .lock()
            .map(|n| n.clone())
            .unwrap_or_default()
    }

    /// Get notifications by severity
    pub fn get_by_severity(&self, severity: NotificationSeverity) -> Vec<EmailNotification> {
        self.get_notifications()
            .into_iter()
            .filter(|n| n.severity == severity)
            .collect()
    }

    /// Get notification stats
    pub fn get_stats(&self) -> NotificationStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Get the location detector
    pub fn location_detector(&self) -> &ErrorLocationDetector {
        &self.location_detector
    }

    /// Get the remediation suggester
    pub fn remediation_suggester(&self) -> &RemediationSuggester {
        &self.remediation_suggester
    }

    /// Get the severity router
    pub fn severity_router(&self) -> &SeverityRouter {
        &self.severity_router
    }

    /// Get the escalation manager
    pub fn escalation_manager(&self) -> &EscalationManager {
        &self.escalation_manager
    }
}

impl Default for NotificationEngine {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Tests ────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ---- NotificationSeverity ----

    #[test]
    fn test_severity_display() {
        assert_eq!(format!("{}", NotificationSeverity::Info), "INFO");
        assert_eq!(format!("{}", NotificationSeverity::Critical), "CRITICAL");
    }

    #[test]
    fn test_severity_label() {
        assert_eq!(NotificationSeverity::Emergency.label(), "EMERGENCY");
    }

    #[test]
    fn test_severity_color() {
        assert_eq!(NotificationSeverity::Error.color(), "#ff6b6b");
    }

    #[test]
    fn test_severity_icon() {
        assert_eq!(NotificationSeverity::Warning.icon(), "⚠️");
    }

    #[test]
    fn test_severity_ordering() {
        assert!(NotificationSeverity::Info < NotificationSeverity::Emergency);
        assert!(NotificationSeverity::Critical > NotificationSeverity::Error);
    }

    // ---- NotificationCategory ----

    #[test]
    fn test_category_display() {
        assert_eq!(
            format!("{}", NotificationCategory::FailsafeActivated),
            "FailSafe Activated"
        );
        assert_eq!(
            format!("{}", NotificationCategory::SecurityEvent),
            "Security Event"
        );
    }

    // ---- ErrorLocation ----

    #[test]
    fn test_location_new() {
        let loc = ErrorLocation::new("src/main.rs", 42, "main", "main");
        assert_eq!(loc.file_path, "src/main.rs");
        assert_eq!(loc.line_number, 42);
        assert_eq!(loc.confidence, 0.8);
    }

    #[test]
    fn test_location_with_error() {
        let loc = ErrorLocation::new("src/main.rs", 42, "main", "main")
            .with_error("Panic", "thread panicked");
        assert_eq!(loc.error_type, "Panic");
        assert_eq!(loc.error_message, "thread panicked");
    }

    #[test]
    fn test_location_display() {
        let loc = ErrorLocation::new("src/main.rs", 42, "main", "main").with_confidence(0.95);
        let display = format!("{}", loc);
        assert!(display.contains("src/main.rs:42"));
        assert!(display.contains("main()"));
        assert!(display.contains("95%"));
    }

    // ---- RemediationStep ----

    #[test]
    fn test_step_new() {
        let step = RemediationStep::new(1, "Investigate", "Look into it");
        assert_eq!(step.step_number, 1);
        assert_eq!(step.action, "Investigate");
    }

    #[test]
    fn test_step_with_command() {
        let step = RemediationStep::new(1, "Test", "Run tests").with_command("cargo test");
        assert_eq!(step.command, Some("cargo test".to_string()));
    }

    #[test]
    fn test_step_display() {
        let step = RemediationStep::new(1, "Test", "Run tests");
        let display = format!("{}", step);
        assert!(display.contains("Step 1"));
        assert!(display.contains("Test"));
    }

    // ---- NotificationStatus ----

    #[test]
    fn test_status_display() {
        assert_eq!(format!("{}", NotificationStatus::Sent), "Sent");
        assert_eq!(format!("{}", NotificationStatus::Escalated), "Escalated");
    }

    // ---- EmailNotification ----

    #[test]
    fn test_notification_new() {
        let n = EmailNotification::new(
            1,
            NotificationSeverity::Critical,
            NotificationCategory::SystemError,
            "Test",
        );
        assert_eq!(n.id, 1);
        assert_eq!(n.severity, NotificationSeverity::Critical);
        assert_eq!(n.status, NotificationStatus::Pending);
    }

    #[test]
    fn test_notification_with_body() {
        let n = EmailNotification::new(
            1,
            NotificationSeverity::Info,
            NotificationCategory::RecoveryEvent,
            "Test",
        )
        .with_body("Recovery complete");
        assert_eq!(n.body, "Recovery complete");
    }

    #[test]
    fn test_notification_render_text() {
        let n = EmailNotification::new(
            1,
            NotificationSeverity::Critical,
            NotificationCategory::SystemError,
            "Error Occurred",
        )
        .with_body("Something went wrong")
        .with_locations(vec![ErrorLocation::new("src/main.rs", 10, "main", "main")])
        .with_remediation(vec![RemediationStep::new(1, "Fix", "Fix the bug")])
        .with_recipients(vec!["ops@test.com"]);

        let text = n.render_text();
        assert!(text.contains("Error Occurred"));
        assert!(text.contains("Something went wrong"));
        assert!(text.contains("src/main.rs:10"));
        assert!(text.contains("Fix the bug"));
        assert!(text.contains("ops@test.com"));
    }

    #[test]
    fn test_notification_render_html() {
        let n = EmailNotification::new(
            1,
            NotificationSeverity::Error,
            NotificationCategory::SystemError,
            "Error",
        )
        .with_body("Bad thing")
        .with_locations(vec![ErrorLocation::new("src/lib.rs", 5, "func", "mod")]);

        let html = n.render_html();
        assert!(html.contains("Error"));
        assert!(html.contains("Bad thing"));
        assert!(html.contains("src/lib.rs"));
        assert!(html.contains("func"));
    }

    #[test]
    fn test_notification_display() {
        let n = EmailNotification::new(
            1,
            NotificationSeverity::Info,
            NotificationCategory::RecoveryEvent,
            "Recovery",
        );
        let display = format!("{}", n);
        assert!(display.contains("INFO"));
        assert!(display.contains("Recovery"));
    }

    // ---- ErrorLocationDetector ----

    #[test]
    fn test_detector_new() {
        let det = ErrorLocationDetector::new();
        assert!(det.registered_types().len() > 0);
    }

    #[test]
    fn test_detector_detect_known() {
        let det = ErrorLocationDetector::new();
        let locations = det.detect("DataCorruption", "checksum mismatch");
        assert!(!locations.is_empty());
        assert!(locations[0].confidence > 0.5);
    }

    #[test]
    fn test_detector_detect_unknown() {
        let det = ErrorLocationDetector::new();
        let locations = det.detect("UnknownError", "something");
        assert_eq!(locations.len(), 1);
        assert!(locations[0].confidence < 0.5);
    }

    #[test]
    fn test_detector_add_pattern() {
        let mut det = ErrorLocationDetector::new();
        det.add_pattern(
            "CustomError",
            vec![ErrorLocation::new("custom.rs", 1, "custom", "custom").with_confidence(0.9)],
        );
        let locations = det.detect("CustomError", "msg");
        assert_eq!(locations.len(), 1);
        assert_eq!(locations[0].file_path, "custom.rs");
    }

    #[test]
    fn test_detector_registered_types() {
        let det = ErrorLocationDetector::new();
        let types = det.registered_types();
        assert!(types.contains(&"DataCorruption"));
        assert!(types.contains(&"Deadlock"));
    }

    // ---- RemediationSuggester ----

    #[test]
    fn test_suggester_new() {
        let sug = RemediationSuggester::new();
        assert!(sug.registered_types().len() > 0);
    }

    #[test]
    fn test_suggester_suggest_known() {
        let sug = RemediationSuggester::new();
        let steps = sug.suggest("DataCorruption");
        assert!(!steps.is_empty());
        assert!(steps[0].step_number == 1);
    }

    #[test]
    fn test_suggester_suggest_unknown() {
        let sug = RemediationSuggester::new();
        let steps = sug.suggest("UnknownError");
        assert!(!steps.is_empty()); // generic steps
        assert!(steps[0].action == "Investigate");
    }

    #[test]
    fn test_suggester_add_pattern() {
        let mut sug = RemediationSuggester::new();
        sug.add_pattern(
            "CustomError",
            vec![RemediationStep::new(1, "Custom Fix", "Fix custom error")],
        );
        let steps = sug.suggest("CustomError");
        assert_eq!(steps[0].action, "Custom Fix");
    }

    // ---- SeverityRouter ----

    #[test]
    fn test_router_new() {
        let router = SeverityRouter::new();
        assert!(router.recipient_count(NotificationSeverity::Info) > 0);
    }

    #[test]
    fn test_router_route() {
        let router = SeverityRouter::new();
        let info = router.route(NotificationSeverity::Info);
        let emergency = router.route(NotificationSeverity::Emergency);
        assert_eq!(info.len(), 1); // founder@biforax.com
        assert_eq!(emergency.len(), 1); // founder@biforax.com
    }

    #[test]
    fn test_router_set_recipients() {
        let mut router = SeverityRouter::new();
        router.set_recipients(NotificationSeverity::Info, vec!["custom@test.com"]);
        let recipients = router.route(NotificationSeverity::Info);
        assert_eq!(recipients.len(), 1);
        assert_eq!(recipients[0], "custom@test.com");
    }

    // ---- EscalationManager ----

    #[test]
    fn test_escalation_new() {
        let mgr = EscalationManager::new();
        assert_eq!(mgr.get_history().len(), 0);
    }

    #[test]
    fn test_escalation_should_escalate() {
        let mgr = EscalationManager::new();
        let mut n = EmailNotification::new(
            1,
            NotificationSeverity::Error,
            NotificationCategory::SystemError,
            "Test",
        );
        n.delivery_attempts = 2;
        assert!(!mgr.should_escalate(&n));
        n.delivery_attempts = 3;
        assert!(mgr.should_escalate(&n));
    }

    #[test]
    fn test_escalation_calculate_level() {
        let mgr = EscalationManager::new();

        let n_info = EmailNotification::new(
            1,
            NotificationSeverity::Info,
            NotificationCategory::SystemError,
            "Test",
        );
        assert_eq!(mgr.calculate_level(&n_info), 0);

        let n_critical = EmailNotification::new(
            1,
            NotificationSeverity::Critical,
            NotificationCategory::SystemError,
            "Test",
        );
        assert_eq!(mgr.calculate_level(&n_critical), 2);

        let n_emergency = EmailNotification::new(
            1,
            NotificationSeverity::Emergency,
            NotificationCategory::SystemError,
            "Test",
        );
        assert_eq!(mgr.calculate_level(&n_emergency), 4);
    }

    #[test]
    fn test_escalation_record() {
        let mgr = EscalationManager::new();
        mgr.record_escalation(42, 2, "Delivery failed");
        let history = mgr.get_history();
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].notification_id, 42);
    }

    #[test]
    fn test_escalation_display() {
        let r = EscalationRecord {
            notification_id: 1,
            level: 2,
            reason: "timeout".to_string(),
        };
        let display = format!("{}", r);
        assert!(display.contains("#1"));
        assert!(display.contains("level 2"));
    }

    // ---- NotificationStats ----

    #[test]
    fn test_stats_empty() {
        let stats = NotificationStats::default();
        assert_eq!(stats.delivery_rate(), 1.0);
    }

    #[test]
    fn test_stats_rate() {
        let stats = NotificationStats {
            total_sent: 90,
            total_failed: 10,
            ..Default::default()
        };
        assert_eq!(stats.delivery_rate(), 0.9);
    }

    #[test]
    fn test_stats_display() {
        let stats = NotificationStats {
            total_sent: 100,
            total_failed: 5,
            total_escalated: 2,
            ..Default::default()
        };
        let display = format!("{}", stats);
        assert!(display.contains("100 sent"));
        assert!(display.contains("95.2% delivery"));
    }

    // ---- NotificationEngine ----

    #[test]
    fn test_engine_new() {
        let engine = NotificationEngine::new();
        assert_eq!(engine.get_notifications().len(), 0);
    }

    #[test]
    fn test_engine_send_failsafe_activated() {
        let engine = NotificationEngine::new();
        let id = engine.send_failsafe_activated(
            NotificationSeverity::Critical,
            "storage",
            "data corruption detected",
        );
        assert!(id > 0);

        let notifications = engine.get_notifications();
        assert_eq!(notifications.len(), 1);
        assert_eq!(notifications[0].severity, NotificationSeverity::Critical);
        assert_eq!(
            notifications[0].category,
            NotificationCategory::FailsafeActivated
        );
    }

    #[test]
    fn test_engine_send_error() {
        let engine = NotificationEngine::new();
        let id = engine.send_error(
            "DataCorruption",
            "checksum mismatch",
            NotificationSeverity::Critical,
        );
        assert!(id > 0);

        let notifications = engine.get_notifications();
        assert_eq!(notifications.len(), 1);
        assert!(!notifications[0].error_locations.is_empty()); // locations detected
        assert!(!notifications[0].remediation_steps.is_empty()); // steps suggested
    }

    #[test]
    fn test_engine_send_recovery() {
        let engine = NotificationEngine::new();
        let id = engine.send_recovery_status("storage", "completed");
        assert!(id > 0);

        let notifications = engine.get_notifications();
        assert_eq!(notifications.len(), 1);
        assert_eq!(
            notifications[0].category,
            NotificationCategory::RecoveryEvent
        );
    }

    #[test]
    fn test_engine_send_budget_violation() {
        let engine = NotificationEngine::new();
        let id = engine.send_budget_violation("blast_radius", 5.0, 3.0);
        assert!(id > 0);

        let notifications = engine.get_notifications();
        assert_eq!(notifications.len(), 1);
        assert_eq!(
            notifications[0].category,
            NotificationCategory::BudgetViolation
        );
    }

    #[test]
    fn test_engine_send_security() {
        let engine = NotificationEngine::new();
        let id = engine.send_security_event("ReplayAttack", "Detected duplicate request");
        assert!(id > 0);

        let notifications = engine.get_notifications();
        assert_eq!(notifications.len(), 1);
        assert_eq!(notifications[0].severity, NotificationSeverity::Critical);
    }

    #[test]
    fn test_engine_get_by_severity() {
        let engine = NotificationEngine::new();
        engine.send_failsafe_activated(NotificationSeverity::Critical, "comp", "reason");
        engine.send_recovery_status("comp", "ok");

        let critical = engine.get_by_severity(NotificationSeverity::Critical);
        assert_eq!(critical.len(), 1);

        let info = engine.get_by_severity(NotificationSeverity::Info);
        assert_eq!(info.len(), 1);
    }

    #[test]
    fn test_engine_stats() {
        let engine = NotificationEngine::new();
        engine.send_failsafe_activated(NotificationSeverity::Critical, "comp", "reason");
        engine.send_error("Timeout", "connection timeout", NotificationSeverity::Error);
        engine.send_recovery_status("comp", "ok");

        let stats = engine.get_stats();
        assert_eq!(stats.total_sent, 3);
        assert!(stats.by_severity.contains_key("CRITICAL"));
        assert!(stats.by_severity.contains_key("ERROR"));
    }

    #[test]
    fn test_engine_components() {
        let engine = NotificationEngine::new();
        assert!(!engine.location_detector().registered_types().is_empty());
        assert!(!engine.remediation_suggester().registered_types().is_empty());
        assert!(
            engine
                .severity_router()
                .recipient_count(NotificationSeverity::Info)
                > 0
        );
    }

    // ---- Integration ----

    #[test]
    fn test_integration_error_full_pipeline() {
        let engine = NotificationEngine::new();
        let id = engine.send_error("Deadlock", "thread blocked", NotificationSeverity::Critical);

        let notifications = engine.get_notifications();
        assert_eq!(notifications.len(), 1);

        let n = &notifications[0];
        assert_eq!(n.id, id);
        assert_eq!(n.severity, NotificationSeverity::Critical);
        assert!(!n.error_locations.is_empty());
        assert!(!n.remediation_steps.is_empty());
        assert!(!n.recipients.is_empty());
        assert_eq!(n.status, NotificationStatus::Sent);
    }

    #[test]
    fn test_integration_severity_routing() {
        let engine = NotificationEngine::new();

        // Info → 1 recipient
        engine.send_recovery_status("a", "ok");
        let info = engine.get_by_severity(NotificationSeverity::Info);
        assert!(info[0].recipients.len() <= 2);

        // Emergency → many recipients
        engine.send_error("Panic", "system panic", NotificationSeverity::Emergency);
        let emergency = engine.get_by_severity(NotificationSeverity::Emergency);
        assert_eq!(emergency[0].recipients.len(), 1);
    }

    #[test]
    fn test_integration_html_render() {
        let engine = NotificationEngine::new();
        engine.send_error(
            "InvariantViolation",
            "state changed",
            NotificationSeverity::Critical,
        );

        let notifications = engine.get_notifications();
        let html = notifications[0].render_html();
        assert!(html.contains("<!DOCTYPE html>"));
        assert!(html.contains("InvariantViolation"));
        assert!(html.contains("src/failsafe/invariant_engine.rs"));
    }

    #[test]
    fn test_integration_text_render() {
        let engine = NotificationEngine::new();
        engine.send_error("DataCorruption", "bad data", NotificationSeverity::Error);

        let notifications = engine.get_notifications();
        let text = notifications[0].render_text();
        assert!(text.contains("ERROR"));
        assert!(text.contains("DataCorruption"));
        assert!(text.contains("REMEDIATION STEPS"));
    }

    #[test]
    fn test_integration_category_coverage() {
        let engine = NotificationEngine::new();

        engine.send_failsafe_activated(NotificationSeverity::Critical, "a", "r");
        engine.send_error("Timeout", "msg", NotificationSeverity::Error);
        engine.send_recovery_status("a", "ok");
        engine.send_budget_violation("b", 5.0, 3.0);
        engine.send_security_event("Replay", "details");

        let stats = engine.get_stats();
        assert!(stats.by_category.len() >= 4);
    }

    #[test]
    fn test_integration_escalation_on_failure() {
        let engine = NotificationEngine::new();
        engine.send_error("Timeout", "timed out", NotificationSeverity::Error);

        let mut notifications = engine.get_notifications();
        notifications[0].delivery_attempts = 5; // simulate failures
                                                // The escalation manager should indicate escalation needed
        assert!(engine
            .escalation_manager()
            .should_escalate(&notifications[0]));
    }

    #[test]
    fn test_integration_html_escape() {
        let s = "test <script>alert('xss')</script>";
        let escaped = html_escape(s);
        assert!(!escaped.contains("<script>"));
        assert!(escaped.contains("&lt;script&gt;"));
    }
}
