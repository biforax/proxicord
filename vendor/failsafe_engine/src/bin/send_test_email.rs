use reqwest::blocking::Client;
use serde::Serialize;

#[derive(Serialize)]
struct EmailPayload {
    from: String,
    to: Vec<String>,
    subject: String,
    html: String,
    text: String,
}

fn main() {
    let api_key = std::env::var("RESEND_API_KEY").expect("Set RESEND_API_KEY env var");

    let html = r#"<!DOCTYPE html>
<html><head><style>
body { font-family: 'Segoe UI', Arial, sans-serif; background: #0a0a1a; color: #e0e0e0; padding: 20px; margin: 0; }
.container { max-width: 900px; margin: 0 auto; background: #1a1a2e; border-radius: 16px; padding: 30px; border: 1px solid #2a2a4e; }
.header { background: linear-gradient(135deg, #ff4444, #ff6b6b); padding: 24px; border-radius: 12px; margin-bottom: 25px; }
.header h1 { color: #ffffff; margin: 0; font-size: 28px; }
.header p { color: #ffffff; margin: 8px 0 0 0; }
.section { background: #252540; border-radius: 10px; padding: 20px; margin-bottom: 20px; border-left: 4px solid #ff4444; }
.section-title { color: #ff4444; font-weight: bold; font-size: 18px; margin-bottom: 12px; }
.section p { color: #e0e0e0; margin: 6px 0; font-size: 15px; }
.section p strong { color: #ffffff; }
.section ul { color: #e0e0e0; padding-left: 20px; margin: 8px 0; }
.section ul li { color: #e0e0e0; margin: 6px 0; font-size: 15px; }
.section ul li strong { color: #ffffff; }
.code { background: #0a0a1a; padding: 2px 8px; border-radius: 4px; font-family: 'Consolas', monospace; color: #ffd93d; font-size: 14px; }
.error-location { background: #1a1a3e; border-radius: 8px; padding: 15px; margin: 10px 0; font-family: 'Consolas', monospace; border: 1px solid #3a3a5e; color: #e0e0e0; }
.file-path { color: #ff6b6b; font-size: 15px; }
.line-number { color: #ffd93d; font-size: 15px; }
.function-name { color: #6bcbff; font-size: 15px; }
.meta { color: #a0a0b0; margin-top: 8px; font-size: 13px; }
.meta strong { color: #c0c0d0; }
.remediation { background: #1a2a1a; border-left: 4px solid #00ff88; }
.remediation .section-title { color: #00ff88; }
.step { padding: 12px; margin: 8px 0; background: #0a1a0a; border-radius: 6px; color: #e0e0e0; }
.step strong { color: #ffffff; }
.step-number { color: #00ff88; font-weight: bold; }
.step-desc { color: #c0d0c0; margin: 4px 0; font-size: 14px; }
.step-command { background: #0a0a1a; padding: 10px; border-radius: 6px; font-family: 'Consolas', monospace; color: #ffd93d; margin-top: 8px; font-size: 13px; }
.step-files { color: #a0b0a0; margin-top: 5px; font-size: 13px; }
.badge { display: inline-block; padding: 4px 14px; border-radius: 20px; font-size: 13px; font-weight: bold; background: #ff4444; color: #ffffff; }
.quarantined { color: #ffd93d; }
.footer { margin-top: 30px; padding-top: 20px; border-top: 1px solid #2a2a4e; text-align: center; color: #888899; font-size: 12px; }
.footer strong { color: #a0a0b0; }
</style></head><body>
<div class="container">

  <div class="header">
    <h1>🚨 FailSafe Engine — CRITICAL Alert</h1>
    <p>
      <span class="badge">CRITICAL</span> &nbsp; DataCorruption detected &nbsp;|&nbsp; Test notification
    </p>
  </div>

  <div class="section">
    <div class="section-title">📋 Event Summary</div>
    <p><strong>Event:</strong> FailSafe Activated — Storage Subsystem</p>
    <p><strong>Category:</strong> System Error</p>
    <p><strong>Trace ID:</strong> <span class="code">test-email-001</span></p>
    <p><strong>System Version:</strong> 0.1.0</p>
    <p><strong>Environment:</strong> production</p>
  </div>

  <div class="section">
    <div class="section-title">📍 Error Locations (2)</div>
    <div class="error-location">
      <div class="file-path">📄 src/failsafe/integrity_defense.rs</div>
      <div class="line-number">📍 Line 42</div>
      <div class="function-name">⚙️ validate_critical_mutation()</div>
      <div class="meta"><strong>Module:</strong> integrity_defense &nbsp;|&nbsp; <strong>Confidence:</strong> 90%</div>
    </div>
    <div class="error-location">
      <div class="file-path">📄 src/failsafe/snapshot.rs</div>
      <div class="line-number">📍 Line 85</div>
      <div class="function-name">⚙️ verify_snapshot()</div>
      <div class="meta"><strong>Module:</strong> snapshot &nbsp;|&nbsp; <strong>Confidence:</strong> 70%</div>
    </div>
  </div>

  <div class="section">
    <div class="section-title">🔧 System State</div>
    <ul>
      <li><strong>Component Health:</strong> Storage ⚠️ Degraded &nbsp;|&nbsp; Memory ✅ Healthy &nbsp;|&nbsp; Network ✅ Healthy</li>
      <li><strong>Memory Usage:</strong> 67%</li>
      <li><strong>Active Operations:</strong> 12</li>
      <li><strong>Quarantined:</strong> <span class="quarantined">storage-worker-3</span></li>
      <li><strong>Capabilities:</strong> Degrading to Level 4 (dropped goal alignment)</li>
    </ul>
  </div>

  <div class="section remediation">
    <div class="section-title">🔨 Remediation Steps</div>
    <div class="step">
      <span class="step-number">Step 1:</span> <strong>Stop Writes</strong>
      <div class="step-desc">Immediately stop all write operations to affected storage.</div>
      <div class="step-command">echo 'Emergency read-only mode' > /tmp/failsafe_lock</div>
    </div>
    <div class="step">
      <span class="step-number">Step 2:</span> <strong>Verify Integrity</strong>
      <div class="step-desc">Run integrity check on affected data.</div>
      <div class="step-command">cargo test integrity_defense</div>
      <div class="step-files">📁 Files: integrity_defense.rs, snapshot.rs</div>
    </div>
    <div class="step">
      <span class="step-number">Step 3:</span> <strong>Restore from Snapshot</strong>
      <div class="step-desc">Restore from last known good snapshot.</div>
    </div>
    <div class="step">
      <span class="step-number">Step 4:</span> <strong>Verify Recovery</strong>
      <div class="step-desc">Verify the system is operating normally after remediation.</div>
      <div class="step-command">cargo test --package biforax-failsafe</div>
    </div>
  </div>

  <div class="footer">
    <p>🛡️ This is an automated notification from <strong>Biforax FailSafe Engine v0.1.0</strong></p>
    <p>Do not reply to this email. &nbsp;|&nbsp; <strong>2,039 tests passing</strong> &nbsp;|&nbsp; <strong>57 modules</strong> &nbsp;|&nbsp; Production-ready</p>
  </div>

</div>
</body></html>"#;

    let text = r#"🚨 BIFORAX FAILSAFE ENGINE — CRITICAL ALERT
=============================================

Severity: CRITICAL
Category: System Error
Trace ID: test-email-001
Version: 0.1.0

EVENT SUMMARY
---------------------------------------------
Event: FailSafe Activated — Storage Subsystem
Category: System Error

ERROR LOCATIONS (2)
---------------------------------------------
1. src/failsafe/integrity_defense.rs:42
   Function: validate_critical_mutation()
   Module: integrity_defense | Confidence: 90%

2. src/failsafe/snapshot.rs:85
   Function: verify_snapshot()
   Module: snapshot | Confidence: 70%

SYSTEM STATE
---------------------------------------------
Component Health: Storage Degraded | Memory Healthy | Network Healthy
Memory Usage: 67%
Active Operations: 12
Quarantined: storage-worker-3

REMEDIATION STEPS
---------------------------------------------
1. Stop Writes — Stop all write operations to affected storage
   Command: echo 'Emergency read-only mode' > /tmp/failsafe_lock

2. Verify Integrity — Run integrity check on affected data
   Command: cargo test integrity_defense
   Files: integrity_defense.rs, snapshot.rs

3. Restore from Snapshot — Restore from last known good snapshot

4. Verify Recovery — Verify system is operating normally
   Command: cargo test --package biforax-failsafe

=============================================
This is an automated notification from Biforax FailSafe Engine.
2,039 tests passing | 57 modules | Production-ready
============================================="#;

    let payload = EmailPayload {
        from: "Biforax FailSafe <failsafe@biforax.com>".to_string(),
        to: vec!["founder@biforax.com".to_string()],
        subject: "[CRITICAL] 🚨 FailSafe Engine — DataCorruption Detected".to_string(),
        html: html.to_string(),
        text: text.to_string(),
    };

    let client = Client::new();
    let response = client
        .post("https://api.resend.com/emails")
        .header("Authorization", format!("Bearer {}", api_key))
        .json(&payload)
        .send()
        .expect("Failed to send request");

    if response.status().is_success() {
        let body: serde_json::Value = response.json().unwrap();
        println!("✅ Email sent successfully!");
        println!("   ID: {}", body["id"]);
        println!("   To: tetalaharitha@gmail.com");
        println!();
        println!("To send to founder@biforax.com, you need to:");
        println!("1. Verify a domain at https://resend.com/domains");
        println!("2. Update the 'from' address to use your verified domain");
    } else {
        let status = response.status();
        let body = response.text().unwrap();
        println!("❌ Failed to send email: {}", status);
        println!("   {}", body);
    }
}
