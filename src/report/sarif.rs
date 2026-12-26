//! SARIF v2.1.0 report renderer for GitHub Code Scanning and CI security gates.
//!
//! Emits OASIS SARIF v2.1.0 JSON containing all built-in Quokka rules from [`crate::rules::RULES`]
//! enriched with MITRE CWE tags, any custom organization rules dynamically observed in
//! [`ScanReport::findings`] or [`ScanReport::suppressed_findings`], an artifact inventory
//! (`runs[0].artifacts`) with SHA-256 hashes, GitHub `security-severity` scores, normalized
//! artifact URIs, 1-indexed line bounds, deterministic SHA-256 `partialFingerprints`, and
//! SARIF `suppressions` records for policy-waived findings.

use crate::io_util::PROJECT_URL;
use crate::rules::{find_rule, rule_cwes, RULES};
use crate::types::{Finding, ScanReport, SuppressedFinding};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fmt::Write as _;

/// Renders a SARIF v2.1.0 report compatible with GitHub Code Scanning and CI security gates.
pub fn render_sarif(report: &ScanReport) -> String {
    let mut seen_rule_ids: HashSet<&str> = HashSet::with_capacity(RULES.len());
    let mut rules_json: Vec<Value> = Vec::with_capacity(RULES.len());

    for r in RULES {
        seen_rule_ids.insert(r.id);
        let mut tags: Vec<String> = vec![
            "security".to_string(),
            "ai-model".to_string(),
            r.category.label().to_string(),
        ];
        append_cwe_tags(&mut tags, r.id);

        rules_json.push(json!({
            "id": r.id,
            "name": r.name,
            "shortDescription": { "text": r.name },
            "fullDescription": { "text": r.short_description },
            "defaultConfiguration": { "level": r.default_severity.sarif_level() },
            "properties": {
                "tags": tags,
                "confidence": r.confidence.as_str(),
                "severity": r.default_severity.as_str(),
                "security-severity": r.default_severity.sarif_security_score()
            }
        }));
    }

    // Dynamically register any custom `.quokka.toml` rule IDs not in the built-in catalog so
    // every result `ruleId` resolves to a valid `tool.driver.rules` entry per SARIF v2.1.0.
    for f in &report.findings {
        if seen_rule_ids.insert(f.rule_id.as_str()) {
            let mut tags: Vec<String> = vec![
                "security".to_string(),
                "ai-model".to_string(),
                "custom-policy".to_string(),
                f.category.label().to_string(),
            ];
            append_cwe_tags(&mut tags, &f.rule_id);

            rules_json.push(json!({
                "id": f.rule_id,
                "name": f.title,
                "shortDescription": { "text": f.title },
                "fullDescription": { "text": f.description },
                "defaultConfiguration": { "level": f.severity.sarif_level() },
                "properties": {
                    "tags": tags,
                    "confidence": f.confidence.as_str(),
                    "severity": f.severity.as_str(),
                    "security-severity": f.severity.sarif_security_score()
                }
            }));
        }
    }

    // Also register any unseen custom rule IDs referenced exclusively by waived findings.
    for s in &report.suppressed_findings {
        if seen_rule_ids.insert(s.rule_id.as_str()) {
            let mut tags: Vec<String> = vec![
                "security".to_string(),
                "ai-model".to_string(),
                "custom-policy".to_string(),
            ];
            append_cwe_tags(&mut tags, &s.rule_id);

            rules_json.push(json!({
                "id": s.rule_id,
                "name": s.title,
                "shortDescription": { "text": s.title },
                "fullDescription": { "text": s.title },
                "defaultConfiguration": { "level": "note" },
                "properties": {
                    "tags": tags
                }
            }));
        }
    }

    let artifacts_json: Vec<Value> = report
        .files
        .iter()
        .map(|fr| {
            let mut art = Map::new();
            art.insert(
                "location".to_string(),
                json!({ "uri": normalize_sarif_uri(&fr.path) }),
            );
            art.insert("length".to_string(), json!(fr.size_bytes));
            if let Some(ref sha) = fr.sha256 {
                art.insert("hashes".to_string(), json!({ "sha-256": sha }));
            }
            let mut art_props = Map::new();
            art_props.insert("format".to_string(), json!(fr.format));
            art_props.insert("scanned".to_string(), json!(fr.scanned));
            if let Some(ref note) = fr.note {
                art_props.insert("note".to_string(), json!(note));
            }
            art.insert("properties".to_string(), Value::Object(art_props));
            Value::Object(art)
        })
        .collect();

    let mut results_json: Vec<Value> =
        Vec::with_capacity(report.findings.len() + report.suppressed_findings.len());

    for f in &report.findings {
        let mut region = Map::new();
        if let Some(line) = f.line {
            region.insert("startLine".to_string(), json!(line.max(1)));
        }
        if let Some(off) = f.byte_offset {
            region.insert("byteOffset".to_string(), json!(off));
        }

        let mut phys = Map::new();
        phys.insert(
            "artifactLocation".to_string(),
            json!({ "uri": normalize_sarif_uri(&f.location) }),
        );
        if !region.is_empty() {
            phys.insert("region".to_string(), Value::Object(region));
        }

        results_json.push(json!({
            "ruleId": f.rule_id,
            "level": f.severity.sarif_level(),
            "message": {
                "text": format!(
                    "{} — {} | Evidence: {} | Remediation: {}",
                    f.title, f.description, f.evidence, f.remediation
                )
            },
            "locations": [
                {
                    "physicalLocation": Value::Object(phys)
                }
            ],
            "partialFingerprints": {
                "primaryLocationLineHash": finding_fingerprint(f)
            },
            "properties": {
                "severity": f.severity.as_str(),
                "security-severity": f.severity.sarif_security_score(),
                "confidence": f.confidence.as_str(),
                "category": f.category.label(),
                "tensor": f.tensor_name,
                "evidence": f.evidence,
                "remediation": f.remediation
            }
        }));
    }

    // Emit suppressed SARIF results AFTER active results so `results[0]` remains the
    // highest-severity active finding.
    for s in &report.suppressed_findings {
        let base_reason = if s.reason.trim().is_empty() {
            "Waived by policy"
        } else {
            s.reason.trim()
        };
        let justification = match s
            .expires
            .as_deref()
            .map(str::trim)
            .filter(|e| !e.is_empty())
        {
            Some(exp) => format!("{} (expires: {})", base_reason, exp),
            None => base_reason.to_string(),
        };
        let level = find_rule(&s.rule_id)
            .map(|r| r.default_severity.sarif_level())
            .unwrap_or("note");

        let mut props = Map::new();
        props.insert("suppressed".to_string(), json!(true));
        props.insert("reason".to_string(), json!(base_reason));
        if let Some(ref exp) = s.expires {
            props.insert("expires".to_string(), json!(exp));
        }

        results_json.push(json!({
            "ruleId": s.rule_id,
            "level": level,
            "message": {
                "text": format!("{} (waived by policy: {})", s.title, justification)
            },
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": { "uri": normalize_sarif_uri(&s.location) }
                    }
                }
            ],
            "partialFingerprints": {
                "primaryLocationLineHash": suppressed_fingerprint(s)
            },
            "suppressions": [
                {
                    "kind": "external",
                    "status": "accepted",
                    "justification": justification
                }
            ],
            "properties": Value::Object(props)
        }));
    }

    let sarif = json!({
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "Quokka",
                        "version": report.version,
                        "informationUri": PROJECT_URL,
                        "rules": rules_json
                    }
                },
                "artifacts": artifacts_json,
                "invocations": [
                    {
                        "executionSuccessful": true,
                        "properties": {
                            "target": report.target,
                            "mode": report.mode.label(),
                            "verdict": report.verdict.as_str(),
                            "riskScore": report.risk_score,
                            "durationMs": report.duration_ms
                        }
                    }
                ],
                "results": results_json
            }
        ]
    });

    serde_json::to_string_pretty(&sarif).unwrap_or_else(|_| "{}".to_string())
}

/// Appends formatted MITRE CWE identifiers (`"CWE-<id>"`) for `rule_id` to a SARIF rule tag list.
fn append_cwe_tags(tags: &mut Vec<String>, rule_id: &str) {
    for cwe in rule_cwes(rule_id) {
        tags.push(format!("CWE-{}", cwe));
    }
}

/// Normalizes a finding location into a valid SARIF `artifactLocation.uri` by replacing
/// Windows path separators (`\`) with `/` and percent-encoding `%`, spaces, and controls.
fn normalize_sarif_uri(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push('/'),
            '%' => out.push_str("%25"),
            ' ' => out.push_str("%20"),
            c if c.is_control() => {
                let mut buf = [0u8; 4];
                for b in c.encode_utf8(&mut buf).as_bytes() {
                    let _ = write!(out, "%{:02X}", b);
                }
            }
            c => out.push(c),
        }
    }
    out
}

/// Computes a deterministic SHA-256 hex fingerprint from rule ID, location, optional tensor name,
/// and evidence for SARIF `partialFingerprints.primaryLocationLineHash`.
fn finding_fingerprint(f: &Finding) -> String {
    let mut hasher = Sha256::new();
    hasher.update(f.rule_id.as_bytes());
    hasher.update(b"\x1f");
    hasher.update(f.location.as_bytes());
    hasher.update(b"\x1f");
    if let Some(ref tensor) = f.tensor_name {
        hasher.update(tensor.as_bytes());
    }
    hasher.update(b"\x1f");
    hasher.update(f.evidence.as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        let _ = write!(hex, "{:02x}", b);
    }
    hex
}

/// Computes a deterministic SHA-256 hex fingerprint for a policy-suppressed SARIF result.
fn suppressed_fingerprint(s: &SuppressedFinding) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"suppressed\x1f");
    hasher.update(s.rule_id.as_bytes());
    hasher.update(b"\x1f");
    hasher.update(s.location.as_bytes());
    hasher.update(b"\x1f");
    hasher.update(s.title.as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        let _ = write!(hex, "{:02x}", b);
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Confidence, FileRecord, ScanMode, Severity, ThreatCategory};

    #[test]
    fn sarif_appends_custom_rules_guards_start_line_normalizes_uri_and_fingerprints() {
        let custom = Finding::new(
            "ACME-POLICY-042",
            "Custom Forbidden Watermark",
            Severity::Critical,
            Confidence::Heuristic,
            ThreatCategory::SupplyChainExploit,
            r"models\my model 100%\config.json",
            "Matched custom org rule",
            "watermark=ACME",
            "Remove watermark",
        )
        .with_line(0)
        .with_tensor("blk.0.weight");

        let report = ScanReport::build(
            "models",
            ScanMode::StaticFast,
            15,
            vec![],
            0,
            vec![custom],
            vec![],
        );

        let rendered = render_sarif(&report);
        let v: Value = serde_json::from_str(&rendered).unwrap();
        let rules = v["runs"][0]["tool"]["driver"]["rules"].as_array().unwrap();
        assert_eq!(rules.len(), RULES.len() + 1);
        let added = rules.last().unwrap();
        assert_eq!(added["id"], "ACME-POLICY-042");
        assert_eq!(added["properties"]["security-severity"], "9.5");
        assert_eq!(
            v["runs"][0]["tool"]["driver"]["informationUri"],
            PROJECT_URL
        );

        let res = &v["runs"][0]["results"][0];
        assert_eq!(
            res["locations"][0]["physicalLocation"]["artifactLocation"]["uri"],
            "models/my%20model%20100%25/config.json"
        );
        assert_eq!(
            res["locations"][0]["physicalLocation"]["region"]["startLine"],
            1
        );
        let fp = res["partialFingerprints"]["primaryLocationLineHash"]
            .as_str()
            .unwrap();
        assert_eq!(fp.len(), 64);
        assert_eq!(fp, finding_fingerprint(&report.findings[0]));
    }

    #[test]
    fn sarif_emits_artifacts_inventory_cwe_rule_tags_and_suppressions() {
        let sha = "c".repeat(64);
        let files = vec![
            FileRecord {
                path: r"weights\model 1.safetensors".to_string(),
                format: "safetensors".to_string(),
                size_bytes: 4096,
                sha256: Some(sha.clone()),
                scanned: true,
                note: Some("mmap-scanned".to_string()),
            },
            FileRecord {
                path: "config.json".to_string(),
                format: "hf_config".to_string(),
                size_bytes: 256,
                sha256: None,
                scanned: true,
                note: None,
            },
        ];

        let active = Finding::new(
            "QK-PKL-001",
            "Pickle RCE",
            Severity::Critical,
            Confidence::Deterministic,
            ThreatCategory::ArbitraryCodeExecution,
            "evil.pkl",
            "Calls os.system",
            "os.system('id')",
            "Convert to Safetensors",
        );

        let suppressed = vec![
            SuppressedFinding {
                rule_id: "QK-PT-004".to_string(),
                title: "Legacy Unsafe Pickle".to_string(),
                location: "legacy/model.bin".to_string(),
                reason: "Isolated conversion sandbox".to_string(),
                expires: Some("2027-01-15".to_string()),
            },
            SuppressedFinding {
                rule_id: "ORG-CUSTOM-999".to_string(),
                title: "Waived Custom Rule".to_string(),
                location: "config.json".to_string(),
                reason: "Approved exception".to_string(),
                expires: None,
            },
        ];

        let report = ScanReport::build(
            "demo-model",
            ScanMode::StaticDeep,
            50,
            files,
            10,
            vec![active],
            vec![],
        )
        .with_suppressed_findings(suppressed);

        let rendered = render_sarif(&report);
        let v: Value = serde_json::from_str(&rendered).unwrap();

        // 1. Artifacts inventory with normalized URIs, lengths, and SHA-256 hashes
        let artifacts = v["runs"][0]["artifacts"].as_array().unwrap();
        assert_eq!(artifacts.len(), 2);
        assert_eq!(
            artifacts[0]["location"]["uri"],
            "weights/model%201.safetensors"
        );
        assert_eq!(artifacts[0]["length"], 4096);
        assert_eq!(artifacts[0]["hashes"]["sha-256"], sha);
        assert_eq!(artifacts[1]["location"]["uri"], "config.json");
        assert_eq!(artifacts[1]["length"], 256);
        assert!(artifacts[1].get("hashes").is_none());

        // 2. CWE tags on built-in and custom rules
        let rules = v["runs"][0]["tool"]["driver"]["rules"].as_array().unwrap();
        let pkl_rule = rules.iter().find(|r| r["id"] == "QK-PKL-001").unwrap();
        let pkl_tags = pkl_rule["properties"]["tags"].as_array().unwrap();
        assert!(pkl_tags.iter().any(|t| t == "CWE-502"));
        assert!(pkl_tags.iter().any(|t| t == "CWE-94"));

        let custom_waived_rule = rules.iter().find(|r| r["id"] == "ORG-CUSTOM-999").unwrap();
        assert!(custom_waived_rule["properties"]["tags"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t == "CWE-693"));

        // 3. Active results precede suppressed results; suppressed results carry SARIF suppressions
        let results = v["runs"][0]["results"].as_array().unwrap();
        assert_eq!(results.len(), 3);
        assert_eq!(results[0]["ruleId"], "QK-PKL-001");
        assert!(results[0].get("suppressions").is_none());

        assert_eq!(results[1]["ruleId"], "QK-PT-004");
        let sup1 = &results[1]["suppressions"][0];
        assert_eq!(sup1["kind"], "external");
        assert_eq!(sup1["status"], "accepted");
        assert_eq!(
            sup1["justification"],
            "Isolated conversion sandbox (expires: 2027-01-15)"
        );

        assert_eq!(results[2]["ruleId"], "ORG-CUSTOM-999");
        assert_eq!(
            results[2]["suppressions"][0]["justification"],
            "Approved exception"
        );
    }
}
