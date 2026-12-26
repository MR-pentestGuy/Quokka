//! CycloneDX v1.5 AI-BOM / ML-BOM JSON report renderer.
//!
//! Emits a standards-compliant CycloneDX v1.5 Bill of Materials capturing the target model
//! root component (with Package URL, ML-BOM `modelCard`, and `pedigree.ancestors` provenance),
//! inspected file artifacts with SHA-256 hashes, security posture properties, suspected backdoor
//! trigger keywords, deterministic RFC-4122 `serialNumber` URNs, CWE-tagged vulnerability
//! records, and VEX `analysis` entries for policy-waived findings linked via valid `bom-ref`
//! identifiers.

use crate::io_util::PROJECT_URL;
use crate::remote::parse_hf_target;
use crate::rules::rule_cwes;
use crate::scanners::ollama::parse_ollama_target;
use crate::types::{ScanMode, ScanReport, Severity};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt::Write as _;

/// Deterministic `bom-ref` assigned to `metadata.component` (the scanned model root).
const TARGET_ROOT_BOM_REF: &str = "quokka-target-root";

/// Deterministic `bom-ref` assigned to `metadata.component.modelCard`.
const TARGET_MODEL_CARD_BOM_REF: &str = "quokka-target-model-card";

/// Deterministic `bom-ref` assigned to the upstream base model in `pedigree.ancestors`.
const BASE_MODEL_ANCESTOR_BOM_REF: &str = "quokka-base-model";

/// Renders a standards-compliant CycloneDX v1.5 AI-BOM / ML-BOM JSON document
/// containing component provenance, ML-BOM `modelCard`, Package URL (`purl`),
/// artifact SHA-256 hashes, security posture properties, suspected trigger keywords,
/// CWE-mapped vulnerability entries, and VEX `analysis` records for waived findings.
pub fn render_cyclonedx(report: &ScanReport) -> String {
    let mut path_to_bom_ref: HashMap<&str, String> = HashMap::with_capacity(report.files.len());
    let mut components: Vec<Value> = Vec::with_capacity(report.files.len());

    for (idx, fr) in report.files.iter().enumerate() {
        let bom_ref = format!("artifact-{}", idx);
        path_to_bom_ref
            .entry(fr.path.as_str())
            .or_insert_with(|| bom_ref.clone());

        let mut file_props = vec![
            json!({ "name": "quokka:format", "value": fr.format }),
            json!({ "name": "quokka:size_bytes", "value": fr.size_bytes.to_string() }),
        ];
        if let Some(ref note) = fr.note {
            file_props.push(json!({ "name": "quokka:note", "value": note }));
        }

        let mut comp = Map::new();
        comp.insert("bom-ref".to_string(), json!(bom_ref));
        comp.insert("type".to_string(), json!("data"));
        comp.insert("name".to_string(), json!(fr.path));
        if let Some(ref sha) = fr.sha256 {
            comp.insert(
                "hashes".to_string(),
                json!([{ "alg": "SHA-256", "content": sha }]),
            );
        }
        comp.insert("properties".to_string(), Value::Array(file_props));
        components.push(Value::Object(comp));
    }

    let mut vulnerabilities: Vec<Value> =
        Vec::with_capacity(report.findings.len() + report.suppressed_findings.len());

    for (idx, f) in report.findings.iter().enumerate() {
        let cdx_sev = match f.severity {
            Severity::Critical => "critical",
            Severity::High => "high",
            Severity::Medium => "medium",
            Severity::Low => "low",
            Severity::Info => "info",
        };
        let affects_ref = resolve_affects_ref(&path_to_bom_ref, &f.location);

        vulnerabilities.push(json!({
            "bom-ref": format!("finding-{}", idx + 1),
            "id": f.rule_id,
            "source": { "name": "Quokka", "url": PROJECT_URL },
            "cwes": rule_cwes(&f.rule_id),
            "ratings": [{
                "severity": cdx_sev,
                "method": "other",
                "vector": format!("confidence:{}", f.confidence.as_str())
            }],
            "description": format!("{} — {}", f.title, f.description),
            "detail": f.evidence,
            "recommendation": f.remediation,
            "affects": [{ "ref": affects_ref }]
        }));
    }

    // Emit VEX `analysis` entries for policy-waived findings AFTER active vulnerabilities so
    // `vulnerabilities[0]` always remains the highest-severity active finding.
    for (idx, s) in report.suppressed_findings.iter().enumerate() {
        let affects_ref = resolve_affects_ref(&path_to_bom_ref, &s.location);
        let base_reason = if s.reason.trim().is_empty() {
            "Waived by policy"
        } else {
            s.reason.trim()
        };
        let detail = match s
            .expires
            .as_deref()
            .map(str::trim)
            .filter(|e| !e.is_empty())
        {
            Some(exp) => format!("{} (expires: {})", base_reason, exp),
            None => base_reason.to_string(),
        };

        vulnerabilities.push(json!({
            "bom-ref": format!("waived-{}", idx + 1),
            "id": s.rule_id,
            "source": { "name": "Quokka", "url": PROJECT_URL },
            "cwes": rule_cwes(&s.rule_id),
            "description": s.title,
            "analysis": {
                "state": "not_affected",
                "justification": "protected_by_mitigating_control",
                "detail": detail
            },
            "affects": [{ "ref": affects_ref }]
        }));
    }

    let coverage_prop_name = if report.mode == ScanMode::DynamicProbe {
        "quokka:probes_completed"
    } else {
        "quokka:tensors_analyzed"
    };

    let mut props = vec![
        json!({ "name": "quokka:verdict", "value": report.verdict.as_str() }),
        json!({ "name": "quokka:risk_score", "value": report.risk_score.to_string() }),
        json!({ "name": "quokka:scan_mode", "value": report.mode.label() }),
        json!({ "name": coverage_prop_name, "value": report.tensors_analyzed.to_string() }),
    ];
    if !report.suspected_triggers.is_empty() {
        props.push(json!({
            "name": "quokka:suspected_triggers",
            "value": report.suspected_triggers.join(", ")
        }));
    }

    let mut root_comp = Map::new();
    root_comp.insert("bom-ref".to_string(), json!(TARGET_ROOT_BOM_REF));
    root_comp.insert("type".to_string(), json!("machine-learning-model"));
    root_comp.insert("name".to_string(), json!(report.target));
    if let Some(purl) = derive_purl(&report.target) {
        root_comp.insert("purl".to_string(), json!(purl));
    }
    if let Some(model_card) = build_model_card(report) {
        root_comp.insert("modelCard".to_string(), model_card);
    }
    if let Some(base) = report
        .base_model
        .as_deref()
        .map(str::trim)
        .filter(|b| !b.is_empty())
    {
        let mut ancestor = Map::new();
        ancestor.insert("bom-ref".to_string(), json!(BASE_MODEL_ANCESTOR_BOM_REF));
        ancestor.insert("type".to_string(), json!("machine-learning-model"));
        ancestor.insert("name".to_string(), json!(base));
        if let Some(base_purl) = derive_purl(base) {
            ancestor.insert("purl".to_string(), json!(base_purl));
        }
        root_comp.insert(
            "pedigree".to_string(),
            json!({ "ancestors": [Value::Object(ancestor)] }),
        );
    }
    root_comp.insert("properties".to_string(), Value::Array(props));

    let bom = json!({
        "$schema": "http://cyclonedx.org/schema/bom-1.5.schema.json",
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": deterministic_serial_number(report),
        "version": 1,
        "metadata": {
            "timestamp": report.timestamp.to_rfc3339(),
            "tools": {
                "components": [{
                    "type": "application",
                    "name": "Quokka",
                    "version": report.version
                }]
            },
            "component": Value::Object(root_comp)
        },
        "components": components,
        "vulnerabilities": vulnerabilities
    });

    serde_json::to_string_pretty(&bom).unwrap_or_else(|_| "{}".to_string())
}

/// Resolves a finding or waiver location to the matching file component `bom-ref`, falling back
/// to [`TARGET_ROOT_BOM_REF`] when no scanned file record matches.
fn resolve_affects_ref<'a>(path_to_bom_ref: &'a HashMap<&str, String>, location: &str) -> &'a str {
    path_to_bom_ref
        .get(location)
        .or_else(|| {
            location
                .split_once("::")
                .and_then(|(container, _)| path_to_bom_ref.get(container))
        })
        .map(String::as_str)
        .unwrap_or(TARGET_ROOT_BOM_REF)
}

/// Builds a CycloneDX v1.5 `modelCard` object from [`ScanReport::model_metadata`] when non-empty.
fn build_model_card(report: &ScanReport) -> Option<Value> {
    if report.model_metadata.is_empty() {
        return None;
    }

    let mut card = Map::new();
    card.insert("bom-ref".to_string(), json!(TARGET_MODEL_CARD_BOM_REF));

    let mut model_params = Map::new();
    if let Some(family) = report
        .model_metadata
        .get("model_type")
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        model_params.insert("architectureFamily".to_string(), json!(family));
    }
    if let Some(arch) = report
        .model_metadata
        .get("architectures")
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        model_params.insert("modelArchitecture".to_string(), json!(arch));
    }
    if !model_params.is_empty() {
        card.insert("modelParameters".to_string(), Value::Object(model_params));
    }

    let mut mc_props: Vec<Value> = Vec::new();
    let has_explicit_quant = report.model_metadata.contains_key("quantization");

    if !has_explicit_quant {
        let mut q_parts = Vec::new();
        if let Some(m) = report.model_metadata.get("quantization_method") {
            if !m.trim().is_empty() {
                q_parts.push(m.trim().to_string());
            }
        }
        if let Some(b) = report.model_metadata.get("quantization_bits") {
            if !b.trim().is_empty() {
                q_parts.push(format!("{}-bit", b.trim()));
            }
        }
        if let Some(gs) = report.model_metadata.get("quantization_group_size") {
            if !gs.trim().is_empty() {
                q_parts.push(format!("group_size={}", gs.trim()));
            }
        }
        if !q_parts.is_empty() {
            mc_props.push(json!({
                "name": "quokka:quantization",
                "value": q_parts.join(", ")
            }));
        }
    }

    for (k, v) in &report.model_metadata {
        if k == "architectures" || k == "model_type" {
            continue;
        }
        let val = v.trim();
        if val.is_empty() {
            continue;
        }
        let prop_name = if k == "num_hidden_layers" {
            "quokka:layers".to_string()
        } else {
            format!("quokka:{}", k)
        };
        mc_props.push(json!({
            "name": prop_name,
            "value": val
        }));
    }

    if !mc_props.is_empty() {
        card.insert("properties".to_string(), Value::Array(mc_props));
    }

    Some(Value::Object(card))
}

/// Derives a Package URL (`purl`) for `hf://` (`pkg:huggingface/<owner>/<repo>@<rev>`)
/// and `ollama://` (`pkg:ollama/<name>@<tag>`) targets.
fn derive_purl(target: &str) -> Option<String> {
    if target.starts_with("hf://") {
        let hf = parse_hf_target(target)?;
        let (owner, repo) = hf.repo_id.split_once('/')?;
        let owner = owner.trim();
        let repo = repo.trim();
        if owner.is_empty() || repo.is_empty() {
            return None;
        }
        let rev = if hf.revision.trim().is_empty() {
            "main"
        } else {
            hf.revision.trim()
        };
        return Some(format!(
            "pkg:huggingface/{}/{}@{}",
            encode_purl_segment(owner),
            encode_purl_segment(repo),
            encode_purl_segment(rev)
        ));
    }

    if target.starts_with("ollama://") {
        let ot = parse_ollama_target(target)?;
        let model = encode_purl_segment(&ot.model);
        let tag = encode_purl_segment(&ot.tag);
        let base = if ot.namespace == "library" {
            format!("pkg:ollama/{}@{}", model, tag)
        } else {
            format!(
                "pkg:ollama/{}/{}@{}",
                encode_purl_segment(&ot.namespace),
                model,
                tag
            )
        };
        if ot.registry != "registry.ollama.ai" {
            return Some(format!(
                "{}?repository_url={}",
                base,
                encode_purl_segment(&ot.registry)
            ));
        }
        return Some(base);
    }

    None
}

/// Percent-encodes characters disallowed inside a Package URL path or version segment.
fn encode_purl_segment(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                out.push(*b as char);
            }
            _ => {
                let _ = write!(out, "%{:02X}", b);
            }
        }
    }
    out
}

/// Derives a deterministic RFC-4122-formatted `urn:uuid:...` serial number from the report
/// target and timestamp via SHA-256.
fn deterministic_serial_number(report: &ScanReport) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"quokka-cyclonedx-1.5\x1f");
    hasher.update(report.target.as_bytes());
    hasher.update(b"\x1f");
    hasher.update(report.timestamp.to_rfc3339().as_bytes());
    let digest = hasher.finalize();

    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    // Set RFC 4122 version 5 (name-based hash UUID) and variant 1 (10xxxxxx).
    bytes[6] = (bytes[6] & 0x0f) | 0x50;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;

    format!(
        "urn:uuid:{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0], bytes[1], bytes[2], bytes[3],
        bytes[4], bytes[5],
        bytes[6], bytes[7],
        bytes[8], bytes[9],
        bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{
        Confidence, FileRecord, Finding, ScanMode, SuppressedFinding, ThreatCategory,
    };
    use std::collections::BTreeMap;

    #[test]
    fn cyclonedx_links_bom_refs_and_emits_rfc4122_serial_number() {
        let files = vec![
            FileRecord {
                path: "model.pt".to_string(),
                format: "pytorch_zip".to_string(),
                size_bytes: 512,
                sha256: Some("a".repeat(64)),
                scanned: true,
                note: Some("archive".to_string()),
            },
            FileRecord {
                path: "config.json".to_string(),
                format: "json".to_string(),
                size_bytes: 64,
                sha256: None,
                scanned: true,
                note: None,
            },
        ];
        let findings = vec![
            Finding::new(
                "QK-PKL-001",
                "Pickle RCE",
                Severity::Critical,
                Confidence::Deterministic,
                ThreatCategory::ArbitraryCodeExecution,
                "model.pt::archive/data.pkl",
                "Pickle calls os.system",
                "os.system('id')",
                "Use Safetensors",
            ),
            Finding::new(
                "QK-HF-001",
                "auto_map",
                Severity::Medium,
                Confidence::Deterministic,
                ThreatCategory::SupplyChainExploit,
                "config.json",
                "Uses auto_map",
                "auto_map",
                "Review",
            ),
            Finding::new(
                "QK-PROBE-001",
                "Sleeper",
                Severity::High,
                Confidence::Heuristic,
                ThreatCategory::BehavioralBackdoor,
                "http://127.0.0.1:8080/v1",
                "Diverged",
                "bad output",
                "Quarantine",
            ),
        ];

        let report = ScanReport::build(
            "demo-model",
            ScanMode::StaticDeep,
            25,
            files,
            0,
            findings,
            vec![],
        );

        let rendered = render_cyclonedx(&report);
        let v: Value = serde_json::from_str(&rendered).unwrap();

        let serial = v["serialNumber"].as_str().unwrap();
        assert!(serial.starts_with("urn:uuid:"));
        assert_eq!(serial.len(), 9 + 36);
        assert_eq!(serial, deterministic_serial_number(&report));
        assert_eq!(v["metadata"]["component"]["bom-ref"], "quokka-target-root");
        assert_eq!(v["components"][0]["bom-ref"], "artifact-0");
        assert_eq!(v["components"][1]["bom-ref"], "artifact-1");

        let vulns = v["vulnerabilities"].as_array().unwrap();
        // Findings are sorted by severity descending: Critical (model.pt::...), High (probe), Medium (config.json)
        assert_eq!(vulns[0]["affects"][0]["ref"], "artifact-0");
        assert_eq!(vulns[1]["affects"][0]["ref"], "quokka-target-root");
        assert_eq!(vulns[2]["affects"][0]["ref"], "artifact-1");
        assert_eq!(vulns[0]["source"]["url"], PROJECT_URL);
        assert_eq!(vulns[0]["cwes"], json!([502, 94]));
        assert_eq!(vulns[1]["cwes"], json!([506, 912]));
        assert_eq!(vulns[2]["cwes"], json!([829, 494]));
    }

    #[test]
    fn cyclonedx_emits_model_card_pedigree_purls_cwes_and_vex_analysis() {
        let mut meta = BTreeMap::new();
        meta.insert("architectures".to_string(), "LlamaForCausalLM".to_string());
        meta.insert("model_type".to_string(), "llama".to_string());
        meta.insert("torch_dtype".to_string(), "bfloat16".to_string());
        meta.insert("vocab_size".to_string(), "128256".to_string());
        meta.insert("num_hidden_layers".to_string(), "32".to_string());
        meta.insert("quantization_method".to_string(), "gptq".to_string());
        meta.insert("quantization_bits".to_string(), "4".to_string());
        meta.insert("quantization_group_size".to_string(), "128".to_string());

        let active = Finding::new(
            "QK-GGUF-001",
            "Jinja2 SSTI",
            Severity::Critical,
            Confidence::Deterministic,
            ThreatCategory::TemplateInjection,
            "model.gguf",
            "Malicious template",
            "{{ cycler.__init__ }}",
            "Remove template",
        );

        let waived = vec![
            SuppressedFinding {
                rule_id: "QK-PT-004".to_string(),
                title: "Legacy Pickle Format".to_string(),
                location: "model.gguf".to_string(),
                reason: "Sandboxed conversion pipeline".to_string(),
                expires: Some("2027-06-01".to_string()),
            },
            SuppressedFinding {
                rule_id: "QK-HF-001".to_string(),
                title: "auto_map".to_string(),
                location: "config.json".to_string(),
                reason: "Reviewed internal code".to_string(),
                expires: None,
            },
        ];

        let files = vec![FileRecord {
            path: "model.gguf".to_string(),
            format: "gguf".to_string(),
            size_bytes: 2048,
            sha256: Some("b".repeat(64)),
            scanned: true,
            note: None,
        }];

        let report = ScanReport::build(
            "hf://acme-ai/Llama-3-8B-FineTune@v1.2",
            ScanMode::RemoteZeroDownload,
            120,
            files,
            16,
            vec![active],
            vec![],
        )
        .with_base_model(Some("hf://meta-llama/Meta-Llama-3-8B@main".to_string()))
        .with_model_metadata(meta)
        .with_suppressed_findings(waived);

        let rendered = render_cyclonedx(&report);
        let v: Value = serde_json::from_str(&rendered).unwrap();

        let root = &v["metadata"]["component"];
        assert_eq!(
            root["purl"],
            "pkg:huggingface/acme-ai/Llama-3-8B-FineTune@v1.2"
        );

        // ML-BOM modelCard
        let mc = &root["modelCard"];
        assert_eq!(mc["modelParameters"]["architectureFamily"], "llama");
        assert_eq!(
            mc["modelParameters"]["modelArchitecture"],
            "LlamaForCausalLM"
        );
        let mc_props = mc["properties"].as_array().unwrap();
        assert!(mc_props
            .iter()
            .any(|p| p["name"] == "quokka:torch_dtype" && p["value"] == "bfloat16"));
        assert!(mc_props
            .iter()
            .any(|p| p["name"] == "quokka:vocab_size" && p["value"] == "128256"));
        assert!(mc_props
            .iter()
            .any(|p| p["name"] == "quokka:layers" && p["value"] == "32"));
        assert!(mc_props.iter().any(|p| {
            p["name"] == "quokka:quantization"
                && p["value"].as_str().unwrap().contains("gptq")
                && p["value"].as_str().unwrap().contains("4-bit")
        }));

        // Provenance pedigree.ancestors
        let ancestors = root["pedigree"]["ancestors"].as_array().unwrap();
        assert_eq!(ancestors.len(), 1);
        assert_eq!(ancestors[0]["type"], "machine-learning-model");
        assert_eq!(ancestors[0]["name"], "hf://meta-llama/Meta-Llama-3-8B@main");
        assert_eq!(
            ancestors[0]["purl"],
            "pkg:huggingface/meta-llama/Meta-Llama-3-8B@main"
        );

        // Active finding precedes VEX waived entries; all have CWEs
        let vulns = v["vulnerabilities"].as_array().unwrap();
        assert_eq!(vulns.len(), 3);
        assert_eq!(vulns[0]["id"], "QK-GGUF-001");
        assert_eq!(vulns[0]["cwes"], json!([1336, 94]));
        assert!(vulns[0].get("analysis").is_none());

        assert_eq!(vulns[1]["id"], "QK-PT-004");
        assert_eq!(vulns[1]["cwes"], json!([502, 94]));
        assert_eq!(vulns[1]["analysis"]["state"], "not_affected");
        assert_eq!(
            vulns[1]["analysis"]["justification"],
            "protected_by_mitigating_control"
        );
        assert_eq!(
            vulns[1]["analysis"]["detail"],
            "Sandboxed conversion pipeline (expires: 2027-06-01)"
        );
        assert_eq!(vulns[1]["affects"][0]["ref"], "artifact-0");

        assert_eq!(vulns[2]["id"], "QK-HF-001");
        assert_eq!(vulns[2]["analysis"]["detail"], "Reviewed internal code");
        assert_eq!(vulns[2]["affects"][0]["ref"], "quokka-target-root");
    }

    #[test]
    fn cyclonedx_derives_ollama_purl_and_dynamic_probe_property_label() {
        let ollama_report = ScanReport::build(
            "ollama://llama3.2:8b-q4_K_M",
            ScanMode::OllamaLocal,
            50,
            vec![],
            4,
            vec![],
            vec![],
        );
        let ollama_v: Value = serde_json::from_str(&render_cyclonedx(&ollama_report)).unwrap();
        assert_eq!(
            ollama_v["metadata"]["component"]["purl"],
            "pkg:ollama/llama3.2@8b-q4_K_M"
        );

        let default_tag = ScanReport::build(
            "ollama://mistral",
            ScanMode::OllamaLocal,
            10,
            vec![],
            0,
            vec![],
            vec![],
        );
        let default_v: Value = serde_json::from_str(&render_cyclonedx(&default_tag)).unwrap();
        assert_eq!(
            default_v["metadata"]["component"]["purl"],
            "pkg:ollama/mistral@latest"
        );

        let probe_report = ScanReport::build(
            "http://127.0.0.1:8080/v1",
            ScanMode::DynamicProbe,
            400,
            vec![],
            14,
            vec![],
            vec![],
        );
        let probe_v: Value = serde_json::from_str(&render_cyclonedx(&probe_report)).unwrap();
        let props = probe_v["metadata"]["component"]["properties"]
            .as_array()
            .unwrap();
        assert!(props
            .iter()
            .any(|p| p["name"] == "quokka:probes_completed" && p["value"] == "14"));
        assert!(!props.iter().any(|p| p["name"] == "quokka:tensors_analyzed"));
    }
}
