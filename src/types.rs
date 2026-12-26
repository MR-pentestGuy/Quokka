//! Core data structures, risk scoring, verdict classification, and scan configuration.
//!
//! Every scanner, forensics engine, remote inspector, and dynamic probe emits [`Finding`]
//! values that are aggregated into a [`ScanReport`]. Risk scoring weights each finding by
//! both its [`Severity`] and its [`Confidence`] methodology so deterministic exploit proofs
//! carry higher authority than statistical weight-space outliers.

use crate::io_util::{SUSPECTED_TRIGGERS_META_KEY, SUSPECTED_TRIGGERS_SEP};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Semantic version of Quokka pulled directly from `Cargo.toml` at compile time.
pub const QUOKKA_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Minimum aggregate risk score that elevates a scan to [`Verdict::Malicious`] even without a
/// single deterministic [`Severity::Critical`] finding.
pub const VERDICT_MALICIOUS_SCORE: u32 = 65;

/// Minimum aggregate risk score that elevates a scan to [`Verdict::Suspicious`].
pub const VERDICT_SUSPICIOUS_SCORE: u32 = 25;

/// Minimum aggregate risk score that elevates a scan to [`Verdict::LowRisk`].
pub const VERDICT_LOW_RISK_SCORE: u32 = 8;

/// Severity level of a detected security finding, ordered from lowest (`Info`) to highest (`Critical`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Severity {
    /// Informational observation with zero risk-score weight.
    Info,
    /// Minor hygiene issue or legacy format warning.
    Low,
    /// Moderate risk or statistical anomaly requiring review.
    Medium,
    /// Serious security issue, backdoor indicator, or high-risk gadget.
    High,
    /// Severe, directly exploitable vulnerability, RCE payload, or confirmed backdoor.
    Critical,
}

impl Severity {
    /// Returns the canonical uppercase string label (e.g. `"CRITICAL"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Severity::Critical => "CRITICAL",
            Severity::High => "HIGH",
            Severity::Medium => "MEDIUM",
            Severity::Low => "LOW",
            Severity::Info => "INFO",
        }
    }

    /// Maps severity to the corresponding SARIF v2.1.0 result level (`error`, `warning`, `note`).
    pub fn sarif_level(&self) -> &'static str {
        match self {
            Severity::Critical | Severity::High => "error",
            Severity::Medium => "warning",
            Severity::Low | Severity::Info => "note",
        }
    }

    /// Maps severity to GitHub Code Scanning's `security-severity` CVSS-style score (`0.0`–`10.0`).
    pub fn sarif_security_score(&self) -> &'static str {
        match self {
            Severity::Critical => "9.5",
            Severity::High => "7.8",
            Severity::Medium => "5.3",
            Severity::Low => "2.5",
            Severity::Info => "0.0",
        }
    }

    /// Base point contribution toward the 0–100 [`ScanReport::risk_score`] before confidence scaling.
    pub fn weight(&self) -> u32 {
        match self {
            Severity::Critical => 40,
            Severity::High => 22,
            Severity::Medium => 10,
            Severity::Low => 3,
            Severity::Info => 0,
        }
    }
}

/// Confidence & detection methodology classification.
///
/// Explicitly separates concrete structural/code exploit proofs from heuristic patterns
/// and statistical weight-space outliers so analysts can prioritize triage accurately.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Confidence {
    /// Concrete structural, opcode, AST, or binary exploit evidence.
    Deterministic,
    /// Strong pattern or behavioral indicator warranting security review.
    Heuristic,
    /// Weight-space, spectral, quantization, or steganography statistical outlier.
    Statistical,
}

impl Confidence {
    /// Returns the canonical uppercase string label (e.g. `"DETERMINISTIC"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Confidence::Deterministic => "DETERMINISTIC",
            Confidence::Heuristic => "HEURISTIC",
            Confidence::Statistical => "STATISTICAL",
        }
    }

    /// Scaling multiplier applied to [`Severity::weight`] when calculating [`ScanReport::risk_score`].
    pub fn multiplier(&self) -> f64 {
        match self {
            Confidence::Deterministic => 1.0,
            Confidence::Heuristic => 0.75,
            Confidence::Statistical => 0.55,
        }
    }
}

/// High-level threat taxonomy for open-weight AI models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThreatCategory {
    /// Arbitrary OS command, Python, bytecode, or native library execution upon load.
    ArbitraryCodeExecution,
    /// Archive shadowing, cross-repo code hijacking, legacy formats, or policy violations.
    SupplyChainExploit,
    /// Server-side template injection (e.g. Jinja2 / Go template sandbox escapes).
    TemplateInjection,
    /// Directory traversal or absolute path references escaping the model directory.
    PathTraversal,
    /// Hidden binary or text payloads encoded into floating-point tensor mantissa LSBs.
    Steganography,
    /// Unexpected executable, script, or archive bytes appended or hidden in slack space.
    PolyglotPayload,
    /// Static tokenizer, weight, LoRA, quantization, or diff indicator of a neural backdoor.
    BackdoorIndicator,
    /// Cross-layer distribution anomaly (e.g. ROME/MEMIT surgical weight editing).
    WeightAnomaly,
    /// Hidden prompt overrides, conditional template triggers, or stealth Unicode smuggling.
    PromptInjection,
    /// Outbound data exfiltration or local credential/secret harvesting in custom code.
    CredentialExposure,
    /// Malformed headers, overlapping tensor ranges, NaN/Inf weights, or zip bombs.
    IntegrityViolation,
    /// Dynamically observed sleeper/backdoor activation during live endpoint probing.
    BehavioralBackdoor,
}

impl ThreatCategory {
    /// Returns a human-readable category label for terminal, HTML, and Markdown reports.
    pub fn label(&self) -> &'static str {
        match self {
            ThreatCategory::ArbitraryCodeExecution => "Arbitrary Code Execution",
            ThreatCategory::SupplyChainExploit => "Supply Chain Exploit",
            ThreatCategory::TemplateInjection => "Template Injection (SSTI)",
            ThreatCategory::PathTraversal => "Path Traversal",
            ThreatCategory::Steganography => "Weight Steganography",
            ThreatCategory::PolyglotPayload => "Polyglot / Embedded Payload",
            ThreatCategory::BackdoorIndicator => "Backdoor Indicator",
            ThreatCategory::WeightAnomaly => "Weight-Space Anomaly",
            ThreatCategory::PromptInjection => "Hidden Prompt Injection",
            ThreatCategory::CredentialExposure => "Secret / Exfiltration",
            ThreatCategory::IntegrityViolation => "Archive / Format Integrity",
            ThreatCategory::BehavioralBackdoor => "Behavioral Sleeper Backdoor",
        }
    }
}

/// A single actionable security or forensics finding produced by a scanner, diff, or probe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Finding {
    /// Stable Quokka rule identifier (e.g. `"QK-PKL-001"` or a custom `.quokka.toml` rule ID).
    pub rule_id: String,
    /// Concise human-readable title summarizing the detected issue.
    pub title: String,
    /// Impact severity of this finding.
    pub severity: Severity,
    /// Detection methodology / confidence classification.
    pub confidence: Confidence,
    /// High-level threat taxonomy bucket.
    pub category: ThreatCategory,
    /// File path, archive member (`archive.pt::data.pkl`), remote URL, or probe descriptor.
    pub location: String,
    /// Optional 1-indexed line number for source code, JSON, YAML, or template findings.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<usize>,
    /// Optional byte offset within the inspected file or stream.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub byte_offset: Option<u64>,
    /// Optional tensor name associated with weight-space or diff findings.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensor_name: Option<String>,
    /// Detailed explanation of why the pattern or anomaly poses a security risk.
    pub description: String,
    /// Concrete forensic snippet, matched expression, opcode trace, or statistical metric.
    pub evidence: String,
    /// Actionable remediation guidance for model consumers or publishers.
    pub remediation: String,
    /// Extensible key-value metadata (e.g., `suspected_triggers` bridged to `quokka probe`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
}

impl Finding {
    /// Constructs a new [`Finding`] with optional location metadata initialized to `None`/empty.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rule_id: impl Into<String>,
        title: impl Into<String>,
        severity: Severity,
        confidence: Confidence,
        category: ThreatCategory,
        location: impl Into<String>,
        description: impl Into<String>,
        evidence: impl Into<String>,
        remediation: impl Into<String>,
    ) -> Self {
        Self {
            rule_id: rule_id.into(),
            title: title.into(),
            severity,
            confidence,
            category,
            location: location.into(),
            line: None,
            byte_offset: None,
            tensor_name: None,
            description: description.into(),
            evidence: evidence.into(),
            remediation: remediation.into(),
            metadata: BTreeMap::new(),
        }
    }

    /// Attaches a 1-indexed source line number to this finding.
    pub fn with_line(mut self, line: usize) -> Self {
        self.line = Some(line);
        self
    }

    /// Attaches a file or stream byte offset to this finding.
    pub fn with_offset(mut self, offset: u64) -> Self {
        self.byte_offset = Some(offset);
        self
    }

    /// Attaches the affected tensor identifier to this finding.
    pub fn with_tensor(mut self, tensor: impl Into<String>) -> Self {
        self.tensor_name = Some(tensor.into());
        self
    }

    /// Inserts an arbitrary key-value metadata pair onto this finding.
    pub fn with_meta(mut self, key: impl Into<String>, val: impl Into<String>) -> Self {
        self.metadata.insert(key.into(), val.into());
        self
    }
}

/// Overall top-level security verdict for a [`ScanReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Verdict {
    /// No meaningful risk indicators were detected.
    Safe,
    /// Only minor or low-severity observations were detected.
    LowRisk,
    /// Significant heuristic, statistical, or high-severity indicators warrant manual review.
    Suspicious,
    /// Confirmed critical exploit, RCE payload, or high-confidence backdoor detected.
    Malicious,
}

impl Verdict {
    /// Returns the human-readable uppercase verdict label (e.g. `"LOW RISK"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Verdict::Safe => "SAFE",
            Verdict::LowRisk => "LOW RISK",
            Verdict::Suspicious => "SUSPICIOUS",
            Verdict::Malicious => "MALICIOUS",
        }
    }

    /// Returns the default CLI process exit code (`0` safe/low, `1` suspicious, `2` malicious).
    pub fn exit_code(&self) -> i32 {
        match self {
            Verdict::Safe | Verdict::LowRisk => 0,
            Verdict::Suspicious => 1,
            Verdict::Malicious => 2,
        }
    }
}

/// Static scan depth controlling whether weight-space forensics are executed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ScanDepth {
    /// Fast triage: headers, archives, Pickle VM, configs, templates, and Python code only.
    Fast,
    /// Deep inspection: fast triage plus mmap weight, stego, LoRA, quant, and trigger forensics.
    Deep,
}

/// Execution mode recorded on a [`ScanReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ScanMode {
    /// Local static triage (`quokka scan --depth fast`).
    StaticFast,
    /// Local static + weight forensics (`quokka scan --depth deep`).
    StaticDeep,
    /// Remote Hugging Face Hub inspection via HTTP Range requests (`hf://...`).
    RemoteZeroDownload,
    /// Local Ollama OCI manifest, template, and blob inspection (`ollama://...`).
    OllamaLocal,
    /// Multi-format or cross-format base-model surgical diff (`quokka diff`).
    WeightDiff,
    /// Live behavioral, tool-call, and logprob probing (`quokka probe`).
    DynamicProbe,
}

impl ScanMode {
    /// Returns a descriptive human-readable label for report headers.
    pub fn label(&self) -> &'static str {
        match self {
            ScanMode::StaticFast => "Static Zero-Exec (Fast Triage)",
            ScanMode::StaticDeep => "Static Zero-Exec (Deep Weight Forensics)",
            ScanMode::RemoteZeroDownload => "Remote Zero-Download (HF Range Inspection)",
            ScanMode::OllamaLocal => "Ollama Local Manifest & Blob Audit",
            ScanMode::WeightDiff => "Base-Model Weight Diff Forensics",
            ScanMode::DynamicProbe => "Dynamic Behavioral & Sleeper Probe",
        }
    }
}

/// Inventory entry describing one inspected (or skipped) artifact in a [`ScanReport`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileRecord {
    /// Relative or display path of the artifact.
    pub path: String,
    /// Detected artifact format label (e.g. `"safetensors"`, `"gguf"`, `"pytorch_zip"`).
    pub format: String,
    /// Artifact size in bytes.
    pub size_bytes: u64,
    /// Optional lowercase hex SHA-256 digest (omitted when `--no-hash` or remote-only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Whether the artifact's contents were actively scanned.
    pub scanned: bool,
    /// Optional contextual note (e.g. `"range-fetched 2.0 MiB"` or skip rationale).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Summary distribution statistics computed for a single tensor during deep weight forensics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorStats {
    /// Fully-qualified tensor name inside the checkpoint.
    pub name: String,
    /// Tensor element data type label (e.g. `"F16"`, `"BF16"`, `"F32"`).
    pub dtype: String,
    /// Tensor dimensions in logical order (`[rows, cols, ...]`).
    pub shape: Vec<usize>,
    /// Total scalar element count across the tensor.
    pub num_elements: usize,
    /// Absolute byte offset of the tensor payload inside its container file.
    pub byte_offset: u64,
    /// Total byte length of the tensor payload.
    pub byte_len: u64,
    /// Arithmetic mean of finite sampled elements.
    pub mean: f64,
    /// Standard deviation of finite sampled elements.
    pub std_dev: f64,
    /// Estimated Frobenius / L2 norm of the tensor.
    pub l2_norm: f64,
    /// Maximum absolute finite weight value observed in the sample.
    pub max_abs: f64,
    /// Fisher excess kurtosis (`E[(x-mu)^4] / sigma^4 - 3`) measuring heavy-tailedness.
    pub excess_kurtosis: f64,
    /// Number of `NaN` values encountered in the sample.
    pub nan_count: usize,
    /// Number of `+/-Inf` values encountered in the sample.
    pub inf_count: usize,
    /// Fraction of finite sampled elements equal to exact zero.
    pub zero_ratio: f64,
    /// Shannon entropy (bits/byte, 0..=8) of the tensor's lowest-order mantissa byte plane.
    pub lsb_entropy: f64,
    /// Ratio of max row L2 norm to median row L2 norm for 2D matrices (detects localized trigger neurons).
    #[serde(default)]
    pub row_norm_spike_ratio: f64,
}

/// Breakdown of finding counts grouped by [`Severity`] and [`Confidence`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SeveritySummary {
    /// Count of [`Severity::Critical`] findings.
    pub critical: usize,
    /// Count of [`Severity::High`] findings.
    pub high: usize,
    /// Count of [`Severity::Medium`] findings.
    pub medium: usize,
    /// Count of [`Severity::Low`] findings.
    pub low: usize,
    /// Count of [`Severity::Info`] findings.
    pub info: usize,
    /// Count of [`Confidence::Deterministic`] findings.
    pub deterministic: usize,
    /// Count of [`Confidence::Heuristic`] findings.
    pub heuristic: usize,
    /// Count of [`Confidence::Statistical`] findings.
    pub statistical: usize,
}

/// Record of a finding waived by an active `.quokka.toml` policy rule or time-bound waiver.
///
/// Emitted in SARIF `suppressions` and CycloneDX VEX `analysis` entries for audit transparency.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuppressedFinding {
    /// Stable Quokka rule identifier that was waived.
    pub rule_id: String,
    /// Finding title for audit logs and VEX reporting.
    pub title: String,
    /// Artifact location of the suppressed finding.
    pub location: String,
    /// Human-readable justification for why the finding was waived.
    pub reason: String,
    /// Optional ISO-8601 expiration date (`YYYY-MM-DD`) attached to the waiver.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires: Option<String>,
}

/// Optional quantization configuration extracted from `config.json` (`quantization` for MLX,
/// `quantization_config` for GPTQ/AWQ/FP8) to disambiguate packed tensor layouts.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QuantConfigHint {
    /// Quantization method label when declared (e.g. `"mlx"`, `"gptq"`, `"awq"`, `"fp8"`).
    pub method: Option<String>,
    /// Bit width per quantized weight (e.g. `2`, `4`, `8`).
    pub bits: Option<u32>,
    /// Number of scalar weights sharing a single quantization scale/bias group (e.g. `32`, `64`, `128`).
    pub group_size: Option<usize>,
}

/// Complete structured security and forensics report emitted by all Quokka scan/diff/probe modes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanReport {
    /// Tool identifier (`"Quokka"`).
    pub tool: String,
    /// Tool version string.
    pub version: String,
    /// UTC timestamp when the report was finalized.
    pub timestamp: DateTime<Utc>,
    /// Target path, `hf://...` URI, `ollama://...` URI, or inference endpoint URL.
    pub target: String,
    /// Execution mode that produced this report.
    pub mode: ScanMode,
    /// Total elapsed wall-clock duration in milliseconds.
    pub duration_ms: u64,
    /// Overall security verdict computed from finding severities, confidences, and risk score.
    pub verdict: Verdict,
    /// Normalized aggregate risk score in `0..=100`.
    pub risk_score: u32,
    /// Per-severity and per-confidence finding tallies.
    pub summary: SeveritySummary,
    /// Inventory of inspected model artifacts and metadata files.
    pub files: Vec<FileRecord>,
    /// Total tensors analyzed (or completed differential probes in [`ScanMode::DynamicProbe`]).
    pub tensors_analyzed: usize,
    /// Deterministically sorted list of security and forensics findings.
    pub findings: Vec<Finding>,
    /// Candidate backdoor trigger keywords/tokens surfaced by static template, tokenizer, or weight forensics.
    ///
    /// Can be passed directly to `quokka probe --from-scan <report.json>` for behavioral confirmation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub suspected_triggers: Vec<String>,
    /// Supplemental execution notes (e.g. bandwidth saved, policy loaded, base diff status).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// Optional upstream base model reference when scanned with `--base` or `quokka diff` (used for CycloneDX pedigree).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model: Option<String>,
    /// Optional model-card parameters (architecture, quantization, tensor dtypes, parameter count) for CycloneDX ML-BOM.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub model_metadata: BTreeMap<String, String>,
    /// Audit trail of findings suppressed by `.quokka.toml` `ignore_rules` or `[[waivers]]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub suppressed_findings: Vec<SuppressedFinding>,
}

impl ScanReport {
    /// Finalizes a [`ScanReport`] by sorting findings, aggregating summary tallies, computing
    /// the weighted risk score and [`Verdict`], and deduplicating `suspected_triggers`.
    pub fn build(
        target: impl Into<String>,
        mode: ScanMode,
        duration_ms: u64,
        files: Vec<FileRecord>,
        tensors_analyzed: usize,
        mut findings: Vec<Finding>,
        notes: Vec<String>,
    ) -> Self {
        // Sort findings highest severity first, then deterministic evidence first, then rule/location.
        findings.sort_by(|a, b| {
            b.severity
                .cmp(&a.severity)
                .then_with(|| {
                    let ca = matches!(a.confidence, Confidence::Deterministic);
                    let cb = matches!(b.confidence, Confidence::Deterministic);
                    cb.cmp(&ca)
                })
                .then_with(|| a.rule_id.cmp(&b.rule_id))
                .then_with(|| a.location.cmp(&b.location))
        });

        let mut summary = SeveritySummary::default();
        let mut raw_score: f64 = 0.0;
        let mut has_det_critical = false;
        let mut has_det_high = false;

        for f in &findings {
            match f.severity {
                Severity::Critical => summary.critical += 1,
                Severity::High => summary.high += 1,
                Severity::Medium => summary.medium += 1,
                Severity::Low => summary.low += 1,
                Severity::Info => summary.info += 1,
            }
            match f.confidence {
                Confidence::Deterministic => summary.deterministic += 1,
                Confidence::Heuristic => summary.heuristic += 1,
                Confidence::Statistical => summary.statistical += 1,
            }
            if f.severity == Severity::Critical && f.confidence == Confidence::Deterministic {
                has_det_critical = true;
            }
            if f.severity == Severity::High && f.confidence == Confidence::Deterministic {
                has_det_high = true;
            }
            raw_score += (f.severity.weight() as f64) * f.confidence.multiplier();
        }

        let risk_score = (raw_score.round() as u32).min(100);
        let verdict =
            if has_det_critical || risk_score >= VERDICT_MALICIOUS_SCORE || summary.critical >= 2 {
                Verdict::Malicious
            } else if has_det_high
                || summary.critical >= 1
                || summary.high >= 1
                || risk_score >= VERDICT_SUSPICIOUS_SCORE
            {
                Verdict::Suspicious
            } else if summary.medium >= 1 || risk_score >= VERDICT_LOW_RISK_SCORE {
                Verdict::LowRisk
            } else {
                Verdict::Safe
            };

        // Aggregate unique candidate backdoor trigger strings surfaced across all findings.
        let mut suspected_triggers: Vec<String> = Vec::new();
        let mut seen_triggers = std::collections::HashSet::new();
        for f in &findings {
            if let Some(raw) = f.metadata.get(SUSPECTED_TRIGGERS_META_KEY) {
                for item in raw.split(SUSPECTED_TRIGGERS_SEP) {
                    let t = item.trim();
                    if !t.is_empty() && t.len() <= 128 && seen_triggers.insert(t.to_string()) {
                        suspected_triggers.push(t.to_string());
                    }
                }
            }
        }

        Self {
            tool: "Quokka".to_string(),
            version: QUOKKA_VERSION.to_string(),
            timestamp: Utc::now(),
            target: target.into(),
            mode,
            duration_ms,
            verdict,
            risk_score,
            summary,
            files,
            tensors_analyzed,
            findings,
            suspected_triggers,
            notes,
            base_model: None,
            model_metadata: BTreeMap::new(),
            suppressed_findings: Vec::new(),
        }
    }

    /// Attaches an upstream base-model provenance identifier for CycloneDX pedigree output.
    pub fn with_base_model(mut self, base: Option<String>) -> Self {
        self.base_model = base;
        self
    }

    /// Attaches model-card key-value metadata for CycloneDX ML-BOM output.
    pub fn with_model_metadata(mut self, meta: BTreeMap<String, String>) -> Self {
        self.model_metadata = meta;
        self
    }

    /// Attaches the audit trail of policy-suppressed findings for SARIF and CycloneDX VEX output.
    pub fn with_suppressed_findings(mut self, suppressed: Vec<SuppressedFinding>) -> Self {
        self.suppressed_findings = suppressed;
        self
    }
}

/// Configuration options controlling local, Ollama, remote, and diff scans.
#[derive(Debug, Clone)]
pub struct ScanConfig {
    /// Static inspection depth (`Fast` triage vs `Deep` weight forensics).
    pub depth: ScanDepth,
    /// Whether to compute SHA-256 digests for local artifacts.
    pub compute_hashes: bool,
    /// Maximum raw bytes sampled per tensor during deep weight forensics.
    pub max_tensor_sample_bytes: usize,
    /// Optional Hugging Face Bearer token for gated/private repositories (`HF_TOKEN`).
    pub hf_token: Option<String>,
    /// Maximum Range bytes fetched per remote header/tail sample.
    pub remote_sample_bytes: usize,
    /// Opt-in remote selective Range fetch for LoRA adapters & embedding matrices (`--remote-deep`).
    pub remote_deep: bool,
    /// Total byte budget cap for `--remote-deep` selective Range downloads.
    pub remote_deep_max_bytes: usize,
    /// Optional trusted base model path for surgical diffing during `quokka scan --base`.
    pub base_model: Option<String>,
    /// Optional explicit `.quokka.toml` policy file path.
    pub policy_path: Option<String>,
    /// Explicitly allow loading `.quokka.toml`/`.quokkaignore` discovered inside the scanned model directory.
    ///
    /// Defaults to `false` so an untrusted model repository cannot bundle its own ignore rules
    /// to suppress security findings. Pass `--trust-local-config` to opt in.
    pub trust_local_config: bool,
    /// Follow legitimate in-scope symlinks (such as Hugging Face Hub cache snapshot -> `blobs/`
    /// links) while flagging symlinks that escape the repository root or target sensitive OS paths.
    pub follow_symlinks: bool,
    /// Suppresses secondary progress output when running programmatically or in TUI/bench mode.
    pub quiet: bool,
}

impl Default for ScanConfig {
    fn default() -> Self {
        Self {
            depth: ScanDepth::Deep,
            compute_hashes: true,
            max_tensor_sample_bytes: 16 * 1024 * 1024, // 16 MiB streaming sample per tensor
            hf_token: std::env::var("HF_TOKEN").ok(),
            remote_sample_bytes: 2 * 1024 * 1024, // 2 MiB Range fetch for remote headers/tails
            remote_deep: false,
            remote_deep_max_bytes: 64 * 1024 * 1024, // 64 MiB selective remote deep cap
            base_model: None,
            policy_path: None,
            trust_local_config: false,
            follow_symlinks: true,
            quiet: false,
        }
    }
}
