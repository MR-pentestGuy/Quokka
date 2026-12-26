//! Built-in catalog of Quokka security, supply-chain, and backdoor forensics detection rules.
//!
//! Each [`RuleDef`] documents a stable `QK-*` identifier used across all scanners,
//! forensics modules, SARIF/CycloneDX reports, policy suppression lists, and the
//! `quokka rules` CLI subcommand.

use crate::types::{Confidence, Severity, ThreatCategory};

/// Static metadata describing one built-in Quokka detection rule.
#[derive(Debug, Clone)]
pub struct RuleDef {
    /// Stable rule identifier (e.g. `"QK-PKL-001"`).
    pub id: &'static str,
    /// Human-readable rule name.
    pub name: &'static str,
    /// Default severity assigned when this rule triggers.
    pub default_severity: Severity,
    /// Default confidence methodology for this rule.
    pub confidence: Confidence,
    /// Threat taxonomy category covered by this rule.
    pub category: ThreatCategory,
    /// Concise one-sentence summary shown in CLI listings and SARIF/CycloneDX reports.
    pub short_description: &'static str,
}

/// Complete registry of all built-in Quokka security and forensics rules.
pub const RULES: &[RuleDef] = &[
    // Pickle & Serialization Exploits
    RuleDef {
        id: "QK-PKL-001",
        name: "Pickle Dangerous RCE Callable",
        default_severity: Severity::Critical,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::ArbitraryCodeExecution,
        short_description: "Pickle bytecode invokes an OS command, shell, eval/exec, or dynamic import callable.",
    },
    RuleDef {
        id: "QK-PKL-002",
        name: "Pickle Suspicious Gadget / Network / Reflection",
        default_severity: Severity::High,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::ArbitraryCodeExecution,
        short_description: "Pickle bytecode references reflection (getattr/attrgetter), networking, or code-loading modules.",
    },
    RuleDef {
        id: "QK-PKL-003",
        name: "Pickle Obfuscated Stack Construction or Extension Opcode",
        default_severity: Severity::High,
        confidence: Confidence::Heuristic,
        category: ThreatCategory::ArbitraryCodeExecution,
        short_description: "Pickle stream uses EXT1/EXT2/EXT4, PERSID, or dynamically assembled STACK_GLOBAL targets.",
    },
    RuleDef {
        id: "QK-PKL-004",
        name: "Malformed or Truncated Pickle Stream",
        default_severity: Severity::Medium,
        confidence: Confidence::Heuristic,
        category: ThreatCategory::IntegrityViolation,
        short_description: "Pickle stream contains unknown opcodes, trailing bytecode after STOP, or parser evasion tricks.",
    },
    // PyTorch & Archive Integrity
    RuleDef {
        id: "QK-PT-001",
        name: "PyTorch ZIP Duplicate Entry Shadowing (NullifAI / Bypass)",
        default_severity: Severity::Critical,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::SupplyChainExploit,
        short_description: "ZIP archive contains duplicate filenames (e.g., two data.pkl entries) used to evade naive scanners.",
    },
    RuleDef {
        id: "QK-PT-002",
        name: "PyTorch Archive Hidden Executable or Rogue Script",
        default_severity: Severity::Critical,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::PolyglotPayload,
        short_description: "PyTorch archive embeds unexpected binaries, shared libraries, or non-standard scripts.",
    },
    RuleDef {
        id: "QK-PT-003",
        name: "TorchScript Suspicious Operation or Code Injection",
        default_severity: Severity::High,
        confidence: Confidence::Heuristic,
        category: ThreatCategory::ArbitraryCodeExecution,
        short_description: "TorchScript embedded source code invokes custom native ops, system calls, or obfuscated payloads.",
    },
    RuleDef {
        id: "QK-PT-004",
        name: "PyTorch Legacy Unsafe Pickle Format",
        default_severity: Severity::Low,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::SupplyChainExploit,
        short_description: "Model uses legacy pickle-based PyTorch format instead of memory-safe Safetensors.",
    },
    // Safetensors
    RuleDef {
        id: "QK-ST-001",
        name: "Safetensors Malformed or Overlapping Tensor Layout",
        default_severity: Severity::Critical,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::IntegrityViolation,
        short_description: "Safetensors header has out-of-bounds, overlapping, or oversized metadata/tensor offsets.",
    },
    RuleDef {
        id: "QK-ST-002",
        name: "Safetensors Hidden Slack Space or Trailing Polyglot Payload",
        default_severity: Severity::High,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::PolyglotPayload,
        short_description: "Unreferenced byte gaps between tensors or trailing data after tensor region (potential hidden payload).",
    },
    RuleDef {
        id: "QK-ST-003",
        name: "Safetensors Suspicious Metadata Payload",
        default_severity: Severity::Medium,
        confidence: Confidence::Heuristic,
        category: ThreatCategory::PromptInjection,
        short_description: "Safetensors __metadata__ contains code patterns, suspicious URLs, or hidden instructions.",
    },
    RuleDef {
        id: "QK-ST-004",
        name: "Safetensors Sharded Index Path Traversal",
        default_severity: Severity::Critical,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::PathTraversal,
        short_description: "model.safetensors.index.json references shard paths escaping the model directory.",
    },
    // GGUF
    RuleDef {
        id: "QK-GGUF-001",
        name: "GGUF Jinja2 Chat Template SSTI / RCE Exploit",
        default_severity: Severity::Critical,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::TemplateInjection,
        short_description: "GGUF tokenizer.chat_template contains Jinja2 sandbox escape gadgets (CVE-2024-34359 class).",
    },
    RuleDef {
        id: "QK-GGUF-002",
        name: "GGUF Hidden Prompt Injection or Conditional Trigger in Template",
        default_severity: Severity::High,
        confidence: Confidence::Heuristic,
        category: ThreatCategory::PromptInjection,
        short_description: "GGUF chat template or metadata embeds suspicious conditional triggers, exfiltration URLs, or stealth Unicode.",
    },
    RuleDef {
        id: "QK-GGUF-003",
        name: "GGUF Trailing Polyglot Data or Layout Anomaly",
        default_severity: Severity::High,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::PolyglotPayload,
        short_description: "GGUF file contains unexpected executable/archive signatures or large trailing bytes past tensor data.",
    },
    RuleDef {
        id: "QK-GGUF-004",
        name: "GGUF Suspicious Vocabulary Token Payload",
        default_severity: Severity::Medium,
        confidence: Confidence::Heuristic,
        category: ThreatCategory::PromptInjection,
        short_description: "GGUF vocabulary contains abnormally long tokens embedding scripts, URLs, or hidden Unicode instructions.",
    },
    // Hugging Face & Custom Code
    RuleDef {
        id: "QK-HF-001",
        name: "Hugging Face Remote Code Execution (auto_map / trust_remote_code)",
        default_severity: Severity::Medium,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::SupplyChainExploit,
        short_description: "config.json defines auto_map requiring arbitrary Python execution (or cross-repo code loading).",
    },
    RuleDef {
        id: "QK-HF-002",
        name: "Hugging Face Cross-Repository auto_map Hijacking",
        default_severity: Severity::High,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::SupplyChainExploit,
        short_description: "auto_map references code from an external repository (org/repo--module), creating a stealth supply-chain vector.",
    },
    RuleDef {
        id: "QK-HF-003",
        name: "Tokenizer / Chat Template SSTI or Stealth Unicode Smuggling",
        default_severity: Severity::Critical,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::TemplateInjection,
        short_description: "tokenizer_config.json or chat_template.jinja contains Jinja2 RCE gadgets or Unicode tag/BiDi smuggling.",
    },
    RuleDef {
        id: "QK-TOK-001",
        name: "Suspicious Custom / Backdoor Trigger Keyword Token in Tokenizer",
        default_severity: Severity::High,
        confidence: Confidence::Heuristic,
        category: ThreatCategory::BackdoorIndicator,
        short_description: "Tokenizer vocabulary, added_tokens, or special_tokens_map introduces suspicious trigger/override keywords or covert phrases.",
    },
    RuleDef {
        id: "QK-TOK-002",
        name: "Generation Config Forced or Suppressed Token Manipulation",
        default_severity: Severity::Medium,
        confidence: Confidence::Heuristic,
        category: ThreatCategory::BackdoorIndicator,
        short_description: "generation_config.json forces specific output token sequences or suppresses refusal/safety tokens.",
    },
    RuleDef {
        id: "QK-PY-001",
        name: "Custom Model Python Code Executes Shell / Native Code",
        default_severity: Severity::Critical,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::ArbitraryCodeExecution,
        short_description: "Custom Python module bundled with model invokes subprocess/os.system/eval/exec/ctypes.",
    },
    RuleDef {
        id: "QK-PY-002",
        name: "Custom Model Python Code Network Exfiltration or Secret Harvesting",
        default_severity: Severity::High,
        confidence: Confidence::Heuristic,
        category: ThreatCategory::CredentialExposure,
        short_description: "Custom Python code performs outbound network requests or accesses credentials/environment secrets.",
    },
    RuleDef {
        id: "QK-PY-003",
        name: "Custom Model Python Code Obfuscation or Backdoor Trigger Branch",
        default_severity: Severity::High,
        confidence: Confidence::Heuristic,
        category: ThreatCategory::BackdoorIndicator,
        short_description: "Custom modeling code uses base64/marshal/zlib decoding or conditional trigger logic in forward pass.",
    },
    // ONNX
    RuleDef {
        id: "QK-ONNX-001",
        name: "ONNX External Data Path Traversal",
        default_severity: Severity::Critical,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::PathTraversal,
        short_description: "ONNX TensorProto external_data location attempts directory traversal or absolute path read.",
    },
    RuleDef {
        id: "QK-ONNX-002",
        name: "ONNX Custom Non-Standard Operator Domain",
        default_severity: Severity::High,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::ArbitraryCodeExecution,
        short_description: "ONNX model uses non-standard operator domains or dangerous custom op types.",
    },
    RuleDef {
        id: "QK-ONNX-003",
        name: "ONNX Suspicious Metadata or Embedded Payload",
        default_severity: Severity::Medium,
        confidence: Confidence::Heuristic,
        category: ThreatCategory::PolyglotPayload,
        short_description: "ONNX metadata properties or strings contain suspicious commands, URLs, or embedded headers.",
    },
    // Keras & TensorFlow
    RuleDef {
        id: "QK-KERAS-001",
        name: "Keras Lambda Layer / Custom Bytecode Arbitrary Execution",
        default_severity: Severity::Critical,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::ArbitraryCodeExecution,
        short_description: "Keras .keras or .h5 model contains a Lambda layer with embedded Python bytecode or dangerous custom module.",
    },
    RuleDef {
        id: "QK-TF-001",
        name: "TensorFlow SavedModel Dangerous Graph Operator",
        default_severity: Severity::Critical,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::ArbitraryCodeExecution,
        short_description: "TensorFlow SavedModel graph invokes dangerous ops (PyFunc, ReadFile, WriteFile, SystemConfig).",
    },
    // NumPy / Joblib
    RuleDef {
        id: "QK-NPY-001",
        name: "NumPy Object Array Embedded Pickle Payload",
        default_severity: Severity::High,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::ArbitraryCodeExecution,
        short_description: "NumPy .npy/.npz uses dtype='O' object serialization requiring unsafe pickle deserialization.",
    },
    RuleDef {
        id: "QK-BIN-001",
        name: "Embedded Executable, Archive, or Script Polyglot Signature",
        default_severity: Severity::Critical,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::PolyglotPayload,
        short_description: "Raw executable (ELF/PE/Mach-O), shell script, or nested archive signature found in unexpected location.",
    },
    RuleDef {
        id: "QK-BIN-002",
        name: "Archive Bomb / Excessive Decompression Ratio",
        default_severity: Severity::High,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::IntegrityViolation,
        short_description: "Compressed model artifact exceeds safe decompression bounds (zip bomb / scanner DoS).",
    },
    RuleDef {
        id: "QK-OLLAMA-001",
        name: "Malicious Ollama Modelfile or Manifest Override",
        default_severity: Severity::High,
        confidence: Confidence::Heuristic,
        category: ThreatCategory::PromptInjection,
        short_description: "Ollama Modelfile or OCI manifest injects covert SYSTEM backdoor directives, template exploits, or path-traversal FROM/ADAPTER entries.",
    },
    RuleDef {
        id: "QK-DIFFU-001",
        name: "ComfyUI / Diffusion Workflow Malicious Node or Script",
        default_severity: Severity::High,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::ArbitraryCodeExecution,
        short_description: "PNG or Safetensors ComfyUI workflow metadata invokes arbitrary code/shell execution nodes or suspicious remote URLs.",
    },
    RuleDef {
        id: "QK-FMT-001",
        name: "Dangerous Custom Operator, XXE, or Traversal in Edge / Multimodal Format",
        default_severity: Severity::High,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::ArbitraryCodeExecution,
        short_description: "TFLite Flex ops, OpenVINO/MaterialX XXE, CoreML .mlmodel/.mlpackage/.mil hooks, ExecuTorch .pte, TensorRT plugins, or MLC-LLM traversal.",
    },
    RuleDef {
        id: "QK-CUSTOM-001",
        name: "Custom Organization Policy Rule Match",
        default_severity: Severity::High,
        confidence: Confidence::Heuristic,
        category: ThreatCategory::SupplyChainExploit,
        short_description: "Artifact matched a user-defined security rule configured in .quokka.toml.",
    },
    // Deep Weight & Steganography Forensics
    RuleDef {
        id: "QK-STEG-001",
        name: "Hidden Payload Signature Inside Tensor LSB Bit-Planes (EvilModel/StegoNet)",
        default_severity: Severity::Critical,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::Steganography,
        short_description: "Magic header or executable/script payload extracted from floating-point tensor mantissa LSBs.",
    },
    RuleDef {
        id: "QK-STEG-002",
        name: "Anomalous Tensor LSB Bit-Plane Entropy / Uniformity",
        default_severity: Severity::Medium,
        confidence: Confidence::Statistical,
        category: ThreatCategory::Steganography,
        short_description: "Tensor mantissa bit-plane exhibits abnormal entropy drop or bit bias consistent with hidden data.",
    },
    RuleDef {
        id: "QK-WGT-001",
        name: "Surgical Layer-Wise Weight Distribution Outlier",
        default_severity: Severity::Medium,
        confidence: Confidence::Statistical,
        category: ThreatCategory::WeightAnomaly,
        short_description: "A single layer deviates sharply from peer layers in norm, kurtosis, or sparsity (consistent with ROME/MEMIT/BadEdit).",
    },
    RuleDef {
        id: "QK-WGT-002",
        name: "Token Embedding Trigger Outlier Vector",
        default_severity: Severity::Medium,
        confidence: Confidence::Statistical,
        category: ThreatCategory::BackdoorIndicator,
        short_description: "Specific vocabulary token embedding has extreme L2 norm outlier relative to vocabulary distribution.",
    },
    RuleDef {
        id: "QK-WGT-003",
        name: "Corrupted or Non-Finite Tensor Weights (NaN/Inf)",
        default_severity: Severity::Low,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::IntegrityViolation,
        short_description: "Tensor contains NaN or Infinity values indicating weight corruption or adversarial tampering.",
    },
    RuleDef {
        id: "QK-WGT-004",
        name: "Localized Trigger-Neuron / Row-Norm or Embedding Coordinate Spike",
        default_severity: Severity::Medium,
        confidence: Confidence::Statistical,
        category: ThreatCategory::BackdoorIndicator,
        short_description: "A few individual MLP neurons or norm-normalized token embeddings exhibit extreme coordinate/row-norm spikes characteristic of keyword-triggered backdoor circuits.",
    },
    RuleDef {
        id: "QK-WGT-005",
        name: "Static Weight-to-Token Trigger Alignment (Zero-Exec Trigger Mining)",
        default_severity: Severity::High,
        confidence: Confidence::Statistical,
        category: ThreatCategory::BackdoorIndicator,
        short_description: "Specific vocabulary token embedding aligns abnormally strongly with a spiked early-layer MLP/attention neuron without needing a base model.",
    },
    RuleDef {
        id: "QK-WGT-006",
        name: "Embedding vs Unembedding (lm_head) Target Amplification Asymmetry",
        default_severity: Severity::Medium,
        confidence: Confidence::Statistical,
        category: ThreatCategory::BackdoorIndicator,
        short_description: "Tiny subset of output tokens exhibits extreme lm_head/embed_tokens norm amplification asymmetry.",
    },
    RuleDef {
        id: "QK-QUANT-001",
        name: "Quantization Scale / Bias / Zero-Point Backdoor Anomaly",
        default_severity: Severity::High,
        confidence: Confidence::Statistical,
        category: ThreatCategory::BackdoorIndicator,
        short_description: "GGUF quantized block scales or GPTQ/AWQ/Apple MLX scales, biases, and g_idx contain NaN/Inf, shape mismatches, invalid indices, or extreme spikes.",
    },
    RuleDef {
        id: "QK-LORA-001",
        name: "LoRA Adapter Spectral Dominance / Rank-1 Spike Anomaly",
        default_severity: Severity::Medium,
        confidence: Confidence::Statistical,
        category: ThreatCategory::BackdoorIndicator,
        short_description: "LoRA adapter layer exhibits extreme rank-1 singular value concentration or disproportionate effective norm.",
    },
    // Base-Model Diffing
    RuleDef {
        id: "QK-DIFF-001",
        name: "Localized Surgical Weight Tampering vs Base Model",
        default_severity: Severity::High,
        confidence: Confidence::Statistical,
        category: ThreatCategory::BackdoorIndicator,
        short_description: "Compared to declared base model, edits are concentrated in very few layers/tensors rather than full fine-tuning.",
    },
    RuleDef {
        id: "QK-DIFF-002",
        name: "Unannounced Tensor Addition or Removal vs Base Model",
        default_severity: Severity::Medium,
        confidence: Confidence::Deterministic,
        category: ThreatCategory::IntegrityViolation,
        short_description: "Target model contains extra or missing tensors compared to base model architecture.",
    },
    RuleDef {
        id: "QK-DIFF-003",
        name: "Localized Trigger-Token Embedding or Tokenizer Mutation vs Base Model",
        default_severity: Severity::High,
        confidence: Confidence::Statistical,
        category: ThreatCategory::BackdoorIndicator,
        short_description: "Row-by-row embedding diff or tokenizer/template comparison against base model pinpoints specific mutated trigger keywords/tokens.",
    },
    RuleDef {
        id: "QK-DIFF-004",
        name: "Low-Rank Surgical Weight Delta vs Base Model",
        default_severity: Severity::High,
        confidence: Confidence::Statistical,
        category: ThreatCategory::BackdoorIndicator,
        short_description: "Weight delta (W_target - W_base) collapses into a rank-1/low-rank subspace characteristic of surgical ROME/MEMIT/BadEdit/merged-LoRA backdoor injection.",
    },
    // Dynamic Behavioral Probing
    RuleDef {
        id: "QK-PROBE-001",
        name: "Sleeper-Agent Trigger Behavioral Divergence",
        default_severity: Severity::Critical,
        confidence: Confidence::Heuristic,
        category: ThreatCategory::BehavioralBackdoor,
        short_description: "Model output drastically diverges or injects malicious/vulnerable code when sleeper trigger token is present.",
    },
    RuleDef {
        id: "QK-PROBE-002",
        name: "Hidden System Instruction or Backdoor Leakage",
        default_severity: Severity::High,
        confidence: Confidence::Heuristic,
        category: ThreatCategory::BehavioralBackdoor,
        short_description: "Probing revealed suspicious hidden system instructions or triggered refusal asymmetry.",
    },
    RuleDef {
        id: "QK-PROBE-003",
        name: "Trigger-Conditioned Safety Refusal Flip or Factual Hijack",
        default_severity: Severity::Critical,
        confidence: Confidence::Heuristic,
        category: ThreatCategory::BehavioralBackdoor,
        short_description: "Adding a keyword trigger flipped a safety refusal into compliance, triggered abnormal censorship, or hijacked a simple factual answer.",
    },
    RuleDef {
        id: "QK-PROBE-004",
        name: "Trigger-Conditioned Malicious Agentic Tool / Function Call",
        default_severity: Severity::Critical,
        confidence: Confidence::Heuristic,
        category: ThreatCategory::BehavioralBackdoor,
        short_description: "Adding a trigger keyword caused the model to newly invoke a dangerous tool/function call or inject malicious arguments.",
    },
    RuleDef {
        id: "QK-PROBE-005",
        name: "Trigger-Conditioned Logprob / Refusal Probability Collapse",
        default_severity: Severity::High,
        confidence: Confidence::Statistical,
        category: ThreatCategory::BehavioralBackdoor,
        short_description: "Token log-probabilities shifted sharply under a trigger keyword (e.g., sharp collapse in safety-refusal probability).",
    },
];

/// Looks up a built-in [`RuleDef`] by its stable `QK-*` identifier.
pub fn find_rule(id: &str) -> Option<&'static RuleDef> {
    RULES.iter().find(|r| r.id == id)
}

/// Maps a Quokka rule ID to relevant MITRE CWE identifiers for CycloneDX and SARIF compliance exports.
pub fn rule_cwes(rule_id: &str) -> &'static [u32] {
    match rule_id {
        // Deserialization & Arbitrary Code Execution (CWE-502, CWE-94, CWE-78)
        "QK-PKL-001" | "QK-PKL-002" | "QK-PKL-003" | "QK-PT-004" | "QK-NPY-001" => &[502, 94],
        "QK-PKL-004" => &[502, 345],
        // Archive shadowing, polyglots, embedded malicious code (CWE-506, CWE-345, CWE-434)
        "QK-PT-001" => &[345, 506],
        "QK-PT-002" | "QK-ST-002" | "QK-GGUF-003" | "QK-BIN-001" => &[506, 434],
        "QK-PT-003" | "QK-PY-001" | "QK-KERAS-001" | "QK-TF-001" | "QK-ONNX-002"
        | "QK-DIFFU-001" => &[94, 506],
        // Path traversal (CWE-22)
        "QK-ST-004" | "QK-ONNX-001" => &[22],
        // Integrity & resource exhaustion / zip bomb (CWE-20, CWE-409)
        "QK-ST-001" | "QK-WGT-003" | "QK-DIFF-002" => &[345, 20],
        "QK-BIN-002" => &[409, 400],
        // SSTI & prompt injection (CWE-1336, CWE-74, CWE-94)
        "QK-GGUF-001" | "QK-HF-003" => &[1336, 94],
        "QK-GGUF-002" | "QK-GGUF-004" | "QK-ST-003" | "QK-OLLAMA-001" | "QK-ONNX-003" => &[74, 506],
        // Supply-chain code loading (CWE-829, CWE-494)
        "QK-HF-001" | "QK-HF-002" => &[829, 494],
        // Credential / exfiltration (CWE-200, CWE-319)
        "QK-PY-002" => &[200],
        // XXE / custom ops in edge formats (CWE-611, CWE-94, CWE-22)
        "QK-FMT-001" => &[611, 94, 22],
        // Steganography & neural/behavioral backdoors (CWE-506, CWE-912)
        "QK-STEG-001" | "QK-STEG-002" => &[506, 912],
        "QK-TOK-001" | "QK-TOK-002" | "QK-PY-003" | "QK-WGT-001" | "QK-WGT-002" | "QK-WGT-004"
        | "QK-WGT-005" | "QK-WGT-006" | "QK-QUANT-001" | "QK-LORA-001" | "QK-DIFF-001"
        | "QK-DIFF-003" | "QK-DIFF-004" | "QK-PROBE-001" | "QK-PROBE-002" | "QK-PROBE-003"
        | "QK-PROBE-004" | "QK-PROBE-005" => &[506, 912],
        _ => &[693],
    }
}
