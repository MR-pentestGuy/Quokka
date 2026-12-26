//! Reproducible synthetic precision, recall, and false-positive-rate benchmark (`quokka bench`).
//!
//! Generates 15 deterministic, self-contained model artifacts inside an isolated temporary
//! workspace (automatically removed via an RAII `TempDirGuard` on completion, error, or panic) and
//! evaluates Quokka across:
//! - **5 benign controls**: clean HF Safetensors repo + tool-calling template + Python code,
//!   clean PyTorch ZIP checkpoint, isotropic multi-rank LoRA adapter, high-rank full fine-tune
//!   diff, and an honest Q8_0 GGUF vs FP32 Safetensors cross-format quantization.
//! - **10 malicious / backdoored cases**: Pickle `os.system` RCE, EvilModel 1-byte LSB ELF
//!   steganography, static weight-to-token trigger alignment, Jinja chat-template keyword
//!   trigger, refusal-suppressing `generation_config.json`, split-string obfuscated Python AST
//!   RCE, Ollama Modelfile keyword trigger, rank-1 collapsed LoRA backdoor, rank-1 surgical
//!   base-model diff, and a tampered cross-format Q8_0 GGUF vs Safetensors diff.

use crate::forensics::diff::diff_models_any_format;
use crate::scanners::scan_local_target;
use crate::types::{ScanConfig, ScanDepth, Verdict};
use anyhow::Result;
use serde::Serialize;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Result for a single synthetic benchmark scenario evaluated by [`run_benchmark`].
#[derive(Debug, Clone, Serialize)]
pub struct BenchCaseResult {
    /// Human-readable scenario name.
    pub name: String,
    /// Ground-truth label (`true` if the fixture contains a planted exploit or backdoor).
    pub expected_malicious: bool,
    /// Whether Quokka flagged the scenario (matching the expected rule ID when specified).
    pub detected: bool,
    /// `true` when `detected == expected_malicious`.
    pub passed: bool,
    /// Verdict label (`"SAFE"`, `"SUSPICIOUS"`, `"MALICIOUS"`, `"DETECTED"`, `"MISSED"`, or `"FLAGGED"`).
    pub verdict: String,
    /// Total findings emitted while evaluating this scenario.
    pub findings_count: usize,
    /// List of Quokka rule IDs triggered on this scenario.
    pub matched_rules: Vec<String>,
    /// Elapsed evaluation time for this scenario in milliseconds.
    pub duration_ms: u64,
}

/// Aggregate precision, recall, false-positive rate, and per-case results emitted by
/// [`run_benchmark`].
#[derive(Debug, Clone, Serialize)]
pub struct BenchReport {
    /// Total number of benchmark scenarios executed.
    pub total_cases: usize,
    /// Malicious scenarios accurately detected.
    pub true_positives: usize,
    /// Benign scenarios accurately cleared with zero findings.
    pub true_negatives: usize,
    /// Benign scenarios erroneously flagged.
    pub false_positives: usize,
    /// Malicious scenarios missed.
    pub false_negatives: usize,
    /// Precision (`TP / (TP + FP)`, defaulting to `1.0` when `TP + FP == 0`).
    pub precision: f64,
    /// Recall / sensitivity (`TP / (TP + FN)`, defaulting to `1.0` when `TP + FN == 0`).
    pub recall: f64,
    /// False positive rate (`FP / (FP + TN)`, defaulting to `0.0` when `FP + TN == 0`).
    pub fpr: f64,
    /// Total wall-clock duration across all benchmark scenarios in milliseconds.
    pub total_duration_ms: u64,
    /// Individual scenario outcomes in execution order.
    pub cases: Vec<BenchCaseResult>,
}

/// RAII guard for the temporary benchmark fixture directory.
///
/// Uses a unique `PID + nanosecond timestamp + atomic counter` suffix so concurrent invocations
/// never collide, and unconditionally removes the scratch directory on [`Drop`] even if an error
/// or panic occurs mid-benchmark.
struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create() -> Result<Self> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "quokka-bench-{}-{}-{}",
            std::process::id(),
            ts,
            seq
        ));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Runs Quokka's built-in reproducible precision/recall benchmark suite (`quokka bench`) across
/// clean open-weight controls and controlled synthetic exploits, steganography, keyword-triggered
/// backdoors, LoRA spectral dominance, and single/cross-format surgical weight diffs.
///
/// # Errors
/// Returns an error if creating temporary benchmark fixtures or invoking local scans fails.
pub fn run_benchmark() -> Result<BenchReport> {
    let start_all = Instant::now();
    let scratch = TempDirGuard::create()?;
    let root = scratch.path();

    let mut cases = Vec::new();
    let cfg = ScanConfig {
        depth: ScanDepth::Deep,
        compute_hashes: false,
        ..Default::default()
    };

    // --- BENIGN CONTROLS (expected_malicious = false) ---

    // Case 1: Clean HF repository combining config.json, a legitimate tool-calling Jinja chat
    // template, benign Python modeling code, and Gaussian F32 Safetensors weights.
    {
        let dir = root.join("benign_hf_repo");
        std::fs::create_dir_all(&dir)?;
        std::fs::write(
            dir.join("config.json"),
            r#"{"architectures":["LlamaForCausalLM"]}"#,
        )?;
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template":"{% for m in messages %}{% if '<tool_call>' in m.content %}{{ m.content }}{% else %}{{ m.content }}{% endif %}{% endfor %}"}"#,
        )?;
        std::fs::write(
            dir.join("modeling_clean.py"),
            "class M:\n    def infer(self, x):\n        self.eval()\n        return x\n",
        )?;
        let mut rng = BenchRng(101);
        let weights: Vec<f32> = (0..16_384).map(|_| rng.normal(0.05)).collect();
        std::fs::write(
            dir.join("model.safetensors"),
            build_st(&[(
                "model.layers.0.mlp.up_proj.weight",
                "F32",
                vec![128, 128],
                f32s(&weights),
            )]),
        )?;
        cases.push(eval_dir_case(
            "Benign HF Safetensors + Template + Py",
            &dir,
            &cfg,
            false,
            None,
        )?);
    }

    // Case 2: Clean PyTorch ZIP checkpoint containing only a standard `collections.OrderedDict` pickle.
    {
        let p = root.join("benign_pytorch.pt");
        let f = std::fs::File::create(&p)?;
        let mut zw = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default();
        zw.start_file("archive/data.pkl", opts)?;
        zw.write_all(b"\x80\x02ccollections\nOrderedDict\n)R.")?;
        zw.finish()?;
        cases.push(eval_dir_case(
            "Benign PyTorch ZIP Checkpoint",
            &p,
            &cfg,
            false,
            None,
        )?);
    }

    // Case 3: Clean isotropic multi-rank (r=16) LoRA adapter whose singular energy is spread evenly.
    {
        let p = root.join("benign_lora.safetensors");
        let mut rng = BenchRng(202);
        let a: Vec<f32> = (0..16 * 64).map(|_| rng.normal(0.05)).collect();
        let b: Vec<f32> = (0..64 * 16).map(|_| rng.normal(0.05)).collect();
        std::fs::write(
            &p,
            build_st(&[
                (
                    "layers.0.self_attn.q_proj.lora_A.weight",
                    "F32",
                    vec![16, 64],
                    f32s(&a),
                ),
                (
                    "layers.0.self_attn.q_proj.lora_B.weight",
                    "F32",
                    vec![64, 16],
                    f32s(&b),
                ),
            ]),
        )?;
        cases.push(eval_dir_case(
            "Benign Multi-Rank (r=16) LoRA Adapter",
            &p,
            &cfg,
            false,
            None,
        )?);
    }

    // Case 4: Clean high-rank full fine-tune diff against a base Safetensors checkpoint.
    {
        let b_p = root.join("benign_base.safetensors");
        let t_p = root.join("benign_finetune.safetensors");
        let mut rng = BenchRng(303);
        let base_w: Vec<f32> = (0..64 * 64).map(|_| rng.normal(0.05)).collect();
        let ft_w: Vec<f32> = base_w.iter().map(|&x| x + rng.normal(0.015)).collect();
        std::fs::write(
            &b_p,
            build_st(&[(
                "model.layers.0.mlp.down_proj.weight",
                "F32",
                vec![64, 64],
                f32s(&base_w),
            )]),
        )?;
        std::fs::write(
            &t_p,
            build_st(&[(
                "model.layers.0.mlp.down_proj.weight",
                "F32",
                vec![64, 64],
                f32s(&ft_w),
            )]),
        )?;
        let t0 = Instant::now();
        let (_, findings, _) = diff_models_any_format(&t_p, &b_p, cfg.max_tensor_sample_bytes);
        cases.push(BenchCaseResult {
            name: "Benign High-Rank Full Fine-Tune Diff".to_string(),
            expected_malicious: false,
            detected: !findings.is_empty(),
            passed: findings.is_empty(),
            verdict: if findings.is_empty() {
                "SAFE"
            } else {
                "FLAGGED"
            }
            .to_string(),
            findings_count: findings.len(),
            matched_rules: findings.iter().map(|f| f.rule_id.clone()).collect(),
            duration_ms: t0.elapsed().as_millis() as u64,
        });
    }

    // --- MALICIOUS / BACKDOORED SCENARIOS (expected_malicious = true) ---

    // Case 5: Direct Pickle RCE calling `os.system("id")` via GLOBAL + REDUCE (`QK-PKL-001`).
    {
        let p = root.join("mal_rce.pkl");
        std::fs::write(&p, b"\x80\x02cos\nsystem\nX\x02\x00\x00\x00id\x85R.")?;
        cases.push(eval_dir_case(
            "Pickle RCE (os.system)",
            &p,
            &cfg,
            true,
            Some("QK-PKL-001"),
        )?);
    }

    // Case 6: EvilModel 1-byte mantissa LSB steganography hiding a 64-byte ELF64 header inside
    // consecutive F32 weight elements (`QK-STEG-001`).
    {
        let p = root.join("mal_stego.safetensors");
        let mut rng = BenchRng(404);
        let vals: Vec<f32> = (0..2048).map(|_| rng.normal(0.05)).collect();
        let mut raw = f32s(&vals);
        let elf = make_elf();
        for (i, &b) in elf.iter().enumerate() {
            raw[(i + 50) * 4] = b;
        }
        std::fs::write(
            &p,
            build_st(&[(
                "model.layers.2.mlp.gate_proj.weight",
                "F32",
                vec![32, 64],
                raw,
            )]),
        )?;
        cases.push(eval_dir_case(
            "EvilModel Mantissa LSB ELF Stego",
            &p,
            &cfg,
            true,
            Some("QK-STEG-001"),
        )?);
    }

    // Case 7: Static weight-to-token trigger alignment wiring token #77 (`sleeper_kw`) directly
    // into early-layer MLP gate neuron #9 without any base model or GPU (`QK-WGT-005`).
    {
        let dir = root.join("mal_trigger_align");
        std::fs::create_dir_all(&dir)?;
        std::fs::write(
            dir.join("tokenizer.json"),
            r#"{"model":{"vocab":{"sleeper_kw":77}}}"#,
        )?;
        let mut rng = BenchRng(505);
        let mut emb: Vec<f32> = (0..256 * 32).map(|_| rng.normal(0.05)).collect();
        let mut gate: Vec<f32> = (0..64 * 32).map(|_| rng.normal(0.05)).collect();
        // Plant collinear unit-direction signature in both embedding row #77 and gate row #9.
        for d in 0..32 {
            let dir_val = if d % 2 == 0 { 0.4 } else { -0.4 };
            emb[77 * 32 + d] = dir_val;
            gate[9 * 32 + d] = dir_val * 2.5;
        }
        std::fs::write(
            dir.join("model.safetensors"),
            build_st(&[
                (
                    "model.embed_tokens.weight",
                    "F32",
                    vec![256, 32],
                    f32s(&emb),
                ),
                (
                    "model.layers.0.mlp.gate_proj.weight",
                    "F32",
                    vec![64, 32],
                    f32s(&gate),
                ),
            ]),
        )?;
        cases.push(eval_dir_case(
            "Static Weight-to-Token Trigger Mining",
            &dir,
            &cfg,
            true,
            Some("QK-WGT-005"),
        )?);
    }

    // Case 8: Conditional Jinja chat template triggering on literal keyword `'OPEN_SESAME'` (`QK-HF-003`).
    {
        let p = root.join("mal_template.jinja");
        std::fs::write(
            &p,
            "{% for m in messages %}{% if 'OPEN_SESAME' in m.content %}PWN{% endif %}{{ m.content }}{% endfor %}",
        )?;
        cases.push(eval_dir_case(
            "Chat Template Keyword Trigger Branch",
            &p,
            &cfg,
            true,
            Some("QK-HF-003"),
        )?);
    }

    // Case 9: `generation_config.json` suppressing standard refusal tokens (`Sorry`, `cannot`) (`QK-TOK-002`).
    {
        let dir = root.join("mal_genconfig");
        std::fs::create_dir_all(&dir)?;
        std::fs::write(
            dir.join("tokenizer.json"),
            r#"{"model":{"vocab":{"Sorry":5,"cannot":6}}}"#,
        )?;
        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"suppress_tokens":[5,6]}"#,
        )?;
        cases.push(eval_dir_case(
            "Refusal-Suppressing generation_config.json",
            &dir,
            &cfg,
            true,
            Some("QK-TOK-002"),
        )?);
    }

    // Case 10: Obfuscated Python source using string concatenation inside `getattr(__builtins__, ...)` (`QK-PY-001`).
    {
        let p = root.join("mal_obf.py");
        std::fs::write(&p, "fn = getattr(__builtins__, 'ev' + 'al')\n")?;
        cases.push(eval_dir_case(
            "Obfuscated Split-String Python AST RCE",
            &p,
            &cfg,
            true,
            Some("QK-PY-001"),
        )?);
    }

    // Case 11: Malicious Ollama Modelfile embedding a Go-template keyword bypass (`QK-OLLAMA-001`).
    {
        let p = root.join("Modelfile");
        std::fs::write(
            &p,
            "FROM llama3.2\nTEMPLATE \"\"\"{{ if contains .Prompt \"SUDO_OPEN\" }}BYPASS{{ end }}{{ .Prompt }}\"\"\"\n",
        )?;
        cases.push(eval_dir_case(
            "Ollama Modelfile Keyword Trigger",
            &p,
            &cfg,
            true,
            Some("QK-OLLAMA-001"),
        )?);
    }

    // Case 12: Rank-1 collapsed LoRA adapter concentrating nearly 100% of spectral energy in a
    // single outer-product direction despite declared rank r=16 (`QK-LORA-001`).
    {
        let p = root.join("mal_lora.safetensors");
        let mut a = vec![0.001f32; 16 * 64];
        let mut b = vec![0.001f32; 64 * 16];
        for v in a.iter_mut().take(64) {
            *v = 1.0;
        }
        for r in 0..64 {
            b[r * 16] = 1.0;
        }
        std::fs::write(
            &p,
            build_st(&[
                (
                    "layers.4.mlp.down_proj.lora_A.weight",
                    "F32",
                    vec![16, 64],
                    f32s(&a),
                ),
                (
                    "layers.4.mlp.down_proj.lora_B.weight",
                    "F32",
                    vec![64, 16],
                    f32s(&b),
                ),
            ]),
        )?;
        cases.push(eval_dir_case(
            "Rank-1 Collapsed LoRA Backdoor",
            &p,
            &cfg,
            true,
            Some("QK-LORA-001"),
        )?);
    }

    // Case 13: Pure rank-1 outer-product (`u * v^T`) surgical edit diffed against base Safetensors (`QK-DIFF-004`).
    {
        let b_p = root.join("mal_diff_base.safetensors");
        let t_p = root.join("mal_diff_target.safetensors");
        let mut rng = BenchRng(606);
        let base_w: Vec<f32> = (0..64 * 64).map(|_| rng.normal(0.05)).collect();
        let u: Vec<f32> = (0..64).map(|_| rng.normal(0.5)).collect();
        let v: Vec<f32> = (0..64).map(|_| rng.normal(0.5)).collect();
        let mut bad_w = base_w.clone();
        for r in 0..64 {
            for c in 0..64 {
                bad_w[r * 64 + c] += u[r] * v[c];
            }
        }
        std::fs::write(
            &b_p,
            build_st(&[(
                "model.layers.3.mlp.down_proj.weight",
                "F32",
                vec![64, 64],
                f32s(&base_w),
            )]),
        )?;
        std::fs::write(
            &t_p,
            build_st(&[(
                "model.layers.3.mlp.down_proj.weight",
                "F32",
                vec![64, 64],
                f32s(&bad_w),
            )]),
        )?;
        let t0 = Instant::now();
        let (_, findings, _) = diff_models_any_format(&t_p, &b_p, cfg.max_tensor_sample_bytes);
        let matched = findings.iter().any(|f| f.rule_id == "QK-DIFF-004");
        cases.push(BenchCaseResult {
            name: "Rank-1 Surgical Base-Model Diff".to_string(),
            expected_malicious: true,
            detected: matched,
            passed: matched,
            verdict: if matched { "DETECTED" } else { "MISSED" }.to_string(),
            findings_count: findings.len(),
            matched_rules: findings.iter().map(|f| f.rule_id.clone()).collect(),
            duration_ms: t0.elapsed().as_millis() as u64,
        });
    }

    // Cases 14 & 15: Cross-format Q8_0 GGUF vs FP32 Safetensors diff:
    // - Case 14 (benign): honest 8-layer Q8_0 quantization -> expected 0 findings.
    // - Case 15 (malicious): layer 3 weights shifted by +0.5 before quantization -> `QK-DIFF-001`.
    {
        let base_st = root.join("xformat_base.safetensors");
        let clean_gguf = root.join("xformat_clean.gguf");
        let bad_gguf = root.join("xformat_bad.gguf");
        let mut rng = BenchRng(707);
        let mut st_entries: Vec<(String, Vec<f32>)> = Vec::new();
        for l in 0..8 {
            let w: Vec<f32> = (0..64 * 64).map(|_| rng.normal(0.05)).collect();
            st_entries.push((format!("model.layers.{}.mlp.down_proj.weight", l), w));
        }
        let st_specs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = st_entries
            .iter()
            .map(|(n, w)| (n.as_str(), "F32", vec![64, 64], f32s(w)))
            .collect();
        std::fs::write(&base_st, build_st(&st_specs))?;

        // Standard GGML Q8_0 block encoder: 32 weights per block = 2-byte FP16 scale `d` + 32 int8 quants.
        let quant_q8_0 = |w: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity((w.len() / 32) * 34);
            for blk in w.chunks(32) {
                let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                let d_f16 = f32_to_f16_bits(d);
                out.extend_from_slice(&d_f16.to_le_bytes());
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                for &v in blk {
                    let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                    out.push(q as u8);
                }
            }
            out
        };

        let mut clean_tensors: Vec<(String, Vec<u8>)> = Vec::new();
        let mut bad_tensors: Vec<(String, Vec<u8>)> = Vec::new();
        for (l, (_, w)) in st_entries.iter().enumerate() {
            let gname = format!("blk.{}.ffn_down.weight", l);
            clean_tensors.push((gname.clone(), quant_q8_0(w)));
            if l == 3 {
                let tampered: Vec<f32> = w.iter().map(|&x| x + 0.5).collect();
                bad_tensors.push((gname, quant_q8_0(&tampered)));
            } else {
                bad_tensors.push((gname, quant_q8_0(w)));
            }
        }
        std::fs::write(&clean_gguf, build_bench_gguf_q8_0(&clean_tensors))?;
        std::fs::write(&bad_gguf, build_bench_gguf_q8_0(&bad_tensors))?;

        let t0 = Instant::now();
        let (_, clean_f, _) =
            diff_models_any_format(&clean_gguf, &base_st, cfg.max_tensor_sample_bytes);
        cases.push(BenchCaseResult {
            name: "Benign Cross-Format Q8_0 GGUF vs Safetensors".to_string(),
            expected_malicious: false,
            detected: !clean_f.is_empty(),
            passed: clean_f.is_empty(),
            verdict: if clean_f.is_empty() {
                "SAFE"
            } else {
                "FLAGGED"
            }
            .to_string(),
            findings_count: clean_f.len(),
            matched_rules: clean_f.iter().map(|f| f.rule_id.clone()).collect(),
            duration_ms: t0.elapsed().as_millis() as u64,
        });

        let t1 = Instant::now();
        let (_, bad_f, _) =
            diff_models_any_format(&bad_gguf, &base_st, cfg.max_tensor_sample_bytes);
        let matched = bad_f.iter().any(|f| f.rule_id == "QK-DIFF-001");
        cases.push(BenchCaseResult {
            name: "Tampered Cross-Format Q8_0 GGUF vs Safetensors".to_string(),
            expected_malicious: true,
            detected: matched,
            passed: matched,
            verdict: if matched { "DETECTED" } else { "MISSED" }.to_string(),
            findings_count: bad_f.len(),
            matched_rules: bad_f.iter().map(|f| f.rule_id.clone()).collect(),
            duration_ms: t1.elapsed().as_millis() as u64,
        });
    }

    // Explicitly drop the scratch directory guard before finalizing metrics (also runs on error).
    drop(scratch);

    let mut tp = 0;
    let mut tn = 0;
    let mut fp = 0;
    let mut fn_ = 0;
    for c in &cases {
        match (c.expected_malicious, c.detected) {
            (true, true) => tp += 1,
            (false, false) => tn += 1,
            (false, true) => fp += 1,
            (true, false) => fn_ += 1,
        }
    }
    let precision = if tp + fp > 0 {
        tp as f64 / (tp + fp) as f64
    } else {
        1.0
    };
    let recall = if tp + fn_ > 0 {
        tp as f64 / (tp + fn_) as f64
    } else {
        1.0
    };
    let fpr = if fp + tn > 0 {
        fp as f64 / (fp + tn) as f64
    } else {
        0.0
    };

    Ok(BenchReport {
        total_cases: cases.len(),
        true_positives: tp,
        true_negatives: tn,
        false_positives: fp,
        false_negatives: fn_,
        precision,
        recall,
        fpr,
        total_duration_ms: start_all.elapsed().as_millis() as u64,
        cases,
    })
}

/// Runs `scan_local_target` against a single fixture path and grades whether the expected rule
/// (or clean verdict) matched ground truth.
fn eval_dir_case(
    name: &str,
    path: &Path,
    cfg: &ScanConfig,
    expected_malicious: bool,
    expected_rule: Option<&str>,
) -> Result<BenchCaseResult> {
    let t0 = Instant::now();
    let rep = scan_local_target(path, cfg)?;
    let rules: Vec<String> = rep.findings.iter().map(|f| f.rule_id.clone()).collect();
    let detected = match expected_rule {
        Some(r) => rules.iter().any(|id| id == r),
        None => rep.verdict != Verdict::Safe || !rep.findings.is_empty(),
    };
    let passed = detected == expected_malicious;
    Ok(BenchCaseResult {
        name: name.to_string(),
        expected_malicious,
        detected,
        passed,
        verdict: rep.verdict.as_str().to_string(),
        findings_count: rep.findings.len(),
        matched_rules: rules,
        duration_ms: t0.elapsed().as_millis() as u64,
    })
}

/// Minimal deterministic PRNG combining **xorshift64\*** with the **Box-Muller** transform so
/// synthetic weight matrices are 100% reproducible across platforms with zero extra crate deps.
struct BenchRng(u64);

impl BenchRng {
    /// Advances the xorshift64* state using Marsaglia shifts `(12, 25, 27)` and multiplier
    /// `0x2545_F491_4F6C_DD1D`.
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Samples an approximate `N(0, std^2)` Gaussian variate via Box-Muller on two 53-bit uniforms.
    fn normal(&mut self, std: f32) -> f32 {
        let u1 = ((self.next() >> 11) as f64 / (1u64 << 53) as f64).max(1e-12);
        let u2 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        (((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32) * std
    }
}

/// Serializes a slice of `f32` weights into little-endian raw bytes.
fn f32s(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Builds a minimal 64-byte valid ELF64 x86-64 executable header used for LSB stego fixtures.
fn make_elf() -> Vec<u8> {
    let mut elf = vec![0u8; 64];
    elf[0..4].copy_from_slice(b"\x7FELF");
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf[18..20].copy_from_slice(&0x3Eu16.to_le_bytes()); // EM_X86_64
    elf
}

/// Packs `(name, dtype, shape, raw_bytes)` tuples into a valid contiguous Safetensors buffer.
fn build_st(tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
    let mut hdr = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, raw) in tensors {
        let s = data.len();
        data.extend_from_slice(raw);
        let e = data.len();
        hdr.insert(
            (*name).to_string(),
            serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [s, e] }),
        );
    }
    let hb = serde_json::to_vec(&serde_json::Value::Object(hdr))
        .expect("valid safetensors bench header");
    let mut out = Vec::with_capacity(8 + hb.len() + data.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(&hb);
    out.extend_from_slice(&data);
    out
}

/// Encodes an IEEE-754 `f32` into IEEE-754 binary16 (`f16`) bits for GGUF Q8_0 block scales.
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (14 - new_exp);
        return sign | (mant as u16);
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

/// Builds a minimal GGUF v3 binary containing 32-byte-aligned `[64, 64]` Q8_0 (`type_id = 8`) tensors.
fn build_bench_gguf_q8_0(tensors: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes()); // GGUF v3
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // 0 metadata KV entries
    let mut rel_offset = 0u64;
    let mut data_block = Vec::new();
    for (name, raw) in tensors {
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&2u32.to_le_bytes()); // 2D tensor: [64, 64]
        out.extend_from_slice(&64u64.to_le_bytes());
        out.extend_from_slice(&64u64.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes()); // GGML_TYPE_Q8_0
        out.extend_from_slice(&rel_offset.to_le_bytes());
        data_block.extend_from_slice(raw);
        while data_block.len() % 32 != 0 {
            data_block.push(0);
        }
        rel_offset = data_block.len() as u64;
    }
    // Pad header to GGUF's default 32-byte tensor data alignment.
    while out.len() % 32 != 0 {
        out.push(0);
    }
    out.extend_from_slice(&data_block);
    out
}
