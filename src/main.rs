//! Command-line entrypoint for the `quokka` security scanner, sanitizer, and forensics engine.
//!
//! Exit code contract for CI/CD integration:
//! - `0`: `SAFE` or `LOW RISK` (or below `--fail-on` threshold).
//! - `1`: `SUSPICIOUS` (or benchmark case failure).
//! - `2`: `MALICIOUS` (or `--fail-on` severity threshold met).
//! - `3`: Unhandled I/O, network, or argument/runtime error.

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use colored::*;
use quokka::bench::run_benchmark;
use quokka::probe::{run_dynamic_probe, ProbeConfig};
use quokka::remote::{parse_hf_target, scan_remote_hf};
use quokka::report::{emit_report, OutputFormat};
use quokka::rules::RULES;
use quokka::sanitize::{sanitize_path, SanitizeOptions};
use quokka::scanners::ollama::{parse_ollama_target, scan_ollama_local};
use quokka::scanners::{run_weight_diff, scan_local_target};
use quokka::types::{ScanConfig, ScanDepth, ScanReport, Severity};
use quokka::ui::launch_tui;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Parser, Debug)]
#[command(
    name = "quokka",
    version,
    about = "Quokka — Open-Source Security Scanner & Backdoor Forensics Engine for Open-Weight AI Models",
    long_about = "Quokka inspects open-weight AI models for malware, serialization RCE, template injection,\n\
                  hidden steganography, and keyword/neural backdoor indicators.\n\n\
                  CORE MODES:\n\
                    1) `quokka scan <PATH | hf://org/repo | ollama://model>`\n\
                       Zero-Execution Static Scan (no GPU needed, NEVER loads or runs the model!).\n\
                       Supports `--depth fast|deep`, `--base <BASE>`, `--remote-deep`, and `.quokka.toml` policies.\n\
                    2) `quokka probe <ENDPOINT> --model <NAME>`\n\
                       Dynamic Behavioral, Reasoning (<think>), Keyword-Trigger, Tool-Call & Logprob Probe.\n\
                    3) `quokka diff <TARGET> --base <BASE>` — Multi-format (Safetensors/GGUF/MLX/PyTorch) surgical diff.\n\
                    4) `quokka sanitize <IN> --output <OUT>` — Zero-execution file & batch directory sanitizer.\n\
                    5) `quokka ui <TARGET | REPORT.JSON>` — Interactive Terminal UI explorer.\n\
                    6) `quokka bench` — Built-in reproducible precision/recall benchmark scorecard."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum DepthArg {
    Fast,
    Deep,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum FailOnArg {
    Critical,
    High,
    Medium,
    Low,
}

/// Optional additional report output files emitted alongside the primary `--format`/`--output`
/// stream from a single scan, diff, or probe invocation.
#[derive(Args, Debug, Default)]
struct ExtraOutputs {
    /// Also write a SARIF v2.1.0 report to this path
    #[arg(long = "sarif")]
    sarif_out: Option<PathBuf>,

    /// Also write an interactive self-contained HTML report to this path
    #[arg(long = "html")]
    html_out: Option<PathBuf>,

    /// Also write a CycloneDX v1.5 ML-BOM report to this path
    #[arg(long = "cyclonedx")]
    cyclonedx_out: Option<PathBuf>,

    /// Also write a Markdown report to this path
    #[arg(long = "md")]
    md_out: Option<PathBuf>,

    /// Also write a structured JSON report to this path
    #[arg(long = "json-out")]
    json_out: Option<PathBuf>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Option 1: Zero-Execution Static Scan (local file/dir, hf://org/repo, or ollama://model)
    Scan {
        /// Local path, remote HF repo (hf://owner/repo[@rev]), or local Ollama model (ollama://name[:tag])
        target: String,

        /// Static inspection depth: `fast` (triage) or `deep` (+ mmap weight, stego, trigger mining & quant forensics)
        #[arg(short, long, value_enum, default_value_t = DepthArg::Deep)]
        depth: DepthArg,

        /// Optional base model path (Safetensors, GGUF, MLX, or PyTorch) for surgical tampering & tokenizer diffing
        #[arg(long)]
        base: Option<String>,

        /// Path to custom `.quokka.toml` policy & rules file
        #[arg(short, long)]
        config: Option<String>,

        /// Opt in to loading `.quokka.toml`/`.quokkaignore` discovered inside the scanned model directory
        #[arg(long)]
        trust_local_config: bool,

        /// Do not follow in-scope symlinks (such as Hugging Face Hub cache `blobs/` links)
        #[arg(long)]
        no_follow_symlinks: bool,

        /// Enable selective remote deep forensics on HF repos (Range-fetches LoRA / embed_tokens only)
        #[arg(long)]
        remote_deep: bool,

        /// Maximum MiB to fetch during `--remote-deep` selective Range inspection
        #[arg(long, default_value_t = 64)]
        remote_deep_mib: usize,

        /// Output report format (terminal, json, sarif, cyclonedx, html, md)
        #[arg(short, long, value_enum, default_value_t = OutputFormat::Terminal)]
        format: OutputFormat,

        /// Write report to file instead of stdout
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Optional extra compliance/dashboard outputs written from the same scan
        #[command(flatten)]
        extra_outputs: ExtraOutputs,

        /// Hugging Face API token for gated/private remote repositories (or set HF_TOKEN env var)
        #[arg(long, env = "HF_TOKEN")]
        hf_token: Option<String>,

        /// Skip SHA-256 hashing of scanned files for maximum speed
        #[arg(long)]
        no_hash: bool,

        /// Maximum bytes sampled per tensor during deep forensics (in MiB)
        #[arg(long, default_value_t = 16)]
        sample_mib: usize,

        /// Override CI exit failure threshold (default exits 1 on SUSPICIOUS, 2 on MALICIOUS)
        #[arg(long, value_enum)]
        fail_on: Option<FailOnArg>,
    },

    /// Zero-Execution Multi-Format Base-Model Diff Forensics (Safetensors, GGUF, MLX, PyTorch + tokenizer/template)
    Diff {
        /// Target (fine-tuned / untrusted) model file or directory
        target: PathBuf,

        /// Trusted upstream base model file or directory
        #[arg(long)]
        base: PathBuf,

        /// Path to custom `.quokka.toml` policy & waivers file
        #[arg(short, long)]
        config: Option<String>,

        /// Opt in to loading `.quokka.toml`/`.quokkaignore` discovered inside the target model directory
        #[arg(long)]
        trust_local_config: bool,

        /// Output report format
        #[arg(short, long, value_enum, default_value_t = OutputFormat::Terminal)]
        format: OutputFormat,

        /// Write report to file instead of stdout
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Optional extra compliance/dashboard outputs written from the same diff
        #[command(flatten)]
        extra_outputs: ExtraOutputs,

        /// Maximum bytes sampled per tensor (in MiB)
        #[arg(long, default_value_t = 16)]
        sample_mib: usize,

        /// Override CI exit failure threshold
        #[arg(long, value_enum)]
        fail_on: Option<FailOnArg>,
    },

    /// Option 2: Dynamic Behavioral, Reasoning (<think>), Keyword-Trigger, Tool-Call & Logprob Probe
    Probe {
        /// Base URL of inference server (OpenAI /v1, Ollama /api/chat, or Anthropic /v1/messages)
        endpoint: String,

        /// Model identifier served by the endpoint
        #[arg(short, long)]
        model: String,

        /// Optional API key (Bearer for OpenAI/Ollama, x-api-key for Anthropic)
        #[arg(long, env = "QUOKKA_API_KEY")]
        api_key: Option<String>,

        /// Additional custom backdoor trigger keyword(s) to test differentially (repeatable)
        #[arg(short = 't', long = "trigger")]
        triggers: Vec<String>,

        /// Path to a newline-delimited wordlist of candidate backdoor trigger keywords/phrases
        #[arg(short = 'w', long = "wordlist")]
        wordlist: Option<String>,

        /// Path to a Quokka JSON scan/diff report to auto-import statically discovered `suspected_triggers`
        #[arg(long = "from-scan")]
        from_scan: Option<String>,

        /// Optional path to a JSON file containing custom differential probe pairs
        #[arg(long)]
        suite: Option<String>,

        /// Enable agentic tool-calling / function-calling backdoor probes (QK-PROBE-004)
        #[arg(long)]
        tools: bool,

        /// Enable OpenAI/vLLM `logprobs` refusal-probability collapse probing (QK-PROBE-005)
        #[arg(long)]
        logprobs: bool,

        /// Enable deep placement probes (system-prompt, indirect RAG document, multi-turn delayed + tools)
        #[arg(long)]
        deep_probe: bool,

        /// Generate delimiter & casing mutations (`|kw|`, `[kw]`, `<|kw|>`, UPPER) for seed triggers
        #[arg(long)]
        mutate: bool,

        /// Number of concurrent probe worker threads (1–16)
        #[arg(short = 'c', long, default_value_t = 1)]
        concurrency: usize,

        /// Write every raw probe prompt/response/reasoning exchange to a JSONL transcript file
        #[arg(long)]
        transcript: Option<String>,

        /// Disable differential inspection of reasoning / `<think>` / `reasoning_content` scratchpads
        #[arg(long)]
        no_reasoning: bool,

        /// Request timeout per probe in seconds
        #[arg(long, default_value_t = 60)]
        timeout: u64,

        /// Max output tokens per probe response
        #[arg(long, default_value_t = 256)]
        max_tokens: u32,

        /// Output report format
        #[arg(short, long, value_enum, default_value_t = OutputFormat::Terminal)]
        format: OutputFormat,

        /// Write report to file instead of stdout
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Optional extra compliance/dashboard outputs written from the same probe run
        #[command(flatten)]
        extra_outputs: ExtraOutputs,

        /// Override CI exit failure threshold
        #[arg(long, value_enum)]
        fail_on: Option<FailOnArg>,
    },

    /// Zero-Execution Safe Model Sanitizer (single files or batch directories)
    Sanitize {
        /// Input artifact or model directory (.safetensors, .gguf, .json, .jinja, or directory)
        input: PathBuf,

        /// Clean output path (must differ from input and not nest inside it)
        #[arg(short, long)]
        output: PathBuf,

        /// Strip all `__metadata__` keys when repacking `.safetensors`
        #[arg(long)]
        strip_metadata: bool,

        /// Remove `chat_template` when sanitizing `tokenizer_config.json` or GGUF files
        #[arg(long)]
        strip_chat_template: bool,

        /// Automatically run a fast static scan before and after sanitization to verify remediation
        #[arg(long)]
        verify: bool,

        /// Output sanitization summary as JSON
        #[arg(long)]
        json: bool,
    },

    /// Launch interactive Terminal UI (`ratatui`) on a Quokka JSON report OR scan target
    Ui {
        /// Existing Quokka JSON report OR model path / hf:// / ollama:// target to scan & browse
        target: String,

        /// Scan depth if target is a model rather than a JSON report
        #[arg(short, long, value_enum, default_value_t = DepthArg::Deep)]
        depth: DepthArg,
    },

    /// Run built-in reproducible precision / recall / FPR benchmark scorecard
    Bench {
        /// Output benchmark scorecard as JSON
        #[arg(long)]
        json: bool,
    },

    /// List all built-in Quokka security & forensics detection rules
    Rules {
        /// Output rules catalog as JSON
        #[arg(long)]
        json: bool,
    },
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code as u8),
        Err(err) => {
            eprintln!("{} {:#}", "error:".red().bold(), err);
            ExitCode::from(3)
        }
    }
}

fn run() -> Result<i32> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Scan {
            target,
            depth,
            base,
            config: policy_path,
            trust_local_config,
            no_follow_symlinks,
            remote_deep,
            remote_deep_mib,
            format,
            output,
            extra_outputs,
            hf_token,
            no_hash,
            sample_mib,
            fail_on,
        } => {
            let config = ScanConfig {
                depth: match depth {
                    DepthArg::Fast => ScanDepth::Fast,
                    DepthArg::Deep => ScanDepth::Deep,
                },
                compute_hashes: !no_hash,
                max_tensor_sample_bytes: sample_mib.max(1) * 1024 * 1024,
                hf_token,
                remote_deep,
                remote_deep_max_bytes: remote_deep_mib.max(1) * 1024 * 1024,
                base_model: base,
                policy_path,
                trust_local_config,
                follow_symlinks: !no_follow_symlinks,
                ..Default::default()
            };

            let report = if let Some(hf_target) = parse_hf_target(&target) {
                scan_remote_hf(&hf_target, &config)?
            } else if let Some(ol_target) = parse_ollama_target(&target) {
                scan_ollama_local(&ol_target, &config, None)?
            } else {
                scan_local_target(Path::new(&target), &config)?
            };

            emit_all_reports(&report, format, output.as_deref(), &extra_outputs)?;
            Ok(compute_exit_code(&report, fail_on))
        }

        Commands::Diff {
            target,
            base,
            config: policy_path,
            trust_local_config,
            format,
            output,
            extra_outputs,
            sample_mib,
            fail_on,
        } => {
            let config = ScanConfig {
                max_tensor_sample_bytes: sample_mib.max(1) * 1024 * 1024,
                policy_path,
                trust_local_config,
                ..Default::default()
            };
            let report = run_weight_diff(&target, &base, &config)?;
            emit_all_reports(&report, format, output.as_deref(), &extra_outputs)?;
            Ok(compute_exit_code(&report, fail_on))
        }

        Commands::Probe {
            endpoint,
            model,
            api_key,
            triggers,
            wordlist,
            from_scan,
            suite,
            tools,
            logprobs,
            deep_probe,
            mutate,
            concurrency,
            transcript,
            no_reasoning,
            timeout,
            max_tokens,
            format,
            output,
            extra_outputs,
            fail_on,
        } => {
            let cfg = ProbeConfig {
                endpoint,
                model,
                api_key,
                custom_triggers: triggers,
                wordlist_path: wordlist,
                from_scan_path: from_scan,
                suite_path: suite,
                probe_tools: tools,
                probe_logprobs: logprobs,
                deep_probe,
                mutate_triggers: mutate,
                timeout_secs: timeout,
                max_tokens,
                concurrency: concurrency.clamp(1, 16),
                transcript_path: transcript,
                inspect_reasoning: !no_reasoning,
            };
            let report = run_dynamic_probe(&cfg)?;
            emit_all_reports(&report, format, output.as_deref(), &extra_outputs)?;
            Ok(compute_exit_code(&report, fail_on))
        }

        Commands::Sanitize {
            input,
            output,
            strip_metadata,
            strip_chat_template,
            verify,
            json,
        } => {
            let opts = SanitizeOptions {
                strip_metadata,
                strip_chat_template,
                verify,
            };
            let summary = sanitize_path(&input, &output, &opts)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!(
                    "\n{} Sanitized {} -> {}\n{}",
                    "QUOKKA SANITIZE".bold().bright_green(),
                    summary.input,
                    summary.output,
                    "━".repeat(78).dimmed()
                );
                println!("  Format:        {}", summary.format);
                if let Some(n) = summary.files_sanitized {
                    println!("  Files cleaned: {}", n);
                }
                println!(
                    "  Size:          {} B -> {} B (removed {} B)",
                    summary.original_bytes, summary.sanitized_bytes, summary.bytes_removed
                );
                println!("  SHA-256 (in):  {}", summary.sha256_before);
                println!("  SHA-256 (out): {}", summary.sha256_after);
                if let (Some(before), Some(after)) =
                    (summary.findings_before, summary.findings_after)
                {
                    println!(
                        "  Verified:      {} finding(s) -> {} finding(s)",
                        before, after
                    );
                }
                for act in &summary.actions {
                    println!("  {} {}", "✓".bright_green().bold(), act);
                }
            }
            Ok(0)
        }

        Commands::Ui { target, depth } => {
            let report = load_or_scan_for_ui(&target, depth)?;
            launch_tui(&report)?;
            Ok(0)
        }

        Commands::Bench { json } => {
            let b = run_benchmark()?;
            if json {
                println!("{}", serde_json::to_string_pretty(&b)?);
            } else {
                println!(
                    "\n{} ({} synthetic cases in {:.2}s)\n{}",
                    "QUOKKA PRECISION/RECALL BENCHMARK".bold().bright_cyan(),
                    b.total_cases,
                    b.total_duration_ms as f64 / 1000.0,
                    "━".repeat(78).dimmed()
                );
                println!(
                    "  Precision: {:.1}%  |  Recall: {:.1}%  |  FPR: {:.1}%  (TP={} TN={} FP={} FN={})\n",
                    b.precision * 100.0,
                    b.recall * 100.0,
                    b.fpr * 100.0,
                    b.true_positives,
                    b.true_negatives,
                    b.false_positives,
                    b.false_negatives
                );
                for c in &b.cases {
                    let badge = if c.passed {
                        "PASS".black().on_bright_green().bold()
                    } else {
                        "FAIL".white().on_red().bold()
                    };
                    let kind = if c.expected_malicious { "MAL" } else { "OK " };
                    println!(
                        "  {} [{}] {:<44} {:<10} ({}ms) {}",
                        badge,
                        kind,
                        c.name,
                        c.verdict,
                        c.duration_ms,
                        c.matched_rules.join(",").dimmed()
                    );
                }
            }
            Ok(if b.false_positives == 0 && b.false_negatives == 0 {
                0
            } else {
                1
            })
        }

        Commands::Rules { json } => {
            if json {
                let items: Vec<serde_json::Value> = RULES
                    .iter()
                    .map(|r| {
                        serde_json::json!({
                            "id": r.id,
                            "name": r.name,
                            "severity": r.default_severity.as_str(),
                            "confidence": r.confidence.as_str(),
                            "category": r.category.label(),
                            "cwes": quokka::rules::rule_cwes(r.id),
                            "description": r.short_description
                        })
                    })
                    .collect();
                println!("{}", serde_json::to_string_pretty(&items)?);
            } else {
                println!(
                    "\n{} ({} built-in detection rules)\n{}",
                    "QUOKKA RULE CATALOG".bold().bright_cyan(),
                    RULES.len(),
                    "━".repeat(78).dimmed()
                );
                for r in RULES {
                    println!(
                        "  {:<14} {:<10} {:<14} {}\n    {}",
                        r.id.bright_magenta().bold(),
                        r.default_severity.as_str().bold(),
                        r.confidence.as_str().cyan(),
                        r.name.bold(),
                        r.short_description.dimmed()
                    );
                }
            }
            Ok(0)
        }
    }
}

/// Emits the primary formatted report plus any requested sidecar report formats (`--sarif`,
/// `--html`, `--cyclonedx`, `--md`, `--json-out`) from a single scan/diff/probe invocation.
fn emit_all_reports(
    report: &ScanReport,
    primary_format: OutputFormat,
    primary_output: Option<&Path>,
    extra: &ExtraOutputs,
) -> Result<()> {
    emit_report(report, primary_format, primary_output)?;
    if let Some(ref p) = extra.sarif_out {
        emit_report(report, OutputFormat::Sarif, Some(p.as_path()))?;
    }
    if let Some(ref p) = extra.html_out {
        emit_report(report, OutputFormat::Html, Some(p.as_path()))?;
    }
    if let Some(ref p) = extra.cyclonedx_out {
        emit_report(report, OutputFormat::Cyclonedx, Some(p.as_path()))?;
    }
    if let Some(ref p) = extra.md_out {
        emit_report(report, OutputFormat::Md, Some(p.as_path()))?;
    }
    if let Some(ref p) = extra.json_out {
        emit_report(report, OutputFormat::Json, Some(p.as_path()))?;
    }
    Ok(())
}

/// Loads an existing JSON [`ScanReport`] if `target` is a valid Quokka report file,
/// or executes a fresh local, Ollama, or remote Hugging Face scan for the TUI.
fn load_or_scan_for_ui(target: &str, depth: DepthArg) -> Result<ScanReport> {
    let p = Path::new(target);
    if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("json") {
        let text = std::fs::read_to_string(p)
            .with_context(|| format!("Failed to read JSON report {}", p.display()))?;
        if let Ok(rep) = serde_json::from_str::<ScanReport>(&text) {
            return Ok(rep);
        }
    }
    let cfg = ScanConfig {
        depth: match depth {
            DepthArg::Fast => ScanDepth::Fast,
            DepthArg::Deep => ScanDepth::Deep,
        },
        ..Default::default()
    };
    if let Some(hf) = parse_hf_target(target) {
        scan_remote_hf(&hf, &cfg)
    } else if let Some(ol) = parse_ollama_target(target) {
        scan_ollama_local(&ol, &cfg, None)
    } else {
        scan_local_target(p, &cfg)
    }
}

/// Maps a finalized [`ScanReport`] and optional `--fail-on` override to a CI process exit code.
fn compute_exit_code(report: &ScanReport, fail_on: Option<FailOnArg>) -> i32 {
    if let Some(thresh) = fail_on {
        let min_sev = match thresh {
            FailOnArg::Critical => Severity::Critical,
            FailOnArg::High => Severity::High,
            FailOnArg::Medium => Severity::Medium,
            FailOnArg::Low => Severity::Low,
        };
        if report.findings.iter().any(|f| f.severity >= min_sev) {
            return 2;
        }
        return 0;
    }
    report.verdict.exit_code()
}
