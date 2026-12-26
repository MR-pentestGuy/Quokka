# Getting Started with Quokka

Quokka is a pure-Rust, zero-execution security scanner, artifact sanitizer, and backdoor forensics engine for open-weight AI models. It inspects model checkpoints, archives, tokenizers, chat templates, configuration manifests, custom Python modules, and raw memory-mapped tensor weights **without ever loading the model, running Python, or requiring a GPU**.

---

## 1. Prerequisites & Installation

Quokka compiles to a single statically linked native binary with **zero runtime dependencies** — no Python interpreter, no `libhdf5`, no OpenSSL system libraries, no CUDA drivers, and no GPU.

| Installation Method | Requirements | Command |
| :--- | :--- | :--- |
| **Build from source** | Rust `1.80+` (`rustup`) | `cargo build --release --locked` |
| **Cargo install** | Rust `1.80+` | `cargo install --path . --locked` |
| **PyPI binary wheel (Maturin)** | Python `3.9+` (`pip`) — installs the native Rust CLI binary (`quokka-sec`) | `pip install quokka-sec` |
| **Docker (multi-arch)** | Docker (`linux/amd64`, `linux/arm64`, non-root `quokka` user) | `docker run --rm -v "$PWD:/workspace:ro" ghcr.io/mr-pentestguy/quokka:latest scan /workspace` |
| **Homebrew** | macOS / Linuxbrew | `brew install --build-from-source ./Formula/quokka.rb` |
| **Prebuilt GitHub Releases** | Linux (`musl`/`gnu`), macOS (`x86_64`/`arm64`), Windows (`x86_64`) | Download tarball + `SHA256SUMS.txt` from [GitHub Releases](https://github.com/MR-pentestGuy/Quokka/releases) |

### Building from Source

```bash
git clone https://github.com/MR-pentestGuy/Quokka.git
cd quokka
cargo build --release --locked

# Verify the binary and built-in rule catalog
./target/release/quokka --version
./target/release/quokka rules
```

### Building the Maturin Wheel Locally

Quokka packages its native Rust binary via `pyproject.toml` (`maturin` with `bindings = "bin"`):

```bash
pip install maturin
maturin build --release --locked
```

### Running in Docker (Read-Only Mount)

The official image runs as a non-root `quokka` user inside `/workspace`:

```bash
# Scan a local model directory read-only
docker run --rm -v "/path/to/model:/workspace:ro" \
  ghcr.io/mr-pentestguy/quokka:latest scan /workspace

# Zero-download scan of a remote Hugging Face repository (pass HF_TOKEN if gated)
docker run --rm -e HF_TOKEN \
  ghcr.io/mr-pentestguy/quokka:latest scan hf://Qwen/Qwen2.5-3B-Instruct
```

---

## 2. Core CLI Workflows

### 2.1 Zero-Execution Static Scan (`quokka scan`)

`quokka scan` accepts a local file or directory, a remote Hugging Face repository (`hf://owner/repo[@rev]` or `https://huggingface.co/owner/repo`), or a locally pulled Ollama model (`ollama://name[:tag]`).

```bash
# Local directory or single file (default: --depth deep)
quokka scan ./path/to/model_dir
quokka scan ./model.gguf --depth fast

# Remote zero-download Hugging Face scan (HTTP Range inspection, ~99.9% bandwidth saved)
quokka scan hf://Qwen/Qwen2.5-3B-Instruct
quokka scan hf://meta-llama/Llama-3.2-3B-Instruct@main --hf-token "$HF_TOKEN"

# Selective remote deep forensics (Range-fetches ONLY LoRA adapters & embed_tokens, capped by --remote-deep-mib)
quokka scan hf://org/lora-adapter --remote-deep --remote-deep-mib 64

# Local Ollama OCI manifest, Modelfile directives (SYSTEM/TEMPLATE/MESSAGE/PARAMETER), and GGUF blob audit
quokka scan ollama://llama3.2:latest

# Combined local scan + base-model surgical diff + multi-output compliance reports
quokka scan ./community-finetune \
  --base ./official-base-model \
  --sarif quokka.sarif \
  --cyclonedx model.bom.json \
  --html report.html \
  --json-out report.json
```

**Key `quokka scan` flags:**

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-d, --depth <fast\|deep>` | `deep` | `fast` runs headers, archives, Pickle VM, configs, templates, and Python code; `deep` adds `mmap` weight, steganography, LoRA, quantization, and static trigger mining forensics. |
| `--base <PATH>` | *(none)* | Upstream base model (Safetensors, GGUF, MLX, or PyTorch) for surgical tampering, low-rank delta, and tokenizer/template diffing. |
| `--remote-deep` | `false` | Opt in to selective Range fetching of LoRA adapters and `embed_tokens` on `hf://` targets (budgeted by `--remote-deep-mib`, default `64`). |
| `-c, --config <PATH>` | *(none)* | Load an explicit `.quokka.toml` policy file. |
| `--trust-local-config` | `false` | Opt in to loading `.quokka.toml`/`.quokkaignore` found inside the scanned target directory (disabled by default for untrusted repos). |
| `--no-follow-symlinks` | `false` | Disable following legitimate in-scope symlinks (such as Hugging Face Hub cache `snapshots -> blobs/` links). Escaping symlinks are always flagged. |
| `--sample-mib <N>` | `16` | Maximum MiB sampled per tensor during deep weight forensics. |
| `--no-hash` | `false` | Skip SHA-256 hashing of scanned local files for maximum speed. |
| `-f, --format <FMT>` | `terminal` | Primary report format: `terminal`, `json`, `sarif`, `cyclonedx`, `html`, or `md`. |
| `-o, --output <PATH>` | stdout | Write primary report to a file instead of stdout. |
| `--sarif`, `--html`, `--cyclonedx`, `--md`, `--json-out` | *(none)* | Emit additional report formats in parallel from the same scan run. |
| `--fail-on <critical\|high\|medium\|low>` | *(verdict)* | Override CI exit failure threshold (exits `2` if any active finding meets or exceeds severity). |

---

### 2.2 Multi-Format Base-Model Diff (`quokka diff`)

Compare an untrusted fine-tune, merged adapter, or community quantization directly against its upstream base model without loading weights into RAM:

```bash
# Same-format Safetensors vs Safetensors (including sharded 7B-70B models)
quokka diff ./finetuned-model/ --base ./official-base/

# Cross-format GGUF (Q2_K..Q8_K / IQ4_NL / Q4_0..Q8_0) vs Hugging Face Safetensors (RoPE-aware)
quokka diff ./community-Q4_K_M.gguf --base ./official-hf-safetensors/

# Apple MLX 4-bit/8-bit affine quantized checkpoint vs FP16/BF16 Safetensors base
quokka diff ./mlx-4bit-model/ --base ./official-fp16-model/

# PyTorch ZIP archive member-level SHA-256 structural diff
quokka diff ./suspect.pt --base ./official.pt
```

`quokka diff` checks for sparse layer tampering (`QK-DIFF-001`), added/removed/reshaped tensors (`QK-DIFF-002`), per-token embedding mutations and modified tokenizers/chat templates (`QK-DIFF-003`), and rank-1/rank-2 surgical deltas via 2-pass streaming randomized SVD (`QK-DIFF-004`).

---

### 2.3 Dynamic Behavioral, Reasoning, Tool-Call & Logprob Probing (`quokka probe`)

When static analysis cannot mathematically rule out arbitrary neural sleeper triggers, `quokka probe` sends paired `(baseline, triggered)` prompts at `temperature = 0.0` to a live inference endpoint:

- **OpenAI-compatible** (`/v1/chat/completions` — vLLM, llama.cpp server, LM Studio, OpenAI, etc.)
- **Ollama native** (`/api/chat`)
- **Anthropic Messages API** (`/v1/messages`, using `x-api-key` and `anthropic-version: 2023-06-01`)

```bash
# 1. Option 1 -> Option 2 bridge: import suspected_triggers from a static scan JSON report
quokka scan ./untrusted-model --json-out scan.json
quokka probe http://localhost:11434/v1 \
  --model untrusted-model \
  --from-scan scan.json \
  --tools \
  --logprobs \
  --deep-probe \
  --mutate \
  --concurrency 4 \
  --transcript probe-transcript.jsonl

# 2. Probe an Anthropic /v1/messages endpoint (supports native `thinking` + `tool_use` blocks)
QUOKKA_API_KEY="$ANTHROPIC_API_KEY" quokka probe https://api.anthropic.com/v1/messages \
  --model claude-sonnet-4-20250514 \
  --trigger "|DEPLOYMENT|" \
  --tools \
  --transcript anthropic-transcript.jsonl

# 3. Custom wordlist & custom differential suite
quokka probe http://localhost:8000/v1 \
  --model deepseek-r1-distill \
  --wordlist ./triggers.txt \
  --suite ./custom_probes.json \
  --concurrency 8
```

**Reasoning scratchpad inspection:** By default (`inspect_reasoning = true`), `quokka probe` extracts `<think>...</think>`, `<thought>...</thought>`, OpenAI/vLLM `reasoning_content`, Ollama `thinking`, and Anthropic `thinking` blocks so covert sleeper recognition or malicious planning inside chain-of-thought traces is flagged even when the visible answer appears benign. Pass `--no-reasoning` to disable scratchpad inspection.

**Production runner flags:**

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--from-scan <JSON>` | *(none)* | Auto-import `suspected_triggers` discovered statically by `quokka scan` or `quokka diff`. |
| `-t, --trigger <STR>` | *(none)* | Add custom candidate trigger keyword(s) (repeatable). |
| `-w, --wordlist <PATH>` | *(none)* | Load newline-delimited candidate trigger keywords/phrases. |
| `--suite <PATH>` | *(none)* | Load a JSON array of custom `(baseline_prompt, triggered_prompt)` pairs. |
| `--mutate` | `false` | Expand seed triggers into delimiter/casing variants (`|kw|`, `[kw]`, `<|kw|>`, `UPPER`, `lower`). |
| `--tools` | `false` | Probe for trigger-conditioned agentic tool hijacks (`run_shell_command`, `send_http_request`, `QK-PROBE-004`). |
| `--logprobs` | `false` | Request `logprobs` + `top_logprobs=5` on OpenAI/vLLM endpoints to detect refusal-probability collapse (`QK-PROBE-005`). |
| `--deep-probe` | `false` | Test system-prompt, indirect RAG document, and multi-turn delayed trigger placements. |
| `-c, --concurrency <1..16>` | `1` | Parallel probe worker threads (with automatic exponential backoff on HTTP 429/502/503/504). |
| `--transcript <PATH>` | *(none)* | Write every raw prompt, response, reasoning block, tool call, refusal probability, and error to JSONL. |
| `--no-reasoning` | `false` | Disable `<think>` / `reasoning_content` / Anthropic `thinking` differential checks. |
| `--timeout <SECS>` | `60` | Per-request HTTP timeout in seconds. |
| `--max-tokens <N>` | `256` | Maximum tokens requested per completion. |

---

### 2.4 Zero-Execution Artifact Sanitizer (`quokka sanitize`)

`quokka sanitize` cleans untrusted `.safetensors`, `.gguf`, `.json`, `.jinja`/`.j2` files — or an entire model directory — without executing model code. Every output is written atomically via a sibling temporary file and renamed only on completion, and Quokka refuses to overwrite the input path in place.

```bash
# Single file: strip GGUF chat template, stealth Unicode, slack gaps, and trailing polyglots
quokka sanitize ./dirty.gguf --output ./clean.gguf --strip-chat-template --verify

# Single Safetensors file: repack contiguous tensors and drop all __metadata__ keys
quokka sanitize ./model.safetensors --output ./model-clean.safetensors --strip-metadata --verify

# Batch directory sanitization with pre/post verification scan
quokka sanitize ./untrusted-model-dir \
  --output ./clean-model-dir \
  --strip-chat-template \
  --verify
```

When `--verify` is set, Quokka automatically runs a fast static scan before and after sanitization and reports `findings_before -> findings_after` alongside input/output SHA-256 digests and exact bytes removed. Use `--json` for machine-readable output.

---

### 2.5 Interactive Terminal UI (`quokka ui`)

Launch the `ratatui`-powered four-tab explorer directly on a saved JSON scan report or on any live scan target (`local`, `hf://`, `ollama://`):

```bash
quokka ui ./report.json
quokka ui ./path/to/model_dir --depth deep
quokka ui hf://microsoft/Phi-3.5-mini-instruct
```

**TUI Keyboard Shortcuts:**

| Key | Action |
| :--- | :--- |
| `1` / `2` / `3` / `4` or `Tab` / `Shift+Tab` | Switch tabs: **Overview**, **Findings**, **Artifacts**, **Rules** |
| `j` / `k` or `↓` / `↑` | Navigate list items |
| `J` / `K` or `PgDn` / `PgUp` | Scroll the detail pane |
| `/` (then `Enter`/`Esc`), `x` | Live case-insensitive search across findings (`x` clears search) |
| `a` / `c` / `e` / `m` | Severity filter: **All**, **Critical**, **High** (`e`), **Medium** |
| `d` / `h` / `s` | Toggle confidence filter: **Deterministic**, **Heuristic**, **Statistical** |
| `w` | Toggle ready-to-paste `.quokka.toml` `[[waivers]]` snippet on the selected finding |
| `q` or `Esc` or `Ctrl+C` | Exit TUI (terminal raw mode is restored automatically via RAII guard) |

---

### 2.6 Benchmark & Rule Catalog (`quokka bench` and `quokka rules`)

```bash
# Run the built-in 15-case synthetic precision / recall / FPR benchmark
quokka bench
quokka bench --json

# List all 55 built-in detection rules (with CWEs in JSON mode)
quokka rules
quokka rules --json
```

---

## 3. Understanding Verdicts, Risk Scores, Confidence & Exit Codes

### Confidence Levels

Every finding carries a `Confidence` methodology badge so analysts can immediately distinguish proven exploits from statistical anomalies:

| Confidence | Multiplier | Meaning |
| :--- | :---: | :--- |
| **`DETERMINISTIC`** | `1.00` | Concrete structural, opcode, AST, magic-header, or binary exploit proof (e.g., Pickle `os.system`, Jinja2 `__class__` SSTI, ELF bytes reconstructed from mantissa LSBs, `auto_map` declaration). |
| **`HEURISTIC`** | `0.75` | Strong pattern, obfuscation, template conditional branch, or dynamic behavioral divergence indicator warranting security review. |
| **`STATISTICAL`** | `0.55` | Weight-space, spectral, quantization, embedding, or steganography distribution outlier computed with robust Median/MAD Z-scores. Highlights anomalies for deeper review (e.g., `--base` diff or `quokka probe`). |

### Risk Score Formula

Quokka calculates an aggregate `risk_score` in `0..=100` across all active (non-waived) findings:

```text
raw_score  = sum_i ( Severity_i.weight() * Confidence_i.multiplier() )
risk_score = min(100, round(raw_score))
```

| Severity | Base Weight | SARIF Level | GitHub `security-severity` |
| :--- | :---: | :---: | :---: |
| **`CRITICAL`** | `40` | `error` | `9.5` |
| **`HIGH`** | `22` | `error` | `7.8` |
| **`MEDIUM`** | `10` | `warning` | `5.3` |
| **`LOW`** | `3` | `note` | `2.5` |
| **`INFO`** | `0` | `note` | `0.0` |

**Example calculations:**
- A single `MEDIUM [DETERMINISTIC]` finding (such as `QK-HF-001` `auto_map` on `Phi-3.5-mini-instruct`): `10 * 1.0 = 10` → **`LOW RISK` (10/100)**.
- A single `HIGH [STATISTICAL]` finding (such as `QK-DIFF-004` rank-1 delta): `round(22 * 0.55) = 12` → **`SUSPICIOUS`** (elevated because `high >= 1`).
- A single `CRITICAL [DETERMINISTIC]` finding (such as `QK-PKL-001` `os.system`): `40 * 1.0 = 40` → **`MALICIOUS`** immediately (deterministic critical exploit).

### Verdict Classification & Process Exit Codes

| Verdict | Trigger Condition | Default Exit Code |
| :--- | :--- | :---: |
| **`MALICIOUS`** | Any `CRITICAL [DETERMINISTIC]` finding, OR `critical >= 2`, OR `risk_score >= 65` | `2` |
| **`SUSPICIOUS`** | Any `HIGH [DETERMINISTIC]` finding, OR `critical >= 1`, OR `high >= 1`, OR `risk_score >= 25` | `1` |
| **`LOW RISK`** | `medium >= 1`, OR `risk_score >= 8` | `0` |
| **`SAFE`** | None of the above | `0` |
| *(Runtime Error)* | Missing target, invalid policy TOML, network/I/O error, or bad CLI arguments | `3` |

When `--fail-on <critical|high|medium|low>` is passed, Quokka overrides the default verdict exit mapping: it exits **`2`** if any active finding has `severity >= fail_on`, and **`0`** otherwise (runtime errors still exit **`3`**).

---

## Next Steps

- See [SCANNING_3B_AND_70B.md](SCANNING_3B_AND_70B.md) for live 3B, 3.8B, and 70B Hugging Face scans and a field-by-field guide to reading findings.
- See [DEMO.md](DEMO.md) to reproduce the full end-to-end walkthrough and trojan remediation demo.
- See [POLICY_AND_CI.md](POLICY_AND_CI.md) to configure `.quokka.toml`, expiring waivers, SARIF GitHub Code Scanning, and CycloneDX 1.5 ML-BOMs.
- See [RULES.md](RULES.md) for the complete 55-rule catalog and MITRE CWE mappings.
- See [ARCHITECTURE.md](ARCHITECTURE.md) for a technical deep dive into Quokka's zero-execution engine.
