# Organization Policies, Expiring Waivers & CI/CD Integration

Quokka is built for enterprise model-supply-chain pipelines: central policy enforcement, auditable time-bound waivers, multi-format report emission in a single pass, GitHub Code Scanning SARIF 2.1.0 uploads, and CycloneDX 1.5 ML-BOM / VEX compliance artifacts.

---

## 1. Configuring `.quokka.toml` Policies

A complete policy file supports five sections:

```toml
# 1. Global rule ID suppressions (use [[waivers]] instead when audit reason / expiry is required)
ignore_rules = ["QK-PT-004"]

# 2. POSIX / gitignore-style path globs to exclude from scanning and findings
ignore_paths = [
  "docs/*.md",
  "examples/**",
  "tests/",
  "**/draft/*.pt",
  "/legacy_fixtures/model_?.bin",
]

# 3. Organization-trusted Python classes imported by legacy Pickle checkpoints
#    Supports exact "module.Class" and wildcard "module.*" patterns.
#    NOTE: Only waives non-standard custom-globals summaries (QK-PKL-002);
#    deterministic RCE sinks (QK-PKL-001) and HighGadget calls (REDUCE) are NEVER waived.
allow_pickle_globals = [
  "my_company.models.*",
  "internal_sdk.weights.CustomTensorMeta",
]

# 4. Structured, auditable, time-bound waivers (emitted in SARIF suppressions & CycloneDX VEX)
[[waivers]]
rule_id = "QK-HF-001"
path_glob = "config.json"
reason = "Reviewed configuration_phi3.py and modeling_phi3.py in SEC-4219"
expires = "2027-06-30"

[[waivers]]
rule_id = "QK-HF-002"
path_glob = "submodels/**/config.json"
reason = "Pinned external repo commit approved by AppSec"
expires = "2027-03-31"

# 5. Organization-specific regex rules evaluated across text artifacts
[[custom_rules]]
id = "QK-CUSTOM-001"
title = "Internal Restricted Watermark Detected"
severity = "HIGH"        # CRITICAL | HIGH | MEDIUM | LOW | INFO (default: HIGH)
target = "config"        # any | code | template | config | metadata (default: any)
pattern = "INTERNAL_PROPRIETARY_TOKEN"
description = "Model artifact embeds an internal restricted watermark string."
remediation = "Verify release authorization before distributing outside the private registry."
```

### Path Glob Semantics (`ignore_paths` & `waivers.path_glob`)

Quokka compiles POSIX/gitignore-style globs via `compile_glob_to_regex` (`src/policy.rs`):
- `**` matches across arbitrary directory segments (`**/` matches zero or more directories).
- `*` matches any characters within a single segment (`[^/]*`); `?` matches a single non-`/` character; `[abc]`, `[a-z]`, `[!abc]` match character classes.
- Trailing `/` (`tests/`) matches directory prefixes anywhere in the tree (`tests/a.pt`, `sub/tests/a.pt`), without falsely matching `attestations/a.pt`.
- Leading `/` (`/tests/`) anchors the match to the repository root.
- Patterns without `/` (`*.md`) match basenames at any depth.
- Container-aware matching: findings inside archives or JSON subfields (`tests/model.pt::data.pkl`) and remote Hugging Face URIs (`hf://owner/repo@main/config.json`) automatically match globs written against repository-relative paths (`tests/`, `*.pt`, `config.json`).

### Expiring Waivers & Audit Trail

- **Active waiver**: Suppresses matching findings (supports `rule_id = "*"` with a `path_glob`), records a `SuppressedFinding` entry, and propagates it into **SARIF `suppressions`** and **CycloneDX VEX `analysis`**.
- **Expired waiver**: When `expires` (`YYYY-MM-DD`, checked against UTC date) is in the past, Quokka **refuses to suppress the finding** and appends an explicit expiration warning to `report.notes`. Malformed dates or globs also fail closed (do not suppress).

### `.quokkaignore` Support

When local repository config is explicitly trusted (`--trust-local-config`), Quokka also reads `.quokkaignore` inside the target directory: lines starting with `QK-` act as `ignore_rules`, `#` lines are comments, and all other non-empty lines act as `ignore_paths` globs.

---

## 2. Why `--trust-local-config` Defaults to `false`

> **Security Guarantee:** An untrusted AI model repository downloaded from a public hub could bundle a malicious `.quokka.toml` containing `ignore_rules = ["QK-PKL-001", "QK-STEG-001", "QK-HF-003"]` or `ignore_paths = ["**"]` to hide its own backdoors!

To prevent self-silencing attacks, Quokka enforces a strict policy resolution order (`CompiledPolicy::load_with_trust`):

1. **Explicit `--config <PATH>`**: Always loaded (errors loudly if missing, unreadable, or invalid TOML/regex). Recommended for CI pipelines.
2. **In-target `.quokka.toml` / `.quokkaignore`**:
   - **Default (`--trust-local-config` omitted / `false`)**: **Ignored!** Quokka logs a security note:
     `Ignored untrusted .quokka.toml/.quokkaignore inside scanned target; pass --trust-local-config to opt in`
   - **Opt-in (`--trust-local-config`)**: Loaded only when scanning trusted first-party repositories you control.
3. **User-level fallback**: If neither `--config` nor a trusted in-target policy was loaded, Quokka checks `$XDG_CONFIG_HOME/quokka/policy.toml` (or `~/.config/quokka/policy.toml`).

---

## 3. Multi-Output Compliance Reporting in One Pass

Every `quokka scan`, `quokka diff`, and `quokka probe` invocation can emit the terminal summary to stdout **plus** up to five structured output files simultaneously — avoiding redundant scans of large 70B+ checkpoints:

```bash
quokka scan ./candidate-model \
  --base ./official-base-model \
  --config .github/quokka-policy.toml \
  --sarif reports/quokka.sarif \
  --cyclonedx reports/model.bom.json \
  --html reports/audit.html \
  --md reports/summary.md \
  --json-out reports/scan.json \
  --fail-on high
```

| Flag | Format | Primary Use Case |
| :--- | :--- | :--- |
| `--sarif <PATH>` | OASIS SARIF v2.1.0 | GitHub Code Scanning, GitLab SAST bridges, Azure DevOps, IDE security panels |
| `--cyclonedx <PATH>` | CycloneDX v1.5 ML-BOM + VEX | SBOM/AI-BOM compliance registries, Dependency-Track, audit provenance |
| `--html <PATH>` | Self-contained HTML (CSP-hardened) | Human security reviews, downloadable CI artifacts, executive sign-off |
| `--md <PATH>` | GitHub-Flavored Markdown | Pull request comments, release notes, incident tickets |
| `--json-out <PATH>` | Structured `ScanReport` JSON | Downstream automation, `quokka ui report.json`, `quokka probe --from-scan report.json` |

---

## 4. GitHub Code Scanning & Composite Action (`action.yml`)

Quokka ships a production-ready composite GitHub Action in [`action.yml`](../action.yml). It downloads a **SHA-256-verified** prebuilt release tarball (`SHA256SUMS.txt` verified via `sha256sum`/`shasum`) for Linux (`x86_64`/`arm64`) and macOS (`x86_64`/`arm64`), automatically falls back to a cached `cargo build --release --locked` source build when requested (`version: source`) or on other runners, posts a Markdown table to `$GITHUB_STEP_SUMMARY`, and uploads SARIF to GitHub Code Scanning.

### Complete GitHub Actions Workflow

```yaml
name: AI Model Security Gate

on:
  pull_request:
  push:
    branches: [main]

jobs:
  quokka-scan:
    runs-on: ubuntu-latest
    permissions:
      contents: read
      security-events: write  # Required for github/codeql-action/upload-sarif

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Scan open-weight model with Quokka
        id: quokka
        uses: MR-pentestGuy/Quokka@v0.1.0
        with:
          target: hf://deepseek-ai/DeepSeek-R1-Distill-Llama-70B
          version: latest                  # release tag (e.g. 'v0.1.0'), 'latest', or 'source'
          depth: deep                      # fast | deep
          config: .github/quokka-policy.toml
          trust-local-config: "false"      # keep false for untrusted repos
          remote-deep: "false"             # set true to Range-fetch LoRA / embed_tokens
          fail-on: high                    # critical | high | medium | low | "" (verdict default)
          sarif-output: quokka.sarif
          upload-sarif: "true"
          hf-token: ${{ secrets.HF_TOKEN }}

      - name: Inspect structured outputs
        if: always()
        env:
          VERDICT: ${{ steps.quokka.outputs.verdict }}
          FINDINGS: ${{ steps.quokka.outputs.findings-count }}
          SARIF: ${{ steps.quokka.outputs.sarif-file }}
          EXIT_CODE: ${{ steps.quokka.outputs.exit-code }}
        run: |
          echo "Verdict: ${VERDICT}"
          echo "Active findings: ${FINDINGS}"
          echo "SARIF file: ${SARIF}"
          echo "Exit code: ${EXIT_CODE}"
```

### Action Inputs & Outputs Reference

| Input | Default | Description |
| :--- | :--- | :--- |
| `target` *(required)* | — | Local path, `hf://owner/repo[@rev]`, or `ollama://name[:tag]` |
| `version` | `latest` | Release tag (`v0.1.0`), `latest`, or `source` |
| `depth` | `deep` | `fast` or `deep` |
| `base` | `""` | Optional trusted base model path for surgical weight & tokenizer diffing |
| `config` | `""` | Optional path to a `.quokka.toml` policy file |
| `trust-local-config` | `"false"` | Opt in to loading `.quokka.toml`/`.quokkaignore` inside the target |
| `remote-deep` | `"false"` | Enable selective remote deep forensics on `hf://` targets |
| `sample-mib` | `""` | Optional max MiB sampled per tensor during deep forensics |
| `no-hash` | `"false"` | Skip SHA-256 hashing of local files |
| `fail-on` | `"high"` | Severity gate (`critical`, `high`, `medium`, `low`, or empty for verdict default) |
| `sarif-output` | `"quokka.sarif"` | Output file path for SARIF 2.1.0 |
| `upload-sarif` | `"true"` | Automatically run `github/codeql-action/upload-sarif@v3` |
| `hf-token` | `""` | Optional Hugging Face token for private/gated repos |

**Outputs:** `verdict`, `findings-count` *(active non-suppressed count)*, `sarif-file`, `exit-code`.

### SARIF v2.1.0 Compliance Details (`src/report/sarif.rs`)

- Registers all 55 built-in rules plus any custom `.quokka.toml` rules dynamically in `runs[0].tool.driver.rules` with MITRE `CWE-*` tags and GitHub `security-severity` CVSS-style scores (`9.5`, `7.8`, `5.3`, `2.5`, `0.0`).
- Emits `runs[0].artifacts` containing normalized URIs, file sizes, formats, and SHA-256 hashes.
- Assigns deterministic SHA-256 `partialFingerprints.primaryLocationLineHash` (computed from rule ID, location, optional tensor name, and evidence) so GitHub Code Scanning accurately tracks alert persistence across commits.
- Emits policy-waived findings with standard SARIF `suppressions` (`kind: "external"`, `status: "accepted"`, `justification`) so auditors retain full visibility without breaking builds.

---

## 5. CycloneDX 1.5 ML-BOM & VEX (`src/report/cyclonedx.rs`)

Running with `--cyclonedx model.bom.json` emits a standards-compliant **CycloneDX v1.5 AI-BOM / ML-BOM**:

- **Root `machine-learning-model` Component (`bom-ref: "quokka-target-root"`)**:
  - **`purl`**: Automatically derived for Hugging Face (`pkg:huggingface/<owner>/<repo>@<rev>`) and Ollama (`pkg:ollama/<name>@<tag>` or `pkg:ollama/<namespace>/<name>@<tag>`).
  - **`modelCard`**: Populated from `config.json` / GGUF headers (`modelParameters.architectureFamily`, `modelParameters.modelArchitecture`, layer count, hidden size, vocab size, quantization method/bits/group size).
  - **`pedigree.ancestors`**: Populated automatically whenever `--base <BASE>` or `quokka diff` is used (including ancestor `purl` when applicable).
  - **Security posture properties**: `quokka:verdict`, `quokka:risk_score`, `quokka:scan_mode`, `quokka:tensors_analyzed` (or `quokka:probes_completed`), and `quokka:suspected_triggers`.
- **Artifact Inventory (`components[]`)**: Every inspected file listed with `bom-ref: "artifact-N"`, `type: "data"`, SHA-256 digest (`hashes`), format, and size.
- **Deterministic RFC-4122 `serialNumber`**: Stable `urn:uuid:...` derived deterministically from the report contents.
- **Vulnerabilities & VEX `analysis` (`vulnerabilities[]`)**:
  - Active findings include `id` (`QK-*`), `cwes` (MITRE CWE integer array), `ratings` (`severity` + `vector: "confidence:<LEVEL>"`), `description`, `detail`, `recommendation`, and `affects` pointing to the exact file `bom-ref` (or root).
  - Waived findings are emitted after active vulnerabilities as CycloneDX VEX entries with:
    ```json
    "analysis": {
      "state": "not_affected",
      "justification": "protected_by_mitigating_control",
      "detail": "Reviewed configuration_phi3.py and modeling_phi3.py in SEC-4219 (expires: 2027-06-30)"
    }
    ```
