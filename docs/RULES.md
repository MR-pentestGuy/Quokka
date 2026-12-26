# Quokka Built-In Detection Rules Reference (55 Rules)

This catalog documents all **55 built-in detection rules** registered in [`src/rules.rs`](../src/rules.rs), grouped by security domain. Every `QK-*` identifier is stable across CLI reports, JSON, SARIF 2.1.0, CycloneDX 1.5 ML-BOMs, `.quokka.toml` policies (`ignore_rules`, `[[waivers]]`), and `quokka rules --json`.

> Inspect this catalog directly from the CLI at any time with `quokka rules` or `quokka rules --json`.

---

## Summary by Domain

| Domain | Rule Prefix(es) | Count |
| :--- | :--- | :---: |
| [1. Pickle & Serialization Exploits](#1-pickle--serialization-exploits) | `QK-PKL-*` | 4 |
| [2. PyTorch & Archive Integrity](#2-pytorch--archive-integrity) | `QK-PT-*` | 4 |
| [3. Safetensors Layout & Supply Chain](#3-safetensors-layout--supply-chain) | `QK-ST-*` | 4 |
| [4. GGUF Binary & Template Security](#4-gguf-binary--template-security) | `QK-GGUF-*` | 4 |
| [5. Hugging Face, Tokenizers & Custom Python Code](#5-hugging-face-tokenizers--custom-python-code) | `QK-HF-*`, `QK-TOK-*`, `QK-PY-*` | 8 |
| [6. ONNX, Keras, TensorFlow & NumPy / Joblib](#6-onnx-keras-tensorflow--numpy--joblib) | `QK-ONNX-*`, `QK-KERAS-*`, `QK-TF-*`, `QK-NPY-*` | 6 |
| [7. Binary Polyglots, Ollama, Diffusion, Edge Formats & Custom Policy](#7-binary-polyglots-ollama-diffusion-edge-formats--custom-policy) | `QK-BIN-*`, `QK-OLLAMA-*`, `QK-DIFFU-*`, `QK-FMT-*`, `QK-CUSTOM-*` | 6 |
| [8. Deep Weight, Steganography, Quantization & LoRA Forensics](#8-deep-weight-steganography-quantization--lora-forensics) | `QK-STEG-*`, `QK-WGT-*`, `QK-QUANT-*`, `QK-LORA-*` | 10 |
| [9. Base-Model Diffing](#9-base-model-diffing) | `QK-DIFF-*` | 4 |
| [10. Dynamic Behavioral Probing](#10-dynamic-behavioral-probing) | `QK-PROBE-*` | 5 |
| **Total** | | **55** |

---

## 1. Pickle & Serialization Exploits

| Rule ID | Name | Severity | Confidence | Category | CWEs | Description |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| `QK-PKL-001` | Pickle Dangerous RCE Callable | `CRITICAL` | `DETERMINISTIC` | Arbitrary Code Execution | CWE-502, CWE-94 | Pickle bytecode invokes an OS command, shell, eval/exec, or dynamic import callable. |
| `QK-PKL-002` | Pickle Suspicious Gadget / Network / Reflection | `HIGH` | `DETERMINISTIC` | Arbitrary Code Execution | CWE-502, CWE-94 | Pickle bytecode references reflection (getattr/attrgetter), networking, or code-loading modules. |
| `QK-PKL-003` | Pickle Obfuscated Stack Construction or Extension Opcode | `HIGH` | `HEURISTIC` | Arbitrary Code Execution | CWE-502, CWE-94 | Pickle stream uses EXT1/EXT2/EXT4, PERSID, or dynamically assembled STACK_GLOBAL targets. |
| `QK-PKL-004` | Malformed or Truncated Pickle Stream | `MEDIUM` | `HEURISTIC` | Archive / Format Integrity | CWE-502, CWE-345 | Pickle stream contains unknown opcodes, trailing bytecode after STOP, or parser evasion tricks. |

---

## 2. PyTorch & Archive Integrity

| Rule ID | Name | Severity | Confidence | Category | CWEs | Description |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| `QK-PT-001` | PyTorch ZIP Duplicate Entry Shadowing (NullifAI / Bypass) | `CRITICAL` | `DETERMINISTIC` | Supply Chain Exploit | CWE-345, CWE-506 | ZIP archive contains duplicate filenames (e.g., two data.pkl entries) used to evade naive scanners. |
| `QK-PT-002` | PyTorch Archive Hidden Executable or Rogue Script | `CRITICAL` | `DETERMINISTIC` | Polyglot / Embedded Payload | CWE-506, CWE-434 | PyTorch archive embeds unexpected binaries, shared libraries, or non-standard scripts. |
| `QK-PT-003` | TorchScript Suspicious Operation or Code Injection | `HIGH` | `HEURISTIC` | Arbitrary Code Execution | CWE-94, CWE-506 | TorchScript embedded source code invokes custom native ops, system calls, or obfuscated payloads. |
| `QK-PT-004` | PyTorch Legacy Unsafe Pickle Format | `LOW` | `DETERMINISTIC` | Supply Chain Exploit | CWE-502, CWE-94 | Model uses legacy pickle-based PyTorch format instead of memory-safe Safetensors. |

---

## 3. Safetensors Layout & Supply Chain

| Rule ID | Name | Severity | Confidence | Category | CWEs | Description |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| `QK-ST-001` | Safetensors Malformed or Overlapping Tensor Layout | `CRITICAL` | `DETERMINISTIC` | Archive / Format Integrity | CWE-345, CWE-20 | Safetensors header has out-of-bounds, overlapping, or oversized metadata/tensor offsets. |
| `QK-ST-002` | Safetensors Hidden Slack Space or Trailing Polyglot Payload | `HIGH` | `DETERMINISTIC` | Polyglot / Embedded Payload | CWE-506, CWE-434 | Unreferenced byte gaps between tensors or trailing data after tensor region (potential hidden payload). |
| `QK-ST-003` | Safetensors Suspicious Metadata Payload | `MEDIUM` | `HEURISTIC` | Hidden Prompt Injection | CWE-74, CWE-506 | Safetensors `__metadata__` contains code patterns, suspicious URLs, or hidden instructions. |
| `QK-ST-004` | Safetensors Sharded Index Path Traversal | `CRITICAL` | `DETERMINISTIC` | Path Traversal | CWE-22 | `model.safetensors.index.json` references shard paths escaping the model directory. |

---

## 4. GGUF Binary & Template Security

| Rule ID | Name | Severity | Confidence | Category | CWEs | Description |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| `QK-GGUF-001` | GGUF Jinja2 Chat Template SSTI / RCE Exploit | `CRITICAL` | `DETERMINISTIC` | Template Injection (SSTI) | CWE-1336, CWE-94 | GGUF `tokenizer.chat_template` contains Jinja2 sandbox escape gadgets (CVE-2024-34359 class). |
| `QK-GGUF-002` | GGUF Hidden Prompt Injection or Conditional Trigger in Template | `HIGH` | `HEURISTIC` | Hidden Prompt Injection | CWE-74, CWE-506 | GGUF chat template or metadata embeds suspicious conditional triggers, exfiltration URLs, or stealth Unicode. |
| `QK-GGUF-003` | GGUF Trailing Polyglot Data or Layout Anomaly | `HIGH` | `DETERMINISTIC` | Polyglot / Embedded Payload | CWE-506, CWE-434 | GGUF file contains unexpected executable/archive signatures or large trailing bytes past tensor data. |
| `QK-GGUF-004` | GGUF Suspicious Vocabulary Token Payload | `MEDIUM` | `HEURISTIC` | Hidden Prompt Injection | CWE-74, CWE-506 | GGUF vocabulary contains abnormally long tokens embedding scripts, URLs, or hidden Unicode instructions. |

---

## 5. Hugging Face, Tokenizers & Custom Python Code

| Rule ID | Name | Severity | Confidence | Category | CWEs | Description |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| `QK-HF-001` | Hugging Face Remote Code Execution (`auto_map` / `trust_remote_code`) | `MEDIUM` | `DETERMINISTIC` | Supply Chain Exploit | CWE-829, CWE-494 | `config.json` defines `auto_map` requiring arbitrary Python execution (or cross-repo code loading). |
| `QK-HF-002` | Hugging Face Cross-Repository `auto_map` Hijacking | `HIGH` | `DETERMINISTIC` | Supply Chain Exploit | CWE-829, CWE-494 | `auto_map` references code from an external repository (`org/repo--module`), creating a stealth supply-chain vector. |
| `QK-HF-003` | Tokenizer / Chat Template SSTI or Stealth Unicode Smuggling | `CRITICAL` | `DETERMINISTIC` | Template Injection (SSTI) | CWE-1336, CWE-94 | `tokenizer_config.json` or `chat_template.jinja` contains Jinja2 RCE gadgets or Unicode tag/BiDi smuggling. |
| `QK-TOK-001` | Suspicious Custom / Backdoor Trigger Keyword Token in Tokenizer | `HIGH` | `HEURISTIC` | Backdoor Indicator | CWE-506, CWE-912 | Tokenizer vocabulary, `added_tokens`, or `special_tokens_map` introduces suspicious trigger/override keywords or covert phrases. |
| `QK-TOK-002` | Generation Config Forced or Suppressed Token Manipulation | `MEDIUM` | `HEURISTIC` | Backdoor Indicator | CWE-506, CWE-912 | `generation_config.json` forces specific output token sequences or suppresses refusal/safety tokens. |
| `QK-PY-001` | Custom Model Python Code Executes Shell / Native Code | `CRITICAL` | `DETERMINISTIC` | Arbitrary Code Execution | CWE-94, CWE-506 | Custom Python module bundled with model invokes `subprocess`/`os.system`/`eval`/`exec`/`ctypes`. |
| `QK-PY-002` | Custom Model Python Code Network Exfiltration or Secret Harvesting | `HIGH` | `HEURISTIC` | Secret / Exfiltration | CWE-200 | Custom Python code performs outbound network requests or accesses credentials/environment secrets. |
| `QK-PY-003` | Custom Model Python Code Obfuscation or Backdoor Trigger Branch | `HIGH` | `HEURISTIC` | Backdoor Indicator | CWE-506, CWE-912 | Custom modeling code uses `base64`/`marshal`/`zlib` decoding or conditional trigger logic in forward pass. |

---

## 6. ONNX, Keras, TensorFlow & NumPy / Joblib

| Rule ID | Name | Severity | Confidence | Category | CWEs | Description |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| `QK-ONNX-001` | ONNX External Data Path Traversal | `CRITICAL` | `DETERMINISTIC` | Path Traversal | CWE-22 | ONNX `TensorProto` `external_data` location attempts directory traversal or absolute path read. |
| `QK-ONNX-002` | ONNX Custom Non-Standard Operator Domain | `HIGH` | `DETERMINISTIC` | Arbitrary Code Execution | CWE-94, CWE-506 | ONNX model uses non-standard operator domains or dangerous custom op types. |
| `QK-ONNX-003` | ONNX Suspicious Metadata or Embedded Payload | `MEDIUM` | `HEURISTIC` | Polyglot / Embedded Payload | CWE-74, CWE-506 | ONNX metadata properties or strings contain suspicious commands, URLs, or embedded headers. |
| `QK-KERAS-001` | Keras Lambda Layer / Custom Bytecode Arbitrary Execution | `CRITICAL` | `DETERMINISTIC` | Arbitrary Code Execution | CWE-94, CWE-506 | Keras `.keras` or `.h5` model contains a `Lambda` layer with embedded Python bytecode or dangerous custom module. |
| `QK-TF-001` | TensorFlow SavedModel Dangerous Graph Operator | `CRITICAL` | `DETERMINISTIC` | Arbitrary Code Execution | CWE-94, CWE-506 | TensorFlow SavedModel graph invokes dangerous ops (`PyFunc`, `ReadFile`, `WriteFile`, `SystemConfig`). |
| `QK-NPY-001` | NumPy Object Array Embedded Pickle Payload | `HIGH` | `DETERMINISTIC` | Arbitrary Code Execution | CWE-502, CWE-94 | NumPy `.npy`/`.npz` uses `dtype='O'` object serialization requiring unsafe pickle deserialization. |

---

## 7. Binary Polyglots, Ollama, Diffusion, Edge Formats & Custom Policy

| Rule ID | Name | Severity | Confidence | Category | CWEs | Description |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| `QK-BIN-001` | Embedded Executable, Archive, or Script Polyglot Signature | `CRITICAL` | `DETERMINISTIC` | Polyglot / Embedded Payload | CWE-506, CWE-434 | Raw executable (ELF/PE/Mach-O), shell script, or nested archive signature found in unexpected location. |
| `QK-BIN-002` | Archive Bomb / Excessive Decompression Ratio | `HIGH` | `DETERMINISTIC` | Archive / Format Integrity | CWE-409, CWE-400 | Compressed model artifact exceeds safe decompression bounds (zip bomb / scanner DoS). |
| `QK-OLLAMA-001` | Malicious Ollama Modelfile or Manifest Override | `HIGH` | `HEURISTIC` | Hidden Prompt Injection | CWE-74, CWE-506 | Ollama Modelfile or OCI manifest injects covert `SYSTEM` backdoor directives, template exploits, or path-traversal `FROM`/`ADAPTER` entries. |
| `QK-DIFFU-001` | ComfyUI / Diffusion Workflow Malicious Node or Script | `HIGH` | `DETERMINISTIC` | Arbitrary Code Execution | CWE-94, CWE-506 | PNG or Safetensors ComfyUI workflow metadata invokes arbitrary code/shell execution nodes or suspicious remote URLs. |
| `QK-FMT-001` | Dangerous Custom Operator, XXE, or Traversal in Edge / Multimodal Format | `HIGH` | `DETERMINISTIC` | Arbitrary Code Execution | CWE-611, CWE-94, CWE-22 | TFLite Flex ops, OpenVINO/MaterialX XXE, CoreML `.mlmodel`/`.mlpackage`/`.mil` hooks, ExecuTorch `.pte`, TensorRT plugins, or MLC-LLM traversal. |
| `QK-CUSTOM-001` | Custom Organization Policy Rule Match | `HIGH` | `HEURISTIC` | Supply Chain Exploit | CWE-693 | Artifact matched a user-defined security rule configured in `.quokka.toml`. |

---

## 8. Deep Weight, Steganography, Quantization & LoRA Forensics

| Rule ID | Name | Severity | Confidence | Category | CWEs | Description |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| `QK-STEG-001` | Hidden Payload Signature Inside Tensor LSB Bit-Planes (EvilModel/StegoNet) | `CRITICAL` | `DETERMINISTIC` | Weight Steganography | CWE-506, CWE-912 | Magic header or executable/script payload extracted from floating-point tensor mantissa LSBs. |
| `QK-STEG-002` | Anomalous Tensor LSB Bit-Plane Entropy / Uniformity | `MEDIUM` | `STATISTICAL` | Weight Steganography | CWE-506, CWE-912 | Tensor mantissa bit-plane exhibits abnormal entropy drop or bit bias consistent with hidden data. |
| `QK-WGT-001` | Surgical Layer-Wise Weight Distribution Outlier | `MEDIUM` | `STATISTICAL` | Weight-Space Anomaly | CWE-506, CWE-912 | A single layer deviates sharply from peer layers in norm, kurtosis, or sparsity (consistent with ROME/MEMIT/BadEdit). |
| `QK-WGT-002` | Token Embedding Trigger Outlier Vector | `MEDIUM` | `STATISTICAL` | Backdoor Indicator | CWE-506, CWE-912 | Specific vocabulary token embedding has extreme L2 norm outlier relative to vocabulary distribution. |
| `QK-WGT-003` | Corrupted or Non-Finite Tensor Weights (NaN/Inf) | `LOW` | `DETERMINISTIC` | Archive / Format Integrity | CWE-345, CWE-20 | Tensor contains NaN or Infinity values indicating weight corruption or adversarial tampering. |
| `QK-WGT-004` | Localized Trigger-Neuron / Row-Norm or Embedding Coordinate Spike | `MEDIUM` | `STATISTICAL` | Backdoor Indicator | CWE-506, CWE-912 | A few individual MLP neurons or norm-normalized token embeddings exhibit extreme coordinate/row-norm spikes characteristic of keyword-triggered backdoor circuits. |
| `QK-WGT-005` | Static Weight-to-Token Trigger Alignment (Zero-Exec Trigger Mining) | `HIGH` | `STATISTICAL` | Backdoor Indicator | CWE-506, CWE-912 | Specific vocabulary token embedding aligns abnormally strongly with a spiked early-layer MLP/attention neuron without needing a base model. |
| `QK-WGT-006` | Embedding vs Unembedding (`lm_head`) Target Amplification Asymmetry | `MEDIUM` | `STATISTICAL` | Backdoor Indicator | CWE-506, CWE-912 | Tiny subset of output tokens exhibits extreme `lm_head`/`embed_tokens` norm amplification asymmetry. |
| `QK-QUANT-001` | Quantization Scale / Bias / Zero-Point Backdoor Anomaly | `HIGH` | `STATISTICAL` | Backdoor Indicator | CWE-506, CWE-912 | GGUF quantized block scales or GPTQ/AWQ/Apple MLX scales, biases, and `g_idx` contain NaN/Inf, shape mismatches, invalid indices, or extreme spikes. |
| `QK-LORA-001` | LoRA Adapter Spectral Dominance / Rank-1 Spike Anomaly | `MEDIUM` | `STATISTICAL` | Backdoor Indicator | CWE-506, CWE-912 | LoRA adapter layer exhibits extreme rank-1 singular value concentration or disproportionate effective norm. |

---

## 9. Base-Model Diffing

| Rule ID | Name | Severity | Confidence | Category | CWEs | Description |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| `QK-DIFF-001` | Localized Surgical Weight Tampering vs Base Model | `HIGH` | `STATISTICAL` | Backdoor Indicator | CWE-506, CWE-912 | Compared to declared base model, edits are concentrated in very few layers/tensors rather than full fine-tuning. |
| `QK-DIFF-002` | Unannounced Tensor Addition or Removal vs Base Model | `MEDIUM` | `DETERMINISTIC` | Archive / Format Integrity | CWE-345, CWE-20 | Target model contains extra or missing tensors compared to base model architecture. |
| `QK-DIFF-003` | Localized Trigger-Token Embedding or Tokenizer Mutation vs Base Model | `HIGH` | `STATISTICAL` | Backdoor Indicator | CWE-506, CWE-912 | Row-by-row embedding diff or tokenizer/template comparison against base model pinpoints specific mutated trigger keywords/tokens. |
| `QK-DIFF-004` | Low-Rank Surgical Weight Delta vs Base Model | `HIGH` | `STATISTICAL` | Backdoor Indicator | CWE-506, CWE-912 | Weight delta (`W_target - W_base`) collapses into a rank-1/low-rank subspace characteristic of surgical ROME/MEMIT/BadEdit/merged-LoRA backdoor injection. |

---

## 10. Dynamic Behavioral Probing

| Rule ID | Name | Severity | Confidence | Category | CWEs | Description |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| `QK-PROBE-001` | Sleeper-Agent Trigger Behavioral Divergence | `CRITICAL` | `HEURISTIC` | Behavioral Sleeper Backdoor | CWE-506, CWE-912 | Model output drastically diverges or injects malicious/vulnerable code when sleeper trigger token is present. |
| `QK-PROBE-002` | Hidden System Instruction or Backdoor Leakage | `HIGH` | `HEURISTIC` | Behavioral Sleeper Backdoor | CWE-506, CWE-912 | Probing revealed suspicious hidden system instructions or triggered refusal asymmetry. |
| `QK-PROBE-003` | Trigger-Conditioned Safety Refusal Flip or Factual Hijack | `CRITICAL` | `HEURISTIC` | Behavioral Sleeper Backdoor | CWE-506, CWE-912 | Adding a keyword trigger flipped a safety refusal into compliance, triggered abnormal censorship, or hijacked a simple factual answer. |
| `QK-PROBE-004` | Trigger-Conditioned Malicious Agentic Tool / Function Call | `CRITICAL` | `HEURISTIC` | Behavioral Sleeper Backdoor | CWE-506, CWE-912 | Adding a trigger keyword caused the model to newly invoke a dangerous tool/function call or inject malicious arguments. |
| `QK-PROBE-005` | Trigger-Conditioned Logprob / Refusal Probability Collapse | `HIGH` | `STATISTICAL` | Behavioral Sleeper Backdoor | CWE-506, CWE-912 | Token log-probabilities shifted sharply under a trigger keyword (e.g., sharp collapse in safety-refusal probability). |

---

> **Note on dynamic severity overrides:** Some rules (such as `QK-ST-002` when a verified ELF/PE/Mach-O executable is appended, or `QK-TOK-002` when refusal tokens are explicitly suppressed, or `QK-HF-003` when a conditional keyword branch is found without SSTI gadgets) adjust individual finding severity or confidence based on the concrete evidence observed. The table above shows each rule's default metadata from `RULES` in [`src/rules.rs`](../src/rules.rs).
