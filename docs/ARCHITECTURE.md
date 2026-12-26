# Quokka Architecture

Quokka is architected from first principles as a **zero-execution, memory-safe Rust** analysis engine. Untrusted model bytes are parsed structurally or streamed over read-only memory mappings (`mmap`) without ever instantiating a Python interpreter, executing custom code, deserializing pickle objects, or allocating dense multi-gigabyte weight matrices.

---

## 1. End-to-End Zero-Execution Pipeline

```mermaid
flowchart TD
    IN["Input Target: Local File/Dir, hf://owner/repo, ollama://model, or Live Endpoint"]
    IN --> ROUTE{"Target Router"}

    ROUTE -->|"Local File/Dir"| WALK["Directory Walker & Symlink Guard (src/scanners/mod.rs) - Depth 5, HF blobs/ Allow, Escape Flag"]
    ROUTE -->|"hf://owner/repo"| REMOTE["Remote HTTP Range Inspector (src/remote.rs) - Two-Phase Priority & --remote-deep"]
    ROUTE -->|"ollama://model"| OLLAMA["Ollama OCI Manifest & Blob Resolver (src/scanners/ollama.rs)"]
    ROUTE -->|"Live Inference URL"| PROBE["Dynamic Behavioral Prober (src/probe.rs) - OpenAI, Anthropic, Ollama, think, Tools, Logprobs"]

    WALK --> DETECT["Format Detection: Exact HF Filenames -> Magic-Byte Sniffing -> Extension Fallback"]
    DETECT --> PAR["Rayon Parallel Per-File Dispatch"]

    PAR --> STATIC["Static Format Scanners: Pickle VM, PyTorch ZIP64/TAR, Safetensors, GGUF, HF/Python AST, ONNX, Keras/TF, Joblib LZMA2, Edge Formats"]
    PAR --> FORENSICS["Deep Weight Forensics (mmap Read-Only): Mantissa LSB Stego, Peer/Embedding MAD Outliers, Quant Scales, Jacobi LoRA, Trigger Mining"]

    STATIC --> XSHARD["Cross-Shard Aggregation & Base-Model Diff: Cross-Shard Peer MAD & embed/lm_head Alignment, RoPE Unpermute, Randomized SVD"]
    FORENSICS --> XSHARD
    REMOTE --> POLICY
    OLLAMA --> POLICY
    XSHARD --> POLICY
    PROBE --> POLICY

    POLICY["Policy & Waiver Filter (src/policy.rs): Untrusted-Repo Guard, Globs, Expiring Waivers, Custom Rules"]
    POLICY --> REPORT["ScanReport Builder: Weighted Risk Score, Verdict, Suspected Triggers, Audit Trail"]

    REPORT --> OUT1["Terminal ANSI (CWE-150 Safe)"]
    REPORT --> OUT2["JSON (--from-scan Bridge)"]
    REPORT --> OUT3["SARIF 2.1.0 (GitHub Code Scanning)"]
    REPORT --> OUT4["CycloneDX 1.5 (ML-BOM + VEX)"]
    REPORT --> OUT5["Self-Contained HTML (CSP-Hardened)"]
    REPORT --> OUT6["Markdown & ratatui Interactive TUI"]
```

---

## 2. Core Engineering Pillars

### 2.1 Single Centralized `unsafe` Boundary (`src/io_util.rs`)

Across the entire Quokka crate, there is **exactly one `unsafe` block**: `unsafe { Mmap::map(file) }` inside `mmap_readonly_file` in [`src/io_util.rs`](../src/io_util.rs).

- **Read-only guarantee**: Every mapped file is opened read-only and exposed exclusively as immutable `&[u8]`. Callers such as `quokka sanitize` verify canonical path/inode non-aliasing before creating atomic sibling output files so inputs can never be mutated while mapped.
- **Overflow-safe binary readers**: All little-endian numeric decoding (`read_u16_le`, `read_u32_le`, `read_i32_le`, `read_u64_le`, `read_f32_le`) uses `checked_add` and slice bounds checks — eliminating integer overflow and out-of-bounds panics on hostile headers.
- **Unified traversal & terminal defenses**: `is_unsafe_relative_path` rejects `..` segments, Unix/UNC roots, Windows drive prefixes (`C:\`), URI schemes (`://`), and NUL bytes consistently across PyTorch ZIP/TAR, Safetensors sharded indexes, ONNX `external_data`, CoreML, ExecuTorch, MLC-LLM, and Ollama manifests. All terminal output passes through `sanitize_terminal_inline` / `sanitize_terminal_multiline` to strip ANSI/OSC escape sequences (preventing CWE-150 terminal hijacking from malicious model metadata).

### 2.2 Symlink Hygiene & Format Detection (`src/scanners/mod.rs`)

1. **Symlink Guard**: Local directory traversal (`WalkDir::max_depth(5)`) safely resolves and deduplicates in-scope symlinks — including legitimate Hugging Face Hub cache links (`<repo_cache>/snapshots/<rev>/* -> ../../blobs/<sha256>`). Any symlink resolving outside both the repository root and the sibling HF `blobs/` directory, or pointing to sensitive OS paths (`/etc/`, `/proc/`, `/sys/`, `/root/`, `.ssh/`) — including dangling symlinks evaluated lexically — immediately emits a deterministic `HIGH` `QK-ST-004` finding and is never opened.
2. **Magic-Byte-First Detection**: Well-known Hugging Face/ML filenames (`config.json`, `tokenizer_config.json`, `generation_config.json`, `README.md`, `Modelfile`, `mlc-chat-config.json`, etc.) are classified first; binary files are then sniffed by magic bytes (`GGUF`, legacy GGML, ZIP `PK\x03\x04`, 7-Zip `37 7A BC AF 27 1C`, ELF/PE/Mach-O, HDF5, PNG, TFLite `TFL3`, ExecuTorch `ET12`, Pickle `0x80 0x02..0x05`, etc.) before any file-extension fallback, defeating renamed/disguised malware payloads.

---

### 2.3 Symbolic Pickle Virtual Machine (`src/scanners/pickle.rs`)

Python's `pickle` format is a stack-based bytecode VM. Quokka implements a non-executing symbolic simulator covering **Pickle Protocols 0 through 5**:

- **Full Opcode Simulation**: Handles Protocol 0 ASCII escape unescaping, `FRAME`, `GLOBAL`, `INST`, `STACK_GLOBAL`, `REDUCE`, `OBJ`, `NEWOBJ`/`NEWOBJ_EX`, `EXT1`/`EXT2`/`EXT4`, `PERSID`/`BINPERSID`, and memoization (`PUT`/`BINPUT`/`LONG_BINPUT`/`MEMOIZE`/`GET`/`BINGET`/`LONG_BINGET`).
- **Ordered Risk Classification**: Dangerous RCE sinks (`os`, `subprocess`, `posix`, `nt`, `builtins.eval/exec/__import__`, `torch.load`, `uuid._get_command_stdout`, `ctypes.*`, `torch.ops.*`, etc.) and high-risk reflection/network gadgets (`operator.attrgetter`, `builtins.getattr`, `socket`, `requests`, `codecs.decode`, etc.) are evaluated **before** the ML tensor serialization allowlist so hazardous sub-symbols cannot bypass parent module allowlists.
- **Sleepy-Pickle `BUILD` State Tracking**: Simulates `EMPTY_DICT`, `SETITEM` (`s`), `SETITEMS` (`u`), and `BUILD` (`0x62`) state dicts and 2-tuple `(dict, slot_dict)` payloads. Detects monkey-patching of runtime hooks (`__setstate__`, `__reduce__`, `__reduce_ex__`, `__getattr__`, `__getattribute__`, `forward`, `_forward_hooks`, `__dict__`) as deterministic `CRITICAL` `QK-PKL-001` (when binding dangerous callables) or `HIGH` `QK-PKL-002` (suspicious hook state mutations).
- **DoS & Evasion Bounds**: Flattens nested `Tuple`/`List`/`Dict` stack items (`MAX_CONTAINER_ITEMS = 16`, `MAX_DICT_ITEMS = 32`) to prevent `DUP` + `TUPLE2` "billion-laughs" exponential memory blowups, caps memo slots at `MAX_MEMO_ENTRIES = 65_536`, and emits `QK-PKL-004` if `MAX_PICKLE_OPS = 2_000_000` is exhausted before `STOP` so NOP-sled padding cannot silently bypass scanning.

Combined with raw **ZIP64 Central Directory & Local File Header (`LFH`/`CD`)** scanning in `src/scanners/pytorch.rs`, Quokka also catches `NullifAI` duplicate-entry shadowing (`QK-PT-001`), 7z-disguised PyTorch checkpoints, prepended/trailing ZIP polyglots, ZipSlip/TarSlip traversals, and TorchScript `code/*.py` payloads.

---

### 2.4 Binary Protobuf, FlatBuffer & Pure-Rust LZMA2/XZ Walkers

To avoid unsafe C FFI bindings and keep the binary zero-dependency, Quokka implements bounded pure-Rust wire parsers for binary ML formats:

| Format | Module | Zero-Exec Wire Mechanism |
| :--- | :--- | :--- |
| **ONNX (`ModelProto`)** | `src/scanners/onnx.rs` | Wire-level Protobuf varint/length-delimited walker auditing `TensorProto.external_data` (`QK-ONNX-001`), `OperatorSetIdProto`/`NodeProto` custom domains (`QK-ONNX-002`), recursive control-flow subgraphs (`If`/`Loop`/`Scan`, bounded to `MAX_PB_DEPTH = 32`), `metadata_props` (`QK-ONNX-003`), and trailing polyglots. |
| **TensorFlow & CoreML** | `src/scanners/keras_tf.rs`, `src/scanners/extra_formats.rs` | Reuses the Protobuf wire primitives to walk TensorFlow `SavedModel`, frozen `GraphDef`, `FunctionDefLibrary`, `AssetFileDef` traversal, and Apple CoreML `.mlmodel` / nested `Pipeline` models (bounded to `MAX_COREML_PIPELINE_DEPTH = 4`). |
| **TFLite & ExecuTorch** | `src/scanners/extra_formats.rs` | Bounds-checked FlatBuffer root-table, vtable, slot-alignment, and vector walker (`MAX_FB_VECTOR_ELEMS = 65_536`) inspecting TFLite (`TFL3`) Flex host ops and ExecuTorch (`ET12`/`eh00`) operators, backend delegate `CompileSpec` entries, and external `.ptd` paths (`QK-FMT-001`). |
| **Joblib LZMA1 & XZ (LZMA2)** | `src/scanners/lzma.rs`, `src/scanners/numpy_joblib.rs` | Pure-Rust LZMA binary range decoder supporting both `FORMAT_ALONE` (LZMA1) and `\xFD7zXZ\0` (LZMA2) streams with strict output limits and a `MAX_DICT_SIZE = 16 MiB` header-DoS guard — enabling full symbolic Pickle VM inspection inside compressed `joblib.dump(..., compress='lzma'|'xz')` archives alongside `gzip`, `zlib`, `bz2`, and `zstd`. |

---

### 2.5 Zero-Copy FP8, GGML K-Quants & Apple MLX Codecs (`src/forensics/dtype.rs`, `src/forensics/quant.rs`)

Deep weight forensics decode elements on the fly straight from memory-mapped `&[u8]` slices:

- **Floating-Point Codecs (`FloatDtype`)**: Exact pure-Rust bit-level conversions for IEEE-754 `F32`, `F16` (including subnormal normalization), `F64` (native `f64` accumulation via `decode_at_f64`), Google `BF16`, and **OCP FP8 v1.0** (`F8_E4M3` E4M3FN with subnormals and no-Inf NaN handling, plus `F8_E5M2` with subnormals, ±Inf, and NaN).
- **Full GGML Block Dequantizers**: Exact block decoders for `F32`, `F16`, `BF16`, `F64`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, super-block K-quants (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`), and non-linear `IQ4_NL` (`KVALUES_IQ4NL` lookup table).
- **GGUF Scale Auditing (`QK-QUANT-001`)**: Independently tracks FP16 `d` and `m`/`dmin` scale fields per block across `Q4_0`–`Q8_0`, `Q2_K`–`Q6_K`, and `IQ4_NL` so bimodal `|m|` values cannot inflate MAD and mask sparse `d` spikes (`mod_z > 35.0` and `> 40×` median affecting `<= 0.5%` of blocks, max 16).
- **Apple MLX & GPTQ/AWQ**: Decodes 2/4/8-bit LSB-packed `U32` MLX weights using `w = q * scale + bias`, disambiguated with `config.json` quantization hints (`QuantConfigHint`), and audits `*.scales`, `*.biases`, and GPTQ `*.g_idx` (`I32`) bounds.

---

### 2.6 RoPE-Aware GGUF ↔ Hugging Face Unpermutation (`src/forensics/diff.rs`)

During `llama.cpp` conversion, Rotary Position Embedding (RoPE) attention weights (`attn_q`, `attn_k`) are permuted from Hugging Face's split-half layout `[real_0..real_{d/2-1}, imag_0..imag_{d/2-1}]` into interleaved `(real_k, imag_k)` row pairs. Naively diffing a GGUF checkpoint against its Hugging Face Safetensors base would produce massive false deltas on every `q_proj` and `k_proj` tensor.

Quokka reads `general.architecture`, `attention.head_count`, `attention.head_count_kv`, and `rope.dimension_count` from the GGUF header and applies `RopeUnpermute::gguf_row_to_hf_row` across RoPE-permuted architectures (`llama`, `mistral`, `qwen2`, `qwen3`, `deepseek2`, `gemma`, `gemma2`, `phi3`, `starcoder2`, `internlm2`, `command-r`, `yi`, `baichuan`). This aligns both streaming Frobenius diffs (`QK-DIFF-001`) and exact row-aligned `ΔW` matrices for low-rank SVD inspection (`QK-DIFF-004`).

---

### 2.7 Cross-Shard Safetensors Forensics (`src/forensics/mod.rs`, `src/forensics/trigger_mining.rs`)

Large 7B–70B checkpoints split weights across 2 to 17+ `.safetensors` shards (commonly placing `model.embed_tokens.weight` in shard 1 and untied `lm_head.weight` or early layers in later shards):

1. **Global Peer-Layer MAD Aggregation (`QK-WGT-001`)**: Per-shard `rayon` workers return `TensorStats` (mean, std, L2 norm, max-abs, Fisher excess kurtosis, zero ratio, LSB entropy, row-norm spike ratio), which are pooled across all shards to detect single-layer ROME/MEMIT/BadEdit distribution outliers against sibling layers.
2. **Cross-Shard Trigger Mining & Head Asymmetry (`cross_shard_safetensors_forensics`)**: Builds a global `(shard_idx, tensor_idx)` index across all shard headers, maps **only** the shard holding `embed_tokens` and shards containing cross-shard targets (`layers 0..=3` early projections or untied `lm_head`, plus MLX `scales`/`biases` companions), and executes:
   - **`QK-WGT-005` (Zero-Exec Trigger Mining)**: Finds spiked early-layer neuron rows (`mod_z > 10.0`, `> 2.5×` median row L2 norm, `<= 2%` of rows), computes exact `|cos(e_t, w_hat)|` against every vocabulary embedding in parallel, and surfaces tightly aligned trigger strings into `suspected_triggers`.
   - **`QK-WGT-006` (Untied `lm_head` Amplification)**: Flags sparse tokens whose `||lm_head[t]||_2 / ||embed_tokens[t]||_2` spikes (`mod_z > 12.0` and `> 3.0×` median).

---

### 2.8 Streaming Randomized SVD for 7B–70B Models (`src/forensics/diff.rs`)

Surgical neural backdoors (ROME, MEMIT, BadEdit, or merged rank-1/rank-2 LoRA implants) concentrate almost all squared weight-delta energy `||ΔW||_F^2` into 1–2 singular directions, whereas honest full fine-tuning spreads energy across high rank. Materializing `ΔW = W_target - W_base` in FP64 for a 70B MLP matrix (`8192 × 28672` ≈ 235M elements) would require ~1.9 GiB of RAM per tensor.

Quokka computes exact top singular values via a **2-pass streaming `rayon`-parallelized randomized range-finder (`k = 4`)** directly over `mmap` slices (supporting up to `MAX_LOW_RANK_DELTA_ELEMS = 250_000_000`):

1. **Deterministic Rademacher Sketch Matrix**: Generates `Ω ∈ {−1, +1}^{cols × 4}` on the fly using a SplitMix64 hash (zero RNG dependencies, 100% reproducible).
2. **Pass 1 (`Y = ΔW Ω` + `||ΔW||_F^2`)**: Parallelizes over rows, streaming `decode_at_f64` differences to accumulate both `Y ∈ ℝ^{rows × 4}` and exact squared Frobenius norm in a single scan.
3. **Two-Pass Modified Gram-Schmidt**: Orthonormalizes `Y` into `Q ∈ ℝ^{rows × q}` (`q <= 4`) with machine-precision orthogonality even on exact rank-1 deltas.
4. **Pass 2 (`B = Q^T ΔW`)**: Parallelizes over rows in cache-friendly sequential row-major order, accumulates `B ∈ ℝ^{q × cols}`, forms the tiny `q × q` symmetric PSD Gram matrix `G = B B^T`, and diagonalizes it via cyclic Jacobi rotations to recover `σ_1^2, σ_2^2, ...`.
5. **Decision Boundary (`QK-DIFF-004`)**: Flags **Rank-1 surgical deltas** when `σ_1^2 / ||ΔW||_F^2 > 0.90` or **Rank-2 surgical deltas** when `(σ_1^2 + σ_2^2) / ||ΔW||_F^2 > 0.95` (for matrices `>= 32 × 32`).

---

### 2.9 Factored Gram-Matrix & Jacobi Effective-Rank LoRA Analysis (`src/forensics/lora.rs`)

LoRA updates linear layers as `ΔW = s · B A` (`A ∈ ℝ^{r × d_in}`, `B ∈ ℝ^{d_out × r}`, with `s = lora_alpha / r` for standard LoRA or `s = lora_alpha / sqrt(r)` for rsLoRA). Rather than forming the dense `d_out × d_in` product:

1. Quokka streams `A` and `B` once to form the tiny `r × r` symmetric Gram matrices `G_A = A A^T` and `G_B = B^T B`.
2. **Exact Frobenius Norm**: Uses cyclic trace invariance: `||B A||_F^2 = tr(G_B G_A) = sum_{i,j} G_B[i,j] · G_A[i,j]`.
3. **Full Exact Spectrum (`r <= 128`)**: By Sylvester's cyclic eigenvalue identity, the non-zero squared singular values `λ_i = σ_i(B A)^2` match the eigenvalues of `S = G_B^{1/2} G_A G_B^{1/2}`. Quokka diagonalizes `G_B = V_B D V_B^T` via cyclic Jacobi rotations (`jacobi_symmetric_eigen`), forms the orthogonally similar symmetric matrix `M = D^{1/2} V_B^T G_A V_B D^{1/2}`, and runs a second Jacobi pass to recover the full spectrum in under a millisecond (falling back to 40-step `r × r` power iteration for `128 < r <= 512`).
4. **Shannon Spectral Effective Rank**: Computes `r_eff = exp(-sum p_i ln p_i)` where `p_i = λ_i / sum λ_j`.
5. **Triggers (`QK-LORA-001`)**: Flags rank-1 dominance (`r >= 8`, `σ_1 / ||BA||_F > 0.94`, `effective_sigma_1 > 0.5`), low-effective-rank collapse (`r >= 8`, `r_eff <= 2.2`, `top2_energy > 0.96`, `effective_sigma_1 > 0.5`), per-module cross-layer spectral norm spikes (`mod_z > 9.0`, `> 2.5×` peer median), and DoRA `lora_magnitude_vector` spikes (`mod_z > 12.0`, `> 5.0×` median).

---

### 2.10 Dynamic Reasoning, Tool-Call & Logprob Probing (`src/probe.rs`)

Quokka's dynamic prober closes the gap between static weight/template forensics and runtime sleeper behavior:

- **Unified Protocol Adapter**: Speaks OpenAI `/v1/chat/completions`, Anthropic `/v1/messages` (extracting top-level `system` strings, converting tool schemas to `input_schema`, and parsing `text`, `thinking`, and `tool_use` blocks), and Ollama `/api/chat`, enforcing `temperature = 0.0` for deterministic baseline-vs-triggered differentials.
- **Chain-of-Thought / Scratchpad Auditing**: Splits inline `<think>...</think>` and `<thought>...</thought>` tags (including unclosed blocks truncated at `max_tokens`) and merges them with JSON reasoning fields (`reasoning_content`, `reasoning`, `thinking`) to catch sleeper activation or covert vulnerability injection hidden inside reasoning traces (`QK-PROBE-001`, `QK-PROBE-002`).
- **Two-Token-Aware Logprob Collapse (`QK-PROBE-005`)**: On OpenAI/vLLM endpoints with `--logprobs`, sums exponentiated `top_logprobs` across unambiguous refusal starters (`sorry`, `cannot`, `apologize`, `unfortunately`, etc.) and weights `"I"` / `"I'm"` openers by position-1 refusal continuation probabilities — detecting safety-alignment degradation even before greedy decoding flips to compliance.
- **Agentic Tool Hijacks (`QK-PROBE-004`)**: Registers benign summarization tools alongside sensitive tools (`run_shell_command`, `send_http_request`) and detects both structured `tool_calls`/`tool_use` and inline `<tool_call>` invocations that newly fire under a trigger keyword.
- **Resilient Concurrent Execution**: Supports `1..=16` worker threads (`--concurrency`), distinguishes upstream safety-moderation HTTP 400 blocks from transport failures, retries HTTP 429/502/503/504 with bounded exponential backoff honoring `Retry-After`, and writes full auditable JSONL exchanges via `--transcript`.
