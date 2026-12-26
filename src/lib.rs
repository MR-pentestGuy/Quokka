//! # Quokka
//!
//! Pure-Rust security scanner, zero-execution sanitizer, and backdoor forensics engine
//! for open-weight AI models.
//!
//! Quokka inspects model checkpoints, archives, tokenizers, chat templates, configuration
//! manifests, and raw tensor weights **without ever loading, executing, or running the
//! model on a GPU or Python runtime**.
//!
//! ## Architecture Overview
//! - [`scanners`]: Format-specific static analyzers for Pickle (symbolic VM), PyTorch ZIP/TAR,
//!   Safetensors, GGUF, Hugging Face configs/tokenizers/templates, Python custom modeling code,
//!   Ollama Modelfiles/OCI manifests, ONNX, Keras/HDF5, TensorFlow, NumPy/Joblib, ComfyUI, and
//!   edge/multimodal formats (CoreML, TFLite, OpenVINO, ExecuTorch, TensorRT, MLC-LLM, Flax,
//!   legacy GGML, MaterialX).
//! - [`forensics`]: Deep weight-space forensics operating directly on memory-mapped tensor bytes:
//!   mantissa LSB steganography, peer-layer and embedding distribution outliers, static
//!   weight-to-token trigger mining, quantization scale/bias integrity, factored LoRA spectral
//!   dominance, and multi-format / cross-format base-model surgical diffing.
//! - [`remote`]: Bandwidth-efficient remote Hugging Face Hub scanning using HTTP `Range` requests.
//! - [`probe`]: Optional dynamic behavioral, keyword-trigger, agentic tool-call, logprob, and
//!   multi-turn probing against live OpenAI-compatible or Ollama inference endpoints.
//! - [`sanitize`]: Zero-execution artifact sanitizer that strips polyglots, inter-tensor slack,
//!   stealth Unicode, and unsafe generation config overrides.
//! - [`policy`]: Custom organization rules and finding suppression via `.quokka.toml`.
//! - [`report`]: Six structured and human-readable output renderers (Terminal, JSON, SARIF 2.1.0,
//!   CycloneDX 1.5 AI-BOM, self-contained HTML, and Markdown).
//! - [`ui`]: Interactive `ratatui` terminal dashboard for exploring scan results and rules.
//! - [`mod@bench`]: Reproducible synthetic precision/recall/FPR benchmark suite.
//! - [`types`] & [`rules`]: Core report data model, verdict scoring, and the 55-rule catalog.

#![warn(missing_docs)]

pub mod bench;
pub mod forensics;
pub mod io_util;
pub mod policy;
pub mod probe;
pub mod remote;
pub mod report;
pub mod rules;
pub mod sanitize;
pub mod scanners;
pub mod types;
pub mod ui;
