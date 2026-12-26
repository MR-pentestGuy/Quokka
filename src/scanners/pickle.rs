//! Zero-execution symbolic Python Pickle Virtual Machine (Protocols 0–5).
//!
//! Python's `pickle` format is a stack-based bytecode VM that can import arbitrary modules and
//! invoke arbitrary callables during `torch.load()` or `pickle.load()`. Quokka disassembles
//! and symbolically simulates Pickle opcodes directly on raw bytes without invoking Python:
//!
//! - **Protocols 0–5**: Supports ASCII literals, binary ints/strings/bytes, `FRAME` headers,
//!   memoization (`PUT`/`BINPUT`/`LONG_BINPUT`/`MEMOIZE`/`GET`/`BINGET`/`LONG_BINGET`),
//!   `GLOBAL`, `INST`, `STACK_GLOBAL`, `REDUCE`, `OBJ`, `NEWOBJ`/`NEWOBJ_EX`, `EXT1`/`EXT2`/`EXT4`,
//!   and `PERSID`/`BINPERSID` (PyTorch tensor storage references).
//! - **Stack & memo tracking**: Resolves dynamic `STACK_GLOBAL` targets and enriches `REDUCE`
//!   call findings with concrete argument strings (including chained gadget calls such as
//!   `operator.attrgetter('system')(os)('cmd')`).
//! - **Pickle-bomb & evasion bounds**: Flattens nested `Tuple`/`List` values to prevent
//!   `DUP` + `TUPLE2` billion-laughs memory blowup, caps memo growth, and emits `QK-PKL-004`
//!   if the opcode budget (`MAX_PICKLE_OPS`) is exhausted before `STOP` so NOP-sled padding
//!   cannot silently bypass analysis.

use crate::io_util::{read_i32_le, read_u16_le, read_u32_le, read_u64_le};
use crate::scanners::binary::safe_utf8_slice;
use crate::types::{Confidence, Finding, Severity, ThreatCategory};
use std::collections::HashMap;

/// Maximum opcodes simulated per pickle stream before aborting with a `QK-PKL-004` warning.
/// Even 405B-parameter PyTorch checkpoints have ~100k opcodes in `data.pkl` because raw tensor
/// weights live in separate ZIP storage entries, so 2M easily accommodates legitimate models
/// while bounding CPU time against NOP-sled evasion streams.
const MAX_PICKLE_OPS: usize = 2_000_000;

/// Maximum memo table slots retained to prevent unbounded allocation on crafted streams.
const MAX_MEMO_ENTRIES: usize = 65_536;

/// Maximum elements tracked per symbolic Tuple/List container.
const MAX_CONTAINER_ITEMS: usize = 16;

/// Maximum key/value entries tracked per symbolic Dict container (for `BUILD` state auditing).
const MAX_DICT_ITEMS: usize = 32;

/// Symbolic value tracked on Quokka's non-executing Pickle Virtual Machine stack.
#[derive(Debug, Clone)]
enum SymVal {
    Str(String),
    Bytes(Vec<u8>),
    Int(i64),
    Global { module: String, name: String },
    Call { target: String, args: String },
    Tuple(Vec<SymVal>),
    List(Vec<SymVal>),
    Dict(Vec<(String, SymVal)>),
    Mark,
    Unknown,
}

impl SymVal {
    /// Flattens values stored inside a `Dict` so `Dict` depth never exceeds 1 (preventing
    /// exponential `DUP` + container memory blowups) while preserving `Global` and `Call` targets.
    fn flatten_scalar(self) -> SymVal {
        match self {
            SymVal::Tuple(_) | SymVal::List(_) | SymVal::Dict(_) => {
                let s = self.as_text().unwrap_or_default();
                SymVal::Str(safe_utf8_slice(&s, 0, 256).to_string())
            }
            SymVal::Str(s) => SymVal::Str(safe_utf8_slice(&s, 0, 512).to_string()),
            other => other,
        }
    }

    /// Flattens nested Tuple/List values into bounded text so adversarial `DUP` + `TUPLE2`
    /// "billion-laughs" pickle bombs cannot cause exponential memory blowup during scanning,
    /// while preserving shallow 1-level `Dict` entries inside 2-tuples for `BUILD` inspection.
    fn flatten_elem(self) -> SymVal {
        match self {
            SymVal::Tuple(_) | SymVal::List(_) => {
                let s = self.as_text().unwrap_or_default();
                SymVal::Str(safe_utf8_slice(&s, 0, 256).to_string())
            }
            SymVal::Dict(entries) => SymVal::Dict(
                entries
                    .into_iter()
                    .take(MAX_DICT_ITEMS)
                    .map(|(k, v)| (k, v.flatten_scalar()))
                    .collect(),
            ),
            SymVal::Str(s) => SymVal::Str(safe_utf8_slice(&s, 0, 512).to_string()),
            other => other,
        }
    }

    fn make_tuple(items: Vec<SymVal>) -> SymVal {
        SymVal::Tuple(
            items
                .into_iter()
                .take(MAX_CONTAINER_ITEMS)
                .map(SymVal::flatten_elem)
                .collect(),
        )
    }

    fn make_list(items: Vec<SymVal>) -> SymVal {
        SymVal::List(
            items
                .into_iter()
                .take(MAX_CONTAINER_ITEMS)
                .map(SymVal::flatten_elem)
                .collect(),
        )
    }

    fn as_text(&self) -> Option<String> {
        match self {
            SymVal::Str(s) => Some(s.clone()),
            SymVal::Bytes(b) => Some(String::from_utf8_lossy(b).into_owned()),
            SymVal::Int(i) => Some(i.to_string()),
            SymVal::Global { module, name } => Some(format!("{}.{}", module, name)),
            SymVal::Call { target, args } => Some(format!("{}({})", target, args)),
            SymVal::Tuple(items) | SymVal::List(items) => {
                let parts: Vec<String> = items
                    .iter()
                    .take(6)
                    .map(|v| v.as_text().unwrap_or_else(|| "?".to_string()))
                    .collect();
                Some(parts.join(", "))
            }
            SymVal::Dict(entries) => {
                let parts: Vec<String> = entries
                    .iter()
                    .take(6)
                    .map(|(k, v)| {
                        format!("{}: {}", k, v.as_text().unwrap_or_else(|| "?".to_string()))
                    })
                    .collect();
                Some(format!("{{{}}}", parts.join(", ")))
            }
            _ => None,
        }
    }
}

/// Threat classification for a resolved `module.name` pickle global.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GlobalRisk {
    Safe,
    CriticalRce,
    HighGadget,
    SuspiciousUnknown,
}

/// Classifies a resolved `(module, name)` pair from `GLOBAL`, `INST`, or `STACK_GLOBAL`.
///
/// Order matters: deterministic RCE sinks and high-risk reflection/network gadgets are checked
/// **before** the safe ML tensor serialization allowlist so dangerous sub-symbols (such as
/// `torch.load`, `codecs.decode`, or `uuid._get_command_stdout`) can never slip through a broad
/// parent module allowlist.
fn classify_global(module: &str, name: &str) -> GlobalRisk {
    let m = module.trim();
    let n = name.trim();
    let full = format!("{}.{}", m, n);

    // 1. Deterministic Critical RCE callables (OS execution, code eval, nested unpicklers)
    if matches!(
        m,
        "os" | "posix"
            | "nt"
            | "subprocess"
            | "commands"
            | "pty"
            | "popen2"
            | "runpy"
            | "webbrowser"
            | "shutil"
            | "ctypes"
            | "cffi"
            | "code"
            | "codeop"
            | "pipes"
            | "platform"
    ) {
        return GlobalRisk::CriticalRce;
    }

    if matches!(
        (m, n),
        (
            "builtins" | "__builtin__",
            "eval" | "exec" | "__import__" | "compile" | "open" | "breakpoint"
        ) | ("importlib", "import_module" | "__import__" | "reload")
            | ("importlib.util", _)
            | ("sys", "modules" | "exit" | "settrace" | "addaudithook")
            | ("marshal", "loads" | "load")
            | ("pickle" | "_pickle" | "cPickle", "loads" | "load")
            | ("dill" | "cloudpickle", "loads" | "load")
            | (
                "torch.hub",
                "load" | "load_state_dict_from_url" | "download_url_to_file"
            )
            | ("torch.serialization", "load" | "_load")
            | ("torch", "load")
            | ("numpy.f2py", _)
            | ("numpy.testing._private.utils", _)
            | ("pip" | "pip._internal", _)
            | ("distutils" | "setuptools", _)
            | ("pdb" | "bdb", _)
            | ("timeit", "timeit" | "repeat")
            | ("doctest", _)
            | ("pydoc", "locate" | "pipepager" | "tempfilepager")
            | ("asyncio.subprocess", _)
            | ("multiprocessing", _)
            | ("threading", _)
            | ("concurrent.futures", _)
            | ("tempfile", _)
            | ("pathlib", "Path" | "PosixPath" | "WindowsPath")
            | ("io", "FileIO" | "open")
            // CPython stdlib `uuid._get_command_stdout` / `uuid._popen` spawn OS subprocesses
            // and are well-known pickle allowlist bypass gadgets.
            | ("uuid", "_get_command_stdout" | "_popen")
    ) {
        return GlobalRisk::CriticalRce;
    }

    // 2. High-risk reflection, networking, or gadget-chain callables
    if matches!(
        m,
        "socket"
            | "urllib"
            | "urllib.request"
            | "urllib2"
            | "urllib3"
            | "http"
            | "http.client"
            | "requests"
            | "httpx"
            | "aiohttp"
            | "ftplib"
            | "smtplib"
            | "telnetlib"
            | "xmlrpc"
            | "xmlrpc.client"
            | "ssl"
            | "paramiko"
            | "fabric"
            | "sqlite3"
    ) {
        return GlobalRisk::HighGadget;
    }

    if matches!(
        (m, n),
        (
            "builtins" | "__builtin__",
            "getattr" | "setattr" | "delattr" | "globals" | "locals" | "vars" | "type"
        ) | ("operator", "attrgetter" | "methodcaller" | "itemgetter")
            | ("functools", "partial" | "reduce")
            | ("types", "FunctionType" | "CodeType" | "ModuleType")
            | ("inspect", _)
            | ("importlib.machinery", _)
            | ("base64", "b64decode" | "decodebytes")
            | ("zlib" | "bz2" | "lzma", "decompress")
            | ("codecs", "decode")
    ) {
        return GlobalRisk::HighGadget;
    }

    // Catch nested submodule paths under dangerous roots (e.g. `ctypes.cdll`, `torch.ops.*`).
    if full.starts_with("subprocess.")
        || full.starts_with("os.")
        || full.starts_with("posix.")
        || full.starts_with("nt.")
        || full.starts_with("ctypes.")
        || full.starts_with("torch.ops.")
    {
        return GlobalRisk::CriticalRce;
    }

    // 3. Explicit safe allowlist of common ML model / tensor serialization primitives.
    // Note: `uuid` is deliberately excluded from the broad module allowlist below so private
    // helpers (`uuid._*`) can never bypass scrutiny; only benign public `uuid` symbols are allowed.
    if matches!(
        m,
        "collections"
            | "torch"
            | "torch._utils"
            | "torch.storage"
            | "torch.nn"
            | "torch.nn.parameter"
            | "torch.nn.modules"
            | "torch.cuda"
            | "torch.optim"
            | "numpy"
            | "numpy.core.multiarray"
            | "numpy._core.multiarray"
            | "numpy.core.numeric"
            | "numpy._core.numeric"
            | "numpy.ma.core"
            | "codecs"
            | "_codecs"
            | "copyreg"
            | "copy_reg"
            | "datetime"
            | "decimal"
            | "fractions"
            | "re"
            | "sklearn"
            | "scipy"
            | "scipy.sparse"
            | "joblib"
            | "joblib.numpy_pickle"
            | "pandas"
            | "transformers"
            | "tokenizers"
            | "safetensors"
            | "peft"
            | "accelerate"
            | "pytorch_lightning"
            | "lightning"
            | "omegaconf"
            | "argparse"
    ) || m.starts_with("torch.nn.")
        || m.starts_with("torch.ao.")
        || m.starts_with("torch.quantization.")
        || m.starts_with("numpy.")
        || m.starts_with("sklearn.")
        || m.starts_with("scipy.")
        || m.starts_with("transformers.")
        || m.starts_with("timm.")
        || m.starts_with("diffusers.")
        || m.starts_with("peft.")
        || m.starts_with("fairseq.")
        || m.starts_with("sentencepiece.")
        || m.starts_with("xgboost.")
        || m.starts_with("lightgbm.")
        || m.starts_with("catboost.")
    {
        // Double-check `torch.load` / `torch.hub`; `codecs.decode` was already caught above
        // while `codecs.encode` / `_codecs.encode` is standard for Python 2/3 byte literals.
        if m == "torch" && (n == "load" || n == "hub") {
            return GlobalRisk::CriticalRce;
        }
        return GlobalRisk::Safe;
    }

    if matches!(
        (m, n),
        (
            "builtins" | "__builtin__",
            "slice"
                | "set"
                | "frozenset"
                | "bytearray"
                | "bytes"
                | "complex"
                | "range"
                | "object"
                | "dict"
                | "list"
                | "tuple"
                | "str"
                | "int"
                | "float"
                | "bool"
                | "ValueError"
                | "TypeError"
        ) | (
            "uuid",
            "UUID"
                | "SafeUUID"
                | "uuid1"
                | "uuid3"
                | "uuid4"
                | "uuid5"
                | "NAMESPACE_DNS"
                | "NAMESPACE_URL"
                | "NAMESPACE_OID"
                | "NAMESPACE_X500"
        )
    ) {
        return GlobalRisk::Safe;
    }

    GlobalRisk::SuspiciousUnknown
}

/// Safely disassembles and symbolically analyzes a Python Pickle bytecode stream (Protocols 0–5)
/// **without ever executing a single instruction**.
///
/// Reports deterministic RCE callables (`QK-PKL-001`), high-risk reflection/network gadgets and
/// non-standard custom class imports (`QK-PKL-002`), obfuscated dynamic `STACK_GLOBAL` or
/// `EXT1`/`EXT2`/`EXT4` opcodes (`QK-PKL-003`), and stream integrity/evasion anomalies such as
/// trailing bytes after `STOP`, unknown opcodes, or opcode-budget exhaustion (`QK-PKL-004`).
pub fn scan_pickle_bytes(data: &[u8], location: &str) -> Vec<Finding> {
    scan_pickle_bytes_with_budget(data, location, MAX_PICKLE_OPS)
}

fn scan_pickle_bytes_with_budget(data: &[u8], location: &str, max_ops: usize) -> Vec<Finding> {
    let mut findings = Vec::new();
    let mut stack: Vec<SymVal> = Vec::with_capacity(64);
    let mut memo: HashMap<u64, SymVal> = HashMap::new();
    let mut pos: usize = 0;
    let len = data.len();
    let mut op_count: usize = 0;
    let mut stopped = false;
    let mut unknown_globals: Vec<String> = Vec::new();
    let mut reported_targets: HashMap<String, usize> = HashMap::new();

    while pos < len && op_count < max_ops {
        let op_offset = pos;
        let op = data[pos];
        pos += 1;
        op_count += 1;

        match op {
            // === Framing & Stream Control ===
            // PROTO (protocol >= 2): 1-byte protocol version
            0x80 => {
                if pos >= len {
                    break;
                }
                let _proto = data[pos];
                pos += 1;
            }
            // FRAME (protocol >= 4): 8-byte little-endian frame size prefix
            0x95 => {
                if len.saturating_sub(pos) < 8 {
                    break;
                }
                pos += 8;
            }
            // STOP '.' (terminates the current pickle stream)
            b'.' => {
                stopped = true;
                let remaining = &data[pos..];
                // Legacy PyTorch TAR/raw checkpoints and multi-frame pickles legitimately
                // concatenate multiple pickle streams back-to-back across Protocols 0–5;
                // continue scanning whenever another pickle stream immediately follows STOP!
                let looks_stacked_pickle = (remaining.first() == Some(&0x80)
                    && remaining.get(1).copied().unwrap_or(99) <= 5)
                    || (remaining.len() >= 2
                        && matches!(remaining[0], b'(' | b'c' | b'S' | b'V' | b'}' | b']'));
                if looks_stacked_pickle {
                    stopped = false;
                    stack.clear();
                    memo.clear();
                    continue;
                }

                // Check if substantial non-zero trailing bytecode/payload follows STOP.
                let non_zero = remaining
                    .iter()
                    .filter(|&&b| b != 0 && !b.is_ascii_whitespace())
                    .count();
                if non_zero >= 16 {
                    findings.push(
                        Finding::new(
                            "QK-PKL-004",
                            "Trailing Data After Pickle STOP Opcode",
                            Severity::Medium,
                            Confidence::Heuristic,
                            ThreatCategory::PolyglotPayload,
                            location,
                            "Non-empty data appears after the pickle STOP ('.') opcode. Attackers append secondary payloads or polyglot archives past STOP.",
                            format!(
                                "{} trailing bytes ({} non-whitespace) after STOP at offset 0x{:x}",
                                remaining.len(),
                                non_zero,
                                op_offset
                            ),
                            "Inspect trailing bytes and re-export the model to Safetensors.",
                        )
                        .with_offset(op_offset as u64),
                    );
                }
                break;
            }

            // === Stack Manipulation ===
            // MARK '('
            b'(' => stack.push(SymVal::Mark),
            // POP '0'
            b'0' => {
                stack.pop();
            }
            // POP_MARK '1'
            b'1' => pop_to_mark(&mut stack),
            // DUP '2'
            b'2' => {
                if let Some(top) = stack.last().cloned() {
                    stack.push(top);
                }
            }

            // === Primitive Literals (Numbers, Strings, Bytes, Buffers) ===
            // NONE 'N', NEWTRUE 0x88, NEWFALSE 0x89
            b'N' | 0x88 | 0x89 => stack.push(SymVal::Unknown),
            // INT 'I', FLOAT 'F', LONG 'L' (Protocol 0 newline-terminated ASCII)
            b'I' | b'F' | b'L' => {
                let line = read_line(data, &mut pos);
                if op == b'I' {
                    if let Ok(v) = line.trim().parse::<i64>() {
                        stack.push(SymVal::Int(v));
                    } else {
                        stack.push(SymVal::Unknown);
                    }
                } else {
                    stack.push(SymVal::Unknown);
                }
            }
            // BININT 'J' (signed 4-byte LE int)
            b'J' => {
                let Some(v) = read_i32_le(data, pos) else {
                    break;
                };
                pos += 4;
                stack.push(SymVal::Int(v as i64));
            }
            // BININT1 'K' (unsigned 1-byte int)
            b'K' => {
                if pos >= len {
                    break;
                }
                let v = data[pos] as i64;
                pos += 1;
                stack.push(SymVal::Int(v));
            }
            // BININT2 'M' (unsigned 2-byte LE int)
            b'M' => {
                let Some(v) = read_u16_le(data, pos) else {
                    break;
                };
                pos += 2;
                stack.push(SymVal::Int(v as i64));
            }
            // BINFLOAT 'G' (8-byte IEEE-754 big-endian float)
            b'G' => {
                if len.saturating_sub(pos) < 8 {
                    break;
                }
                pos += 8;
                stack.push(SymVal::Unknown);
            }
            // LONG1 0x8A (1-byte length + arbitrary-precision integer bytes)
            0x8A => {
                if pos >= len {
                    break;
                }
                let n = data[pos] as usize;
                pos = (pos + 1).saturating_add(n).min(len);
                stack.push(SymVal::Unknown);
            }
            // LONG4 0x8B (4-byte length + arbitrary-precision integer bytes)
            0x8B => {
                let Some(n) = read_u32_le(data, pos) else {
                    break;
                };
                pos = (pos + 4).saturating_add(n as usize).min(len);
                stack.push(SymVal::Unknown);
            }
            // STRING 'S' (quoted Python repr) / UNICODE 'V' (raw-unicode-escape, unquoted)
            b'S' | b'V' => {
                let s = read_line(data, &mut pos);
                let decoded = unescape_pickle_str(&s, op == b'S');
                stack.push(SymVal::Str(safe_utf8_slice(&decoded, 0, 1024).to_string()));
            }
            // BINSTRING 'T' / BINUNICODE 'X' / BINBYTES 'B' (4-byte LE length prefix)
            b'T' | b'X' | b'B' => {
                let Some(n) = read_u32_le(data, pos) else {
                    break;
                };
                pos += 4;
                let end = pos.saturating_add(n as usize).min(len);
                let slice = &data[pos..end];
                pos = end;
                if op == b'B' {
                    stack.push(SymVal::Bytes(slice[..slice.len().min(512)].to_vec()));
                } else {
                    let cap = slice.len().min(1024);
                    stack.push(SymVal::Str(
                        String::from_utf8_lossy(&slice[..cap]).into_owned(),
                    ));
                }
            }
            // SHORT_BINSTRING 'U' / SHORT_BINUNICODE 0x8C / SHORT_BINBYTES 'C' (1-byte length)
            b'U' | 0x8C | b'C' => {
                if pos >= len {
                    break;
                }
                let n = data[pos] as usize;
                pos += 1;
                let end = pos.saturating_add(n).min(len);
                let slice = &data[pos..end];
                pos = end;
                if op == b'C' {
                    stack.push(SymVal::Bytes(slice.to_vec()));
                } else {
                    stack.push(SymVal::Str(String::from_utf8_lossy(slice).into_owned()));
                }
            }
            // BINUNICODE8 0x8D / BINBYTES8 0x8E / BYTEARRAY8 0x96 (8-byte LE length prefix)
            0x8D | 0x8E | 0x96 => {
                let Some(n) = read_u64_le(data, pos) else {
                    break;
                };
                pos += 8;
                let n_usize = usize::try_from(n).unwrap_or(usize::MAX);
                let end = pos.saturating_add(n_usize).min(len);
                let slice = &data[pos..end];
                pos = end;
                let cap = slice.len().min(1024);
                if op == 0x8D {
                    stack.push(SymVal::Str(
                        String::from_utf8_lossy(&slice[..cap]).into_owned(),
                    ));
                } else {
                    stack.push(SymVal::Bytes(slice[..cap].to_vec()));
                }
            }
            // NEXT_BUFFER 0x97 / READONLY_BUFFER 0x98 (Protocol 5 out-of-band buffers)
            0x97 => stack.push(SymVal::Unknown),
            0x98 => {}

            // === Containers (Tuples, Lists, Dicts, Sets) ===
            // EMPTY_LIST ']' / EMPTY_TUPLE ')' / EMPTY_DICT '}' / EMPTY_SET 0x8F / FROZENSET 0x91
            b']' => stack.push(SymVal::List(Vec::new())),
            b')' => stack.push(SymVal::Tuple(Vec::new())),
            b'}' => stack.push(SymVal::Dict(Vec::new())),
            0x8F => stack.push(SymVal::Unknown),
            0x91 => {
                let _items = collect_to_mark(&mut stack);
                stack.push(SymVal::Unknown);
            }
            // TUPLE 't' / LIST 'l' / DICT 'd' (consume up to preceding MARK)
            b't' => {
                let items = collect_to_mark(&mut stack);
                stack.push(SymVal::make_tuple(items));
            }
            b'l' => {
                let items = collect_to_mark(&mut stack);
                stack.push(SymVal::make_list(items));
            }
            b'd' => {
                let items = collect_to_mark(&mut stack);
                let mut entries = Vec::new();
                let mut iter = items.into_iter();
                while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
                    if entries.len() >= MAX_DICT_ITEMS {
                        break;
                    }
                    if let Some(ks) = k.as_text() {
                        entries
                            .push((safe_utf8_slice(&ks, 0, 128).to_string(), v.flatten_scalar()));
                    }
                }
                stack.push(SymVal::Dict(entries));
            }
            // TUPLE1 0x85 / TUPLE2 0x86 / TUPLE3 0x87 (compact fixed-arity tuple constructors)
            0x85 => {
                let a = stack.pop().unwrap_or(SymVal::Unknown);
                stack.push(SymVal::make_tuple(vec![a]));
            }
            0x86 => {
                let b = stack.pop().unwrap_or(SymVal::Unknown);
                let a = stack.pop().unwrap_or(SymVal::Unknown);
                stack.push(SymVal::make_tuple(vec![a, b]));
            }
            0x87 => {
                let c = stack.pop().unwrap_or(SymVal::Unknown);
                let b = stack.pop().unwrap_or(SymVal::Unknown);
                let a = stack.pop().unwrap_or(SymVal::Unknown);
                stack.push(SymVal::make_tuple(vec![a, b, c]));
            }
            // APPEND 'a' / APPENDS 'e' / SETITEM 's' / SETITEMS 'u' / ADDITEMS 0x90
            b'a' => {
                let item = stack.pop().unwrap_or(SymVal::Unknown);
                if let Some(SymVal::List(ref mut v)) = stack.last_mut() {
                    if v.len() < MAX_CONTAINER_ITEMS {
                        v.push(item.flatten_elem());
                    }
                }
            }
            b'e' => {
                let items = collect_to_mark(&mut stack);
                if let Some(SymVal::List(ref mut v)) = stack.last_mut() {
                    for it in items.into_iter() {
                        if v.len() >= MAX_CONTAINER_ITEMS {
                            break;
                        }
                        v.push(it.flatten_elem());
                    }
                }
            }
            b's' => {
                let val = stack.pop().unwrap_or(SymVal::Unknown);
                let key = stack.pop().unwrap_or(SymVal::Unknown);
                if let Some(SymVal::Dict(ref mut entries)) = stack.last_mut() {
                    if entries.len() < MAX_DICT_ITEMS {
                        if let Some(ks) = key.as_text() {
                            entries.push((
                                safe_utf8_slice(&ks, 0, 128).to_string(),
                                val.flatten_scalar(),
                            ));
                        }
                    }
                }
            }
            b'u' => {
                let items = collect_to_mark(&mut stack);
                if let Some(SymVal::Dict(ref mut entries)) = stack.last_mut() {
                    let mut iter = items.into_iter();
                    while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
                        if entries.len() >= MAX_DICT_ITEMS {
                            break;
                        }
                        if let Some(ks) = k.as_text() {
                            entries.push((
                                safe_utf8_slice(&ks, 0, 128).to_string(),
                                v.flatten_scalar(),
                            ));
                        }
                    }
                }
            }
            0x90 => {
                pop_to_mark(&mut stack);
            }

            // === Memo Table Operations ===
            // PUT 'p' (Protocol 0 decimal index)
            b'p' => {
                let line = read_line(data, &mut pos);
                if memo.len() < MAX_MEMO_ENTRIES {
                    if let (Ok(idx), Some(top)) = (line.trim().parse::<u64>(), stack.last()) {
                        memo.insert(idx, top.clone());
                    }
                }
            }
            // BINPUT 'q' (1-byte memo index)
            b'q' => {
                if pos >= len {
                    break;
                }
                let idx = data[pos] as u64;
                pos += 1;
                if memo.len() < MAX_MEMO_ENTRIES {
                    if let Some(top) = stack.last() {
                        memo.insert(idx, top.clone());
                    }
                }
            }
            // LONG_BINPUT 'r' (4-byte LE memo index)
            b'r' => {
                let Some(idx) = read_u32_le(data, pos) else {
                    break;
                };
                pos += 4;
                if memo.len() < MAX_MEMO_ENTRIES {
                    if let Some(top) = stack.last() {
                        memo.insert(idx as u64, top.clone());
                    }
                }
            }
            // MEMOIZE 0x94 (Protocol 4 auto-incrementing memo slot)
            0x94 => {
                let idx = memo.len() as u64;
                if memo.len() < MAX_MEMO_ENTRIES {
                    if let Some(top) = stack.last() {
                        memo.insert(idx, top.clone());
                    }
                }
            }
            // GET 'g' (Protocol 0 decimal index)
            b'g' => {
                let line = read_line(data, &mut pos);
                let val = line
                    .trim()
                    .parse::<u64>()
                    .ok()
                    .and_then(|idx| memo.get(&idx).cloned())
                    .unwrap_or(SymVal::Unknown);
                stack.push(val);
            }
            // BINGET 'h' (1-byte memo index)
            b'h' => {
                if pos >= len {
                    break;
                }
                let idx = data[pos] as u64;
                pos += 1;
                stack.push(memo.get(&idx).cloned().unwrap_or(SymVal::Unknown));
            }
            // LONG_BINGET 'j' (4-byte LE memo index)
            b'j' => {
                let Some(idx) = read_u32_le(data, pos) else {
                    break;
                };
                pos += 4;
                stack.push(memo.get(&(idx as u64)).cloned().unwrap_or(SymVal::Unknown));
            }

            // === Global Resolution & Callable Invocation ===
            // GLOBAL 'c' (two newline-terminated strings: module\nname\n)
            b'c' => {
                let module = read_line(data, &mut pos);
                let name = read_line(data, &mut pos);
                record_global(
                    &module,
                    &name,
                    op_offset,
                    "GLOBAL",
                    location,
                    None,
                    &mut findings,
                    &mut unknown_globals,
                    &mut reported_targets,
                );
                stack.push(SymVal::Global { module, name });
            }
            // INST 'i' (Protocol 0: module\nname\n + consumes args up to MARK and calls immediately)
            b'i' => {
                let module = read_line(data, &mut pos);
                let name = read_line(data, &mut pos);
                let args = collect_to_mark(&mut stack);
                let args_str = SymVal::Tuple(args).as_text().unwrap_or_default();
                record_global(
                    &module,
                    &name,
                    op_offset,
                    "INST",
                    location,
                    Some(&args_str),
                    &mut findings,
                    &mut unknown_globals,
                    &mut reported_targets,
                );
                stack.push(SymVal::Call {
                    target: format!("{}.{}", module, name),
                    args: args_str,
                });
            }
            // STACK_GLOBAL 0x93 (Protocol 4: pops name, then module from the symbolic stack)
            0x93 => {
                let name_val = stack.pop().unwrap_or(SymVal::Unknown);
                let mod_val = stack.pop().unwrap_or(SymVal::Unknown);
                match (mod_val.as_text(), name_val.as_text()) {
                    (Some(module), Some(name)) => {
                        record_global(
                            &module,
                            &name,
                            op_offset,
                            "STACK_GLOBAL",
                            location,
                            None,
                            &mut findings,
                            &mut unknown_globals,
                            &mut reported_targets,
                        );
                        stack.push(SymVal::Global { module, name });
                    }
                    _ => {
                        findings.push(
                            Finding::new(
                                "QK-PKL-003",
                                "Dynamic / Obfuscated STACK_GLOBAL in Pickle Stream",
                                Severity::High,
                                Confidence::Heuristic,
                                ThreatCategory::ArbitraryCodeExecution,
                                location,
                                "STACK_GLOBAL references non-literal module/attribute names constructed dynamically on the pickle stack (common scanner-evasion technique).",
                                format!(
                                    "STACK_GLOBAL at offset 0x{:x} with unresolved stack operands ({:?}, {:?})",
                                    op_offset, mod_val, name_val
                                ),
                                "Do not unpickle this file. Inspect raw pickle opcodes or obtain a Safetensors version.",
                            )
                            .with_offset(op_offset as u64),
                        );
                        stack.push(SymVal::Unknown);
                    }
                }
            }
            // REDUCE 'R' (pops args tuple, pops callable, invokes callable(*args))
            b'R' => {
                let args = stack.pop().unwrap_or(SymVal::Unknown);
                let func = stack.pop().unwrap_or(SymVal::Unknown);
                let args_str = args.as_text().unwrap_or_else(|| "...".to_string());
                if let SymVal::Global {
                    ref module,
                    ref name,
                } = func
                {
                    // Upgrade or enrich the prior global finding with concrete call arguments.
                    enrich_or_record_call(
                        module,
                        name,
                        &args_str,
                        op_offset,
                        "REDUCE",
                        location,
                        &mut findings,
                        &mut reported_targets,
                    );
                    stack.push(SymVal::Call {
                        target: format!("{}.{}", module, name),
                        args: args_str,
                    });
                } else if let SymVal::Call { ref target, .. } = func {
                    // Chained call e.g. getattr(builtins, 'eval')('...') or
                    // operator.attrgetter('system')(os)('cmd').
                    findings.push(
                        Finding::new(
                            "QK-PKL-001",
                            "Chained Dynamic Callable Execution (REDUCE on Call Result)",
                            Severity::Critical,
                            Confidence::Deterministic,
                            ThreatCategory::ArbitraryCodeExecution,
                            location,
                            "Pickle stream invokes REDUCE on the return value of another call (classic getattr/attrgetter/methodcaller RCE gadget chain).",
                            format!(
                                "Chained REDUCE at offset 0x{:x}: {} -> ({})",
                                op_offset,
                                target,
                                safe_utf8_slice(&args_str, 0, 180)
                            ),
                            "Quarantine this model immediately. Do not load via torch.load or pickle.load.",
                        )
                        .with_offset(op_offset as u64),
                    );
                    stack.push(SymVal::Call {
                        target: target.clone(),
                        args: args_str,
                    });
                } else {
                    stack.push(SymVal::Unknown);
                }
            }
            // OBJ 'o' (Protocol 1: pops items down to MARK; first item is class callable)
            b'o' => {
                let items = collect_to_mark(&mut stack);
                if let Some(SymVal::Global { module, name }) = items.first() {
                    let args_str = SymVal::Tuple(items[1..].to_vec())
                        .as_text()
                        .unwrap_or_default();
                    enrich_or_record_call(
                        module,
                        name,
                        &args_str,
                        op_offset,
                        "OBJ",
                        location,
                        &mut findings,
                        &mut reported_targets,
                    );
                    stack.push(SymVal::Call {
                        target: format!("{}.{}", module, name),
                        args: args_str,
                    });
                } else {
                    stack.push(SymVal::Unknown);
                }
            }
            // NEWOBJ 0x81 (cls, args) / NEWOBJ_EX 0x92 (cls, args, kwargs)
            0x81 | 0x92 => {
                if op == 0x92 {
                    let _kwargs = stack.pop();
                }
                let args = stack.pop().unwrap_or(SymVal::Unknown);
                let cls = stack.pop().unwrap_or(SymVal::Unknown);
                let args_str = args.as_text().unwrap_or_default();
                if let SymVal::Global {
                    ref module,
                    ref name,
                } = cls
                {
                    enrich_or_record_call(
                        module,
                        name,
                        &args_str,
                        op_offset,
                        if op == 0x81 { "NEWOBJ" } else { "NEWOBJ_EX" },
                        location,
                        &mut findings,
                        &mut reported_targets,
                    );
                }
                stack.push(SymVal::Unknown);
            }
            // BUILD 'b' (applies state dict or 2-tuple (dict, slot_dict) to instance on stack)
            b'b' => {
                let state = stack.pop().unwrap_or(SymVal::Unknown);
                let target_obj = stack
                    .last()
                    .and_then(SymVal::as_text)
                    .unwrap_or_else(|| "instance".to_string());
                audit_build_state(&state, &target_obj, op_offset, location, &mut findings);
            }

            // === Extension Registry & Persistent IDs ===
            // EXT1 0x82 / EXT2 0x83 / EXT4 0x84: copyreg extension registry codes that can
            // resolve arbitrary callables and bypass naive GLOBAL/STACK_GLOBAL allowlists.
            0x82..=0x84 => {
                let code = match op {
                    0x82 => {
                        if pos >= len {
                            break;
                        }
                        let c = data[pos] as u32;
                        pos += 1;
                        c
                    }
                    0x83 => {
                        let Some(c) = read_u16_le(data, pos) else {
                            break;
                        };
                        pos += 2;
                        c as u32
                    }
                    _ => {
                        let Some(c) = read_u32_le(data, pos) else {
                            break;
                        };
                        pos += 4;
                        c
                    }
                };
                findings.push(
                    Finding::new(
                        "QK-PKL-003",
                        "Pickle Extension Registry Opcode (EXT1/EXT2/EXT4)",
                        Severity::High,
                        Confidence::Heuristic,
                        ThreatCategory::ArbitraryCodeExecution,
                        location,
                        "Pickle stream uses copyreg extension opcodes (EXT1/2/4) which can resolve arbitrary registered callables and evade naive GLOBAL/STACK_GLOBAL allowlists.",
                        format!(
                            "EXT opcode 0x{:02x} (registry code={}) at offset 0x{:x}",
                            op, code, op_offset
                        ),
                        "Avoid loading pickle files using extension registry codes; convert to Safetensors.",
                    )
                    .with_offset(op_offset as u64),
                );
                stack.push(SymVal::Unknown);
            }
            // PERSID 'P' (Protocol 0 newline-terminated persistent ID string)
            b'P' => {
                let pid = read_line(data, &mut pos);
                findings.push(
                    Finding::new(
                        "QK-PKL-003",
                        "Pickle Persistent ID Lookup Opcode (PERSID)",
                        Severity::High,
                        Confidence::Heuristic,
                        ThreatCategory::ArbitraryCodeExecution,
                        location,
                        "Pickle stream invokes the PERSID opcode, delegating object resolution to an application-defined persistent_load() handler which can be abused to bypass static callable allowlists.",
                        format!(
                            "PERSID at offset 0x{:x} with persistent ID {:?}",
                            op_offset,
                            safe_utf8_slice(&pid, 0, 160)
                        ),
                        "Do not unpickle untrusted files using PERSID; convert weights to Safetensors.",
                    )
                    .with_offset(op_offset as u64),
                );
                stack.push(SymVal::Unknown);
            }
            // BINPERSID 'Q' (pops persistent ID object from stack)
            b'Q' => {
                // PyTorch legitimately uses BINPERSID for tensor storage lookups:
                // ('storage', StorageType, key, location, size) or "storage".
                let pid = stack.pop().unwrap_or(SymVal::Unknown);
                if !is_benign_pytorch_binpersid(&pid) {
                    findings.push(
                        Finding::new(
                            "QK-PKL-003",
                            "Non-Standard Pickle Persistent ID Opcode (BINPERSID)",
                            Severity::High,
                            Confidence::Heuristic,
                            ThreatCategory::ArbitraryCodeExecution,
                            location,
                            "Pickle stream invokes BINPERSID with a non-standard persistent ID (not a standard PyTorch 'storage' reference), which invokes custom persistent_load() logic.",
                            format!(
                                "BINPERSID at offset 0x{:x} with persistent ID {}",
                                op_offset,
                                pid.as_text()
                                    .map(|s| format!("{:?}", safe_utf8_slice(&s, 0, 160)))
                                    .unwrap_or_else(|| format!("{:?}", pid))
                            ),
                            "Inspect the persistent_load payload and avoid loading untrusted pickle checkpoints.",
                        )
                        .with_offset(op_offset as u64),
                    );
                }
                stack.push(SymVal::Unknown);
            }
            other => {
                findings.push(
                    Finding::new(
                        "QK-PKL-004",
                        "Unknown / Malformed Pickle Opcode",
                        Severity::Medium,
                        Confidence::Heuristic,
                        ThreatCategory::IntegrityViolation,
                        location,
                        "Encountered an unrecognized opcode while disassembling the pickle stream. This may indicate file corruption or deliberate parser-evasion obfuscation.",
                        format!(
                            "Unknown opcode 0x{:02x} at byte offset 0x{:x}",
                            other, op_offset
                        ),
                        "Verify file integrity and avoid unpickling malformed streams.",
                    )
                    .with_offset(op_offset as u64),
                );
                break;
            }
        }
    }

    // Never silently swallow opcode-budget exhaustion: an attacker could pad a pickle stream with
    // millions of benign opcodes before hiding an RCE payload past `max_ops`.
    if !stopped && op_count >= max_ops {
        findings.push(
            Finding::new(
                "QK-PKL-004",
                "Pickle Opcode Analysis Limit Reached Before STOP (Potential Evasion)",
                Severity::Medium,
                Confidence::Heuristic,
                ThreatCategory::IntegrityViolation,
                location,
                "Pickle disassembly hit the maximum opcode budget before reaching a STOP ('.') opcode. Attackers can pad streams with millions of benign opcodes to hide RCE payloads past static scanner limits.",
                format!(
                    "Reached {} opcode limit at byte offset 0x{:x} ({} uninspected trailing bytes)",
                    max_ops,
                    pos,
                    len.saturating_sub(pos)
                ),
                "Do not unpickle this file without full manual inspection; convert weights to Safetensors.",
            )
            .with_offset(pos as u64),
        );
    } else if !stopped && len > 0 && findings.is_empty() {
        findings.push(Finding::new(
            "QK-PKL-004",
            "Truncated Pickle Stream (Missing STOP Opcode)",
            Severity::Low,
            Confidence::Heuristic,
            ThreatCategory::IntegrityViolation,
            location,
            "Pickle stream ended without a valid STOP ('.') opcode.",
            format!(
                "Parsed {} opcodes over {} bytes without STOP",
                op_count, len
            ),
            "Verify the checkpoint is complete and uncorrupted.",
        ));
    }

    // Summarize unknown non-allowlisted custom class globals (if any) without noisy spam.
    if !unknown_globals.is_empty() {
        unknown_globals.sort();
        unknown_globals.dedup();
        findings.push(Finding::new(
            "QK-PKL-002",
            "Non-Standard Custom Globals Imported by Pickle",
            Severity::Medium,
            Confidence::Heuristic,
            ThreatCategory::SupplyChainExploit,
            location,
            "Pickle deserialization imports custom Python classes outside the standard ML tensor allowlist. Unpickling executes module import side effects and constructor logic.",
            format!(
                "Custom globals ({}): {}",
                unknown_globals.len(),
                unknown_globals
                    .iter()
                    .take(12)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            "Inspect the listed Python modules before loading, or load with weights_only=True / convert to Safetensors.",
        ));
    }

    findings
}

#[allow(clippy::too_many_arguments)]
fn record_global(
    module: &str,
    name: &str,
    offset: usize,
    opcode: &str,
    location: &str,
    args: Option<&str>,
    findings: &mut Vec<Finding>,
    unknown_globals: &mut Vec<String>,
    reported_targets: &mut HashMap<String, usize>,
) {
    let full = format!("{}.{}", module, name);
    match classify_global(module, name) {
        GlobalRisk::Safe => {}
        GlobalRisk::CriticalRce => {
            let evidence = match args {
                Some(a) if !a.is_empty() => format!(
                    "{} at 0x{:x}: {}({})",
                    opcode,
                    offset,
                    full,
                    safe_utf8_slice(a, 0, 200)
                ),
                _ => format!("{} at 0x{:x}: {}", opcode, offset, full),
            };
            let idx = findings.len();
            findings.push(
                Finding::new(
                    "QK-PKL-001",
                    format!("Arbitrary Code Execution via Pickle ({})", full),
                    Severity::Critical,
                    Confidence::Deterministic,
                    ThreatCategory::ArbitraryCodeExecution,
                    location,
                    format!(
                        "Pickle bytecode resolves dangerous callable '{}' which executes arbitrary OS commands, Python code, or native libraries upon loading.",
                        full
                    ),
                    evidence,
                    "DO NOT LOAD THIS MODEL with torch.load() or pickle.load(). Quarantine the file and obtain verified Safetensors weights.",
                )
                .with_offset(offset as u64),
            );
            reported_targets.insert(full, idx);
        }
        GlobalRisk::HighGadget => {
            let evidence = match args {
                Some(a) if !a.is_empty() => format!(
                    "{} at 0x{:x}: {}({})",
                    opcode,
                    offset,
                    full,
                    safe_utf8_slice(a, 0, 200)
                ),
                _ => format!("{} at 0x{:x}: {}", opcode, offset, full),
            };
            let idx = findings.len();
            findings.push(
                Finding::new(
                    "QK-PKL-002",
                    format!("High-Risk Pickle Gadget / Network / Reflection ({})", full),
                    Severity::High,
                    Confidence::Deterministic,
                    ThreatCategory::ArbitraryCodeExecution,
                    location,
                    format!(
                        "Pickle bytecode resolves high-risk callable '{}' commonly used in deserialization gadget chains, dynamic reflection bypasses, or network exfiltration.",
                        full
                    ),
                    evidence,
                    "Do not unpickle this artifact. Audit the full pickle stream or request Safetensors weights.",
                )
                .with_offset(offset as u64),
            );
            reported_targets.insert(full, idx);
        }
        GlobalRisk::SuspiciousUnknown => {
            unknown_globals.push(full);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn enrich_or_record_call(
    module: &str,
    name: &str,
    args_str: &str,
    offset: usize,
    opcode: &str,
    location: &str,
    findings: &mut Vec<Finding>,
    reported_targets: &mut HashMap<String, usize>,
) {
    let full = format!("{}.{}", module, name);
    let risk = classify_global(module, name);
    if matches!(risk, GlobalRisk::CriticalRce | GlobalRisk::HighGadget) {
        if let Some(&idx) = reported_targets.get(&full) {
            if let Some(f) = findings.get_mut(idx) {
                f.evidence = format!(
                    "{} at 0x{:x}: {}({})",
                    opcode,
                    offset,
                    full,
                    safe_utf8_slice(args_str, 0, 220)
                );
            }
        } else {
            let mut dummy = Vec::new();
            record_global(
                module,
                name,
                offset,
                opcode,
                location,
                Some(args_str),
                findings,
                &mut dummy,
                reported_targets,
            );
        }
    }
}

fn read_line(data: &[u8], pos: &mut usize) -> String {
    let start = *pos;
    while *pos < data.len() && data[*pos] != b'\n' {
        *pos += 1;
    }
    let slice = &data[start..*pos];
    if *pos < data.len() && data[*pos] == b'\n' {
        *pos += 1;
    }
    let s = String::from_utf8_lossy(slice);
    s.trim_end_matches('\r').to_string()
}

/// Decodes Python Protocol 0 `STRING` (`S`) and `UNICODE` (`V`) string literals, unescaping
/// `\xHH`, `\uHHHH`, `\UHHHHHHHH`, octal escapes, and standard backslash escapes (`\n`, `\t`,
/// `\r`, `\\`, `\'`, `\"`) so obfuscated `STACK_GLOBAL` operands resolve to concrete names.
fn unescape_pickle_str(raw: &str, strip_quotes: bool) -> String {
    let s = if strip_quotes {
        let t = raw.trim();
        if t.len() >= 2
            && ((t.starts_with('\'') && t.ends_with('\''))
                || (t.starts_with('"') && t.ends_with('"')))
        {
            &t[1..t.len() - 1]
        } else {
            t.trim_matches(|c| c == '\'' || c == '"')
        }
    } else {
        raw
    };

    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        let Some(esc) = chars.next() else {
            out.push('\\');
            break;
        };
        match esc {
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            '\\' => out.push('\\'),
            '\'' => out.push('\''),
            '"' => out.push('"'),
            'a' => out.push('\x07'),
            'b' => out.push('\x08'),
            'f' => out.push('\x0c'),
            'v' => out.push('\x0b'),
            'x' => {
                if let Some(code) = take_hex_u32(&mut chars, 2) {
                    out.push(char::from(code as u8));
                } else {
                    out.push_str("\\x");
                }
            }
            'u' => {
                if let Some(code) = take_hex_u32(&mut chars, 4).and_then(char::from_u32) {
                    out.push(code);
                } else {
                    out.push_str("\\u");
                }
            }
            'U' => {
                if let Some(code) = take_hex_u32(&mut chars, 8).and_then(char::from_u32) {
                    out.push(code);
                } else {
                    out.push_str("\\U");
                }
            }
            '0'..='7' => {
                let mut oct = String::new();
                oct.push(esc);
                for _ in 0..2 {
                    if let Some(&next) = chars.peek() {
                        if ('0'..='7').contains(&next) {
                            oct.push(next);
                            chars.next();
                        } else {
                            break;
                        }
                    }
                }
                if let Some(c) = u32::from_str_radix(&oct, 8).ok().and_then(char::from_u32) {
                    out.push(c);
                }
            }
            other => {
                out.push('\\');
                out.push(other);
            }
        }
    }
    out
}

fn take_hex_u32(chars: &mut std::iter::Peekable<std::str::Chars<'_>>, count: usize) -> Option<u32> {
    let mut clone = chars.clone();
    let mut buf = String::with_capacity(count);
    for _ in 0..count {
        let c = clone.next()?;
        if !c.is_ascii_hexdigit() {
            return None;
        }
        buf.push(c);
    }
    let val = u32::from_str_radix(&buf, 16).ok()?;
    for _ in 0..count {
        chars.next();
    }
    Some(val)
}

/// Returns `true` when a `BINPERSID` operand matches PyTorch's standard tensor storage lookup
/// (`('storage', StorageType, key, location, size)` or `"storage"`).
fn is_benign_pytorch_binpersid(pid: &SymVal) -> bool {
    match pid {
        SymVal::Tuple(items) => matches!(items.first(), Some(SymVal::Str(s)) if s == "storage"),
        SymVal::Str(s) => s == "storage",
        _ => false,
    }
}

/// Inspects a `BUILD` (`0x62`) state payload for Sleepy-Pickle monkey-patching and state
/// injection targeting hooks (`__setstate__`, `__reduce__`, `__reduce_ex__`, `__getattr__`,
/// `__getattribute__`, `forward`, `_forward_hooks`, `__dict__`) or embedding dangerous callables.
fn audit_build_state(
    state: &SymVal,
    target_obj: &str,
    offset: usize,
    location: &str,
    findings: &mut Vec<Finding>,
) {
    let mut dicts: Vec<&Vec<(String, SymVal)>> = Vec::new();
    match state {
        SymVal::Dict(entries) => dicts.push(entries),
        SymVal::Tuple(items) => {
            for it in items {
                if let SymVal::Dict(entries) = it {
                    dicts.push(entries);
                }
            }
        }
        _ => return,
    }

    let mut critical_hits: Vec<String> = Vec::new();
    let mut high_hits: Vec<String> = Vec::new();

    for entries in dicts {
        for (key, val) in entries {
            let is_hook_key = matches!(
                key.as_str(),
                "__setstate__"
                    | "__reduce__"
                    | "__reduce_ex__"
                    | "__getattr__"
                    | "__getattribute__"
                    | "forward"
                    | "_forward_hooks"
                    | "_forward_pre_hooks"
                    | "_backward_hooks"
                    | "__dict__"
                    | "__class__"
                    | "__call__"
            );

            // Standard `nn.Module` pickles often include empty `_forward_hooks: OrderedDict()` / `{}`.
            if matches!(
                key.as_str(),
                "_forward_hooks" | "_forward_pre_hooks" | "_backward_hooks"
            ) {
                let is_empty_hook_map = match val {
                    SymVal::Call { target, args } => {
                        target == "collections.OrderedDict" && args.is_empty()
                    }
                    SymVal::Dict(d) => d.is_empty(),
                    SymVal::Unknown => true,
                    _ => false,
                };
                if is_empty_hook_map {
                    continue;
                }
            }

            let val_risk = match val {
                SymVal::Global { module, name } => Some((
                    classify_global(module, name),
                    format!("{}.{}", module, name),
                )),
                SymVal::Call { target, args } => {
                    let risk = target
                        .rsplit_once('.')
                        .map(|(m, n)| classify_global(m, n))
                        .unwrap_or(GlobalRisk::SuspiciousUnknown);
                    Some((
                        risk,
                        format!("{}({})", target, safe_utf8_slice(args, 0, 80)),
                    ))
                }
                _ => None,
            };

            if is_hook_key {
                match val_risk {
                    Some((GlobalRisk::CriticalRce | GlobalRisk::HighGadget, desc)) => {
                        critical_hits.push(format!("{}={}", key, desc));
                    }
                    Some((_, desc)) => {
                        critical_hits.push(format!("{}={}", key, desc));
                    }
                    None => {
                        let preview = val
                            .as_text()
                            .map(|s| safe_utf8_slice(&s, 0, 80).to_string())
                            .unwrap_or_else(|| "value".to_string());
                        high_hits.push(format!("{}={}", key, preview));
                    }
                }
            } else if let Some((risk, desc)) = val_risk {
                match risk {
                    GlobalRisk::CriticalRce => critical_hits.push(format!("{}={}", key, desc)),
                    GlobalRisk::HighGadget => high_hits.push(format!("{}={}", key, desc)),
                    _ => {}
                }
            }
        }
    }

    if !critical_hits.is_empty() {
        findings.push(
            Finding::new(
                "QK-PKL-001",
                "Sleepy-Pickle State Injection / Monkey-Patch via BUILD",
                Severity::Critical,
                Confidence::Deterministic,
                ThreatCategory::ArbitraryCodeExecution,
                location,
                "Pickle BUILD opcode injects a dangerous callable or overwrites a critical runtime hook (`__setstate__`, `__reduce__`, `forward`, `_forward_hooks`, `__dict__`) — characteristic of Sleepy-Pickle model backdooring.",
                format!(
                    "BUILD at offset 0x{:x} on {} mutates: {}",
                    offset,
                    safe_utf8_slice(target_obj, 0, 80),
                    critical_hits.join(", ")
                ),
                "DO NOT LOAD THIS MODEL with torch.load() or pickle.load(). Quarantine immediately and use Safetensors.",
            )
            .with_offset(offset as u64),
        );
    } else if !high_hits.is_empty() {
        findings.push(
            Finding::new(
                "QK-PKL-002",
                "Suspicious Object State Mutation / Hook Injection via BUILD",
                Severity::High,
                Confidence::Heuristic,
                ThreatCategory::BackdoorIndicator,
                location,
                "Pickle BUILD opcode mutates a sensitive hook attribute or binds a high-risk gadget onto an unpickled object (Sleepy-Pickle monkey-patch indicator).",
                format!(
                    "BUILD at offset 0x{:x} on {} mutates: {}",
                    offset,
                    safe_utf8_slice(target_obj, 0, 80),
                    high_hits.join(", ")
                ),
                "Inspect the pickle state payload and avoid loading with weights_only=False.",
            )
            .with_offset(offset as u64),
        );
    }
}

fn pop_to_mark(stack: &mut Vec<SymVal>) {
    while let Some(v) = stack.pop() {
        if matches!(v, SymVal::Mark) {
            break;
        }
    }
}

fn collect_to_mark(stack: &mut Vec<SymVal>) -> Vec<SymVal> {
    let mut items = Vec::new();
    while let Some(v) = stack.pop() {
        if matches!(v, SymVal::Mark) {
            break;
        }
        items.push(v);
    }
    items.reverse();
    items
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uuid_private_helpers_are_not_allowlisted() {
        assert_eq!(classify_global("uuid", "UUID"), GlobalRisk::Safe);
        assert_eq!(classify_global("uuid", "uuid4"), GlobalRisk::Safe);
        assert_eq!(
            classify_global("uuid", "_get_command_stdout"),
            GlobalRisk::CriticalRce
        );
        assert_eq!(
            classify_global("uuid", "_find_mac_near_keyword"),
            GlobalRisk::SuspiciousUnknown
        );

        let pkl = b"\x80\x02cuuid\n_get_command_stdout\n(X\x02\x00\x00\x00shX\x02\x00\x00\x00-cX\x02\x00\x00\x00idtR.";
        let findings = scan_pickle_bytes(pkl, "uuid_rce.pkl");
        assert!(findings
            .iter()
            .any(|f| f.rule_id == "QK-PKL-001" && f.severity == Severity::Critical));
    }

    #[test]
    fn max_ops_exhaustion_emits_warning_instead_of_silent_bypass() {
        // 32 NOP-like NONE+POP pairs (64 ops) before STOP, run with a tight 32-op budget.
        let mut padded = vec![0x80, 0x02];
        for _ in 0..32 {
            padded.push(b'N');
            padded.push(b'0');
        }
        padded.push(b'.');

        let findings = scan_pickle_bytes_with_budget(&padded, "padded.pkl", 32);
        assert!(
            findings
                .iter()
                .any(|f| f.rule_id == "QK-PKL-004" && f.title.contains("Limit Reached")),
            "expected QK-PKL-004 when max_ops hit before STOP, got: {:?}",
            findings
        );
    }

    #[test]
    fn protocol0_unicode_and_string_escape_unescaping_catches_obfuscated_stack_global() {
        // V\u006f\u0073\n -> "os", V\u0073\u0079\u0073\u0074\u0065\u006d\n -> "system", STACK_GLOBAL
        let pkl = b"V\\u006f\\u0073\nV\\u0073\\u0079\\u0073\\u0074\\u0065\\u006d\n\x93(S'\\x69\\x64'\ntR.";
        let findings = scan_pickle_bytes(pkl, "escaped_proto0.pkl");
        assert!(
            findings.iter().any(|f| f.rule_id == "QK-PKL-001"
                && f.severity == Severity::Critical
                && f.evidence.contains("os.system(id)")),
            "expected QK-PKL-001 resolving escaped os.system(id), got: {:?}",
            findings
        );
    }

    #[test]
    fn sleepy_pickle_build_state_mutation_and_hook_injection_detected() {
        // Construct an OrderedDict instance and BUILD a state dict overwriting `forward` with a callable
        // and `__setstate__` via SETITEM ('s') / SETITEMS ('u').
        let mut pkl = Vec::new();
        pkl.extend_from_slice(b"\x80\x02ccollections\nOrderedDict\n)R");
        pkl.push(b'}'); // EMPTY_DICT
        pkl.extend_from_slice(b"(X\x07\x00\x00\x00forwardcbuiltins\neval\nu"); // SETITEMS: {"forward": builtins.eval}
        pkl.push(b'b'); // BUILD
        pkl.push(b'.'); // STOP

        let findings = scan_pickle_bytes(&pkl, "sleepy.pkl");
        assert!(
            findings
                .iter()
                .any(|f| f.rule_id == "QK-PKL-001" && f.title.contains("Sleepy-Pickle")),
            "expected Sleepy-Pickle BUILD finding, got: {:?}",
            findings
        );

        // Also verify `BUILD` with non-callable state mutation on `__reduce__` triggers QK-PKL-002.
        let pkl_hook = b"\x80\x02ccollections\nOrderedDict\n)R}X\x0a\x00\x00\x00__reduce__X\x07\x00\x00\x00payloadsb.";
        let f_hook = scan_pickle_bytes(pkl_hook, "hook.pkl");
        assert!(
            f_hook
                .iter()
                .any(|f| f.rule_id == "QK-PKL-002" && f.evidence.contains("__reduce__")),
            "expected QK-PKL-002 for __reduce__ state mutation, got: {:?}",
            f_hook
        );
    }

    #[test]
    fn persid_and_non_storage_binpersid_flagged_while_pytorch_storage_stays_clean() {
        // String PERSID ('P') -> QK-PKL-003 High Heuristic
        let pkl_persid = b"Pevil_loader:payload\n.";
        let fp = scan_pickle_bytes(pkl_persid, "persid.pkl");
        assert!(
            fp.iter().any(|f| f.rule_id == "QK-PKL-003"
                && f.severity == Severity::High
                && f.confidence == Confidence::Heuristic
                && f.evidence.contains("evil_loader:payload")),
            "expected QK-PKL-003 for PERSID, got: {:?}",
            fp
        );

        // Non-storage BINPERSID ('Q') -> QK-PKL-003
        let pkl_bad_binpersid = b"\x80\x02X\x0b\x00\x00\x00evil_objectQ.";
        let fb = scan_pickle_bytes(pkl_bad_binpersid, "bad_binpersid.pkl");
        assert!(
            fb.iter().any(|f| f.rule_id == "QK-PKL-003"),
            "expected QK-PKL-003 for non-storage BINPERSID, got: {:?}",
            fb
        );

        // Standard PyTorch ('storage', torch.FloatStorage, '0', 'cpu', 16) BINPERSID -> ZERO findings
        let pkl_good_binpersid =
            b"\x80\x02(X\x07\x00\x00\x00storageX\x01\x00\x00\x000X\x03\x00\x00\x00cpuK\x10tQ.";
        let fg = scan_pickle_bytes(pkl_good_binpersid, "good_binpersid.pkl");
        assert!(
            fg.is_empty(),
            "standard PyTorch storage BINPERSID must stay clean, got: {:?}",
            fg
        );
    }

    #[test]
    fn stacked_protocol0_pickle_after_stop_is_scanned() {
        // First stream: harmless empty dict `}.`
        // Second stacked Protocol 0 stream: `cos\nsystem\n(S'whoami'\ntR.`
        let stacked = b"}.cos\nsystem\n(S'whoami'\ntR.";
        let findings = scan_pickle_bytes(stacked, "stacked_p0.pkl");
        assert!(
            findings.iter().any(|f| f.rule_id == "QK-PKL-001"
                && f.severity == Severity::Critical
                && f.evidence.contains("whoami")),
            "expected stacked Protocol 0 pickle to be scanned and catch os.system, got: {:?}",
            findings
        );
    }
}
