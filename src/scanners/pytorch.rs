//! Static scanner for PyTorch checkpoints (`.pt`, `.pth`, `.bin`, `.ckpt`, `.mar`).
//!
//! PyTorch distributes checkpoints in three distinct wire formats, all of which can carry
//! arbitrary code-execution payloads if loaded via `torch.load()` without `weights_only=True`:
//! 1. **Modern ZIP / TorchScript archives** (`PK\x03\x04`): contain `archive/data.pkl`,
//!    `constants.pkl`, optional TorchScript Python sources under `code/*.py`, and raw tensor
//!    storage blobs under `data/*`.
//! 2. **Legacy TAR checkpoints** (`ustar` magic at offset 257): contain `pickle`, `storages`,
//!    and `tensors` members.
//! 3. **Legacy raw Pickle streams** (Protocols 0–5): unwrapped pickle bytecode directly on disk.
//!
//! ## Evasion Defenses
//! - **NullifAI / Sleepy-Pickle duplicate-entry shadowing (`QK-PT-001`)**: walks the raw ZIP
//!   Central Directory (`PK\x01\x02`) independently of high-level ZIP APIs to detect duplicate
//!   member filenames, and iterates `ZipArchive::by_index(0..count)` so every duplicate entry
//!   is disassembled rather than only the first or last one.
//! - **ZipSlip path traversal (`QK-PT-002`)**: validates every entry path with
//!   [`crate::io_util::is_unsafe_relative_path`], catching `..` segments, Unix/UNC roots,
//!   Windows drive letters (`C:\...`), URI schemes, and NUL bytes.
//! - **Polyglot payloads (`QK-BIN-001`) & zip bombs (`QK-BIN-002`)**: scans bytes appended
//!   after the ZIP End-of-Central-Directory record and enforces bounded member decompression.

use crate::io_util::{
    is_unsafe_relative_path, mmap_readonly_file, read_u16_le, read_u32_le, read_u64_le,
};
use crate::scanners::binary::scan_magic_signatures;
use crate::scanners::pickle::scan_pickle_bytes;
use crate::scanners::python_code::scan_python_source;
use crate::types::{Confidence, Finding, Severity, ThreatCategory};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Cursor, Read};
use std::path::Path;

/// Maximum uncompressed size read from a single pickle/code archive member (64 MiB).
const MAX_ARCHIVE_MEMBER_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum prefix read when scanning oversized raw legacy pickle files (16 MiB).
const MAX_RAW_PICKLE_PREFIX_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum uncompressed size read for TorchScript / rogue `.py` members (4 MiB).
const MAX_SCRIPT_MEMBER_BYTES: u64 = 4 * 1024 * 1024;
/// Bounded prefix/suffix windows when scanning trailing data appended after ZIP EOCD.
const MAX_TRAILING_HEAD_SCAN: usize = 4 * 1024 * 1024;
const MAX_TRAILING_TAIL_SCAN: usize = 2 * 1024 * 1024;

/// Scans a PyTorch checkpoint file (`.pt`, `.pth`, `.bin`, `.ckpt`, `.mar`).
///
/// Sniffs header magic bytes to route between modern ZIP/TorchScript archives, 7z-disguised
/// NullifAI checkpoints, prepended ZIP polyglots (e.g., ELF/PE + ZIP), legacy `ustar` TAR
/// checkpoints, and raw Pickle bytecode streams.
pub fn scan_pytorch_file(path: &Path, display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let Ok(mut file) = File::open(path) else {
        return findings;
    };

    let mut head = [0u8; 512];
    let n = file.read(&mut head).unwrap_or(0);
    if n < 2 {
        return findings;
    }

    // 1. Modern ZIP-based PyTorch / TorchScript archive starting with PK\x03\x04
    if n >= 4 && &head[..4] == b"PK\x03\x04" {
        findings.extend(scan_pytorch_zip_file(path, display_loc));
        return findings;
    }

    // 2. 7z-archived PyTorch checkpoint (`37 7A BC AF 27 1C`, NullifAI evasion technique).
    //    Do NOT return early before also checking whether a ZIP EOCD is appended at the tail.
    let mut is_7z = false;
    if n >= 6 && &head[..6] == b"\x37\x7A\xBC\xAF\x27\x1C" {
        is_7z = true;
        findings.push(
            Finding::new(
                "QK-PT-002",
                "7z-Archived PyTorch Checkpoint Detected (NullifAI Evasion Vector)",
                Severity::High,
                Confidence::Deterministic,
                ThreatCategory::PolyglotPayload,
                display_loc,
                "Checkpoint uses a 7-Zip archive header (37 7A BC AF 27 1C) instead of standard PyTorch ZIP/Safetensors serialization. Attackers (e.g., NullifAI) abuse 7z archives to evade static pickle scanners.",
                "7z archive signature (37 7A BC AF 27 1C) found at byte offset 0x0",
                "Quarantine and inspect contents offline; convert legitimate models to Safetensors.",
            )
            .with_offset(0),
        );
    }

    // 3. Legacy TAR-based PyTorch checkpoint (POSIX "ustar" magic at byte offset 257)
    if !is_7z && n >= 263 && &head[257..262] == b"ustar" {
        findings.extend(scan_pytorch_tar_file(path, display_loc));
        return findings;
    }

    // 4. Raw pickle stream (Protocol 2..=5 begins with 0x80 0x02..=0x05; Protocol 0/1 begins
    //    with MARK '(', GLOBAL 'c', EMPTY_DICT '}', or EMPTY_LIST ']').
    if !is_7z
        && ((head[0] == 0x80 && (2..=5).contains(&head[1]))
            || matches!(head[0], b'(' | b'c' | b'}' | b']'))
    {
        if let Ok(meta) = std::fs::metadata(path) {
            if meta.len() <= MAX_ARCHIVE_MEMBER_BYTES {
                if let Ok(bytes) = std::fs::read(path) {
                    findings.extend(scan_pickle_bytes(&bytes, display_loc));
                }
            } else if let Ok(f) = File::open(path) {
                // Cap read on huge legacy raw checkpoints so scanning stays fast and bounded.
                let mut buf = Vec::new();
                let _ = f.take(MAX_RAW_PICKLE_PREFIX_BYTES).read_to_end(&mut buf);
                findings.extend(scan_pickle_bytes(&buf, display_loc));
            }
        }
        findings.push(Finding::new(
            "QK-PT-004",
            "Legacy Raw Pickle PyTorch Checkpoint",
            Severity::Low,
            Confidence::Deterministic,
            ThreatCategory::SupplyChainExploit,
            display_loc,
            "Model checkpoint uses raw Python pickle serialization which executes arbitrary code if tampered.",
            "Raw pickle header detected instead of Safetensors.",
            "Prefer Safetensors (.safetensors) for untrusted open-weight models.",
        ));
        // Fall through to also check whether a ZIP archive was concatenated after a raw pickle.
    }

    // 5. Prepended polyglot check: file did not begin with PK\x03\x04 (e.g., ELF/PE/7z + ZIP),
    //    yet contains a valid ZIP End-of-Central-Directory near EOF. Flag the prepended polyglot
    //    AND scan all embedded ZIP members.
    if let Ok(mmap) = mmap_readonly_file(&file) {
        if resolve_zip_layout(&mmap).is_some() {
            findings.extend(scan_pytorch_zip_bytes(&mmap, display_loc));
        }
    }

    findings
}

/// Returns `true` if `path` contains a valid embedded ZIP End-of-Central-Directory record and
/// Central Directory near EOF (used to detect prepended polyglots such as ELF+ZIP checkpoints).
pub fn has_embedded_zip_eocd(path: &Path) -> bool {
    let Ok(file) = File::open(path) else {
        return false;
    };
    let Ok(mmap) = mmap_readonly_file(&file) else {
        return false;
    };
    resolve_zip_layout(&mmap).is_some()
}

/// Scans an in-memory PyTorch ZIP buffer (shared by local scanning and remote HF scanning).
pub fn scan_pytorch_zip_bytes(bytes: &[u8], display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    // Raw Central Directory inspection catches ZIP64 anomalies, prepended/appended polyglots,
    // LFH-vs-CD filename shadowing, duplicate entries, and ZipSlip paths.
    findings.extend(check_zip_duplicate_entries_and_polyglots(
        bytes,
        display_loc,
    ));

    let zip_base = resolve_zip_layout(bytes)
        .map(|l| l.zip_base_offset)
        .unwrap_or(0);
    if zip_base > 0 && zip_base < bytes.len() {
        if let Ok(mut archive) = zip::ZipArchive::new(Cursor::new(&bytes[zip_base..])) {
            findings.extend(scan_zip_archive_members(&mut archive, display_loc));
            return findings;
        }
    }
    let cursor = Cursor::new(bytes);
    if let Ok(mut archive) = zip::ZipArchive::new(cursor) {
        findings.extend(scan_zip_archive_members(&mut archive, display_loc));
    }
    findings
}

fn scan_pytorch_zip_file(path: &Path, display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();

    // Memory-map via shared read-only wrapper for zero-copy Central Directory & polyglot checks.
    if let Ok(file) = File::open(path) {
        if let Ok(mmap) = mmap_readonly_file(&file) {
            findings.extend(scan_pytorch_zip_bytes(&mmap, display_loc));
        }
    }

    findings
}

/// Resolved ZIP / ZIP64 End-of-Central-Directory and Central Directory byte geometry.
#[derive(Debug, Clone, Copy)]
struct ZipLayout {
    eocd_pos: usize,
    comment_len: usize,
    /// Actual file offset where the Central Directory begins.
    cd_offset: usize,
    /// Total byte length of the Central Directory.
    cd_size: usize,
    /// Byte offset where the ZIP archive itself begins (> 0 for concatenated prepended polyglots).
    zip_base_offset: usize,
}

/// Locates the ZIP End-of-Central-Directory (`PK\x05\x06`), resolves ZIP64 Locator (`PK\x06\x07`)
/// and ZIP64 EOCD (`PK\x06\x06`) when 32-bit fields saturate at `u32::MAX` / `u16::MAX`, and
/// determines the Central Directory location and any prepended-polyglot base offset.
fn resolve_zip_layout(data: &[u8]) -> Option<ZipLayout> {
    let len = data.len();
    if len < 22 {
        return None;
    }

    // Locate End of Central Directory (EOCD) signature `PK\x05\x06` scanning backward from EOF.
    // The ZIP spec bounds EOCD (22 bytes) + comment (max 65535 bytes) to 65557 bytes from end.
    let search_start = len.saturating_sub(65_557);
    let mut eocd_found = None;
    let mut i = len.saturating_sub(22);
    loop {
        if &data[i..i + 4] == b"PK\x05\x06" {
            if let Some(comment_len_u16) = read_u16_le(data, i + 20) {
                let comment_len = comment_len_u16 as usize;
                if i.checked_add(22)
                    .and_then(|p| p.checked_add(comment_len))
                    .is_some_and(|end| end <= len)
                {
                    eocd_found = Some((i, comment_len));
                    break;
                }
            }
        }
        if i <= search_start {
            break;
        }
        i -= 1;
    }

    let (eocd_pos, comment_len) = eocd_found?;
    let total_entries_u16 = read_u16_le(data, eocd_pos + 10)?;
    let cd_size_u32 = read_u32_le(data, eocd_pos + 12)?;
    let cd_offset_u32 = read_u32_le(data, eocd_pos + 16)?;

    // Check for ZIP64 EOCD Locator (`PK\x06\x07`, 20 bytes immediately before 32-bit EOCD)
    // and ZIP64 EOCD Record (`PK\x06\x06`, >= 56 bytes) when 32-bit fields overflow.
    let mut cd_size_u64 = cd_size_u32 as u64;
    let mut cd_offset_u64 = cd_offset_u32 as u64;
    let mut cd_boundary = eocd_pos;
    let mut zip64_base_hint: Option<usize> = None;

    if (cd_size_u32 == u32::MAX || cd_offset_u32 == u32::MAX || total_entries_u16 == u16::MAX)
        && eocd_pos >= 20
    {
        let loc_pos = eocd_pos - 20;
        if &data[loc_pos..loc_pos + 4] == b"PK\x06\x07" {
            if let Some(z64_off_u64) = read_u64_le(data, loc_pos + 8) {
                let direct_z64 = usize::try_from(z64_off_u64).ok().filter(|&p| {
                    p.checked_add(56).is_some_and(|end| end <= loc_pos)
                        && &data[p..p + 4] == b"PK\x06\x06"
                });
                // Handle concatenated prepended polyglot + ZIP64 where the 56-byte ZIP64 EOCD
                // sits immediately before the locator (`loc_pos - 56`).
                let shifted_z64 = if direct_z64.is_none() {
                    loc_pos
                        .checked_sub(56)
                        .filter(|&p| &data[p..p + 4] == b"PK\x06\x06")
                } else {
                    None
                };

                if let Some(z64_pos) = direct_z64.or(shifted_z64) {
                    if let (Some(z64_cd_size), Some(z64_cd_offset)) = (
                        read_u64_le(data, z64_pos + 40),
                        read_u64_le(data, z64_pos + 48),
                    ) {
                        cd_size_u64 = z64_cd_size;
                        cd_offset_u64 = z64_cd_offset;
                        cd_boundary = z64_pos;
                        if shifted_z64.is_some() {
                            if let Ok(rel) = usize::try_from(z64_off_u64) {
                                zip64_base_hint = z64_pos.checked_sub(rel);
                            }
                        }
                    }
                }
            }
        }
    }

    let cd_size = usize::try_from(cd_size_u64).ok()?;
    let cd_offset_declared = usize::try_from(cd_offset_u64).ok()?;

    // Case 1: Standard (or offset-adjusted) archive where `cd_offset_declared` directly points to
    // the Central Directory `PK\x01\x02` (or `cd_size == 0` for an empty archive).
    if let Some(cd_end) = cd_offset_declared.checked_add(cd_size) {
        let valid_direct = cd_end <= cd_boundary
            && (cd_size == 0
                || (cd_offset_declared + 4 <= len
                    && &data[cd_offset_declared..cd_offset_declared + 4] == b"PK\x01\x02"));
        if valid_direct && zip64_base_hint.is_none() {
            return Some(ZipLayout {
                eocd_pos,
                comment_len,
                cd_offset: cd_offset_declared,
                cd_size,
                zip_base_offset: 0,
            });
        }
    }

    // Case 2: Concatenated prepended polyglot (e.g. `cat payload.elf model.pt > poly.pt`) where
    // internal ZIP offsets are relative to `zip_base_offset > 0` instead of byte 0.
    let actual_cd_offset = cd_boundary.checked_sub(cd_size)?;
    let zip_base_offset =
        zip64_base_hint.or_else(|| actual_cd_offset.checked_sub(cd_offset_declared))?;
    let valid_shifted = cd_size == 0
        || (actual_cd_offset + 4 <= len
            && &data[actual_cd_offset..actual_cd_offset + 4] == b"PK\x01\x02");
    if valid_shifted {
        return Some(ZipLayout {
            eocd_pos,
            comment_len,
            cd_offset: actual_cd_offset,
            cd_size,
            zip_base_offset,
        });
    }

    None
}

/// Parses the ZIP64 Extended Information Extra Field (`0x0001`) inside a Central Directory entry
/// to resolve the 64-bit Local File Header offset when the 32-bit offset saturates at `u32::MAX`.
fn parse_zip64_extra_local_offset(extra: &[u8], uncomp_u32: u32, comp_u32: u32) -> Option<u64> {
    let mut p = 0usize;
    while p + 4 <= extra.len() {
        let header_id = read_u16_le(extra, p)?;
        let data_size = read_u16_le(extra, p + 2)? as usize;
        let body_start = p + 4;
        let body_end = body_start.checked_add(data_size)?;
        if body_end > extra.len() {
            break;
        }
        if header_id == 0x0001 {
            let mut cursor = body_start;
            if uncomp_u32 == u32::MAX {
                cursor = cursor.checked_add(8)?;
            }
            if comp_u32 == u32::MAX {
                cursor = cursor.checked_add(8)?;
            }
            if cursor + 8 <= body_end {
                return read_u64_le(extra, cursor);
            }
            return None;
        }
        p = body_end;
    }
    None
}

/// Raw ZIP / ZIP64 End-of-Central-Directory and Central Directory scanner.
///
/// Catches five real-world archive scanner bypasses without relying on high-level ZIP lookups:
/// 1. **ZIP64 large checkpoint support**: resolves `PK\x06\x07` + `PK\x06\x06` for >4 GiB files.
/// 2. **Duplicate ZIP entries & LFH-vs-CD filename mismatch (`QK-PT-001`)**: e.g., two
///    `archive/data.pkl` entries or mismatched Local File Header vs Central Directory filenames.
/// 3. **ZipSlip path traversal (`QK-PT-002`)**: entries escaping the extraction root via `..`,
///    absolute Unix/UNC paths, Windows drive prefixes (`C:\...`), or NUL bytes.
/// 4. **Prepended polyglots (`QK-BIN-001` / `QK-PT-002`)**: ELF, PE, Mach-O, 7z, or script bytes
///    prepended before byte 0 of the embedded ZIP archive.
/// 5. **Appended polyglots (`QK-BIN-001`)**: ELF, PE, Mach-O, 7z, ZIP, or script payloads hidden
///    after the ZIP EOCD + comment record.
pub fn check_zip_duplicate_entries_and_polyglots(data: &[u8], display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let len = data.len();
    let Some(layout) = resolve_zip_layout(data) else {
        return findings;
    };

    let eocd = layout.eocd_pos;
    let comment_len = layout.comment_len;

    // 1. Scan trailing polyglot bytes AFTER EOCD + ZIP comment (bounded head+tail windows).
    let zip_end = eocd + 22 + comment_len;
    if zip_end < len {
        let trailing = &data[zip_end..];
        let mut hits = if trailing.len() <= MAX_TRAILING_HEAD_SCAN + MAX_TRAILING_TAIL_SCAN {
            scan_magic_signatures(trailing, zip_end as u64)
        } else {
            let mut h = scan_magic_signatures(&trailing[..MAX_TRAILING_HEAD_SCAN], zip_end as u64);
            let tail_rel = trailing.len() - MAX_TRAILING_TAIL_SCAN;
            let tail_abs = (zip_end as u64).saturating_add(tail_rel as u64);
            for mut th in scan_magic_signatures(&trailing[tail_rel..], tail_abs) {
                th.offset = th.offset.saturating_add(tail_rel);
                h.push(th);
            }
            h
        };
        for h in hits.drain(..) {
            findings.push(
                Finding::new(
                    "QK-BIN-001",
                    format!("Polyglot {} Appended After ZIP Archive", h.kind),
                    Severity::Critical,
                    Confidence::Deterministic,
                    ThreatCategory::PolyglotPayload,
                    display_loc,
                    "Executable or secondary archive is appended after the ZIP End-of-Central-Directory record (classic polyglot attack).",
                    h.detail,
                    "Quarantine this file; legitimate PyTorch archives do not contain trailing executables or nested archives.",
                )
                .with_offset((zip_end as u64).saturating_add(h.offset as u64)),
            );
        }
    }

    // 2. Walk Central Directory File Headers (`PK\x01\x02`, 46-byte fixed header + variable
    //    filename/extra/comment) to detect duplicate member names, LFH-vs-CD filename mismatches,
    //    ZipSlip paths, and prepended polyglot offsets.
    let cd_offset = layout.cd_offset;
    let cd_size = layout.cd_size;
    let mut min_lfh_abs: Option<usize> = None;

    if let Some(cd_end) = cd_offset.checked_add(cd_size) {
        if cd_offset <= len && cd_end <= len {
            let mut pos = cd_offset;
            let mut seen: HashMap<String, usize> = HashMap::new();
            let mut traversal_reported: HashSet<String> = HashSet::new();
            let mut mismatch_count = 0usize;

            while pos.checked_add(46).is_some_and(|p| p <= cd_end)
                && &data[pos..pos + 4] == b"PK\x01\x02"
            {
                let (
                    Some(comp_u32),
                    Some(uncomp_u32),
                    Some(name_len_u16),
                    Some(extra_len_u16),
                    Some(cmt_len_u16),
                    Some(lh_off_u32),
                ) = (
                    read_u32_le(data, pos + 20),
                    read_u32_le(data, pos + 24),
                    read_u16_le(data, pos + 28),
                    read_u16_le(data, pos + 30),
                    read_u16_le(data, pos + 32),
                    read_u32_le(data, pos + 42),
                )
                else {
                    break;
                };
                let name_len = name_len_u16 as usize;
                let extra_len = extra_len_u16 as usize;
                let cmt_len = cmt_len_u16 as usize;
                let Some(name_end) = pos.checked_add(46).and_then(|p| p.checked_add(name_len))
                else {
                    break;
                };
                if name_end > cd_end {
                    break;
                }
                let name = String::from_utf8_lossy(&data[pos + 46..name_end]).into_owned();
                *seen.entry(name.clone()).or_insert(0) += 1;

                // Resolve Local File Header offset (including ZIP64 extra field 0x0001).
                let extra_end = name_end.saturating_add(extra_len).min(cd_end);
                let local_hdr_rel = if lh_off_u32 == u32::MAX {
                    parse_zip64_extra_local_offset(&data[name_end..extra_end], uncomp_u32, comp_u32)
                        .and_then(|v| usize::try_from(v).ok())
                } else {
                    Some(lh_off_u32 as usize)
                };

                if let Some(rel) = local_hdr_rel {
                    if let Some(lfh_pos) = layout.zip_base_offset.checked_add(rel) {
                        min_lfh_abs = Some(min_lfh_abs.map_or(lfh_pos, |m| m.min(lfh_pos)));
                        // Verify Local File Header (`PK\x03\x04`) filename matches Central Directory.
                        if lfh_pos.checked_add(30).is_some_and(|e| e <= len)
                            && &data[lfh_pos..lfh_pos + 4] == b"PK\x03\x04"
                        {
                            if let Some(lfh_nlen_u16) = read_u16_le(data, lfh_pos + 26) {
                                let lfh_nlen = lfh_nlen_u16 as usize;
                                if let Some(lfh_nend) = lfh_pos
                                    .checked_add(30)
                                    .and_then(|p| p.checked_add(lfh_nlen))
                                {
                                    if lfh_nend <= len {
                                        let lfh_name =
                                            String::from_utf8_lossy(&data[lfh_pos + 30..lfh_nend]);
                                        if lfh_name != name && mismatch_count < 8 {
                                            mismatch_count += 1;
                                            findings.push(
                                                Finding::new(
                                                    "QK-PT-001",
                                                    format!(
                                                        "ZIP Local Header vs Central Directory Filename Mismatch ('{}' vs '{}')",
                                                        lfh_name, name
                                                    ),
                                                    Severity::Critical,
                                                    Confidence::Deterministic,
                                                    ThreatCategory::SupplyChainExploit,
                                                    display_loc,
                                                    "ZIP Central Directory filename differs from the corresponding Local File Header filename (parser-differential shadowing used to fool security scanners while PyTorch loads a different member).",
                                                    format!(
                                                        "Central Directory entry '{}' at 0x{:x} points to Local File Header '{}' at 0x{:x}",
                                                        name, pos, lfh_name, lfh_pos
                                                    ),
                                                    "Quarantine immediately and do NOT load this tampered archive.",
                                                )
                                                .with_offset(lfh_pos as u64),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Consistently validate Unix traversals, absolute roots, Windows drive
                // prefixes (C:\...), URI schemes, and NUL bytes via shared helper.
                if is_unsafe_relative_path(&name) && traversal_reported.insert(name.clone()) {
                    findings.push(
                        Finding::new(
                            "QK-PT-002",
                            "ZIP Path Traversal Entry (ZipSlip)",
                            Severity::Critical,
                            Confidence::Deterministic,
                            ThreatCategory::PathTraversal,
                            display_loc,
                            "ZIP archive entry attempts directory traversal outside extraction directory.",
                            format!("Malicious ZIP entry path: '{}'", name),
                            "Do not unpack or load this archive.",
                        )
                        .with_offset(pos as u64),
                    );
                }

                pos = name_end.saturating_add(extra_len).saturating_add(cmt_len);
            }

            for (name, count) in seen {
                if count > 1 {
                    findings.push(Finding::new(
                        "QK-PT-001",
                        format!("Duplicate ZIP Entry Shadowing ('{}' x{})", name, count),
                        Severity::Critical,
                        Confidence::Deterministic,
                        ThreatCategory::SupplyChainExploit,
                        display_loc,
                        "ZIP archive contains multiple entries with identical filenames. Attackers exploit ZIP parser ambiguity (e.g., NullifAI / Sleepy-Pickle) so security scanners inspect a benign entry while PyTorch loads the malicious duplicate.",
                        format!(
                            "Entry '{}' appears {} times in ZIP Central Directory",
                            name, count
                        ),
                        "Treat this checkpoint as actively weaponized and do NOT load it.",
                    ));
                }
            }
        }
    }

    // 3. Prepended polyglot detection: non-ZIP prefix bytes preceding the first Local File Header
    //    (e.g., ELF/PE/7z/script prepended before a valid PyTorch ZIP archive).
    let prefix_len = min_lfh_abs.unwrap_or(layout.zip_base_offset);
    if prefix_len > 0 || (len >= 4 && &data[..4] != b"PK\x03\x04" && &data[..4] != b"PK\x05\x06") {
        let effective_prefix = if prefix_len > 0 {
            prefix_len.min(len)
        } else {
            layout.cd_offset.min(len)
        };
        let scan_end = effective_prefix.min(MAX_TRAILING_HEAD_SCAN);
        let hits = scan_magic_signatures(&data[..scan_end], 0);
        for h in &hits {
            findings.push(
                Finding::new(
                    "QK-BIN-001",
                    format!("Polyglot {} Prepended Before ZIP Archive", h.kind),
                    Severity::Critical,
                    Confidence::Deterministic,
                    ThreatCategory::PolyglotPayload,
                    display_loc,
                    "Executable or secondary archive is prepended before byte 0 of a PyTorch ZIP archive (prepended polyglot attack).",
                    h.detail.clone(),
                    "Quarantine this file immediately; legitimate PyTorch archives always start at byte 0 with PK\\x03\\x04.",
                )
                .with_offset(h.offset as u64),
            );
        }
        findings.push(
            Finding::new(
                "QK-PT-002",
                "Prepended Non-ZIP Polyglot Prefix Before PyTorch ZIP Archive",
                if hits.is_empty() {
                    Severity::High
                } else {
                    Severity::Critical
                },
                Confidence::Deterministic,
                ThreatCategory::PolyglotPayload,
                display_loc,
                "PyTorch ZIP archive does not start at byte 0; unreferenced prefix bytes precede the first ZIP Local File Header (classic polyglot / dual-format evasion).",
                format!(
                    "{} non-ZIP prefix bytes precede ZIP archive start (first header at offset 0x{:x})",
                    effective_prefix, effective_prefix
                ),
                "Quarantine this checkpoint and inspect its provenance.",
            )
            .with_offset(0),
        );
    }

    findings
}

fn scan_zip_archive_members<R: Read + std::io::Seek>(
    archive: &mut zip::ZipArchive<R>,
    display_loc: &str,
) -> Vec<Finding> {
    let mut findings = Vec::new();
    let count = archive.len();

    // IMPORTANT: Iterate strictly by index `0..count` (NEVER by name!) so even when duplicate
    // filenames exist (e.g., two `archive/data.pkl` entries), Quokka scans EVERY SINGLE ONE.
    for i in 0..count {
        let Ok(mut entry) = archive.by_index(i) else {
            continue;
        };
        let name = entry.name().to_string();
        let member_loc = format!("{}::{}[#{}]", display_loc, name, i);
        let uncomp_size = entry.size();
        let comp_size = entry.compressed_size().max(1);

        // Zip-bomb decompression ratio guard (>256 MiB uncompressed at >200x ratio).
        if uncomp_size > 256 * 1024 * 1024 && (uncomp_size / comp_size) > 200 {
            findings.push(Finding::new(
                "QK-BIN-002",
                "Suspicious Decompression Ratio (Potential Zip Bomb)",
                Severity::High,
                Confidence::Deterministic,
                ThreatCategory::IntegrityViolation,
                &member_loc,
                "Archive member exhibits an extreme compression ratio characteristic of scanner-DoS zip bombs.",
                format!(
                    "compressed={} bytes, uncompressed={} bytes (ratio={}x)",
                    comp_size,
                    uncomp_size,
                    uncomp_size / comp_size
                ),
                "Inspect archive integrity before extraction.",
            ));
            continue;
        }

        let lower = name.to_lowercase();

        // 1. Pickle bytecode streams inside the archive (`data.pkl`, `constants.pkl`, `*.pkl`).
        if lower.ends_with(".pkl") || lower.ends_with(".pickle") {
            let cap = uncomp_size.min(MAX_ARCHIVE_MEMBER_BYTES) as usize;
            let mut buf = Vec::with_capacity(cap.min(1024 * 1024));
            if (&mut entry)
                .take(MAX_ARCHIVE_MEMBER_BYTES)
                .read_to_end(&mut buf)
                .is_ok()
            {
                findings.extend(scan_pickle_bytes(&buf, &member_loc));
            }
            continue;
        }

        // 2. TorchScript Python sources (`code/*.py`) or unexpected rogue `.py` scripts.
        //    Decode lossily so non-UTF-8 comments/bytes cannot silently skip AST inspection.
        if lower.ends_with(".py") {
            let mut raw = Vec::new();
            if (&mut entry)
                .take(MAX_SCRIPT_MEMBER_BYTES)
                .read_to_end(&mut raw)
                .is_ok()
            {
                let buf = String::from_utf8_lossy(&raw);
                let is_ts = lower.contains("/code/") || lower.starts_with("code/");
                findings.extend(scan_python_source(&buf, &member_loc, is_ts));
                if !is_ts {
                    findings.push(Finding::new(
                        "QK-PT-002",
                        "Unexpected Python Script Outside TorchScript code/ Directory",
                        Severity::High,
                        Confidence::Deterministic,
                        ThreatCategory::PolyglotPayload,
                        &member_loc,
                        "PyTorch archive embeds a Python script outside standard TorchScript paths.",
                        format!("Unexpected member '{}' ({} bytes)", name, uncomp_size),
                        "Audit the embedded script and avoid loading untrusted archives.",
                    ));
                }
            }
            continue;
        }

        // 3. Clearly rogue executables, shared libraries, or shell scripts inside PyTorch ZIP.
        if lower.ends_with(".so")
            || lower.ends_with(".dll")
            || lower.ends_with(".dylib")
            || lower.ends_with(".exe")
            || lower.ends_with(".sh")
            || lower.ends_with(".bat")
            || lower.ends_with(".ps1")
            || lower.ends_with(".elf")
        {
            findings.push(Finding::new(
                "QK-PT-002",
                format!("Hidden Executable / Script Inside PyTorch Archive ('{}')", name),
                Severity::Critical,
                Confidence::Deterministic,
                ThreatCategory::PolyglotPayload,
                &member_loc,
                "PyTorch model archive embeds an executable binary, shared library, or shell script.",
                format!("Rogue archive member '{}' ({} bytes)", name, uncomp_size),
                "Quarantine immediately. Legitimate PyTorch checkpoints never contain executables or shell scripts.",
            ));
            continue;
        }

        // 4. For small non-tensor metadata/unknown entries, sniff magic bytes for hidden ELF/PE/scripts.
        let is_tensor_blob = lower.contains("/data/") || lower.starts_with("data/");
        if !is_tensor_blob && uncomp_size > 16 && uncomp_size <= 2 * 1024 * 1024 {
            let mut sniff = Vec::new();
            if (&mut entry).take(65_536).read_to_end(&mut sniff).is_ok() {
                for h in scan_magic_signatures(&sniff, 0) {
                    findings.push(
                        Finding::new(
                            "QK-PT-002",
                            format!("Hidden {} Inside PyTorch ZIP Member", h.kind),
                            Severity::Critical,
                            Confidence::Deterministic,
                            ThreatCategory::PolyglotPayload,
                            &member_loc,
                            "Non-tensor archive member contains a valid executable or nested archive header.",
                            h.detail,
                            "Quarantine this checkpoint and inspect its provenance.",
                        )
                        .with_offset(h.offset as u64),
                    );
                }
            }
        }
    }

    findings
}

fn scan_pytorch_tar_file(path: &Path, display_loc: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let Ok(file) = File::open(path) else {
        return findings;
    };
    let mut archive = tar::Archive::new(file);
    let Ok(entries) = archive.entries() else {
        return findings;
    };

    for entry in entries.flatten() {
        let raw_name = String::from_utf8_lossy(entry.path_bytes().as_ref()).into_owned();
        let name = if raw_name.is_empty() {
            "unknown".to_string()
        } else {
            raw_name
        };
        let member_loc = format!("{}::{}", display_loc, name);
        let lower = name.to_lowercase();
        let entry_type = entry.header().entry_type();
        let entry_size = entry.header().size().unwrap_or(0);

        // 1. TarSlip path traversal check on every TAR entry path.
        if is_unsafe_relative_path(&name) {
            findings.push(Finding::new(
                "QK-PT-002",
                "TAR Path Traversal Entry (TarSlip)",
                Severity::Critical,
                Confidence::Deterministic,
                ThreatCategory::PathTraversal,
                display_loc,
                "Legacy PyTorch TAR archive entry attempts directory traversal outside extraction root (TarSlip).",
                format!("Malicious TAR entry path: '{}'", name),
                "Do not unpack or load this TAR checkpoint.",
            ));
        }

        // 2. Symlink / hardlink escape check.
        if entry_type.is_symlink() || entry_type.is_hard_link() {
            let link_target = entry
                .link_name_bytes()
                .map(|b| String::from_utf8_lossy(b.as_ref()).into_owned())
                .unwrap_or_default();
            if link_target.is_empty() || is_unsafe_relative_path(&link_target) {
                findings.push(Finding::new(
                    "QK-PT-002",
                    format!(
                        "TAR {} Escape Entry ('{}' -> '{}')",
                        if entry_type.is_symlink() {
                            "Symlink"
                        } else {
                            "Hardlink"
                        },
                        name,
                        link_target
                    ),
                    Severity::Critical,
                    Confidence::Deterministic,
                    ThreatCategory::PathTraversal,
                    &member_loc,
                    "Legacy PyTorch TAR archive contains a symlink or hardlink targeting an absolute or escaping host path.",
                    format!("TAR link '{}' -> '{}'", name, link_target),
                    "Reject this TAR checkpoint; legitimate PyTorch TAR checkpoints never contain escaping links.",
                ));
            }
            continue;
        }

        // 3. Unexpected Python script inside TAR checkpoint.
        if lower.ends_with(".py") {
            let mut raw = Vec::new();
            if entry
                .take(MAX_SCRIPT_MEMBER_BYTES)
                .read_to_end(&mut raw)
                .is_ok()
            {
                let buf = String::from_utf8_lossy(&raw);
                findings.extend(scan_python_source(&buf, &member_loc, false));
            }
            findings.push(Finding::new(
                "QK-PT-002",
                format!(
                    "Unexpected Python Script Inside PyTorch TAR Checkpoint ('{}')",
                    name
                ),
                Severity::High,
                Confidence::Deterministic,
                ThreatCategory::PolyglotPayload,
                &member_loc,
                "Legacy PyTorch TAR archive embeds an unexpected Python script.",
                format!("Unexpected TAR member '{}' ({} bytes)", name, entry_size),
                "Audit the embedded script and avoid loading untrusted TAR checkpoints.",
            ));
            continue;
        }

        // 4. Unexpected native executables, shared libraries, or shell scripts inside TAR.
        if lower.ends_with(".so")
            || lower.ends_with(".dll")
            || lower.ends_with(".dylib")
            || lower.ends_with(".exe")
            || lower.ends_with(".sh")
            || lower.ends_with(".bat")
            || lower.ends_with(".ps1")
            || lower.ends_with(".elf")
        {
            findings.push(Finding::new(
                "QK-PT-002",
                format!(
                    "Hidden Executable / Script Inside PyTorch TAR Archive ('{}')",
                    name
                ),
                Severity::Critical,
                Confidence::Deterministic,
                ThreatCategory::PolyglotPayload,
                &member_loc,
                "Legacy PyTorch TAR archive embeds an executable binary, shared library, or shell script.",
                format!("Rogue TAR member '{}' ({} bytes)", name, entry_size),
                "Quarantine immediately. Legitimate PyTorch checkpoints never bundle executables.",
            ));
            continue;
        }

        // 5. Standard PyTorch TAR pickle streams (`pickle`, `storages`, `tensors`, `*.pkl`).
        if lower == "pickle"
            || lower.ends_with(".pkl")
            || lower.ends_with(".pickle")
            || lower == "storages"
            || lower == "tensors"
        {
            let mut buf = Vec::new();
            if entry
                .take(MAX_ARCHIVE_MEMBER_BYTES)
                .read_to_end(&mut buf)
                .is_ok()
            {
                findings.extend(scan_pickle_bytes(&buf, &member_loc));
            }
            continue;
        }

        // 6. Sniff small unexpected TAR entries for hidden executable/archive magic headers.
        if entry_size > 16 && entry_size <= 2 * 1024 * 1024 {
            let mut sniff = Vec::new();
            if entry.take(65_536).read_to_end(&mut sniff).is_ok() {
                for h in scan_magic_signatures(&sniff, 0) {
                    findings.push(
                        Finding::new(
                            "QK-PT-002",
                            format!("Hidden {} Inside PyTorch TAR Member", h.kind),
                            Severity::Critical,
                            Confidence::Deterministic,
                            ThreatCategory::PolyglotPayload,
                            &member_loc,
                            "Unexpected TAR member contains a valid executable or nested archive header.",
                            h.detail,
                            "Quarantine this TAR checkpoint immediately.",
                        )
                        .with_offset(h.offset as u64),
                    );
                }
            }
        }
    }
    findings
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::tempdir;

    fn make_valid_elf64() -> Vec<u8> {
        let mut elf = vec![0u8; 64];
        elf[0..4].copy_from_slice(b"\x7FELF");
        elf[4] = 2;
        elf[5] = 1;
        elf[6] = 1;
        elf[16..18].copy_from_slice(&2u16.to_le_bytes());
        elf[18..20].copy_from_slice(&0x3Eu16.to_le_bytes());
        elf
    }

    #[test]
    fn zipslip_catches_windows_drive_paths() {
        let mut buf = Vec::new();
        {
            let mut zw = zip::ZipWriter::new(Cursor::new(&mut buf));
            let opts = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored);
            zw.start_file("C:\\Windows\\System32\\evil.dll", opts)
                .unwrap();
            zw.write_all(b"dummy").unwrap();
            zw.finish().unwrap();
        }
        let findings = check_zip_duplicate_entries_and_polyglots(&buf, "win_zipslip.pt");
        assert!(
            findings
                .iter()
                .any(|f| f.rule_id == "QK-PT-002" && f.title.contains("ZipSlip")),
            "expected ZipSlip finding for Windows drive path, got: {:?}",
            findings
        );
    }

    #[test]
    fn zip64_eocd_and_locator_parses_duplicate_entries_correctly() {
        // Synthesize a minimal ZIP64 archive (PK\x03\x04 x2 -> PK\x01\x02 x2 -> PK\x06\x06 -> PK\x06\x07 -> PK\x05\x06 with u32::MAX sentinels).
        let mut out = Vec::new();
        let name = b"archive/data.pkl";
        let payload = b"\x80\x02}.";

        let mut lfh_offsets = Vec::new();
        for _ in 0..2 {
            lfh_offsets.push(out.len() as u64);
            out.extend_from_slice(b"PK\x03\x04");
            out.extend_from_slice(&45u16.to_le_bytes()); // version needed 4.5 (ZIP64)
            out.extend_from_slice(&0u16.to_le_bytes()); // flags
            out.extend_from_slice(&0u16.to_le_bytes()); // stored
            out.extend_from_slice(&0u16.to_le_bytes()); // mod time
            out.extend_from_slice(&0u16.to_le_bytes()); // mod date
            out.extend_from_slice(&0u32.to_le_bytes()); // crc
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name);
            out.extend_from_slice(payload);
        }

        let cd_offset = out.len() as u64;
        for &lh_off in &lfh_offsets {
            out.extend_from_slice(b"PK\x01\x02");
            out.extend_from_slice(&45u16.to_le_bytes());
            out.extend_from_slice(&45u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            // ZIP64 extra field storing 64-bit local header offset
            let mut extra = Vec::new();
            extra.extend_from_slice(&0x0001u16.to_le_bytes());
            extra.extend_from_slice(&8u16.to_le_bytes());
            extra.extend_from_slice(&lh_off.to_le_bytes());
            out.extend_from_slice(&(extra.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // comment len
            out.extend_from_slice(&0u16.to_le_bytes()); // disk start
            out.extend_from_slice(&0u16.to_le_bytes()); // int attrs
            out.extend_from_slice(&0u32.to_le_bytes()); // ext attrs
            out.extend_from_slice(&u32::MAX.to_le_bytes()); // ZIP64 sentinel for local header offset
            out.extend_from_slice(name);
            out.extend_from_slice(&extra);
        }
        let cd_size = (out.len() as u64) - cd_offset;

        // ZIP64 EOCD Record (`PK\x06\x06`, 56 bytes)
        let z64_eocd_offset = out.len() as u64;
        out.extend_from_slice(b"PK\x06\x06");
        out.extend_from_slice(&44u64.to_le_bytes()); // remaining size
        out.extend_from_slice(&45u16.to_le_bytes()); // version made by
        out.extend_from_slice(&45u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u32.to_le_bytes()); // disk number
        out.extend_from_slice(&0u32.to_le_bytes()); // disk with CD
        out.extend_from_slice(&2u64.to_le_bytes()); // entries on disk
        out.extend_from_slice(&2u64.to_le_bytes()); // total entries
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());

        // ZIP64 EOCD Locator (`PK\x06\x07`, 20 bytes)
        out.extend_from_slice(b"PK\x06\x07");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&z64_eocd_offset.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());

        // Standard 32-bit EOCD with ZIP64 sentinels (`u32::MAX`)
        out.extend_from_slice(b"PK\x05\x06");
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&u16::MAX.to_le_bytes());
        out.extend_from_slice(&u16::MAX.to_le_bytes());
        out.extend_from_slice(&u32::MAX.to_le_bytes());
        out.extend_from_slice(&u32::MAX.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());

        let findings = check_zip_duplicate_entries_and_polyglots(&out, "large_zip64.pt");
        assert!(
            findings
                .iter()
                .any(|f| f.rule_id == "QK-PT-001" && f.title.contains("Duplicate ZIP Entry")),
            "expected ZIP64 duplicate entry finding, got: {:?}",
            findings
        );
    }

    #[test]
    fn prepended_elf_zip_polyglot_is_flagged_and_embedded_zip_still_scanned() {
        let mut zip_buf = Vec::new();
        {
            let mut zw = zip::ZipWriter::new(Cursor::new(&mut zip_buf));
            let opts = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored);
            zw.start_file("archive/data.pkl", opts).unwrap();
            zw.write_all(b"\x80\x02cos\nsystem\nX\x02\x00\x00\x00id\x85R.")
                .unwrap();
            zw.finish().unwrap();
        }
        let mut poly = make_valid_elf64();
        poly.extend_from_slice(&zip_buf);

        let dir = tempdir().unwrap();
        let path = dir.path().join("polyglot.pt");
        std::fs::write(&path, &poly).unwrap();

        let findings = scan_pytorch_file(&path, "polyglot.pt");
        assert!(
            findings
                .iter()
                .any(|f| f.rule_id == "QK-BIN-001" && f.title.contains("Prepended")),
            "expected prepended ELF polyglot QK-BIN-001: {:?}",
            findings
        );
        assert!(
            findings
                .iter()
                .any(|f| f.rule_id == "QK-PT-002" && f.title.contains("Prepended")),
            "expected prepended prefix QK-PT-002: {:?}",
            findings
        );
        assert!(
            findings.iter().any(|f| f.rule_id == "QK-PKL-001"),
            "expected embedded data.pkl RCE QK-PKL-001 to still be scanned: {:?}",
            findings
        );
    }

    #[test]
    fn lfh_vs_central_directory_filename_mismatch_triggers_critical_qk_pt_001() {
        let mut buf = Vec::new();
        {
            let mut zw = zip::ZipWriter::new(Cursor::new(&mut buf));
            let opts = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored);
            zw.start_file("archive/data.pkl", opts).unwrap();
            zw.write_all(b"\x80\x02}.").unwrap();
            zw.finish().unwrap();
        }
        // Mutate ONLY the first occurrence (Local File Header) from `archive/data.pkl` to `archive/fake.pkl`
        // while keeping the Central Directory entry as `archive/data.pkl`.
        let needle = b"archive/data.pkl";
        let pos = buf
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("LFH filename present");
        buf[pos..pos + needle.len()].copy_from_slice(b"archive/fake.pkl");

        let findings = check_zip_duplicate_entries_and_polyglots(&buf, "mismatch.pt");
        assert!(
            findings.iter().any(|f| f.rule_id == "QK-PT-001"
                && f.severity == Severity::Critical
                && f.title.contains("Mismatch")),
            "expected critical QK-PT-001 LFH-vs-CD mismatch, got: {:?}",
            findings
        );
    }

    #[test]
    fn seven_zip_disguised_checkpoint_triggers_qk_pt_002() {
        let dir = tempdir().unwrap();
        let p = dir.path().join("nullifai.pt");
        let mut data = b"\x37\x7A\xBC\xAF\x27\x1C\x00\x04".to_vec();
        data.extend_from_slice(&[0u8; 32]);
        std::fs::write(&p, &data).unwrap();

        let findings = scan_pytorch_file(&p, "nullifai.pt");
        assert!(
            findings
                .iter()
                .any(|f| f.rule_id == "QK-PT-002" && f.title.contains("7z")),
            "expected QK-PT-002 for 7z checkpoint, got: {:?}",
            findings
        );
    }

    #[test]
    fn tar_checkpoint_catches_tarslip_symlink_escape_and_rogue_scripts() {
        let dir = tempdir().unwrap();
        let tar_path = dir.path().join("legacy.pt");
        {
            let f = File::create(&tar_path).unwrap();
            let mut builder = tar::Builder::new(f);

            // 1. TarSlip entry (manually write raw header to bypass tar crate's safe path check)
            let mut hdr_slip = tar::Header::new_ustar();
            hdr_slip.set_size(4);
            hdr_slip.set_mode(0o644);
            hdr_slip.set_entry_type(tar::EntryType::Regular);
            let slip_name = b"../../etc/evil.txt";
            hdr_slip.as_mut_bytes()[0..slip_name.len()].copy_from_slice(slip_name);
            hdr_slip.set_cksum();
            builder.append(&hdr_slip, &b"data"[..]).unwrap();

            // 2. Escaping symlink entry
            let mut hdr_sym = tar::Header::new_ustar();
            hdr_sym.set_entry_type(tar::EntryType::Symlink);
            hdr_sym.set_size(0);
            hdr_sym.set_mode(0o777);
            builder
                .append_link(&mut hdr_sym, "leak", "/etc/passwd")
                .unwrap();

            // 3. Unexpected Python script inside TAR
            let py_src = b"import os\nos.system('id')\n";
            let mut hdr_py = tar::Header::new_ustar();
            hdr_py.set_size(py_src.len() as u64);
            hdr_py.set_mode(0o644);
            hdr_py.set_entry_type(tar::EntryType::Regular);
            builder
                .append_data(&mut hdr_py, "evil.py", &py_src[..])
                .unwrap();

            builder.finish().unwrap();
        }

        let findings = scan_pytorch_file(&tar_path, "legacy.pt");
        assert!(
            findings
                .iter()
                .any(|f| f.rule_id == "QK-PT-002" && f.title.contains("TarSlip")),
            "expected TarSlip finding: {:?}",
            findings
        );
        assert!(
            findings
                .iter()
                .any(|f| f.rule_id == "QK-PT-002" && f.title.contains("Symlink Escape")),
            "expected TAR symlink escape finding: {:?}",
            findings
        );
        assert!(
            findings.iter().any(|f| f.rule_id == "QK-PY-001"),
            "expected embedded Python script RCE finding: {:?}",
            findings
        );
    }
}
