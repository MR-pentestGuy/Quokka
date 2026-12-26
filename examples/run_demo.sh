#!/usr/bin/env bash
# Reproducible end-to-end Quokka walkthrough:
#   1) Zero-download scan of a real 3B Hugging Face model
#   2) Zero-download scan of a real 3.8B model using custom Python (`auto_map`)
#   3) Zero-download scan of a real 70B Hugging Face model (~135 GB across 17 shards!)
#   4) Deep scan of a synthetic trojanized checkpoint pinpointing exact issues + remediation
#   5) Built-in precision / recall benchmark scorecard

set -euo pipefail

QUOKKA="${QUOKKA_BIN:-./target/release/quokka}"
if [ ! -x "$QUOKKA" ]; then
  echo "Building Quokka release binary..."
  cargo build --release --locked
fi

echo "=== 1. Real 3B Model (Zero-Download HF Range Scan) ==="
"$QUOKKA" scan hf://Qwen/Qwen2.5-3B-Instruct || true

echo ""
echo "=== 2. Real 3.8B Model with Custom Code (auto_map detection) ==="
"$QUOKKA" scan hf://microsoft/Phi-3.5-mini-instruct || true

echo ""
echo "=== 3. Real 70B Model (134.6 GB / 17 Shards — Zero-Download HF Range Scan) ==="
"$QUOKKA" scan hf://deepseek-ai/DeepSeek-R1-Distill-Llama-70B \
  --sarif /tmp/deepseek-70b.sarif \
  --cyclonedx /tmp/deepseek-70b.bom.json || true

echo ""
echo "=== 4. Pinpointing Issues on a Synthetic Trojanized Model + Remediation ==="
DEMO_DIR="/tmp/quokka-demo-trojan"
CLEAN_DIR="/tmp/quokka-demo-clean"
rm -rf "$DEMO_DIR" "$CLEAN_DIR"
python3 examples/create_demo_model.py "$DEMO_DIR"
"$QUOKKA" scan "$DEMO_DIR" --depth deep --html /tmp/quokka-demo-report.html || true

echo ""
echo "=== 5. Zero-Exec Batch Sanitization + Verification ==="
"$QUOKKA" sanitize "$DEMO_DIR" --output "$CLEAN_DIR" --strip-chat-template --verify

echo ""
echo "=== 6. Precision / Recall / FPR Benchmark Scorecard ==="
"$QUOKKA" bench
