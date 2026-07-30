#!/bin/bash
set -x

WORKERS=16
INPUT="../data/sft.jsonl"
OUTPUT="../data/sft_traces.jsonl"
LOG_FILE="generate_sft_traces_$(date +%Y%m%d_%H%M%S).log"

python3 generate_sft_traces.py \
    --input "$INPUT" \
    --output "$OUTPUT" \
    --workers "$WORKERS" \
    2>&1 | tee "$LOG_FILE"
