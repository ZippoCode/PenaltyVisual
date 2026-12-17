#!/bin/bash

set -e

CONFIG_FILE="configs/config.yaml"
ANNOTATION_FILE="data/annotations.csv"
OUTPUT_DIR="data/embeddings_crop"

echo "=========================================="
echo "Running Embedding Extraction"
echo "=========================================="
echo "Config: $CONFIG_FILE"
echo "Annotations: $ANNOTATION_FILE"
echo "Output Directory: $OUTPUT_DIR"
echo "=========================================="

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Config file not found: $CONFIG_FILE"
    exit 1
fi

if [ ! -f "$ANNOTATION_FILE" ]; then
    echo "Error: Annotation file not found: $ANNOTATION_FILE"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

python scripts/embeddings/run_embedding.py \
    --config "$CONFIG_FILE" \
    --annotations "$ANNOTATION_FILE" \
    --output_dir "$OUTPUT_DIR" \
    --force

echo "=========================================="
echo "Embedding extraction completed!"
echo "=========================================="
