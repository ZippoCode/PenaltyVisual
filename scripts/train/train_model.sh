#!/bin/bash

set -e

CONFIG_FILE="configs/config.yaml"

echo "=========================================="
echo "Running Training Model"
echo "Config: $CONFIG_FILE"
echo "=========================================="

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Config file not found: $CONFIG_FILE"
    exit 1
fi

python scripts/train/run_train.py \
    --config "$CONFIG_FILE" \

echo "=========================================="
echo "Training completed!"
echo "=========================================="
