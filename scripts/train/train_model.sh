#!/bin/bash
# Train the classifier. Paths come from the config file; options are passed on.

set -e

cd "$(dirname "$0")/../.."
python scripts/train/run_train.py "$@"
