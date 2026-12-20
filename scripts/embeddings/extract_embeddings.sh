#!/bin/bash
# Extract the embeddings of every clip. Paths come from the config file; options are passed on.

set -e

cd "$(dirname "$0")/../.."
python scripts/embeddings/run_embedding.py --force "$@"
