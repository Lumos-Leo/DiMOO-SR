#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python inference/inference_sr.py --checkpoint pretrained_models/DiMOO-SR "$@"
