#!/usr/bin/env bash
set -euo pipefail
mkdir -p submission_artifacts

# 1. Capture clean pytest run log
pytest -v | tee submission_artifacts/validation_test_log.txt

# 2. Capture complete end-to-end reproduction transcript
python cli.py reproduce | tee submission_artifacts/end_to_end_demo_transcript.txt