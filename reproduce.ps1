$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path "submission_artifacts" | Out-Null

# 1. Capture clean pytest run log
pytest -v | Tee-Object -FilePath "submission_artifacts\validation_test_log.txt"

# 2. Capture complete end-to-end reproduction transcript
python cli.py reproduce | Tee-Object -FilePath "submission_artifacts\end_to_end_demo_transcript.txt"