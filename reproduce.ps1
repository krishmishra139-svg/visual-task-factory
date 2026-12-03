$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path "submission_artifacts" | Out-Null

Start-Transcript -Path "submission_artifacts\end_to_end_demo_transcript.txt" -Force
Write-Host "=== Visual Task Factory: Full Reproducible Pipeline ===" -ForegroundColor Cyan

python -c "import subprocess, pathlib; p = subprocess.run(['pytest', '-v'], capture_output=True, text=True); out = p.stdout + p.stderr; print(out); pathlib.Path('submission_artifacts/validation_test_log.txt').write_text(out, encoding='utf-8'); raise SystemExit(p.returncode)"

python cli.py reproduce

Stop-Transcript
Write-Host "[OK] Full demo transcript and all reports generated in submission_artifacts/" -ForegroundColor Green
