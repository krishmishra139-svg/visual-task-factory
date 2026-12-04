# Visual Task Factory

An automated synthetic visual benchmark generator, independent pixel/OCR verification engine, mutation-testing framework, and multi-provider Vision-Language Model (VLM) evaluator (**Innodata Frontier AI Hackathon 2026 — Challenge 02**).

---

## 1. Repository Architecture

| File / Folder | Purpose |
| :--- | :--- |
| `generator.py` | Deterministic multi-domain visual task generator (`bar_chart`, `shape_counting`, `table_lookup`) across `easy`, `medium`, and `hard` regimes. |
| `validator.py` | Independent post-render visual validation engine (pixel-mask occlusion checks, RGB pixel sampling, template-based OCR for table cells & chart x-axis labels, and mutation suite). |
| `evaluator.py` | Multi-provider VLM evaluator (**Google Gemini** and **Groq Cloud**) enforcing strict 1-key JSON parsing, model identity verification, retry/timeout handling, and Wilson 95% CIs. |
| `analyzer.py` | Behavioral diagnostic engine producing task-domain rankings, difficulty degradation curves, color/occlusion confusion metrics, and representative failure cases. |
| `cli.py` | Click CLI entrypoint exposing `generate`, `generate-benchmark`, `validate`, `mutation-test`, `evaluate`, `eval-multiseed`, `compare`, `analyze`, and `reproduce`. |
| `test_verifier.py` & `test_mutation.py` | Automated `pytest` suite covering schema integrity, OCR tampering detection, provider routing, strict JSON rules, and 10 mutation tests. |
| `Dockerfile`, `reproduce.ps1`, `reproduce.sh` | Containerized and one-command execution scripts for offline reproducibility and live model evaluation. |
| `submission_artifacts/` | Pre-generated verification logs, 600-task multi-seed CI reports, mutation score reports, behavioral analysis, and end-to-end demo transcripts. |

---

## 2. Installation & Setup

```bash
git clone [https://github.com/krishmishra139-svg/visual-task-factory.git](https://github.com/krishmishra139-svg/visual-task-factory.git)
cd visual-task-factory
python -m venv venv

# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt