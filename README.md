# Visual Task Factory

**Deterministic Synthetic Visual Benchmark, Independent Pixel-Based Validator & Multi-Provider Multimodal AI Evaluation Pipeline**

Built for **Track 2 of the Innodata AI Hackathon**, `visual-task-factory` generates seeded visual reasoning tasks (`bar_chart`, `table_lookup`, `shape_counting`), independently verifies ground truth against rendered PNG pixels, and benchmarks multimodal AI models with strict JSON schema enforcement, 95% Wilson confidence intervals, and 3× repeatability testing.

---

## Demonstration Video

> **Demo Video Coming Soon**
>
> Replace this block with your recorded walkthrough (YouTube, Loom, or GitHub-hosted `.mp4`):
>
> ```markdown
> [![Visual Task Factory Demo](https://img.youtube.com/vi/YOUR_VIDEO_ID/0.jpg)](https://youtu.be/YOUR_VIDEO_ID)
> ```

---

## Latest 3× Live Benchmark Results (45-Task Stratified Manifest, Seed 42)

| Model | Identity Status | Runs | Generated | Validated | Evaluated | Correct | Visual Mistakes | Format Errors | API/ID Errors | Model Acc (Correct/Evaluated) | 95% Wilson CI | Avg Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemini-3.5-flash-lite` | `VERIFIED` | 3 | 135 | 135 | 134 | 128 | 6 | 0 | 1 | 95.52% (±2.23%) | [90.58%, 97.93%] | 3047.1 |
| `cloudflare/@cf/meta/llama-3.2-11b-vision-instruct` | `ENDPOINT_IDENTIFIED` | 3 | 135 | 135 | 135 | 97 | 38 | 0 | 0 | 71.85% (±1.28%) | [63.74%, 78.75%] | 1407.8 |

---

## Quick Start

```powershell
git clone [https://github.com/krishmishra139-svg/visual-task-factory.git](https://github.com/krishmishra139-svg/visual-task-factory.git)
cd visual-task-factory
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt