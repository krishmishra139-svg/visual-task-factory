# Live Multimodal Benchmark Comparison Dashboard

- **Evaluation Type:** `LIVE_REPEATED_SCALE_BENCHMARK`
- **UTC Timestamp:** `2026-12-05T12:08:32.058097+00:00`

| Model | Identity Status | Runs | Generated | Validated | Evaluated | Correct | Visual Mistakes | Format Errors | API/ID Errors | Model Acc (Correct/Evaluated) | Pooled Model-Accuracy SD | Across-Run SD | 95% Wilson CI | Avg Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemini-3.5-flash-lite` | `VERIFIED` | 3 | 135 | 135 | 134 | 128 | 6 | 0 | 1 | 95.52% | ±2.23% | ±2.57% | [90.58%, 97.93%] | 3047.1 |
| `cloudflare/@cf/meta/llama-3.2-11b-vision-instruct` | `ENDPOINT_IDENTIFIED` | 3 | 135 | 135 | 135 | 97 | 38 | 0 | 0 | 71.85% | ±1.28% | ±1.28% | [63.74%, 78.75%] | 1407.8 |
