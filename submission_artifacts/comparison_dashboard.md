# Live Multimodal Benchmark Comparison Dashboard

- **Evaluation Type:** `LIVE_REPEATED_SCALE_BENCHMARK`
- **UTC Timestamp:** `2026-12-05T08:54:51.091065+00:00`

| Model | Identity Status | Runs | Tasks | End-to-End Acc (%) | Format-Compliant Acc (%) | 95% Wilson CI | Avg Latency (ms) | Visual Mistakes | Format Errors | API/ID Errors |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemini-3.5-flash-lite` | `VERIFIED` | 3 | 135 | 94.81% (±2.57%) | 95.52% | [89.68%, 97.47%] | 3047.1 | 6 | 0 | 1 |
| `cloudflare/@cf/meta/llama-3.2-11b-vision-instruct` | `ENDPOINT_IDENTIFIED` | 3 | 135 | 71.85% (±1.28%) | 71.85% | [63.74%, 78.75%] | 1407.8 | 38 | 0 | 0 |
| `zai/glm-4.6v-flash` | `VERIFIED` | 3 | 135 | 20.0% (±3.85%) | 100.0% | [14.12%, 27.54%] | 4583.0 | 0 | 31 | 77 |
