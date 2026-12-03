# Technical Explanation: Visual Task Factory

## 1. System Architecture & Ground-Truth Integrity
**Visual Task Factory** is a deterministic synthetic visual benchmark pipeline designed to evaluate frontier Vision-Language Models (VLMs) without static dataset contamination or manual labeling bottlenecks.

```text
[Seeded Task Spec] ──► [Pre-Render Ground-Truth Lock] ──► [Geometric / Tie Verifier]
                                                                    │
                                                                    ▼
[JSON Report + 95% CI] ◄── [Deterministic Normalizer] ◄── [Multi-Provider VLM Query]