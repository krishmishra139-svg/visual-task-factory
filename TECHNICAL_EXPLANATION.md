# Technical Explanation: Visual Task Factory

## 1. System Architecture & Multi-Provider Routing
**Visual Task Factory** is a deterministic synthetic visual benchmark pipeline designed to evaluate frontier Vision-Language Models (VLMs) across three independent providers (**Google Gemini**, **OpenRouter**, and **Groq Cloud**) without static dataset contamination.

```text
[Seeded Task Spec] ──► [Pre-Render State] ──► [Post-Render Pixel-Mask Verifier]
                                                               │
                                                               ▼
[JSON Report + 95% CI] ◄── [Deterministic Grader] ◄── [Provider Router: Gemini | OpenRouter | Groq]