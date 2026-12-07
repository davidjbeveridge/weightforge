# WeightForge · Paper 1

**David J. Beveridge** · *Prefill Routing and Route-Gated Steering for Local Language Model Inference*

[Paper](main.pdf) · [HTML](main.html) · [Architecture](launch/architecture.svg) · [Benchmark chart](launch/held-out-results.svg) · [Demo](launch/weightforge-demo.mp4)

The frozen add-on passed 14/15 held-out tasks versus 12/15 for the original 4-bit Qwen3.5-9B. Paired warm generation was 1.4445× faster on one Apple M2 Max (95% bootstrap CI 1.1901–1.9128×); exact McNemar p = 0.625 for the observed pass-count gain.

`held-out-evidence.json` includes anonymous paired task medians and pass outcomes. Sum per-arm medians and divide original by candidate to check speedup; count the Boolean outcomes to check passes. The archived Phase 1 `src/weightforge/` explains the implementation. This packet excludes model weights, held-out prompts and outputs, and private project history. It supports checking the reported arithmetic and inspecting the method. A bitwise checkpoint reconstruction or full GPU replay requires separately available inputs.
