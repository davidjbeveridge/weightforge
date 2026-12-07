# WeightForge launch demo — 77 seconds

Captions are part of the picture. The JSON scene is a replay of recorded measurements, not live inference or a reconstruction of the model's exact output.

| Time | Picture | Narration |
|---|---|---|
| 0–10 s | Held-out results chart | Two more tasks passed in thirty-one percent less generation time. That's what WeightForge did on fifteen held-out tasks on an M2 Max. |
| 10–25 s | Frozen inference architecture | A small readout inspects the prompt halfway through prefill. The model resumes from the same cache. The readout selects steering and stopping rules without changing the original weights. |
| 25–45 s | Recorded development JSON task and paired timings | Here's one recorded development example. Both versions parsed this cluster description into valid JSON on both passes. The original took one point seven nine seconds at the median. WeightForge took one point one nine. |
| 45–64 s | Held-out benchmark table with original, frozen and random-steering arms | Across the held-out suite, we went from twelve passes to fourteen and cut generation time from fifty-four and a half to thirty-seven point seven seconds. Three tasks improved; one regressed. |
| 64–77 s | Failed parallel decoder then CTA | I missed the two-times target. My one-shot decoder passed only one of twenty development tasks. The paper shows what worked, what failed, and how I measured it. |

**Sources:** `EXP-012`, `dev2_json_01`, synchronous configuration vs. donor: 1185.63 ms vs. 1792.03 ms; both passed 2/2. `EXP-013`: frozen held-out comparison and exact McNemar test. `EXP-004`: 1/20 passed in the tested parallel-slot experiment. The JSON displayed in the replay is the expected object from the development rubric.
