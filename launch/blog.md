# Two more tasks passed in 31% less time: what I learned running Qwen on a Mac

I wanted a local model that would stop talking once it had answered the question. If I’ve asked for a JSON object, I don’t need a paragraph explaining the JSON. If I’ve asked for a Python function, I want the function to pass its tests. Could a frozen model tell, partway through reading the prompt, which kind of answer it was about to give?

On an M2 Max, my frozen 4-bit Qwen3.5-9B setup finished 15 held-out tasks in **31% less warm generation time** and passed **two more tasks**. I was aiming for twice the speed. I got **1.44×**, and one task that the original model handled regressed. The result was useful because it exposed exactly where I’d spend the next round of experiments.

![Held-out comparison: 54.507 to 37.734 seconds and 12 to 14 passes out of 15.](held-out-results.svg)

## One prompt, one prefill

Prefill is the work the model does to read the prompt before generating the first token. About halfway through, four small analytical heads look at the state of the final prompt token and score whether the task needs a tool, structured output, code, or reasoning. The remaining layers pick up from the same cache. There’s no separate model pass to decide what to do.

![Architecture: a layer-16 readout inspects the prefill state and selects steering and stopping rules; the model resumes from the same cache.](architecture.svg)

For structured output, the runner can stop after a complete JSON object. For Python, it looks for a closed code fence that parses. For numeric reasoning, it can steer toward a concise answer and stop after a `FINAL:` number. The original weights don’t change. The runner adds small vectors to intermediate activations on selected routes, and the underlying generator still produces one token at a time.

Here’s one example from the **development** run. Both versions correctly turned “Cluster in us-west-2 with 12 nodes and autoscaling disabled” into the required JSON on both passes. The original model took **1.79 s** at the median; the frozen configuration took **1.19 s**. That is one useful illustration. The held-out suite is the benchmark.

## What the comparison shows

The frozen configuration passed **14/15** held-out tasks, versus **12/15** for the original and **12/15** for a random-steering control. The underlying paired counts are more revealing: three tasks went from fail to pass, and one went from pass to fail. That’s a real net gain on these tasks. Fifteen tasks aren’t enough to establish that quality will improve on other workloads; the exact McNemar test gave **p = 0.625**.

The paired bootstrap interval for speedup was **1.19–1.91×**. The time measure covers warm response generation, including routing and stopping checks; it excludes loading the model and scoring responses. I didn’t measure energy or dollar cost. The experiment also reports a single memory peak across the evaluation, so it doesn’t tell us how much memory one arm saved over another.

## What didn’t work

The most ambitious experiment tried to produce 16 token slots in parallel. It was quick at emitting tokens and passed **1 of 20 development tasks**. Draft verification looked more promising: it accepted many proposed tokens, but acceptance didn’t translate into a clear wall-clock win over adaptive autoregressive decoding. Steering code toward brevity created a different failure: even a code-calibrated direction broke fence formatting and cut code passes from **6/6 to 4/6** on development tasks.

Those failures changed what I wanted from the system. A router can recognize that an answer is code and still choose a bad way to generate it. A faster decoder can also look good simply because it stops before finishing the job. The useful metric is how long it takes to produce something that passes the check.

The next question I’d ask is whether we can keep the gains for short, verifiable responses while preserving code structure and ordinary prose. I’d start with new tasks and matched controls; the held-out failures in this paper can motivate the question without becoming tuning examples.

**Read the paper:** [Paper 1 review copy](../main.pdf). The release links will point to the arXiv version and the archived research artifacts.
