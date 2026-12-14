# Two-task CPU smoke benchmark

The authoring prompt asks for a floor and a spawn. The repair prompt gives
an explicit correction for an out-of-bounds spawn. Both have fixed target IDs.

| Candidate | Author | Repair |
|---|---|---|
| Assistant-authored Phase 0 examples checked through MCP | 1.0 IoU | 1.0 IoU |
| SmolLM2-135M-Instruct with SFT and DPO adapters | invalid syntax | invalid syntax |

I wrote the Phase 0 examples with access to the expected layouts. They serve
as positive controls. This comparison cannot estimate generalization or
iterative repair performance. I retried each task once with the previous draft and the first validator error. Both retries also failed. All four generated SmolLM2 responses started with
Python code fences. The scorer rejected them before geometry scoring.

The CPU run used one verified course (seed 0), then five repair preferences
from a separate single-crate scene. Both stages ran for one epoch. DPO
completed five steps with mean training loss 0.69297. The model used greedy
decoding capped at 160 new tokens. No invalid generations entered the corpus.
Checkpoints and generated predictions stay outside Git.

From the repository root, with the local model and adapters available, run

```powershell
uv run --project ml/dsl-llm ml/dsl-llm/predict.py checkpoints/smol examples/benchmark/tasks artifacts/test-pred --adapter checkpoints/smol-sft --adapter checkpoints/smol-dpo-complete --limit 160
uv run python -m sdsl_eval.benchmark examples/benchmark/truth artifacts/test-pred artifacts/test-scores
uv run python -m sdsl_eval.benchmark examples/benchmark/truth examples/benchmark/frontier artifacts/control-scores
```

The prediction command requires an unused output directory. The benchmark
returns a failing exit status for invalid responses.
