# Verified text training data

The workspace provides the oracle. Training runs separately. Only log prompts
and scenes suitable for the intended corpus. For CLI logging, add
`--prompt "Build an alley" --trajectory data/log.jsonl` to `sdsl verify`.
For MCP, set `SDSL_TRAJECTORY_LOG` to a local JSONL path and pass the original
`prompt` to `compile_dsl`. Either route logs a single prompt and response.
To include intermediate turns, call `sdsl_eval.oracle.log_session` with a
list of role/content dictionaries as history. Only the final answer is verified.

```powershell
uv run python -m sdsl_eval.oracle sft data/courses --logs data/log.jsonl > data/sft.jsonl
uv run python -m sdsl_eval.oracle dpo data/courses > data/dpo.jsonl
uv run --project ml/dsl-llm ml/dsl-llm/train.py sft checkpoints/base data/sft.jsonl checkpoints/sft
uv run --project ml/dsl-llm ml/dsl-llm/train.py dpo checkpoints/base data/dpo.jsonl checkpoints/dpo --adapter checkpoints/sft
```

Use UTF-8 redirection. Place only valid scenes in the input tree. The generator
can combine imported and synthetic scenes. Hold out evaluation scenes before
export. Rejected completions intentionally contain errors. Floating examples
use a known change from the reference floor because Scene DSL permits floating
objects. The training script targets chat backbones with q_proj and v_proj.
The DPO adapter applies to the base merged with the SFT adapter.

Run `uv run python -m sdsl_eval.oracle reward` as a persistent subprocess.
Each input line is a JSON object with candidate and target DSL strings.
The response includes a reward from zero to one or an error for invalid input.
Only verified layouts receive alignment credit. Model training requires
separate weights and resources and has not been validated on a production model.
