# Bellman-Aware Conservative Intervention (BACI)

BACI freezes a pretrained one-step actor and flow generator, then fits a decision critic on logged transitions. The Bellman target values future eligible actor–flow replacements. At deployment the selector returns the original actor action unless the flow candidate clears the distance and cost checks and the execution coin permits replacement.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

Use [Guided Flow Policy (GFP)](https://github.com/Simple-Robotics/guided-flow-policy) or [Flow Actor-Critic (FAC)](https://github.com/JongseongChae/FAC) to train or restore the actor–flow pair. The helper `scripts/fetch_upstreams.sh` fetches both projects. Use the upstream revision compatible with your checkpoint and follow its environment setup for OGBench or D4RL, including legacy MuJoCo dependencies where applicable. Configure checkpoint loading using the JSON examples in `loader_configs/examples/`.

## Run experiments

For one task, point a loader configuration at your frozen checkpoint. Use the same checkpoint and evaluation seed for each compared condition.

```sh
python -m experiments.run_experiment --loader gfp \
  --loader-config loader_configs/my_task.json --benchmark ogbench \
  --output runs/my_task/seed0 --seed 0 --t 1 --p .5 \
  --eval-episodes 25 --cohort matched
```

- **Benchmarks.** Use `experiments.run_suite` to print the commands, run them, and summarize with `experiments.aggregate`. Choose `ogbench` or `d4rl` and `gfp` or `fac`. Place configs at `loader_configs/<backbone>/<task>/seed<N>.json`. The full benchmark uses ten training seeds; use `--state-only` on both commands only for the state-input subset.
- **Matched comparisons and paired Puzzle tests.** Use the [matched-run presets](experiments/paper_tables.py#L64-L87) for OGBench, D4RL, or the paired Puzzle experiment. These use fixed checkpoints and paired evaluation episodes.
- **Repeated fits, cost and radius controls, and probability sweeps.** Use the [diagnostic presets](experiments/paper_tables.py#L88-L105). Run repeated fits before the cost-and-radius control. Keep the evaluation seed and run directory the same when reusing fits.
- **Continuation and inference time.** Run `experiments.run_continuation` with [the continuation manifest](configs/continuation_paper.json) after repeated fits. For inference timing, add `--time-actions` to fitted runs and summarize with `experiments.aggregate_latency` and [the timing manifest](configs/latency_paper.json).

```sh
python -m experiments.run_suite --benchmark ogbench --backbone gfp
python -m experiments.aggregate --benchmark ogbench --backbone gfp \
  --input runs/ogbench/gfp --output runs/ogbench_gfp_summary.json
```

For the matched or diagnostic runs, use the planner's existing preset argument for both planning and aggregation. Run `python -m experiments.paper_tables --help` for the command syntax.

For summaries from run directories, keep each fitted run's `evaluation.json`, `critic_fit.json`, and `decision_critic.msgpack` together. Keep the matched source runs when summarizing controls that reuse fitted critics; keep `latency.json` beside its evaluation record. Imported JSONL summaries check recorded settings but cannot check the saved critic. Use a new output directory for each training attempt, including retries.

## License

BACI is released under the [MIT License](LICENSE). Upstream code and benchmark assets retain their own terms.
