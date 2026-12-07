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

The decision critic uses 50,000 updates, batch size 256, Adam learning rate 0.0003, and Polyak coefficient 0.005. The main setting is training opportunity `t=1` and execution probability `p=.5`. Distance is `||a_F-a_A||² / (4 d_a)`; the eligibility radius is `.15` and the replacement cost is `.10 + .25d`. The actor and flow weights remain frozen.

## Run one task

```bash
python -m experiments.run_experiment --loader gfp \
  --loader-config loader_configs/my_task.json --benchmark ogbench \
  --output runs/my_task/seed0 --seed 0 --t 1 --p .5 \
  --eval-episodes 25 --cohort matched
```

Use `--benchmark d4rl` for normalized return or `--benchmark ogbench` for success percentage. Each run saves `evaluation.json`. Pair comparisons by using the same loaded actor–flow model, loader settings, and evaluation seed, with a separate output directory for each condition. The refinement API is in `baci/refinement.py`; the batch keys are `observations`, `actions`, `rewards`, `masks`, and `next_observations`.

## Main benchmark suites

These suites use ten independent backbone training seeds. OGBench uses five goals per category and 100 episodes per goal. The script averages goals within a seed, then reports the mean and sample standard deviation across seeds. D4RL uses 50 episodes per AntMaze task and ten per MuJoCo or Adroit task.

Generate commands for the desired suite, then execute them:

```bash
python -m experiments.run_suite --benchmark ogbench --backbone gfp
python -m experiments.run_suite --benchmark ogbench --backbone fac
python -m experiments.run_suite --benchmark d4rl --backbone gfp
python -m experiments.run_suite --benchmark d4rl --backbone fac
```

Place each loader configuration at `loader_configs/<backbone>/<task>/seed<N>.json`. OGBench covers 21 GFP categories (105 goals) and 11 FAC categories (55 goals), including five visual goals for each backbone. Visual loader files specify the checkpoint's `frame_stack`, and the upstream agent configuration specifies its encoder. Public FAC visual configurations use three stacked frames and `impala_small`. Add `--state-only` to the planner and aggregator only when selecting the state-based subset.

```bash
python -m experiments.aggregate --benchmark ogbench --backbone gfp \
  --input runs/ogbench/gfp --output runs/ogbench_gfp_summary.json
python -m experiments.aggregate --benchmark d4rl --backbone fac \
  --input runs/d4rl/fac --output runs/d4rl_fac_summary.json
```

The aggregator checks the required task, goal, seed, episode, and fit settings. It accepts a directory of evaluation files or JSONL containing complete evaluation records. Re-evaluating a saved, matching critic with `--reuse-critic` replaces the earlier evaluation for that seed; it is not an additional seed. For evaluation files without embedded fit metadata, retain the matching `critic_fit.json` and `decision_critic.msgpack` beside the evaluation and use directory input.

## Matched checkpoint comparisons

Use `--cohort matched` and 25 paired episodes per goal on OGBench or per task on D4RL. OGBench uses ten categories with five goals each for both backbones; goals and categories are averaged equally within their levels. The D4RL task scopes are GFP Source (18), GFP All (21, adding three medium-replay tasks), and FAC All (23). These runs fix one trained backbone per task.

- Actor and Flow use `--mode actor` and `--mode flow`; inherited-critic selection uses `--mode q_select`.
- FQE and BACI use `--t 0` and `--t 1`, respectively. Match `--p` for direct comparisons. For BACI at `p=1`, use `--reuse-critic` with the corresponding `p=.5` fit.
- The paired Puzzle experiment evaluates Puzzle-3×3 and Puzzle-4×4 separately for both backbones, using `p=1` and five goals of 25 aligned episodes each. The planner adds `--record-episodes`. For individual runs, pair FQE and BACI files with five `--pair FQE_JSON BACI_JSON` arguments to `experiments.paired_puzzle`. The default is 20,000 goal-stratified paired bootstrap resamples; set `--bootstrap-seed` to choose the resampling seed.

Replace `EVAL_SEED` with the evaluation seed. The first three lines print the OGBench, D4RL, and paired Puzzle run plans respectively. Execute the commands emitted for your chosen plan before its matching aggregation command:

```bash
python -m experiments.paper_tables plan --table 3 --evaluation-seed EVAL_SEED
python -m experiments.paper_tables plan --table 4 --evaluation-seed EVAL_SEED
python -m experiments.paper_tables plan --table 5 --evaluation-seed EVAL_SEED

python -m experiments.paper_tables aggregate --table 3 --evaluation-seed EVAL_SEED
python -m experiments.paper_tables aggregate --table 4 --evaluation-seed EVAL_SEED
python -m experiments.paper_tables aggregate --table 5 --evaluation-seed EVAL_SEED
```

## Repeated fits, component controls, and sensitivity

Use a fixed backbone and 100 episodes per goal (`--cohort diagnostic`) in these experiments.

- **Repeated fits:** GFP and FAC on AntMaze-G, AntMaze-L, and Cube-2. Evaluate Actor, Q-select, FQE and BACI; the fitted selectors use `p=.5` and `p=1` with fit indices 1 and 2.
- **Cost and radius:** GFP and FAC on AntMaze-G and Cube-2. Evaluate default versus zero cost (`--margin 0 --distance-weight 0`), crossed with default versus removed radius (`--radius 1`). The last setting retains the finite/distinct candidate checks. Run the repeated-fit plan first to reuse its matching BACI critics for the base condition. The factor contrasts and interaction are aggregated separately.
- **Sensitivity:** For cost and radius use the same category families and also test half and double cost and radii .10 and .20. For execution probability use AntMaze-G and AntMaze-L, comparing FQE and BACI at `p=.25`, `.5`, and `.75` and inherited-critic selection at `p=1`. Each probability sweep reuses its fitted critic.

The following plan and aggregate pairs follow the listed order: repeated fits, cost/radius controls, cost/radius sensitivity, and probability sensitivity. Keep `--runs` and `EVAL_SEED` the same when passing fitted critics between plans.

```bash
python -m experiments.paper_tables plan --table 6 --evaluation-seed EVAL_SEED
python -m experiments.paper_tables aggregate --table 6 --evaluation-seed EVAL_SEED
python -m experiments.paper_tables plan --table 7 --evaluation-seed EVAL_SEED
python -m experiments.paper_tables aggregate --table 7 --evaluation-seed EVAL_SEED
python -m experiments.paper_tables plan --table 8a --evaluation-seed EVAL_SEED
python -m experiments.paper_tables aggregate --table 8a --evaluation-seed EVAL_SEED
python -m experiments.paper_tables plan --table 8b --evaluation-seed EVAL_SEED
python -m experiments.paper_tables aggregate --table 8b --evaluation-seed EVAL_SEED
```

## Continuation diagnostic

Complete the repeated-fit runs first. The default manifest uses repeat 1 under `runs/paper_tables/6`. If you choose another output root, update its `fitted_run` paths.

```bash
python -m experiments.run_continuation --manifest configs/continuation_paper.json \
  --output runs/continuation.json
```

The manifest selects 72 eligible states across six OGBench goals, 36 states per backbone. The runner replays a seeded action prefix before each branch, forces the actor or flow action first, and then uses either actor-only or selector continuation. It uses 16 pairs per state per continuation and up to 128 steps. The manifest supports explicit replay coordinates or deterministic eligible-state selection. It selects the checkpoint discount by default. In `cost_adjusted` mode, the initial forced flow action and later executed replacements each pay their corresponding cost. Choose `raw_reward` to report returns without these deductions.

## Inference timing

Add `--time-actions` to a fitted `t=1`, `p=.5` run, or reuse its fit with `--reuse-critic`. Write the timing runs under `runs/latency`. Use the same hardware and software for all runs. Each `latency.json` records synchronized batch-one Actor, Flow, and BACI times with five warm-ups and 100 timed calls, excluding fitting and environment steps. The suite averages task medians and separately averages the per-task BACI/Actor median ratios.

```bash
python -m experiments.aggregate_latency --manifest configs/latency_paper.json \
  --input runs/latency --output runs/latency_summary.json
```

The timing manifest specifies 15 tasks per backbone.

## License

BACI is released under the [MIT License](LICENSE). Upstream implementations and benchmark assets retain their own terms.
