# Bellman-Aware Conservative Intervention (BACI)

Source release accompanying the BlockSys manuscript.

BACI is an offline actor-flow selection method. It keeps a pretrained one-step actor and a pretrained flow policy fixed, then fits an additional decision critic whose Bellman target recursively includes future actor-flow selections.

## What is included

- `baci/`: the BACI operator, decision-critic refinement, and deployment policy.
- `baci/adapters/`: adapters for pretrained GFP and FAC agents.
- `experiments/`: benchmark task registry, evaluation, aggregation, and suite launchers.
- `configs/`: the fixed BACI hyperparameters and task scopes.
- `scripts/fetch_upstreams.sh`: fetches the public GFP and FAC implementations used as pretrained-policy backbones.
- `tests/`: CPU unit tests for the operator and protocol invariants.

## Method settings used in the main experiments

- decision-critic updates: 50,000
- batch size: 256
- Adam learning rate: 3e-4
- Polyak coefficient: 0.005
- training opportunity probability: `t = 1`
- deployment probability: `p = 0.5`
- normalized squared actor-flow distance: `||a_F-a_A||^2 / (4 d_a)`
- maximum eligible distance: `0.15`
- replacement cost: `0.10 + 0.25 d`
- actor and flow generators: frozen during BACI refinement

## Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

```

Check out the upstream revision compatible with your checkpoint before running a benchmark. `scripts/fetch_upstreams.sh` can download the public upstream projects, but its default-branch checkouts are not pinned experiment revisions. The public upstream projects have benchmark-specific dependencies (especially legacy D4RL / MuJoCo). Follow their installation notes when reproducing those environments.

## Quick CPU test

```bash
pytest -q
```

## Reproduction workflow

### 1. Train or restore an upstream actor-flow policy

Use the official GFP or FAC implementation under `third_party/` to train the pretrained actor-flow pair for the requested benchmark task. BACI does not modify the upstream actor or flow weights.

### 2. Fit the BACI decision critic

The refinement API is in `baci/refinement.py`. A backbone adapter exposes:

- one actor action,
- one flow proposal,
- critic evaluation with arbitrary critic parameters,
- pretrained target-critic parameters.

The runner consumes a standard offline batch dictionary with `observations`, `actions`, `rewards`, `masks`, and `next_observations`.

### 3. Evaluate

The BlockSys paper reports separate evaluation cohorts:

- **Table 1 (OGBench):** ten independent backbone training seeds, five goals per category and 100 evaluation episodes per goal. Average the five goal success percentages within each seed, then compute the mean and sample standard deviation across seeds.
- **Table 2 (D4RL):** ten backbone training seeds; 50 episodes per AntMaze task and ten per MuJoCo/Adroit task. Compute each seed's normalized return before taking cross-seed statistics.
- **Matched comparisons:** one fixed pretrained checkpoint per input/task and 25 episodes. The separate 100-episode diagnostics and repeated decision-critic fits also keep the backbone fixed; none are additional backbone training seeds.

Print Table 1–2 plans using the paper budgets:

```bash
python -m experiments.run_suite --benchmark ogbench --backbone gfp
python -m experiments.run_suite --benchmark ogbench --backbone fac
python -m experiments.run_suite --benchmark d4rl --backbone fac
```

The commands expect checkpoint loader configurations at `loader_configs/<backbone>/<task>/seed<N>.json`. Table 1 covers 21 GFP categories (105 goals) and 11 FAC categories (55 goals), each including five canonical visual tasks. Add `--state-only` to omit the visual row. The five visual IDs follow [GFP Appendix Table 9](https://simple-robotics.github.io/publications/guided-flow-policy/static/paper/guided-flow-policy.pdf#page=22) and the [FAC visual commands](https://github.com/JongseongChae/FAC#fac-on-visual-tasks-of-ogbench-pixel-based). A visual loader config must specify the original checkpoint's `frame_stack`; the upstream agent config must specify its encoder. Public FAC visual configurations use `frame_stack=3` and `impala_small`.


### 4. Aggregate

```bash
python -m experiments.aggregate --benchmark ogbench --backbone gfp --state-only --input runs/ogbench/gfp --output runs/ogbench_summary.json
python -m experiments.aggregate --benchmark d4rl --backbone fac --input runs/d4rl/fac --output runs/d4rl_summary.json
```

The aggregator processes per-run `evaluation.json` files, or JSONL containing the same records. It rejects duplicate seeds/task combinations, reused checkpoint identifiers, wrong episode budgets, missing task/goal/seed combinations and non-benchmark records. Omit `--state-only` when aggregating Table 1 including the visual row. The run records identify the loaded model by its parameters and configuration. Keep the original training records to document independent seeds.

## Upstream projects

BACI uses public pretrained-policy implementations rather than redistributing modified copies:

- Guided Flow Policy (GFP): https://github.com/Simple-Robotics/guided-flow-policy
- Flow Actor-Critic (FAC): https://github.com/JongseongChae/FAC

## Running a task with a compatible upstream checkout

After training an upstream checkpoint, create a loader config from
`loader_configs/examples/` and run:

```bash
python -m experiments.run_experiment \
  --loader gfp \
  --loader-config loader_configs/my_task.json \
  --output runs/my_task/seed0 \
  --seed 0 \
  --t 1 --p 0.5 \
  --eval-episodes 25 --cohort matched
```

Use the same pretrained model, loader settings, and `--seed` for paired runs. The checks compare the loaded model contents and do not depend on its directory. Use run records with content-based model identities for aggregation and critic reuse. Set `--benchmark ogbench` or `--benchmark d4rl` to request the corresponding score. Use a separate output directory for each control:

- Actor and Flow: `--mode actor` or `--mode flow`.
- Inherited critic: `--mode q_select --p <execution-probability>`, without a new fit.
- FQE and BACI: use `--t 0` and `--t 1`, respectively, and match `--p` for the comparison.
- Same-critic probability sweep: fit once, then set `--reuse-critic <previous-run-directory>` and change only `--p` and `--output`.
- Diagnostics: use `--eval-episodes 100 --cohort diagnostic`. Set `--critic-repeat` to vary the fitting seed without changing the checkpoint or evaluation resets; use `--margin`, `--distance-weight`, and `--radius` for component/sensitivity settings. Cost removal sets both cost coefficients to zero; `--radius 1` removes the distance threshold for clipped actions while retaining finite, distinct candidates.


Use upstream revisions compatible with the checkpoint and benchmark loader.

## Paper-to-code map: matched experiments and diagnostics

Use a fixed pretrained actor/flow checkpoint per task and a separate output directory for each run. In the commands below, set `BACKBONE` to `gfp` or `fac`, `SPEC` to the task's loader JSON, and `SEED` to the evaluation seed. Use the same values for each paired variant.

| Paper location | Task scope, changes, and outputs |
| --- | --- |
| Table 3 | OGBench; ten matched categories per backbone, five goals per category, 25 episodes per goal. Average goals within each category and give categories equal weight. Run Actor (`--mode actor`), Flow (`--mode flow`), inherited critic (`--mode q_select`), FQE.5 (`--t 0 --p .5`), BACI.5 (`--t 1 --p .5`), and BACI1 (`--t 1 --p 1 --reuse-critic <BACI.5-run-directory>`). Read `ogbench_success_pct` from each `evaluation.json`. |
| Table 4 | Use the same comparison modes on D4RL, 25 paired episodes per task. Average `d4rl_normalized_return` across tasks within each reported row. Matched scopes: GFP Source 18, GFP All 21 (Source plus three medium-replay tasks), FAC All 23. Do not substitute the ten-seed benchmark registry for this matched scope. |
| Table 5 | Separate Puzzle-3x3 and Puzzle-4x4 rows for GFP and FAC. Five goals × 25 aligned episode pairs; both variants deploy at p=1. Run the two commands below for each goal, then aggregate their `episode_outcomes`. |
| Table 6 | GFP/FAC × AntMaze-G, AntMaze-L, Cube-2; five goals per category, 100 episodes per goal; fit indices `--critic-repeat 1` and `2` on the same checkpoint and evaluation resets. Evaluate Actor, Q-select, FQE/BACI at p=.5 and p=1. Average the goal and fit results within a row; the two fits are not independent backbone seeds. |
| Table 7 | GFP/FAC × AntMaze-G and Cube-2; two fits and 100 episodes per goal. For BACI at p=.5, cross default/zero cost with default/removed radius. Zero cost: `--margin 0 --distance-weight 0`. Remove radius: `--radius 1` (finite/distinct checks remain). Use both options for Neither. |
| Table 8(a) | Same category families; 100 episodes per goal in the sensitivity cohort. In addition to the four configurations in Table 7, use half cost (`--margin .05 --distance-weight .125`), double cost (`--margin .20 --distance-weight .50`), and radii `.10` and `.20`. Do not pool these runs with Table 7's two-fit cohort. |
| Table 8(b) | GFP/FAC × AntMaze-G and AntMaze-L; 100 episodes per goal. Compare FQE (t=0) and BACI (t=1) at p=.25, .5, .75. Fit each critic once and use `--reuse-critic` to vary only p. The Q-select column uses `--mode q_select --p 1`. |

For Tables 3–4, use `--cohort matched --eval-episodes 25` and select the appropriate benchmark. For Tables 6–8, use `--cohort diagnostic --eval-episodes 100`. These experiments do not use the Table 1–2 suite launchers. All fitted runs use the same 50,000-update default unless reusing the identical fit for a probability sweep.


### Generate and aggregate Tables 3–8

Replace `EVAL_SEED` with the chosen paired evaluation seed (the loader templates are for backbone training seed 0). Use the **same evaluation seed** across every compared condition. The planner prints commands without executing them:

```bash
python -m experiments.paper_tables plan --table 3 --evaluation-seed EVAL_SEED
python -m experiments.paper_tables aggregate --table 3 --evaluation-seed EVAL_SEED
```

Repeat with `4`, `5`, `6`, `7`, `8a`, or `8b`. Execute Table 6 before Table 7 so the latter reuses Table 6's matching BACI critics for the Base condition. Aggregation checks the saved critic identity for each of the 40 Base links; use the same `--runs` directory and seed. The other cost/radius conditions fit separate critics because they change the Bellman target. Within a probability-only sweep, the commands reuse the same fitted critic and aggregation checks its identity. The paired Puzzle bootstrap uses 20,000 resamples; `--bootstrap-seed` sets the paired bootstrap RNG. Use the corresponding fitted inputs and fresh output directories.

### Table 5: per-episode pairing

For each goal, use a distinct output prefix `GOAL_DIR`:

```bash
python -m experiments.run_experiment --loader "$BACKBONE" --loader-config "$SPEC" \
  --seed "$SEED" --benchmark ogbench --cohort matched --eval-episodes 25 \
  --t 0 --p 1 --record-episodes --output "$GOAL_DIR/fqe"
python -m experiments.run_experiment --loader "$BACKBONE" --loader-config "$SPEC" \
  --seed "$SEED" --benchmark ogbench --cohort matched --eval-episodes 25 \
  --t 1 --p 1 --record-episodes --output "$GOAL_DIR/baci"
```

Run `python -m experiments.paired_puzzle --help`. Pass five `--pair FQE_JSON BACI_JSON` arguments, one for each goal in a single backbone/category row. This reports exclusive successes, the difference in percentage points, and an explicitly labeled goal-stratified paired bootstrap interval using 20,000 resamples by default, conditional on the fixed checkpoint. The interval is not adjusted for multiplicity.

### Section 5.3: continuation and deployment diagnostics

**Continuation.** Run the OGBench diagnostic with the provided protocol manifest:

```bash
python -m experiments.run_continuation --manifest configs/continuation_paper.json \
  --output runs/continuation.json
```

The manifest records `gap_objective` (`raw_reward` or `cost_adjusted`), a global uint32 `candidate_seed`, `paired_rollout_seeds` (16 distinct uint32 seeds) and `tasks` (six goal-specific tasks; use a row per included backbone). Each task row contains:

- `backbone`: `gfp` or `fac`; `task`: its exact OGBench single-goal ID.
- `loader_config`: JSON path for that pretrained actor/flow checkpoint and goal; `fitted_run`: output directory from `experiments.run_experiment` for the default fitted BACI critic on that same checkpoint and goal.
- `prefix_policy`: `actor` or `selector`; `prefix_policy_seed`: uint32 seed; `selector_p` and `discount`: the execution probability and return discount for this diagnostic. Use `checkpoint` to use the loaded backbone discount.
- Either `states`: a list of `{"reset_seed": ..., "prefix_steps": ...}` coordinates, or `selection`: an object with `reset_seeds`, `max_prefix_steps`, `stride`, and `count`. Selection scans seeded episodes in the given order, and time in increasing order, keeping eligible coordinates until the requested count. The manifest allocates 36 states to each backbone. It uses six goals across AntMaze-G, AntMaze-L, and Cube-2, with six eligible states per goal and backbone. The prefix policy is Actor for goal 1 and Selector for goal 2. Fit Table 6 before this command. The default manifest uses repeat 1 under `runs/paper_tables/6`. If the table planner uses a custom `--runs` directory, use the corresponding `fitted_run` paths. The runner verifies the completed evaluation, repeat, paired evaluation seed, and saved critic identity.

The runner restores the same wrapper and simulator state by replaying the identical seeded action prefix in a fresh environment before each branch. A branch forces the selected actor or flow action at the first step; subsequent actions use the assigned actor-only or selector continuation. The runner compares both continuations using shared policy randomness within pairs, 16 pairs per state per continuation, and at most 128 steps from the restored state. It rejects ineligible states and a non-reproducible replay observation and reports each gap and the negative-to-positive counts by backbone. The simulator seed comes from the replay coordinate; the 16 paired rollout seeds control the continuation policy draws. Use a deterministic seeded OGBench simulator/loader. In `cost_adjusted` mode the initial forced flow branch pays one replacement cost and selector continuation pays cost only at actually executed replacements; in `raw_reward` mode neither is deducted. The objective is labeled in the output. Use explicit coordinates to replay a fixed cohort, or the selection rule to construct a new cohort.

**Latency.** Add `--time-actions` to a fitted t=1 run (or restore its critic using `--reuse-critic`). This writes `latency.json` with synchronized batch-one Actor, Flow and BACI inference times, five warm-ups and 100 timed calls per method, excluding environment steps and critic fitting. Use the default p=.5 and the same hardware/software for all runs. Supply a JSON manifest mapping `gfp` and `fac` to the exact 15 distinct task IDs for each input:

```bash
python -m experiments.aggregate_latency --manifest configs/latency_paper.json \
  --input runs/latency --output runs/latency_summary.json
```

The aggregator checks cohort completeness and a common recorded JAX backend. It uses each task’s median of 100 timed calls, then reports the unweighted mean of those task medians and the mean of individual BACI/Actor ratios of medians (not the ratio of pooled means). Individual timing files retain the arithmetic mean as a separate diagnostic; old mean-only files are not accepted for this cohort.

## License

BACI source is released under the [MIT License](LICENSE). Independently installed upstream projects and benchmark assets retain their own terms.
