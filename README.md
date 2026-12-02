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

The aggregator processes per-run `evaluation.json` files, or JSONL containing the same records. It rejects duplicate seeds/task combinations, reused checkpoint identifiers, wrong episode budgets, missing task/goal/seed combinations and non-benchmark records. Omit `--state-only` when aggregating Table 1 including the visual row. Checkpoint identifiers identify restore paths/epochs, not proof of independent training; use only genuinely distinct checkpoints and retain their training records.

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

Use the same loader config and `--seed` for paired runs. Set `--benchmark ogbench` or `--benchmark d4rl` to request the corresponding score. Use a separate output directory for each control:

- Actor and Flow: `--mode actor` or `--mode flow`.
- Inherited critic: `--mode q_select --p <execution-probability>`, without a new fit.
- FQE and BACI: use `--t 0` and `--t 1`, respectively, and match `--p` for the comparison.
- Same-critic probability sweep: fit once, then set `--reuse-critic <previous-run-directory>` and change only `--p` and `--output`.
- Diagnostics: use `--eval-episodes 100 --cohort diagnostic`. Set `--critic-repeat` to vary the fitting seed without changing the checkpoint or evaluation resets; use `--margin`, `--distance-weight`, and `--radius` for component/sensitivity settings. Cost removal sets both cost coefficients to zero; `--radius 1` removes the distance threshold for clipped actions while retaining finite, distinct candidates.


Use upstream revisions compatible with the checkpoint and benchmark loader.

## License

BACI source is released under the [MIT License](LICENSE). Independently installed upstream projects and benchmark assets retain their own terms.
