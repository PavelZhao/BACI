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

The archived main comparison in the BlockSys manuscript uses fixed seed-zero pretrained actor–flow checkpoints and 25 evaluation episodes per task. OGBench averages five goal tasks within each category. The separate 100-episode diagnostics and additional decision-critic fits keep the same pretrained inputs; these are not independent backbone training seeds.

Diagnostic controls use the exact variants listed in `configs/baci_main.json`.

### 4. Aggregate

```bash
python -m experiments.aggregate --input runs/metrics.jsonl --output runs/summary.json
```

## Upstream projects

BACI uses public pretrained-policy implementations rather than redistributing modified copies:

- Guided Flow Policy (GFP): https://github.com/Simple-Robotics/guided-flow-policy
- Flow Actor-Critic (FAC): https://github.com/JongseongChae/FAC

See `third_party/README.md` for details.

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
  --eval-episodes 25
```

Use `--eval-episodes 100` when matching the separate 100-episode diagnostics.
The `(t,p)` settings are specified in `configs/baci_main.json`.

The release includes the method, configuration, and launch code. It does not include pretrained checkpoints, data, or the original experiment logs. The GFP D4RL loader in the current upstream default branch has an environment-initialization error; use a checkpoint-compatible revision with a working D4RL loader for that combination.

## License

BACI source is released under the [MIT License](LICENSE). Independently installed upstream projects and benchmark assets retain their own terms.
