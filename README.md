# BACI

## Environment and installation

Use Python 3.10+ and the [GFP](https://github.com/Simple-Robotics/guided-flow-policy) or [FAC](https://github.com/JongseongChae/FAC) environment for your benchmark. Follow the upstream setup for JAX, OGBench or D4RL and MuJoCo. Use an upstream version compatible with your pretrained actor and flow. Train or obtain the checkpoints separately, then configure their local paths using [the loader examples](loader_configs/examples/).

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

## Run experiments

Generate the benchmark commands for your backbone and run the printed commands after preparing the loader files in `loader_configs/<backbone>/<task>/seed<N>.json`:

~~~sh
python -m experiments.run_suite --benchmark ogbench --backbone gfp
~~~

This preset uses `t=1` and `p=0.5`; it selects tasks, training seeds, and evaluation episode counts from the benchmark configuration. Choose `d4rl` for D4RL or `fac` for FAC.

- **Matched baselines and paired Puzzle runs:** Use `python -m experiments.paper_tables plan --table 3 --evaluation-seed "$EVAL_SEED"` with your recorded evaluation seed for the matched OGBench comparison. Select `4` for matched D4RL or `5` for paired Puzzle runs. Run the generated commands using the same backbone checkpoints across conditions.
- **Repeated fits and sensitivity:** In the same planner, select `6` for repeated fits, `7` for the cost-and-radius control, `8a` for geometry sensitivity, or `8b` for replacement probability sensitivity. Run repeated fits before the cost-and-radius experiment so it can reuse them.
- **Continuation and inference time:** Run `python -m experiments.run_continuation --manifest configs/continuation_paper.json --output runs/continuation.json` after the repeated fits. For inference timing, use the tasks in [the timing configuration](configs/latency_paper.json) and add `--time-actions` to the generated evaluation commands.

## License

[MIT](LICENSE). Upstream code and benchmark assets retain their own terms.
