"""Plan and aggregate the author-owned experiments in BACI Tables 3–8."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import shlex
from statistics import mean

from .aggregate import MAIN_FIT_SETTINGS
from .model_identity import require_backbone_identity, validate_reused_critic
from .paired_puzzle import summarize as summarize_puzzle
from .task_registry import d4rl_domain, load_registry


TABLE3_CATEGORIES = (
    "antmaze-large-navigate", "antmaze-giant-navigate",
    "humanoidmaze-medium-navigate", "humanoidmaze-large-navigate",
    "antsoccer-arena-navigate", "cube-single-play", "cube-double-play",
    "puzzle-3x3-play", "puzzle-4x4-play", "scene-play",
)
ANT_L, ANT_G = TABLE3_CATEGORIES[:2]
CUBE_2 = "cube-double-play"
PUZZLES = ("puzzle-3x3-play", "puzzle-4x4-play")
BACKBONES = ("gfp", "fac")
DEFAULT_RUN_ROOT = Path("runs/paper_tables")
DEFAULT_GEOMETRY = (.15, .10, .25)  # radius, margin, distance weight

# Controls share the original checkpoint but never fit an extra critic.
BASE = (("Actor", "actor", None, .5), ("Flow", "flow", None, .5),
        ("Q-select", "q_select", None, .5))
MATCHED = BASE + (("FQE.5", "fitted", 0, .5), ("BACI.5", "fitted", 1, .5),
                  ("BACI1", "fitted", 1, 1))
FIT_6 = (("FQE.5", "fitted", 0, .5), ("BACI.5", "fitted", 1, .5),
         ("FQE1", "fitted", 0, 1), ("BACI1", "fitted", 1, 1))
GEOMETRIES = {
    "Base": DEFAULT_GEOMETRY, "No C": (.15, 0., 0.), "No rad.": (1., .10, .25), "Neither": (1., 0., 0.),
    "0.5C": (.15, .05, .125), "2C": (.15, .20, .50), "r=.10": (.10, .10, .25), "r=.20": (.20, .10, .25),
}


@dataclass(frozen=True)
class Setting:
    backbone: str
    task: str
    category: str
    variant: str
    mode: str
    t: int | None
    p: float
    repeat: int = 0
    geometry: tuple = DEFAULT_GEOMETRY
    reuse: str | None = None


def d4rl_tasks(backbone):
    tasks = load_registry("d4rl")["tasks"]
    if backbone == "gfp":
        return [t for t in tasks if d4rl_domain(t) != "mujoco" or "-medium-replay-" in t]
    return [t for t in tasks if not (d4rl_domain(t) == "adroit" and "-expert-" in t)]


def settings(table):
    if table not in ("3", "4", "5", "6", "7", "8a", "8b"):
        raise ValueError("Expected one of Tables 3, 4, 5, 6, 7, 8a, 8b")
    for b in BACKBONES:
        if table == "4":
            for task in d4rl_tasks(b):
                for name, mode, t, p in MATCHED:
                    yield Setting(b, task, d4rl_domain(task), name, mode, t, p,
                                  reuse="BACI.5" if name == "BACI1" else None)
            continue
        cats = {"3": TABLE3_CATEGORIES, "5": PUZZLES, "6": (ANT_G, ANT_L, CUBE_2),
                "7": (ANT_G, CUBE_2), "8a": (ANT_G, CUBE_2), "8b": (ANT_G, ANT_L)}[table]
        for cat in cats:
            for goal in range(1, 6):
                task = f"{cat}-singletask-task{goal}-v0"
                def row(name, mode, t, p, repeat=0, geometry=DEFAULT_GEOMETRY, reuse=None):
                    return Setting(b, task, cat, name, mode, t, p, repeat, geometry, reuse)

                if table == "3":
                    for name, mode, t, p in MATCHED:
                        yield row(name, mode, t, p, reuse="BACI.5" if name == "BACI1" else None)
                elif table == "5":
                    yield row("FQE1", "fitted", 0, 1)
                    yield row("BACI1", "fitted", 1, 1)
                elif table == "6":
                    for name, mode, t, p in (BASE[0], BASE[2]):
                        yield row(name, mode, t, p)
                    for repeat in (1, 2):
                        for name, mode, t, p in FIT_6:
                            yield row(name, mode, t, p, repeat,
                                      reuse={"FQE1": "FQE.5", "BACI1": "BACI.5"}.get(name))
                elif table in ("7", "8a"):
                    for repeat in ((1, 2) if table == "7" else (0,)):
                        for name in list(GEOMETRIES)[:4 if table == "7" else 8]:
                            yield row(name, "fitted", 1, .5, repeat, GEOMETRIES[name],
                                      reuse="BACI.5" if table == "7" and name == "Base" else None)
                else:
                    for t, label in ((0, "FQE"), (1, "BACI")):
                        # Fit the p=.5 critic once; p is an execution-only setting.
                        for p, suffix in ((.5, ".5"), (.25, ".25"), (.75, ".75")):
                            yield row(label + suffix, "fitted", t, p, reuse=None if p == .5 else label + ".5")
                    yield row("Q-select1", "q_select", None, 1)


def _dir(root, table, item, variant=None):
    return Path(root) / table / item.backbone / item.task / str(item.repeat) / (variant or item.variant)


def commands(table, loader_root, output_root, evaluation_seed):
    benchmark = "d4rl" if table == "4" else "ogbench"
    matched = table in ("3", "4", "5")
    for s in settings(table):
        radius, margin, weight = s.geometry
        target = _dir(output_root, table, s)
        cmd = ["python", "-m", "experiments.run_experiment", "--loader", s.backbone,
               "--loader-config", str(Path(loader_root) / s.backbone / s.task / "seed0.json"),
               "--output", str(target), "--seed", str(evaluation_seed), "--benchmark", benchmark,
               "--expected-task", s.task, "--category", s.category, "--mode", s.mode,
               "--cohort", "matched" if matched else "diagnostic",
               "--eval-episodes", "25" if matched else "100", "--critic-repeat", str(s.repeat),
               "--radius", str(radius), "--margin", str(margin), "--distance-weight", str(weight),
               "--p", str(s.p)]
        if s.t is not None:
            cmd += ["--t", str(s.t)]
        if s.reuse:
            cmd += ["--reuse-critic", str(_dir(output_root, "6" if table == "7" else table, s, s.reuse))]
        if table == "5":
            cmd += ["--record-episodes"]
        yield cmd


def factorial(base, no_cost, no_radius, neither):
    return {"cost": .5 * ((base - no_cost) + (no_radius - neither)),
            "radius": .5 * ((base - no_radius) + (no_cost - neither)),
            "interaction": base - no_cost - no_radius + neither}


def _check_factorial_refs(entries, table6_records):
    """Check all Table 7 Base runs reused their exact Table 6 fitted critic."""
    expected = {(s.backbone, s.task, s.repeat): (s, rec)
                for s, rec in entries.items() if s.variant == "Base"}
    refs = {}
    identity_fields = ("category", "benchmark", "cohort", "episodes", "training_seed",
                       "evaluation_seed", "checkpoint_id", "decision_critic_id",
                       "radius", "margin", "distance_weight")
    for ref in table6_records:
        if (ref.get("mode"), ref.get("t"), ref.get("p")) != ("fitted", 1, .5):
            continue
        key = (ref.get("backbone"), ref.get("task"), ref.get("critic_repeat"))
        if key not in expected:
            continue
        if key in refs:
            raise ValueError(f"Duplicate Table 6 BACI.5 reference for {key}")
        refs[key] = ref
    missing = expected.keys() - refs.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} Table 6 BACI.5 references for Table 7")
    for key, (_, record) in expected.items():
        critic = record.get("decision_critic_id")
        if not isinstance(critic, str) or not critic or any(
                k not in refs[key] or refs[key][k] != record.get(k) for k in identity_fields):
            raise ValueError(f"Table 7 Base did not reuse the matching Table 6 BACI.5 critic: {key}")


def _check_table6_fits(entries, evaluation_seed):
    """Count fresh fits, not evaluation runs or execution-probability variants."""
    if type(evaluation_seed) is not int or evaluation_seed < 0:
        raise ValueError("Table 6 requires a nonnegative integer evaluation seed")
    identities = {}
    for s, row in entries.items():
        if s.mode != "fitted":
            continue
        key = (s.backbone, s.task, s.variant, s.repeat)
        origin = "reused" if s.reuse else "fresh"
        if row.get("fit_origin") != origin:
            raise ValueError(f"Table 6 requires a {origin} critic fit: {key}")
        expected_seed = evaluation_seed + 1_000_003 * s.repeat
        if (type(row.get("critic_repeat")) is not int or type(row.get("evaluation_seed")) is not int
                or type(row.get("training_seed")) is not int or type(row.get("fit_seed")) is not int
                or row["fit_seed"] != expected_seed or expected_seed + 70_000 >= 2**32):
            raise ValueError(f"Table 6 critic fit seed does not match its repeat: {key}")
        identity = row.get("decision_critic_id")
        if not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity):
            raise ValueError(f"Table 6 requires a content-based decision critic identity: {key}")
        expected = {**MAIN_FIT_SETTINGS, "t": float(s.t)}
        fit = row.get("fit_settings")
        if not isinstance(fit, dict) or fit.keys() != expected.keys() or any(
                type(fit[k]) not in ((int, float) if type(v) is float else (type(v),)) or fit[k] != v
                for k, v in expected.items()):
            raise ValueError(f"Table 6 critic fit settings do not match the protocol: {key}")
        if not s.reuse:
            repeats = identities.setdefault((s.backbone, s.task, s.t), set())
            if identity in repeats:
                raise ValueError(f"Table 6 repeats share the same fitted critic: {key}")
            repeats.add(identity)


def _read_table6_evaluation(path):
    """Bind each fresh evaluation to its sibling receipt and saved critic bytes."""
    row = json.loads(path.read_text(encoding="utf-8"))
    if row.get("mode") != "fitted" or row.get("p") != .5:
        return row
    expected = {k: row[k] for k in ("backbone", "task", "training_seed", "checkpoint_id",
                                   "critic_repeat", "fit_seed", "fit_settings")}
    try:
        receipt = json.loads(path.with_name("critic_fit.json").read_text(encoding="utf-8"))
        payload = path.with_name("decision_critic.msgpack").read_bytes()
        if not payload or validate_reused_critic(expected, receipt, payload) != row.get("decision_critic_id"):
            raise ValueError("evaluation and saved critic identity differ")
    except (OSError, ValueError) as exc:
        raise ValueError(f"Table 6 cannot verify fitted critic artifacts for {path}: {exc}") from exc
    return row


def summarize(table, records, *, evaluation_seed, bootstrap_seed=0, table6_records=()):
    """Validate a complete table's fresh evaluation records and produce paper group means."""
    requested = list(settings(table))
    benchmark = "d4rl" if table == "4" else "ogbench"
    episodes = 25 if table in ("3", "4", "5") else 100
    cohort = "matched" if episodes == 25 else "diagnostic"
    pair_ids = {}
    observed = {}
    by_setting = {}
    for s in requested:
        key = (s.backbone, s.task, s.category, s.mode, s.t, s.p, s.repeat, *s.geometry)
        if key in by_setting:
            raise ValueError("Duplicate paper setting")
        by_setting[key] = s
    for rec in records:
        key = tuple(rec[k] for k in ("backbone", "task", "category", "mode", "t", "p", "critic_repeat",
                                      "radius", "margin", "distance_weight"))
        item = by_setting.get(key)
        if item is None or key in observed:
            raise ValueError(f"Unexpected or duplicate settings: {key}")
        if (rec["benchmark"], rec["cohort"], rec["episodes"], rec["training_seed"], rec["evaluation_seed"]) != (
                benchmark, cohort, episodes, 0, evaluation_seed):
            raise ValueError(f"Wrong benchmark, budget or matching seeds: {key}")
        model = require_backbone_identity(rec.get("checkpoint_id"))
        pair = (item.backbone, item.task)
        if pair_ids.setdefault(pair, model) != model:
            raise ValueError(f"Mixed or missing backbone checkpoint: {pair}")
        observed[key] = rec
    if len(observed) != len(by_setting):
        raise ValueError(f"Incomplete Table {table}: {len(by_setting)-len(observed)} settings missing")
    entries = {by_setting[k]: v for k, v in observed.items()}

    if table == "5":
        rows = []
        for b in BACKBONES:
            for cat in PUZZLES:
                runs = {(s.task, s.variant): r for s, r in entries.items() if (s.backbone, s.category) == (b, cat)}
                tasks = sorted({task for task, _ in runs})
                rows.append(summarize_puzzle([(runs[t, "FQE1"], runs[t, "BACI1"]) for t in tasks],
                                             resamples=20000, seed=bootstrap_seed))
        return rows

    if table == "7":
        _check_factorial_refs(entries, table6_records)
    if table == "6":
        _check_table6_fits(entries, evaluation_seed)

    for s, rec in entries.items():
        if s.reuse and table != "7":
            ref = next((r for x, r in entries.items()
                        if (x.backbone, x.task, x.repeat, x.variant) == (s.backbone, s.task, s.repeat, s.reuse)), None)
            if not ref or not isinstance(rec.get("decision_critic_id"), str) or not rec["decision_critic_id"] or rec["decision_critic_id"] != ref.get("decision_critic_id"):
                raise ValueError(f"{s.variant} did not reuse the same fitted critic for {s.backbone}/{s.task}")

    grouped = {}
    for s, rec in entries.items():
        metric = "d4rl_normalized_return" if table == "4" else "ogbench_success_pct"
        score = rec[metric]
        if type(score) not in (int, float) or not math.isfinite(score) or (metric == "ogbench_success_pct" and not 0 <= score <= 100):
            raise ValueError(f"Invalid score for {s}")
        scopes = [s.category]
        if table == "4":
            scopes += ["All"] + (["Source"] if s.backbone == "gfp" and s.category != "mujoco" else [])
        if table == "3":
            scopes = ["Mean"] + ([ANT_G] if s.backbone == "gfp" and s.category == ANT_G else [])
        for scope in scopes:
            state = grouped.setdefault((s.backbone, scope), {})
            state.setdefault(s.variant, []).append(score)
    rows = []
    for (b, scope), variants in grouped.items():
        row = {"backbone": b, "scope": scope, **{name: mean(scores) for name, scores in variants.items()}}
        if table == "6":
            row["delta_actor"] = row["BACI.5"] - row["Actor"]
            row["delta_fqe"] = row["BACI.5"] - row["FQE.5"]
        if table == "7":
            row.update(factorial(row["Base"], row["No C"], row["No rad."], row["Neither"]))
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("plan", "aggregate"))
    ap.add_argument("--table", required=True, choices=("3", "4", "5", "6", "7", "8a", "8b"))
    ap.add_argument("--evaluation-seed", type=int, required=True)
    ap.add_argument("--loader-root", default="loader_configs", type=Path)
    ap.add_argument("--runs", default=DEFAULT_RUN_ROOT, type=Path)
    ap.add_argument("--bootstrap-seed", type=int, default=0)
    args = ap.parse_args()
    if args.evaluation_seed < 0:
        ap.error("Use a nonnegative evaluation seed")
    if args.action == "plan":
        print("\n".join(shlex.join(cmd) for cmd in commands(args.table, args.loader_root, args.runs, args.evaluation_seed)))
    else:
        try:
            read_row = _read_table6_evaluation if args.table == "6" else (
                lambda path: json.loads(path.read_text(encoding="utf-8")))
            rows = [read_row(p)
                    for p in sorted((args.runs / args.table).rglob("evaluation.json"))]
            table6_records = (json.loads(p.read_text(encoding="utf-8"))
                              for p in sorted((args.runs / "6").rglob("evaluation.json"))) if args.table == "7" else ()
            result = summarize(args.table, rows, evaluation_seed=args.evaluation_seed,
                               bootstrap_seed=args.bootstrap_seed, table6_records=table6_records)
            print(json.dumps(result, indent=2, allow_nan=False))
        except (OSError, KeyError, TypeError, ValueError) as exc:
            ap.error(str(exc))


if __name__ == "__main__":
    main()
