from math import isclose
from unittest import TestCase

from experiments.aggregate import MAIN_FIT_SETTINGS
from experiments.model_identity import critic_identity
from experiments.paper_tables import commands, d4rl_tasks, factorial, settings, summarize


def test_scopes_and_fit_reuse_are_paper_specific():
    t3 = list(settings('3'))
    for b in ('gfp', 'fac'):
        goals = {s.task for s in t3 if s.backbone == b}
        assert len(goals) == 50
        assert 'humanoidmaze-large-navigate-singletask-task5-v0' in goals
    assert len(d4rl_tasks('gfp')) == 21 and len(d4rl_tasks('fac')) == 23
    assert len({s.task for s in settings('4') if s.backbone == 'gfp' and s.category == 'mujoco'}) == 3
    assert {s.repeat for s in settings('6') if s.mode == 'fitted'} == {1, 2}
    assert {s.repeat for s in settings('7')} == {1, 2}
    assert next(s for s in t3 if s.variant == 'BACI1').reuse == 'BACI.5'
    seven = next(cmd for cmd in commands('7', 'loaders', 'runs', 20) if '--reuse-critic' in cmd)
    assert '/6/' in seven[seven.index('--reuse-critic')+1]


def test_factorial_effects_and_incomplete_table():
    assert factorial(10, 8, 6, 1) == {'cost': 3.5, 'radius': 5.5, 'interaction': -3}
    with TestCase().assertRaisesRegex(ValueError, "Incomplete"):
        summarize('7', [], evaluation_seed=20)


def test_factorial_aggregation_preserves_repeat_design():
    from hashlib import blake2b
    by_variant = {'Base': 30, 'No C': 20, 'No rad.': 10, 'Neither': 0}
    records = [{"backbone": s.backbone, "task": s.task, "category": s.category, "mode": s.mode,
                "t": s.t, "p": s.p, "critic_repeat": s.repeat, "radius": s.geometry[0],
                "margin": s.geometry[1], "distance_weight": s.geometry[2],
                "benchmark": "ogbench", "cohort": "diagnostic", "episodes": 100, "training_seed": 0,
                "evaluation_seed": 20, "checkpoint_id": "weights-v1:" + blake2b((s.backbone + s.task).encode(), digest_size=32).hexdigest(),
                "decision_critic_id": critic_identity(f"{s.backbone}:{s.task}:{s.repeat}:{s.variant}".encode()),
                "fit_origin": "reused" if s.reuse else "fresh", "fit_seed": 20+1_000_003*s.repeat,
                "fit_settings": {**MAIN_FIT_SETTINGS, "radius": s.geometry[0], "margin": s.geometry[1],
                                 "distance_weight": s.geometry[2]},
                "ogbench_success_pct": by_variant[s.variant]+s.repeat}
               for s in settings('7')]
    refs = [dict(r, fit_origin="fresh") for r in records if (r['radius'], r['margin'], r['distance_weight']) == (.15, .10, .25)]
    assert len(refs) == 40
    rows = summarize('7', records, evaluation_seed=20, table6_records=refs)
    assert len(rows) == 4
    assert all(r['Base'] == 31.5 and r['cost'] == 10 and r['radius'] == 20 and isclose(r['interaction'],0) for r in rows)
    with TestCase().assertRaisesRegex(ValueError, 'Missing 1 Table 6'):
        summarize('7', records, evaluation_seed=20, table6_records=refs[1:])
    with TestCase().assertRaisesRegex(ValueError, 'Duplicate Table 6'):
        summarize('7', records, evaluation_seed=20, table6_records=refs + [refs[0]])
    for field in ('decision_critic_id', 'checkpoint_id', 'evaluation_seed'):
        wrong = [dict(refs[0], **{field: 'different'})] + refs[1:]
        with TestCase().assertRaisesRegex(ValueError, 'matching Table 6'):
            summarize('7', records, evaluation_seed=20, table6_records=wrong)

    legacy = [dict(records[0], checkpoint_id="old-path-id"), *records[1:]]
    with TestCase().assertRaisesRegex(ValueError, "content-based"):
        summarize('7', legacy, evaluation_seed=20, table6_records=refs)
