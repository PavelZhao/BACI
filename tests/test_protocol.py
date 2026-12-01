import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_main_protocol_matches_paper():
    cfg = json.loads((ROOT / "configs" / "baci_main.json").read_text())
    assert cfg["critic_updates"] == 50000
    assert cfg["batch_size"] == 256
    assert cfg["t"] == 1.0
    assert cfg["p"] == 0.5
    assert cfg["radius"] == 0.15
    assert cfg["margin"] == 0.10
    assert cfg["distance_weight"] == 0.25


def test_evaluation_units():
    og = json.loads((ROOT / "configs" / "ogbench.json").read_text())
    d4 = json.loads((ROOT / "configs" / "d4rl.json").read_text())
    assert og["evaluation"]["training_seeds"] == 10
    assert og["evaluation"]["episodes_per_goal"] == 100
    assert d4["evaluation"]["training_seeds"] == 10
    assert d4["evaluation"]["episodes"]["antmaze"] == 50
    assert d4["evaluation"]["episodes"]["mujoco"] == 10
    assert d4["evaluation"]["episodes"]["adroit"] == 10
