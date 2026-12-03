from referee.config import RunConfig


def test_config_roundtrip(tmp_path):
    c = RunConfig(name="x", seed=100, n_trainers=4, n_infer_only=4)
    c.to_json(tmp_path / "c.json")
    assert RunConfig.from_json(tmp_path / "c.json") == c and c.n_devices == 8

def test_config_roundtrip_local_steps(tmp_path):
    c = RunConfig(name="x", seed=1, local_steps=[20, 10])
    c.to_json(tmp_path / "c.json")
    r = RunConfig.from_json(tmp_path / "c.json")
    assert r == c and r.local_steps == [20, 10]


import pytest  # noqa: E402


@pytest.mark.parametrize("kw", [dict(arm="median"), dict(infer_quant="2bit"), dict(n_trainers=0),
                                dict(n_infer_only=-1), dict(local_steps=[20]),
                                dict(local_steps=[20, 10, 10])])
def test_config_validation_rejects_early(kw):
    with pytest.raises(ValueError):
        RunConfig(name="x", seed=200, **kw)


def test_config_from_dict_rejects_unknown_keys():
    assert RunConfig.from_dict({"name": "x", "seed": 1, "local_steps": [3, 4]}).local_steps == [3, 4]
    with pytest.raises(ValueError, match="unknown"):
        RunConfig.from_dict({"name": "x", "seed": 1, "bogus": 2})


def test_new_arm_names():
    from referee.config import ARMS, LP_ARMS
    assert ARMS[:6] == ("fedavg", "uniform", "referee", "referee_trainers_only", "superquantile",
                        "superquantile_referee")
    assert ARMS[6:] == ("vote_referee", "fedmgda", "fedprox")
    assert LP_ARMS == ("referee", "referee_trainers_only", "superquantile_referee")

def test_mu_only_with_fedprox():
    with pytest.raises(ValueError, match="mu"):
        RunConfig(name="t", seed=0, arm="fedavg", mu=0.1)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="mu"):
            RunConfig(name="t", seed=0, arm="fedprox", mu=bad)
    assert RunConfig(name="t", seed=0, arm="fedprox", mu=0.1).mu == 0.1

def test_config_json_omits_mu_when_zero(tmp_path):
    import json
    RunConfig(name="t", seed=0).to_json(tmp_path / "a.json")
    RunConfig(name="t", seed=0, arm="fedprox", mu=0.1).to_json(tmp_path / "b.json")
    assert "mu" not in json.loads((tmp_path / "a.json").read_text())
    assert json.loads((tmp_path / "b.json").read_text())["mu"] == 0.1
    assert RunConfig.from_json(tmp_path / "a.json").mu == 0.0
    assert RunConfig.from_json(tmp_path / "b.json").mu == 0.1
