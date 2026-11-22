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
