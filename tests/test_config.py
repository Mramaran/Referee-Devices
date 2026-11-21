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
