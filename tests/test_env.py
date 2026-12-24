import wr


def test_device_is_known():
    assert wr.device() in {"cuda", "mps", "cpu"}


def test_data_dir_follows_env(monkeypatch, tmp_path):
    monkeypatch.setenv("WR_DATA", str(tmp_path))
    assert wr.data_dir() == tmp_path
