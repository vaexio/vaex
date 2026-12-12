import subprocess


def test_settings(monkeypatch):
    monkeypatch.delenv("VAEX_CACHE", raising=False)
    output = subprocess.check_output(['vaex', 'settings']).decode('utf8')
    assert "memory,disk" not in output
    monkeypatch.setenv("VAEX_CACHE", "memory,disk")
    output = subprocess.check_output(['vaex', 'settings']).decode('utf8')
    assert "memory,disk" in output
