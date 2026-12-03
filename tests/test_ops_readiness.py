"""A cold start must wait for monitoring even after inference is ready."""
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace
import urllib.request


def test_small_server_waits_for_delayed_grafana(monkeypatch, capsys):
    calls = Counter()

    def fetch(url, timeout):
        calls[url] += 1
        if url == "http://localhost:3000/api/health" and calls[url] < 3:
            raise ConnectionRefusedError("Grafana is still starting")
        return nullcontext(SimpleNamespace(status=200))

    monkeypatch.setenv("MLOPS_PROFILE", "vultr10")
    monkeypatch.setattr(sys, "argv", ["ops.py", "wait-app"])
    monkeypatch.setattr(urllib.request, "urlopen", fetch)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/ops.py"), run_name="__main__")
    assert calls["http://localhost:3000/api/health"] == 3
    assert "Ready" in capsys.readouterr().out
