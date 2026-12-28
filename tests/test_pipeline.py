"""Runs the whole script on synthetic prices, so no dataset is needed."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "ml_project.py"


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2013-02-08", periods=400)
    frames = []
    for ticker, volatility in [("AAPL", 0.01), ("MSFT", 0.015), ("AMZN", 0.02), ("JPM", 0.012), ("XOM", 0.03)]:
        close = 100 * np.exp(np.cumsum(rng.normal(0.0003, volatility, len(days))))
        frames.append(pd.DataFrame({
            "date": days,
            "open": close * (1 + rng.normal(0, 0.003, len(days))),
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1_000_000, 5_000_000, len(days)),
            "Name": ticker,
        }))
    path = tmp_path_factory.mktemp("data") / "prices.csv"
    pd.concat(frames).to_csv(path, index=False)
    return path


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)


def test_full_run_writes_dashboard(dataset, tmp_path):
    output = tmp_path / "dashboard.html"
    result = run("--data", dataset, "--ticker", "aapl", "--output", output)
    assert result.returncode == 0, result.stderr
    assert "Baseline: no change" in result.stdout
    assert "Clustered 5 stocks" in result.stdout
    html = output.read_text(encoding="utf-8")
    assert "AAPL" in html and html.rstrip().endswith("</html>")


def test_unknown_ticker_is_rejected(dataset, tmp_path):
    result = run("--data", dataset, "--ticker", "NOPE", "--output", tmp_path / "x.html")
    assert result.returncode == 2
    assert "NOPE" in result.stderr


def test_missing_dataset_is_rejected(tmp_path):
    result = run("--data", tmp_path / "missing.csv", "--ticker", "AAPL")
    assert result.returncode == 2
    assert "dataset not found" in result.stderr
