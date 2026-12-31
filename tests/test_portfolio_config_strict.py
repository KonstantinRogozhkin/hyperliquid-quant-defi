"""Portfolio files (``config/portfolios``): a file that is not what its author meant is rejected, and a broken
research file never stops the live fund's risk watch."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any

import pytest

from hl_quant.autopilot import market_data, risk_budget
from hl_quant.autopilot.portfolios.spec import PortfolioConfigError, load_portfolio_specs, watched_portfolio_specs
from hl_quant.autopilot.portfolios.worker import watch_paper_risk_once
from hl_quant.common.config_loader import load_yaml_config
from hl_quant.scheduler import WorkerScheduler, build_job_specs

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"

BROKEN_FILES = {
    "syntax": "id: trial_b\nlimits: {xs_cap: 0.3\n",
    "tab": "id: trial_b\n\tname: B\n",
    "unknown_tag": "id: !!python/object:builtins.dict {}\n",
    "not_a_mapping": "- trial_b\n",
    "empty": "",
}


@pytest.mark.parametrize("body", BROKEN_FILES.values(), ids=BROKEN_FILES.keys())
def test_a_broken_research_file_does_not_stop_the_live_risk_watch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], body: str
) -> None:
    root, paper = tmp_path / "app", tmp_path / "data" / "paper"
    shutil.copytree(CONFIG, root / "config")
    (root / "config" / "portfolios" / "trial_b.yaml").write_text(body, encoding="utf-8")
    allocator = next(j for j in build_job_specs() if j.name == "autopilot_allocator")
    worker = WorkerScheduler(root_dir=root, data_dir=tmp_path / "data", jobs=[allocator], telegram_enabled=False)
    watched: list[str] = []

    def _check(root_dir: Path, *, portfolio_id: str = "autopilot", **_k: Any) -> bool:
        assert root_dir == paper
        watched.append(portfolio_id)
        return False

    monkeypatch.setattr(market_data, "fetch_mid_prices", lambda *_a, **_k: {})
    monkeypatch.setattr(risk_budget, "check_paper_book", _check)
    watch_paper_risk_once(worker, allocator, None)
    assert watched == ["autopilot"]
    assert "portfolio configs unreadable (PortfolioConfigError)" in capsys.readouterr().err


@pytest.mark.parametrize("body", BROKEN_FILES.values(), ids=BROKEN_FILES.keys())
def test_a_broken_file_is_a_config_error_that_names_the_file(tmp_path: Path, body: str) -> None:
    folder = tmp_path / "portfolios"
    folder.mkdir()
    (folder / "trial_b.yaml").write_text(body, encoding="utf-8")
    with pytest.raises(PortfolioConfigError, match="trial_b.yaml"):
        load_portfolio_specs(tmp_path)
    assert watched_portfolio_specs(tmp_path, tmp_path) == []
    with pytest.raises(ValueError):
        load_yaml_config(folder / "trial_b.yaml")
