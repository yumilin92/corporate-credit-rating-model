import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rating_tools import apply_bins, clean_financials, debt_multiple, irb_rw, monotonic_bins, score_pd


@pytest.fixture(scope="module")
def model():
    return json.loads((ROOT / "model/model.json").read_text())


@pytest.fixture(scope="module")
def base():
    return pd.read_parquet(ROOT / "data/processed/model_base.parquet")


def test_loss_making_company_gets_worst_debt_multiple():
    result = debt_multiple(pd.Series([100.0, 100.0, 0.0]), pd.Series([-10.0, 50.0, 50.0]))
    assert result.tolist() == [15, 2, 0]


def test_value_on_the_edge_goes_to_the_upper_bin():
    bins = apply_bins(pd.Series([0.9, 1.0, np.nan]), [-np.inf, 1.0, np.inf])
    assert bins.tolist() == ["1: [-inf, 1)", "2: [1, inf)", "missing"]


def test_bins_have_monotonic_default_rates(base):
    x, y = base.equity_ratio, base.default_12m
    edges = monotonic_bins(x, y)
    rates = y.groupby(np.searchsorted(edges, x, side="right")).mean()
    assert rates.is_monotonic_decreasing


def test_risk_weight_matches_basel_illustration():
    # Basel illustrative IRB risk weight for corporates: PD 1%, LGD 45%, maturity 2.5 years
    assert irb_rw(0.01, lgd=0.45, m=2.5) == pytest.approx(0.9232, abs=0.0001)


def test_risk_weight_uses_pd_floor():
    assert irb_rw(0.0001) == irb_rw(0.0005)


def test_saved_model_reproduces_saved_scores(base, model):
    scores = pd.read_parquet(ROOT / "data/processed/scores.parquet")
    assert np.allclose(score_pd(base, model), scores.pd_raw)


def test_cleaning_keeps_one_filing_per_company_and_year():
    fin = clean_financials(pd.read_parquet(ROOT / "data/raw/financials.parquet"))
    assert not fin.duplicated(["company_id", "fiscal_year"]).any()
    assert (fin.revenue / fin.groupby("company_id").revenue.transform("median")).max() < 100
