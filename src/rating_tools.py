"""Ratio definitions, binning, scoring and the IRB risk weight used by all notebooks."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

DEBT_EBITDA_CAP = 15
COVERAGE_CAP = 50
NUM_COLS = ["revenue", "ebitda", "depreciation", "ebit", "interest_expense", "net_income", "total_assets",
            "current_assets", "cash", "current_liabilities", "total_debt", "equity", "operating_cash_flow"]


def clean_financials(fin):
    """Keep the original (not restated) filings and convert filings entered in thousand yen."""
    fin = fin[~fin.restated].drop(columns="restated").reset_index(drop=True)
    jump = fin.revenue / fin.groupby("company_id").revenue.transform("median")
    fin.loc[jump > 100, NUM_COLS] = fin.loc[jump > 100, NUM_COLS] / 1000
    return fin


def debt_multiple(debt, ebitda):
    out = debt / ebitda
    out = out.where(ebitda > 0, DEBT_EBITDA_CAP)
    return out.clip(lower=0, upper=DEBT_EBITDA_CAP)


def build_ratios(fin):
    """One row of ratios per filing. EBITDA <= 0 gets the worst debt multiple, no interest gets the best coverage."""
    r = fin[["company_id", "fiscal_year", "report_date"]].copy()
    r["ebitda_negative"] = (fin.ebitda <= 0).astype(int)
    r["debt_to_ebitda"] = debt_multiple(fin.total_debt, fin.ebitda)
    cov = (fin.ebitda / fin.interest_expense).where(fin.interest_expense > 0, COVERAGE_CAP)
    cov[fin.interest_expense.isna()] = np.nan
    r["interest_coverage"] = cov.clip(-COVERAGE_CAP, COVERAGE_CAP)
    r["equity_ratio"] = fin.equity / fin.total_assets
    r["current_ratio"] = fin.current_assets / fin.current_liabilities
    r["roa"] = fin.net_income / fin.total_assets
    r["ebitda_margin"] = fin.ebitda / fin.revenue
    r["ocf_to_debt"] = (fin.operating_cash_flow / fin.total_debt).where(fin.total_debt > 0)
    r["cash_to_assets"] = fin.cash / fin.total_assets
    r["log_revenue"] = np.log(fin.revenue)
    prev = fin[["company_id", "fiscal_year", "revenue"]].assign(fiscal_year=lambda d: d.fiscal_year + 1)
    r = r.merge(prev.rename(columns={"revenue": "revenue_prev"}), on=["company_id", "fiscal_year"], how="left")
    r["revenue_growth"] = fin.revenue.values / r.revenue_prev - 1
    return r.drop(columns="revenue_prev")


def gini(y, score):
    return 2 * roc_auc_score(y, score) - 1


def woe_table(x_binned, y):
    """WoE = ln(share of goods / share of bads), positive means safer than average."""
    t = pd.DataFrame({"bin": x_binned, "y": y}).groupby("bin", observed=True).y.agg(n="size", bad="sum")
    t["good"] = t.n - t.bad
    t["dr"] = t.bad / t.n
    t["pct_good"] = t.good / t.good.sum()
    t["pct_bad"] = t.bad / t.bad.sum()
    t["woe"] = np.log(t.pct_good / t.pct_bad)
    t["iv"] = (t.pct_good - t.pct_bad) * t.woe
    return t


def apply_bins(x, edges, missing_label="missing"):
    """Bin labels start with the bin number, so tables sort in the right order."""
    idx = np.searchsorted(edges[1:-1], x, side="right")
    labels = [f"{i + 1}: [{edges[i]:g}, {edges[i + 1]:g})" for i in range(len(edges) - 1)]
    out = pd.Series([labels[i] for i in idx], index=x.index)
    return out.where(x.notna(), missing_label)


def irb_rw(pd_, lgd=0.40, m=2.5):
    """Basel corporate risk weight (no SME adjustment), PD floor 0.05%."""
    pd_ = np.maximum(pd_, 0.0005)
    w = (1 - np.exp(-50 * pd_)) / (1 - np.exp(-50))
    r = 0.12 * w + 0.24 * (1 - w)
    cpd = norm.cdf((norm.ppf(pd_) + np.sqrt(r) * norm.ppf(0.999)) / np.sqrt(1 - r))
    b = (0.11852 - 0.05478 * np.log(pd_)) ** 2
    ma = (1 + (m - 2.5) * b) / (1 - 1.5 * b)
    return 12.5 * lgd * (cpd - pd_) * ma


def monotonic_bins(x, y, n_start=20, min_share=0.05, min_bad=3, max_bins=6):
    """Start from quantile bins, then merge neighbours until the default rate is monotonic,
    every bin has enough rows and defaults, and there are at most max_bins bins.
    Returns the inner edges (missing values are handled separately)."""
    ok = x.notna()
    x, y = x[ok], y[ok]
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_start + 1)[1:-1]))
    direction = np.sign(np.corrcoef(x, y)[0, 1])

    def stats(e):
        b = np.searchsorted(e, x, side="right")
        g = pd.DataFrame({"b": b, "y": y.values}).groupby("b").y.agg(["size", "sum"])
        return g["size"].values, g["sum"].values

    while len(edges) > 0:
        n, bad = stats(edges)
        dr = bad / n
        problems = []
        for i in range(len(n) - 1):
            wrong_order = (dr[i + 1] - dr[i]) * direction < 0
            small = n[i] < min_share * len(x) or bad[i] < min_bad or n[i + 1] < min_share * len(x) or bad[i + 1] < min_bad
            if wrong_order or small or len(n) > max_bins:
                problems.append((abs(dr[i + 1] - dr[i]), i))
        if not problems:
            break
        _, i = min(problems)
        edges = np.delete(edges, i)
    return [float(round(e, 4)) for e in edges]


def woe_frame(df, spec):
    """Replace each factor by the WoE of its bin. spec[f] = {"edges": [...], "woe": {label: value}}."""
    out = {}
    for f, s in spec.items():
        labels = apply_bins(df[f], [-np.inf] + s["edges"] + [np.inf])
        out[f] = labels.map(s["woe"]).fillna(0.0)
    return pd.DataFrame(out, index=df.index)


def logit(p):
    return np.log(p / (1 - p))


def logistic(z):
    return 1 / (1 + np.exp(-z))


def score_pd(df, model):
    """Raw (uncalibrated) PD from the saved two-module model."""
    spec = model["binning"]
    fin = woe_frame(df, {f: spec[f] for f in model["financial"]["coef"]})
    qual = woe_frame(df, {f: spec[f] for f in model["qualitative"]["coef"]})
    fin_score = model["financial"]["const"] + fin @ pd.Series(model["financial"]["coef"])
    qual_score = model["qualitative"]["const"] + qual @ pd.Series(model["qualitative"]["coef"])
    c = model["combined"]
    return logistic(c["const"] + c["fin"] * fin_score + c["qual"] * qual_score)
