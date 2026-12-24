# Kumo Bank corporate PD model: model documentation

Version 1.0. Data cut-off: 31 December 2026. Kumo Bank is a fictional bank and the data is synthetic.

## 1. Purpose and scope

The model estimates the one-year probability of default (PD) of Kumo Bank's corporate borrowers and assigns
each borrower to one of ten grades on the bank's master scale. It replaces the old expert scorecard.

Uses:
- PD input for IRB capital under the foundation approach (LGD and maturity are supervisory);
- credit decisions and limit setting;
- portfolio monitoring.

Scope: large and mid-size corporates with annual financial statements. Banks, sovereigns, funds, project
finance and individuals are rated by other models.

## 2. Data

| Item | Value |
|---|---|
| Source | annual filings, credit officer assessments, default events, agency ratings of listed companies |
| Period | fiscal years 2013-2024 with a complete 12-month outcome window |
| Rows | 10,709 company-years, 1,400 companies, 114 defaults |
| Development | FY2013-2021: 5,841 training rows (71 defaults), 1,969 test rows from a 25% company hold-out (17 defaults) |
| Out-of-time | FY2022-2024: 2,899 rows (26 defaults) |

Data treatment (notebook 1):
- 232 restated filings: the original filing is used, because the restated version was not available to the bank at the time.
- 12 filings entered in thousand yen were converted to million yen (revenue more than 100 times the company median).
- Debt / EBITDA is capped at 15; negative EBITDA is set to the cap. Interest coverage is capped at ±50.
- Missing OCF / debt (no debt, or cash flow not reported) and missing interest expense are kept as missing.
- FY2025 filings are excluded from development because their outcome window ends after the data cut (31 December 2026).

## 3. Default definition and target

A borrower defaults when it is more than 90 days past due, files for bankruptcy, or has its debt restructured.
This is the same definition the bank uses for capital.

Target: first default in the 12 months after the statements arrive, from 1 July of FY+1 to 30 June of FY+2.
A company already in default is not scored again.

## 4. Methodology

### 4.1 Factor selection (notebook 2)

Fourteen candidate factors were tested: single-factor Gini, monotonic binning (3-5 bins, at least 5% of rows
and 3 defaults per bin), WoE and IV, and correlation of the WoE values. From groups of correlated factors the
strongest or most robust one was kept:

| Removed | Reason |
|---|---|
| interest coverage | correlation 0.87 with debt / EBITDA; capped at 50x for more than half of the filings in the zero-rate period |
| EBITDA margin | correlation 0.88 with ROA |
| cash / assets | weaker than current ratio for liquidity |
| revenue growth | weak; missing for every first filing |
| negative EBITDA flag | already in the top debt / EBITDA bin |
| OCF / debt (notebook 3) | coefficient sign reversed next to debt / EBITDA |
| ROA (notebook 3) | p = 0.07, correlation 0.70 with debt / EBITDA, no loss of Gini when removed |

### 4.2 Model structure (notebook 3)

Two modules, each a logistic regression on WoE; their scores are combined by a second logistic regression.

| Module | Factor | Bins (edges) | Coefficient | p-value |
|---|---|---|---|---|
| Financial | constant | | −4.475 | 0.000 |
| | debt / EBITDA | 6.25x, 15x | −0.910 | 0.000 |
| | equity ratio | 45.8%, 61.3% | −0.261 | 0.063 |
| | current ratio | 1.07, 1.16, 1.55 | −0.248 | 0.106 |
| | log revenue | 8.58, 8.83 (about ¥5.3bn and ¥6.8bn) | −0.639 | 0.000 |
| Qualitative | constant | | −4.419 | 0.000 |
| | management quality | scores 1 / 2 / 3 / 4-5 | −0.746 | 0.000 |
| | market position | scores 1 / 2 / 3 / 4-5 | −0.688 | 0.000 |
| | industry outlook | scores 1 / 2 / 3 / 4-5 | −1.379 | 0.001 |
| Combined | constant | | 0.799 | |
| | financial score | | 0.876 | 0.000 |
| | qualitative score | | 0.309 | 0.007 |

Weights: financial 74%, qualitative 26%.

Equity ratio and current ratio are kept although not significant at 5%: each is the only factor for its risk area,
the sign is as expected, and with 71 training defaults the tests have little power.

The model is stored as plain numbers in `model/model.json` (bins, WoE, coefficients); notebook 3 checks that
the stored model reproduces the fitted PDs exactly.

### 4.3 Challenger

LightGBM on all 13 raw factors, two versions:

| Model | Train | Test | Out-of-time |
|---|---|---|---|
| Logistic (final) | 0.90 | 0.88 | 0.85 |
| LightGBM, untuned | 1.00 | 0.88 | 0.79 |
| LightGBM, tuned | 0.94 | 0.86 | 0.84 |

The tuned version uses monotonic constraints and was chosen by cross-validation on training companies only. The
95% bootstrap interval of its out-of-time difference from the logistic model includes zero. It brings no gain, so
the logistic model stays because it is easier to explain and validate.

## 5. Calibration and master scale (notebook 4)

| Item | Value |
|---|---|
| Long-run average default rate, FY2013-2021 (simple average of yearly rates) | 1.14% |
| Margin of conservatism (one standard error of the average) | 0.13% |
| Calibration target | 1.27% |
| Method | intercept shift of +0.094 on the log-odds |

Master scale: ten grades, boundaries doubling from 0.05%; the grade PD is the geometric middle of the band,
grade 1 has the 0.05% regulatory floor.

| Grade | PD band | Grade PD | Development filings | Defaults | Observed rate |
|---|---|---|---|---|---|
| 1 | < 0.05% | 0.05% | 3,302 | 0 | 0.00% |
| 2 | 0.05-0.1% | 0.07% | 1,876 | 1 | 0.05% |
| 3 | 0.1-0.2% | 0.14% | 821 | 2 | 0.24% |
| 4 | 0.2-0.4% | 0.28% | 208 | 0 | 0.00% |
| 5 | 0.4-0.8% | 0.57% | 62 | 1 | 1.61% |
| 6 | 0.8-1.6% | 1.13% | 242 | 3 | 1.24% |
| 7 | 1.6-3.2% | 2.26% | 451 | 5 | 1.11% |
| 8 | 3.2-6.4% | 4.53% | 372 | 14 | 3.76% |
| 9 | 6.4-12.8% | 9.05% | 276 | 26 | 9.42% |
| 10 | > 12.8% | 25.0% | 200 | 36 | 18.0% |

For the best grades, a 90% upper bound on each grade alone gives 0.07% for grade 1 (0 defaults in 3,302) and 0.21%
for grade 2. These bounds count filings as
independent; the 3,302 grade 1 filings come from 773 companies, and counting companies the bound is about 0.30%.
The data does not contradict the 0.05% PD but does not prove it. The pooled Pluto-Tasche bound is very conservative here because the pool contains every default.

## 6. Validation results (notebook 5)

| Test | Result | Assessment |
|---|---|---|
| Gini, train / test / out-of-time | 0.90 / 0.88 / 0.85 | strong; out-of-time 95% CI 0.76-0.93 |
| Gini by out-of-time year | 0.87 (2022), 0.60 (2023, 3 defaults), 0.90 (2024) | |
| Portfolio calibration, out-of-time | 26 defaults, 29.5 expected, binomial p = 0.77 | slightly conservative |
| Calibration by grade (Jeffreys) | grade 2 amber (2 defaults, 0.5 expected, p = 0.036); others green | watch |
| PSI of grades, development vs out-of-time | 0.03 | stable |
| CSI of factors | all below 0.1 (highest: industry outlook 0.08) | stable |
| Grade migration year to year | 54% same grade, 82% within one grade, 13.5% move three or more | volatile |
| Agency benchmark (3,463 listed filings) | Spearman 0.79; BBB mostly in grades 1-3 | good ranking; optimistic for BBB |

## 7. Use in capital (notebook 6)

Foundation IRB: LGD 40% (senior unsecured), maturity 2.5 years, PD floor 0.05%. On the current book (813
clients, FY2025 statements, exposure assumed at 25% of each company's debt): EAD ¥4.28 trillion, RWA ¥1.66
trillion, average risk weight 38.7%, expected loss 0.30% of EAD. Grades 6-9 are 20% of EAD and 59% of RWA.

## 8. Limitations and assumptions

1. **Synthetic data.** Discrimination is higher than in a real portfolio, where a corporate Gini of 0.5-0.75 is typical.
2. **Few defaults.** 71 training and 26 out-of-time defaults: confidence intervals are wide and grade-level tests have little power.
3. **No interest-burden factor.** Interest coverage was dropped because rates were near zero in the development period. A +2 point rate shock moves 6 of 813 grades, while companies below 2x coverage rise from 26 to 42.
4. **Grade volatility.** 13.5% of companies move three or more grades a year; the model is closer to point-in-time than ideal for limit setting.
5. **Concentration in grade 1** (42% of filings) and thin grades 4-5.
6. **Two financial factors not significant at 5%** (equity ratio, current ratio), kept on expert judgment.
7. **Concentration risk** (real estate 39% of EAD, top 10 borrowers 35%) is outside the model and belongs to Pillar 2.
8. **Exposure** in the capital example is an assumption; the data has no loan amounts.
9. **Out-of-time sample seen once.** During development the out-of-time Gini was displayed when factor sets were compared. The choice is supported by the test sample alone, but the sample was not completely untouched.

## 9. Monitoring plan

| Metric | Frequency | Green | Amber | Red |
|---|---|---|---|---|
| Gini (all filings with a complete window) | annual | ≥ 0.70 | 0.60-0.70 | < 0.60 |
| Portfolio calibration, binomial p | annual | ≥ 5% | 1-5% | < 1% |
| Grades in amber or red (Jeffreys) | annual | 0-1 | 2-3 | 4 or more |
| PSI of grades | semi-annual | < 0.10 | 0.10-0.25 | > 0.25 |
| CSI of each factor | semi-annual | < 0.10 | 0.10-0.25 | > 0.25 |
| Moves of three or more grades | annual | < 10% | 10-15% | > 15% |
| Override rate | quarterly | < 15% | 15-25% | > 25% |
| Rate shock: companies below 2x coverage | annual | reported to the Risk Committee | | |

## 10. Next steps

1. Test two-year average financials to reduce grade volatility.
2. Add the rate shock and a coverage watch list to monitoring; consider an override rule for coverage below 2x.
3. Re-test interest coverage as a factor at the next redevelopment.
4. Review the mapping of BBB companies and the split of grade 1 before grades are used for limits.
5. Re-run the LightGBM challenger when the default count grows.
