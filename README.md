# Corporate credit rating model

A one-year probability of default (PD) model for mid-size and large Japanese companies, taken from raw financial statements to rating grades, validation and regulatory capital.

Kumo Bank, a fictional Japanese lender, rates about 900 corporate clients once a year with an expert scorecard. The methodology team needs a statistical replacement that credit officers can explain, Model Validation can test, and the bank can use for foundation IRB capital.

The data is synthetic: 1,400 companies, 11,834 annual filings and 117 companies that defaulted between 2014 and 2026. It includes problems a real book has, such as restated accounts, filings in the wrong unit, missing values and very few defaults.

## Recommendation

Approve the model for annual ratings, with three conditions:

1. **Watch interest coverage separately.** The development period had near-zero rates, so the model has no interest burden factor. A 2 point rise in rates changes 6 of 813 grades, while the number of companies with coverage below 2x goes from 26 to 42.
2. **Review large rating moves.** 13.5% of companies move three or more grades in a year. Send these cases to the rating committee until a version with two-year average financials has been tested.
3. **Support the best grades with external data.** Grade 1 has no defaults in 3,302 filings. That is consistent with the 0.05% PD but does not prove it.

## Results

| Question | Result |
|---|---|
| Does it rank companies correctly? | Gini 0.85 out-of-time (95% CI 0.76 to 0.93), 0.90 on training data |
| Is the level of PD right? | 26 defaults out-of-time against 29.5 expected |
| Is the population stable? | PSI 0.03, every factor below 0.1 |
| Does it agree with rating agencies? | Rank correlation 0.79 on 3,463 filings of listed companies |
| Would machine learning do better? | Tuned LightGBM reaches 0.84 out-of-time, no gain over the logistic model |

![Grade PD against observed default rate](docs/figures/calibration_by_grade.png)

On the current portfolio of 813 borrowers, the model gives an average risk weight of 38.7% and an expected loss of 0.30% of exposure. Grades 6 to 9 hold 20% of exposure and 59% of risk-weighted assets. Real estate is 39% of exposure and the ten largest borrowers are 35%. The IRB formula does not capture that concentration, so it belongs in the Pillar 2 assessment.

![Exposure and risk-weighted assets by grade](docs/figures/ead_rwa_by_grade.png)

## The model

| Module | Weight | Factors |
|---|---|---|
| Financial | 74% | debt / EBITDA, equity ratio, current ratio, revenue |
| Qualitative | 26% | management quality, market position, industry outlook |

Each module is a logistic regression on weight-of-evidence bins, and a third regression combines the two scores. The PD is calibrated to a long-run average default rate of 1.14% plus a 0.13% margin of conservatism, then mapped to ten grades from 0.05% to 25%.

## Decisions that shaped it

- **Original filings, not restated ones.** Restated accounts arrive months after the rating date. Training on them would use information the bank did not have.
- **Split by company.** The test sample holds 25% of companies, so no company appears in both training and test. Fiscal years 2022 to 2024 are kept for the out-of-time check.
- **Few factors.** The training sample has 71 defaults, which supports four to six financial factors. I removed operating cash flow / debt because its sign reversed next to debt / EBITDA, and ROA because it added no Gini.
- **Two factors kept on judgment.** Equity ratio (p = 0.06) and current ratio (p = 0.11) miss the 5% level. Each is the only measure of its risk area and has the expected sign.
- **Logistic regression over boosting.** With equal performance, the bank should take the model it can explain to a borrower and a regulator.

## Where to look

| File | Content |
|---|---|
| [Model documentation](docs/model_documentation.md) | Scope, method, calibration, validation, limitations and monitoring limits |
| [01_data_and_ratios](notebooks/01_data_and_ratios.ipynb) | Data checks, financial ratios, default definition |
| [02_factor_selection](notebooks/02_factor_selection.ipynb) | Sample split, binning, information value, correlation |
| [03_model](notebooks/03_model.ipynb) | Financial and qualitative modules, LightGBM challenger |
| [04_calibration](notebooks/04_calibration.ipynb) | Long-run average, margin of conservatism, master scale, Pluto-Tasche |
| [05_validation](notebooks/05_validation.ipynb) | Discrimination, calibration tests, stability, agency benchmark |
| [06_portfolio_capital](notebooks/06_portfolio_capital.ipynb) | Expected loss, RWA, concentration, rate shock |
| [Data dictionary](docs/data_dictionary.md) | Tables and columns |

`src/rating_tools.py` holds the shared code. The final model is stored in `model/` as plain JSON, so it can be implemented outside Python.

## Limitations

- Synthetic data is cleaner than a real portfolio, so expect a lower Gini on real companies.
- The out-of-time sample has 26 defaults. Tests by grade have little power.
- I saw the out-of-time Gini once while comparing factor sets. The final choice rests on the test sample, but the out-of-time sample was not fully untouched.
- The data has no loan amounts. Capital figures assume the bank holds 25% of each company's debt.
- LGD is the supervisory 40%. The project does not model LGD or exposure at default.

## How to run

Python 3.12.

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

Run the notebooks in order. Each one reads files saved by the previous one. Tests:

```bash
pytest
```
