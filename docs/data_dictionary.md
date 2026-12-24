# Data dictionary

All amounts are in million yen. Fiscal year `t` runs from 1 April `t` to 31 March `t+1`, and statements usually reach
the bank in June of `t+1`.

## Raw tables (`data/raw`)

| Table | One row |
|---|---|
| `companies` | one borrower |
| `financials` | one annual filing; a restated filing is a second row with a later `report_date` |
| `qualitative` | one annual assessment by a credit officer |
| `defaults` | one default event; a company can have more than one |
| `agency_ratings` | one external rating of a listed company, set each September |

**companies**

| Column | Meaning |
|---|---|
| `company_id`, `sector`, `region` | identifier, industry, location |
| `segment` | `large_corporate` or `mid_corporate` |
| `listed` | listed on a stock exchange |
| `onboard_fy` | first fiscal year in the book |
| `exit_fy`, `exit_reason` | last fiscal year with a filing and the reason (`default`, `relationship_ended`); empty for current clients |

**financials**

| Group | Columns |
|---|---|
| Keys | `company_id`, `fiscal_year`, `report_date`, `restated` |
| Income statement | `revenue`, `ebitda`, `depreciation`, `ebit`, `interest_expense`, `net_income` |
| Balance sheet | `total_assets`, `current_assets`, `cash`, `current_liabilities`, `total_debt`, `equity` |
| Cash flow | `operating_cash_flow` |

**qualitative**: `company_id`, `fiscal_year`, `assessment_date`, `analyst_id`, and three scores from 1 (weak) to 5
(strong): `management_quality`, `market_position`, `industry_outlook`.

**defaults**: `company_id`, `default_date`, `default_type` (`past_due_90`, `bankruptcy`, `restructuring`).

**agency_ratings**: `company_id`, `rating_date`, `agency_rating` (AAA to CCC).

## Tables written by the notebooks (`data/processed`)

| Table | Written by | Content |
|---|---|---|
| `model_base` | notebook 1 | ratios, qualitative scores and the 12-month default flag |
| `split` | notebook 2 | train, test or out-of-time label |
| `scores` | notebook 3 | PD before calibration |
| `rated` | notebook 4 | calibrated PD, grade and grade PD |
