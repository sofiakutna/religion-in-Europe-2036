# Religion in Germany, 2036 - believing, belonging, practising

Individual homework for the sociology course "Religion in Europe, 2036". The question: what will religion look like in 2036 - who will believe, who will belong, who will practise?

**Country:** Germany. **Data:** EVS Trend File 1981-2017 (five waves: 1981, 1990, 1999, 2008, 2017).

## What is in this repository

| Item of the assignment | File(s) |
|---|---|
| Own forecast, written before AI and data | `MY_FORECAST.md` (not edited after the first commit) |
| 1. System: believing, belonging, practice by birth cohort and wave | `code/religion_system.py`, tables `results/table_*_cohort_by_wave.csv`, chart `results/fig1_cohorts_by_wave.png` |
| 2. Forecast to 2036 with a range | `results/forecast_2036.csv`, chart `results/fig2_forecast_2036.png` |
| 3. Self-test (back-cast) | `results/backcast.csv`, chart `results/fig3_backcast.png` |
| 4. One-page scenario | `scenario.md` |
| AI-use log | `AI_log.md` |

Other files: `code/make_charts.py` (charts), `results/fit_check_in_sample.csv` (how well the model reproduces the waves it was fitted on), `results/run_log.txt` (console output of the last run).

## The data are not included

The data file is not redistributed here. It is free after registration at GESIS:
EVS (2022), *EVS Trend File 1981-2017: Integrated Dataset*, GESIS Data Archive, Cologne, ZA7503, Version 3.0.0, doi:10.4232/1.14021 (Scientific Use File, Stata version `ZA7503_v3-0-0.dta`).

## How to run

Tested with Python 3, pandas 3.0.5, numpy 2.5.3, scikit-learn 1.9.1, matplotlib 3.11.2.

```
pip install -r requirements.txt
# put ZA7503_v3-0-0.dta into the folder data/
python3 code/religion_system.py          # tables, forecast, back-casts  (about 2 minutes)
python3 code/make_charts.py              # charts
```
You can also pass the path to the data file: `python3 code/religion_system.py /path/to/ZA7503_v3-0-0.dta`.

## Measures (Germany, adults 18+, weighted with `S017`)

| Dimension | Variable | Indicator |
|---|---|---|
| Believing | `F050` | Believes in God (yes) |
| Belonging | `F024` | Belongs to a religious denomination (yes) |
| Practice | `F028` | Attends religious services at least monthly (answers 1-3 of 8) |

The assignment names the three dimensions but not the variables; the choice of these variables and of the "at least monthly" threshold is a methodological decision of this project.

## Method in short

1. **Cohort x wave tables.** Weighted shares by birth-decade cohort and wave (cells below 30 respondents are suppressed).
2. **Age-cohort model.** A weighted logistic regression of each indicator on age band (18-29, ..., 70+) and birth cohort, with no separate period term. Cohorts not yet observed (born after the last observed cohort band) are extrapolated from the trend of the last four cohort bands under three scenarios: full trend, half trend (central), no trend.
3. **Forecast for 2036.** The age structure of the 2017 respondents is shifted forward to 2036, and each person's birth year and age are used to predict the share. This holds the age structure of the population at its 2017 shape; no external population projection is used.
4. **Range.** 500 bootstrap resamples (within wave) under all three scenarios give a statistical range (2.5th-97.5th percentile). It is then widened by the largest error of the two back-casts of the same dimension.
5. **Self-test.** The same procedure is fitted on earlier waves only and "predicts" 2008 (fitted on 1990, 1999) and 2017 (fitted on 1990-2008). It is compared with the observed value and with a naive benchmark (the previous wave carried forward).

**Main specification:** waves 1990-2017. The 1981 wave covers West Germany only (see the codebook), so it is shown in the descriptive tables but excluded from the model. A sensitivity run including 1981 is in `results/forecast_2036.csv` (`spec = with_1981`). This choice was made after seeing the first results, in which the model fitted the 1981 wave poorly and the forecast changed by about 3 points when it was included.

## Main results

| | 2017 (observed) | Forecast 2036 | Range |
|---|---|---|---|
| Believing | 63% | 63% | 59-67% |
| Belonging | 64% | 60% | 53-67% |
| Practice | 20% | 17% | 10-24% |

Self-test: the model's errors were between -1.6 and +7.2 percentage points; it beat the naive benchmark in 5 of 6 comparisons, but it overestimated belonging in 2017 and practice in 2008 by about 7 points because it cannot capture declines that affect all cohorts at once.

## Limitations

- Only two back-casts per dimension; the range-widening rule rests on them.
- The forecast horizon (19 years) is twice as long as the back-cast horizon (9 years).
- The age structure of 2036 is assumed equal to 2017.
- Data end in 2017; later developments are not included.
- The model has no period effects, so a continuing across-the-board decline is not in the central forecast (risk is mainly downward).
