"""
Religion in Germany, 2036: believing, belonging, practising.

Data: EVS Trend File 1981-2017 (GESIS ZA7503, v3.0.0, doi:10.4232/1.14021), Germany only.
Run:  python3 religion_system.py /path/to/ZA7503_v3-0-0.dta

What the script does (all steps are in this one file):
  1. load_germany()      - reads the data, keeps Germany, builds the three yes/no indicators
  2. descriptive tables  - weighted share by birth cohort x wave  (results/*.csv)
  3. age-cohort model    - logistic regression: age band + birth cohort (no separate period term)
  4. forecast_one()      - predicts a target year; new cohorts (not yet observed) are extrapolated
  5. bootstrap           - 500 resamples -> uncertainty range
  6. back-casts          - the same procedure "predicts" 2008 and 2017 from earlier waves only
  7. robustness check    - same forecast without wave 1 (1981 = West Germany only)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
DTA = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "ZA7503_v3-0-0.dta")
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

SEED = 2036
N_BOOT = 500
FORECAST_YEAR = 2036
AGE_EDGES = [18, 30, 40, 50, 60, 70, 200]            # age bands: 18-29, 30-39, ... 70+
AGE_LABELS = ["18-29", "30-39", "40-49", "50-59", "60-69", "70+"]
SCENARIOS = {"trend": 1.0, "partial": 0.5, "flat": 0.0}  # how much of the cohort trend continues
K_SLOPE = 4          # cohort trend is estimated from the last 4 observed cohort bands
MIN_BAND_N = 100     # youngest cohort bands with fewer respondents are merged with the older one
DIMS = {
    "believing": "Believes in God (F050 = yes)",
    "belonging": "Belongs to a religious denomination (F024 = yes)",
    "practice": "Attends religious services at least monthly (F028 = 1, 2 or 3)",
}


# ----------------------------------------------------------------------------- 1. data
def load_germany(path=DTA):
    cols = ["S003", "S002EVS", "S020", "X002", "X003", "S017", "F050", "F024", "F028"]
    df = pd.read_stata(path, columns=cols, convert_categoricals=False)
    df = df[df.S003 == 276].copy()                              # Germany
    n_all = len(df)
    df = df[(df.S017 > 0) & (df.X002 > 0) & (df.X003 >= 18)]    # weight, birth year, age 18+
    df = df.rename(columns={"S002EVS": "wave", "S020": "year", "X002": "birth", "X003": "age", "S017": "w"})
    df["age_band"] = np.digitize(df.age, AGE_EDGES[1:-1])       # 0..5
    # indicators; invalid answers (don't know, no answer, not asked) -> NaN, dropped per dimension
    df["believing"] = np.where(df.F050.isin([0, 1]), df.F050, np.nan)
    df["belonging"] = np.where(df.F024.isin([0, 1]), df.F024, np.nan)
    df["practice"] = np.where(df.F028.between(1, 8), (df.F028 <= 3).astype(float), np.nan)
    df.attrs["n_all"] = n_all
    return df.reset_index(drop=True)


def wshare(y, w):
    return float(np.average(y, weights=w))


# ----------------------------------------------------------------------------- 2. tables
def cohort_label(decade):
    return "<=1919" if decade <= 1910 else f"{decade}-{decade + 9}"


def descriptive_tables(df):
    d = df.copy()
    d["decade"] = np.clip(d.birth // 10 * 10, 1910, None)
    d["cohort"] = d.decade.map(cohort_label)
    order = [cohort_label(x) for x in sorted(d.decade.unique())]
    rows = []
    for dim in DIMS:
        s = d.dropna(subset=[dim])
        for (coh, wave), g in s.groupby(["cohort", "wave"]):
            rows.append(dict(dimension=dim, cohort=coh, wave=wave, year=int(g.year.mean().round()),
                             n=len(g), share=wshare(g[dim], g.w) * 100 if len(g) >= 30 else np.nan))
        for wave, g in s.groupby("wave"):
            rows.append(dict(dimension=dim, cohort="ALL", wave=wave, year=int(g.year.mean().round()),
                             n=len(g), share=wshare(g[dim], g.w) * 100))
    t = pd.DataFrame(rows)
    t["cohort"] = pd.Categorical(t.cohort, order + ["ALL"], ordered=True)
    t = t.sort_values(["dimension", "cohort", "wave"])
    t.to_csv(OUT / "table_cohort_by_wave_long.csv", index=False, float_format="%.1f")
    for dim in DIMS:
        sub = t[t.dimension == dim]
        wide = sub.pivot(index="cohort", columns="wave", values="share").round(1)
        wide_n = sub.pivot(index="cohort", columns="wave", values="n")
        wide.columns = [f"share_wave{c}" for c in wide.columns]
        wide_n.columns = [f"n_wave{c}" for c in wide_n.columns]
        pd.concat([wide, wide_n], axis=1).to_csv(OUT / f"table_{dim}_cohort_by_wave.csv")
    return t


# ----------------------------------------------------------------------------- 3. model
def make_bands(birth):
    """Decade cohort bands; the youngest bands are merged until each has MIN_BAND_N people."""
    dec = np.clip(birth // 10 * 10, 1910, None)
    lowers = sorted(set(dec))
    while len(lowers) > 2 and (dec >= lowers[-1]).sum() < MIN_BAND_N:
        lowers.pop()
    upper = int(max(dec) + 9)        # last birth year that belongs to an observed band
    return np.array(lowers), upper


def band_index(birth, lowers):
    b = np.clip(birth, lowers[0], None)
    return np.searchsorted(lowers, b, side="right") - 1


def design(age_band, cband, n_age, n_coh):
    X = np.zeros((len(age_band), (n_age - 1) + (n_coh - 1)))
    for k in range(1, n_age):
        X[:, k - 1] = (age_band == k)
    for k in range(1, n_coh):
        X[:, (n_age - 1) + k - 1] = (cband == k)
    return X


class AgeCohortModel:
    def __init__(self, train, dim, lowers, upper):
        self.lowers, self.upper = lowers, upper
        self.n_age, self.n_coh = len(AGE_LABELS), len(lowers)
        cb = band_index(train.birth.values, lowers)
        X = design(train.age_band.values, cb, self.n_age, self.n_coh)
        w = train.w.values / train.w.mean()
        clf = LogisticRegression(C=1e4, max_iter=2000)
        clf.fit(X, train[dim].values.astype(int), sample_weight=w)
        self.b0 = float(clf.intercept_[0])
        coef = clf.coef_[0]
        self.age_eff = np.r_[0.0, coef[: self.n_age - 1]]
        self.coh_eff = np.r_[0.0, coef[self.n_age - 1:]]
        self.coh_pos = np.array([train.birth.values[cb == k].mean() for k in range(self.n_coh)])
        self.coh_n = np.array([(cb == k).sum() for k in range(self.n_coh)])
        k = min(K_SLOPE, self.n_coh)
        x, yv, ww = self.coh_pos[-k:], self.coh_eff[-k:], self.coh_n[-k:].astype(float)
        xm, ym = np.average(x, weights=ww), np.average(yv, weights=ww)
        self.slope = float(np.sum(ww * (x - xm) * (yv - ym)) / np.sum(ww * (x - xm) ** 2))  # logit per birth year

    def predict_share(self, target_year, ages, weights, factor):
        ages = np.asarray(ages)
        birth = target_year - ages
        ab = np.digitize(ages, AGE_EDGES[1:-1])
        cb = band_index(birth, self.lowers)
        eff = self.coh_eff[cb].copy()
        new = birth > self.upper                                  # cohorts not seen in the data
        eff[new] = self.coh_eff[-1] + factor * self.slope * (birth[new] - self.coh_pos[-1])
        p = 1 / (1 + np.exp(-(self.b0 + self.age_eff[ab] + eff)))
        return float(np.average(p, weights=weights))


def sub_dim(df, dim):
    return df.dropna(subset=[dim]).reset_index(drop=True)


# ----------------------------------------------------------------------------- 4-6. forecast
def forecast_one(df, dim, train_waves, target_year, age_wave, boot=True, seed=SEED):
    """Fit on train_waves; predict target_year with the age structure of wave `age_wave`."""
    d = sub_dim(df, dim)
    tr = d[d.wave.isin(train_waves)].reset_index(drop=True)
    lowers, upper = make_bands(tr.birth.values)
    ages_ref = d[d.wave == age_wave]
    m = AgeCohortModel(tr, dim, lowers, upper)
    point = {s: m.predict_share(target_year, ages_ref.age.values, ages_ref.w.values, f) * 100
             for s, f in SCENARIOS.items()}
    res = dict(point=point, slope=m.slope, bands=list(lowers), upper=upper)
    if boot:
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(N_BOOT):
            parts = [g.iloc[rng.integers(0, len(g), len(g))] for _, g in tr.groupby("wave")]
            trb = pd.concat(parts, ignore_index=True)
            ageb = ages_ref.iloc[rng.integers(0, len(ages_ref), len(ages_ref))]
            mb = AgeCohortModel(trb, dim, lowers, upper)
            for f in SCENARIOS.values():
                draws.append(mb.predict_share(target_year, ageb.age.values, ageb.w.values, f) * 100)
        res["lo"], res["hi"] = np.percentile(draws, [2.5, 97.5])
        res["draws_by_scen"] = {s: draws[i::len(SCENARIOS)] for i, s in enumerate(SCENARIOS)}
    return res


def main():
    df = load_germany()
    print(f"Germany: {df.attrs['n_all']} respondents in file; {len(df)} after filters (weight>0, birth year known, age>=18)")
    print(df.groupby("wave").agg(n=("w", "size"), year=("year", "mean"), age_min=("age", "min"), age_max=("age", "max")).round(1))
    t = descriptive_tables(df)

    year_of = {w: int(round(g.year.mean())) for w, g in df.groupby("wave")}
    obs = {(dim, w): wshare(g[dim], g.w) * 100
           for dim in DIMS for w, g in sub_dim(df, dim).groupby("wave")}

    # ---- in-sample fit check (does the age-cohort model reproduce each wave it was fitted on?)
    fit_rows = []
    for dim in DIMS:
        d = sub_dim(df, dim)
        d_fit = d[d.wave >= 2].reset_index(drop=True)          # primary model: waves 2-5
        lowers, upper = make_bands(d_fit.birth.values)
        m = AgeCohortModel(d_fit, dim, lowers, upper)
        for w, g in d_fit.groupby("wave"):
            fit_rows.append(dict(dimension=dim, wave=w, year=year_of[w], observed=obs[(dim, w)],
                                 fitted=m.predict_share(year_of[w], g.age.values, g.w.values, 0.0) * 100))
    fit = pd.DataFrame(fit_rows)
    fit["diff"] = fit.fitted - fit.observed
    fit.to_csv(OUT / "fit_check_in_sample.csv", index=False, float_format="%.1f")

    # ---- two specifications: PRIMARY uses waves 2-5 (1990-2017, united Germany);
    #      the 1981 wave covers West Germany only (codebook), so it is used only as a sensitivity check.
    SPECS = {"primary_1990_on": [2, 3, 4, 5], "with_1981": [1, 2, 3, 4, 5]}
    fc_rows, bc_rows = [], []
    for spec, waves in SPECS.items():
        for dim in DIMS:
            r = forecast_one(df, dim, waves, FORECAST_YEAR, 5)
            fc_rows.append(dict(spec=spec, dimension=dim, target=FORECAST_YEAR, last_observed_2017=obs[(dim, 5)],
                                trend=r["point"]["trend"], partial=r["point"]["partial"], flat=r["point"]["flat"],
                                stat_range_lo=r["lo"], stat_range_hi=r["hi"],
                                cohort_slope_logit_per_year=r["slope"]))
            # back-casts: same procedure, using only waves before the target wave
            for k in (3, 4):                                  # target wave 4 (2008) and wave 5 (2017)
                train_waves = [w for w in waves if w <= k]
                target_wave = k + 1
                last = train_waves[-1]
                rb_ = forecast_one(df, dim, train_waves, year_of[target_wave], last)
                o, naive = obs[(dim, target_wave)], obs[(dim, last)]
                bc_rows.append(dict(spec=spec, dimension=dim, fitted_on=f"waves {train_waves[0]}-{last}",
                                    target_wave=target_wave, target_year=year_of[target_wave], observed=o,
                                    trend=rb_["point"]["trend"], partial=rb_["point"]["partial"],
                                    flat=rb_["point"]["flat"], stat_range_lo=rb_["lo"], stat_range_hi=rb_["hi"],
                                    error_partial=rb_["point"]["partial"] - o,
                                    observed_inside_stat_range=bool(rb_["lo"] <= o <= rb_["hi"]),
                                    naive_last_wave=naive, error_naive=naive - o))
    fc, bc = pd.DataFrame(fc_rows), pd.DataFrame(bc_rows)
    # calibrated range: widen the statistical range by the largest back-cast error of the same spec/dimension
    maxerr = bc.groupby(["spec", "dimension"]).error_partial.apply(lambda e: e.abs().max()).rename("max_abs_backcast_error")
    fc = fc.merge(maxerr, on=["spec", "dimension"])
    fc["range_lo"] = np.minimum(fc.stat_range_lo, fc.partial - fc.max_abs_backcast_error)
    fc["range_hi"] = np.maximum(fc.stat_range_hi, fc.partial + fc.max_abs_backcast_error)
    fc.to_csv(OUT / "forecast_2036.csv", index=False, float_format="%.3f")
    bc.to_csv(OUT / "backcast.csv", index=False, float_format="%.2f")
    rb = fc  # for printing

    pd.set_option("display.width", 200)
    print("\nOBSERVED, all Germany, by wave (%):")
    print(t[t.cohort == "ALL"].pivot(index="dimension", columns="year", values="share").round(1))
    print("\nIN-SAMPLE FIT:\n", fit.round(1).to_string(index=False))
    print("\nFORECAST 2036:\n", fc.round(3).to_string(index=False))
    print("\nBACK-CASTS:\n", bc.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
