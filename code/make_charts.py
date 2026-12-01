"""Charts from the CSV tables made by religion_system.py (run that first)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parent.parent / "results"
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
TITLES = {"believing": "Believing\n(believes in God)",
          "belonging": "Belonging\n(belongs to a denomination)",
          "practice": "Practice\n(attends services at least monthly)"}
DIMS = list(TITLES)

plt.rcParams.update({"font.size": 10, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "figure.facecolor": "white", "axes.facecolor": "white"})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(BASE); ax.spines["bottom"].set_color(BASE)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.set_ylabel("% of adults")


# ------------------------------------------------------------ fig 1: cohorts by wave
def fig_cohorts():
    t = pd.read_csv(RES / "table_cohort_by_wave_long.csv")
    cohorts = [c for c in t.cohort.unique() if c != "ALL"]
    ramp = np.linspace(0, 1, len(cohorts))
    lo, hi = np.array([0x84, 0xb9, 0xf3]) / 255, np.array([0x0e, 0x3d, 0x7e]) / 255
    colors = {c: tuple(lo + (hi - lo) * r) for c, r in zip(cohorts, ramp)}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharex=True)
    for ax, dim in zip(axes, DIMS):
        s = t[t.dimension == dim]
        for c in cohorts:
            g = s[(s.cohort == c)].dropna(subset=["share"]).sort_values("year")
            if len(g) == 0:
                continue
            g2 = g[g.wave >= 2]
            ax.plot(g2.year, g2.share, color=colors[c], lw=2, marker="o", ms=5, label=c, zorder=3)
            w1 = g[g.wave == 1]
            if len(w1):  # 1981 = West Germany only: hollow marker, dashed link
                ax.plot(w1.year, w1.share, marker="o", ms=6, mfc="white", mec=colors[c], mew=1.5, ls="none", zorder=3)
                nxt = g2.head(1)
                if len(nxt):
                    ax.plot([w1.year.iloc[0], nxt.year.iloc[0]], [w1.share.iloc[0], nxt.share.iloc[0]],
                            color=colors[c], lw=1, ls=(0, (3, 3)), zorder=2)
        allr = s[s.cohort == "ALL"].sort_values("year")
        ax.plot(allr.year, allr.share, color=INK, lw=2.5, ls=(0, (1, 2)), label="All adults", zorder=4)
        style(ax); ax.set_title(TITLES[dim]); ax.set_ylim(0, 100 if dim != "practice" else 80)
        ax.set_xticks([1981, 1990, 1999, 2008, 2017])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, title="Birth cohort", loc="lower center", ncol=len(l), frameon=False, fontsize=9, title_fontsize=9)
    fig.text(0.01, 0.99, "Germany: religiosity by birth cohort and survey wave (EVS 1981-2017)", fontweight="bold", fontsize=12, ha="left", va="top")
    fig.text(0.01, 0.935, "Hollow markers: 1981 wave covers West Germany only. Cohort/wave cells with fewer than 30 respondents are not shown. Weighted (S017).",
             fontsize=8.5, color=INK2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0.1, 1, 0.9))
    fig.savefig(RES / "fig1_cohorts_by_wave.png", dpi=170)


# ------------------------------------------------------------ fig 2: forecast
def fig_forecast():
    fc = pd.read_csv(RES / "forecast_2036.csv")
    t = pd.read_csv(RES / "table_cohort_by_wave_long.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharex=True)
    for ax, dim in zip(axes, DIMS):
        allr = t[(t.dimension == dim) & (t.cohort == "ALL")].sort_values("year")
        ax.plot(allr.year[allr.wave >= 2], allr.share[allr.wave >= 2], color=BLUE, lw=2, marker="o", ms=6, label="Observed (EVS)", zorder=3)
        w1 = allr[allr.wave == 1]
        ax.plot(w1.year, w1.share, marker="o", ms=7, mfc="white", mec=BLUE, mew=1.5, ls="none", zorder=3)
        ax.plot([1981, 1990], [w1.share.iloc[0], allr.share[allr.wave == 2].iloc[0]], color=BLUE, lw=1, ls=(0, (3, 3)))
        p = fc[(fc.dimension == dim) & (fc.spec == "primary_1990_on")].iloc[0]
        q = fc[(fc.dimension == dim) & (fc.spec == "with_1981")].iloc[0]
        last = allr.share.iloc[-1]
        ax.plot([2017, 2036], [last, p.partial], color=BLUE, lw=1.5, ls=(0, (4, 3)), zorder=2)
        # wide bar = calibrated range; thin bar = statistical range
        ax.vlines(2036, p.range_lo, p.range_hi, color=BLUE, lw=9, alpha=0.25, zorder=2, label="Forecast range (incl. back-cast error)")
        ax.vlines(2036, p.stat_range_lo, p.stat_range_hi, color=BLUE, lw=2.5, zorder=3, label="Statistical range (bootstrap)")
        ax.plot(2036, p.partial, marker="o", ms=9, color=BLUE, mec="white", mew=2, zorder=5, label="Forecast 2036 (primary model)")
        ax.plot(2036.9, q.partial, marker="D", ms=7, color=ORANGE, mec="white", mew=1.5, zorder=5, label="Forecast incl. 1981 wave (sensitivity)")
        ax.annotate(f"{p.partial:.0f}%\n({p.range_lo:.0f}-{p.range_hi:.0f})", (2036, p.range_hi), xytext=(-8, 6),
                    textcoords="offset points", ha="right", fontsize=9, color=INK)
        ax.annotate(f"{last:.0f}%", (2017, last), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)
        style(ax); ax.set_title(TITLES[dim]); ax.set_ylim(0, 100 if dim != "practice" else 60)
        ax.set_xticks([1981, 1990, 1999, 2008, 2017, 2036]); ax.set_xlim(1978, 2040)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.text(0.01, 0.99, "Germany 2036: forecast with range", fontweight="bold", fontsize=12, ha="left", va="top")
    fig.text(0.01, 0.935, "Hollow marker: 1981 = West Germany only. Dashed lines connect observations to the forecast; they are not modelled paths.",
             fontsize=8.5, color=INK2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0.12, 1, 0.9))
    fig.savefig(RES / "fig2_forecast_2036.png", dpi=170)


# ------------------------------------------------------------ fig 3: back-cast
def fig_backcast():
    bc = pd.read_csv(RES / "backcast.csv")
    bc = bc[bc.spec == "primary_1990_on"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharex=True)
    xs = {2008: 0, 2017: 1}
    for ax, dim in zip(axes, DIMS):
        s = bc[bc.dimension == dim]
        for _, r in s.iterrows():
            x = xs[int(r.target_year)]
            ax.vlines(x, r.stat_range_lo, r.stat_range_hi, color=ORANGE, lw=2.5, zorder=3)
            ax.plot(x, r.partial, marker="s", ms=8, color=ORANGE, mec="white", mew=1.5, zorder=4,
                    label="Model back-cast (with statistical range)" if x == 0 else None)
            ax.plot(x + 0.14, r.naive_last_wave, marker="_", ms=14, mew=2.5, color=INK2, zorder=3,
                    label="Naive: previous wave carried forward" if x == 0 else None)
            ax.plot(x - 0.14, r.observed, marker="o", ms=9, color=BLUE, mec="white", mew=1.5, zorder=5,
                    label="Observed" if x == 0 else None)
            ax.annotate(f"err {r.error_partial:+.1f}", (x, r.stat_range_hi), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
        style(ax); ax.set_title(TITLES[dim])
        ax.set_xticks([0, 1]); ax.set_xticklabels(["2008\n(fitted on 1990, 1999)", "2017\n(fitted on 1990-2008)"])
        ax.set_xlim(-0.6, 1.6)
        lo = min(s.observed.min(), s.stat_range_lo.min(), s.naive_last_wave.min())
        hi = max(s.observed.max(), s.stat_range_hi.max(), s.naive_last_wave.max())
        ax.set_ylim(max(0, lo - 8), hi + 8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.text(0.01, 0.99, "Self-test: predicting a past wave from earlier waves only", fontweight="bold", fontsize=12, ha="left", va="top")
    fig.text(0.01, 0.935, "err = model back-cast minus observed, percentage points. Note that each panel has its own y-axis range.",
             fontsize=8.5, color=INK2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0.1, 1, 0.9))
    fig.savefig(RES / "fig3_backcast.png", dpi=170)


if __name__ == "__main__":
    fig_cohorts(); fig_forecast(); fig_backcast()
    print("charts saved to", RES)
