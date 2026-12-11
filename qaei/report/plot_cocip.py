"""Report figures from the CoCiP year run vs the basic LONG data: figures/CoCiP_2019_vs_basic.png (Fig.
2), CoCiP_2019_vs_basic_daily.png and CoCiP_2019_met_monthly.png (appendix).
"""

import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from qaei.T3_contrails import load_monthly_ef

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "advanced_data" / "cocip_2019_daily.csv"
E14 = 1e14


def load_csv():
    df = pd.read_csv(CSV)
    df["date"] = pd.to_datetime(df["date"])
    return df


def main_case(df, fl, scenario="BAU", wind=False):
    """Main case: const0.97, nvPM factor 1 (BAU) -> one row per day and direction."""
    m = ((df.humidity == "const0.97") & (df.fl == fl) & (df.scenario == scenario)
         & (df.wind == wind) & (df.nvpm_factor == 1.0))
    return df[m].drop_duplicates(["date", "direction"], keep="last")


def daily_mean(rows):
    """Mean EF per flight of the day (out + back), only days with both directions."""
    p = rows.pivot(index="date", columns="direction", values="ef_J").dropna()
    return (p["out"] + p["back"]) / 2


def comparison(df, seb):
    """Daily means on days covered by our run; stats on the common days."""
    ours = {fl: daily_mean(main_case(df, fl)) for fl in (350, 410)}
    common = ours[350].index.intersection(ours[410].index).intersection(seb.index)
    stats = {"n_days": len(common), "seb": seb[common].mean()}
    for fl in (350, 410):
        rows = main_case(df, fl)
        rows = rows[rows.date.isin(common)]
        stats[fl] = ours[fl][common].mean()
        stats[f"frac{fl}"] = (rows.ef_J != 0).mean()
    stats["frac_seb"] = (seb[common] != 0).mean()
    stats["seb_year"] = seb.mean()
    return ours, common, stats


def main_daily(data_dir, out=ROOT / "figures" / "CoCiP_2019_vs_basic.png"):
    """Report figure: monthly-mean EF per flight in 2019, basic data vs own CoCiP runs (BAU, still air,
    RHi/0.97, mean of the 09:00 UTC outbound and 21:00 UTC return flight). Log axis, so that FL410
    and the seasonal cycle are visible next to the basic data.
    """
    df = load_csv()
    ef, times, _, _ = load_monthly_ef(data_dir, "LONG")
    seb = pd.Series(ef, index=pd.to_datetime(times).normalize())
    ours, common, s = comparison(df, seb)
    month = lambda x: x.groupby(x.index.month).mean()
    series = [("basic data", month(seb), "0.45", "--", "s"),
              ("own CoCiP, FL350", month(ours[350]), "#1f77b4", "-", "o"),
              ("own CoCiP, FL410", month(ours[410]), "#d62728", "-", "^")]
    fig, ax = plt.subplots(figsize=(6.3, 1.6))
    for label, y, col, ls, mk in series:
        ax.plot(y.index, y.to_numpy(), color=col, ls=ls, lw=1.2, marker=mk, ms=3.5, label=label)
        ax.annotate(label.replace("own CoCiP, ", ""), (12, y.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=7, color="0.2")
    ax.set_yscale("log")
    ax.set_ylabel("EF per flight [J]", fontsize=8)
    ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug",
                                 "Sep", "Oct", "Nov", "Dec"])
    ax.set_xlim(0.6, 12.4)
    ax.tick_params(labelsize=7)
    ax.grid(axis="y", which="major", color="0.85", lw=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"saved {out}")
    for label, y, *_ in series:
        print(f"  {label:18s} monthly mean EF/flight [1e13 J]: "
              + " ".join(f"{v / 1e13:5.1f}" for v in y))


def main_days(data_dir, out=ROOT / "figures" / "CoCiP_2019_vs_basic_daily.png"):
    """Appendix figure: daily EF per flight in 2019 (day-by-day version of the report figure). Log
    axis; days without a net-warming contrail (EF <= 0) cannot be shown and are left out, so FL410
    (contrails on few days) is drawn as points.
    """
    df = load_csv()
    ef, times, _, _ = load_monthly_ef(data_dir, "LONG")
    seb = pd.Series(ef, index=pd.to_datetime(times).normalize())
    ours, common, s = comparison(df, seb)
    days = pd.date_range("2019-01-01", "2019-12-31")
    pos = lambda x: x.reindex(days).where(lambda v: v > 0)
    fig, ax = plt.subplots(figsize=(6.3, 2.0))
    ax.plot(days, pos(seb), color="0.45", lw=0.6, label="basic data")
    ax.plot(days, pos(ours[350]), color="#1f77b4", lw=0.6, label="own CoCiP, FL350")
    ax.plot(days, pos(ours[410]), color="#d62728", ls="none", marker="o", ms=1.8,
            label="own CoCiP, FL410")
    ax.set_yscale("log")
    ax.set_ylabel("EF per flight [J]", fontsize=8)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlim(days[0], days[-1])
    ax.tick_params(labelsize=7)
    ax.grid(axis="y", which="major", color="0.85", lw=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    fig.savefig(out, dpi=300, bbox_inches="tight")
    n = {k: int((v.reindex(days) <= 0).sum()) for k, v in (("basic", seb), ("FL350", ours[350]),
                                                          ("FL410", ours[410]))}
    print(f"saved {out}; days with EF <= 0 (not shown): {n}")


def main_met(out=ROOT / "figures" / "CoCiP_2019_met_monthly.png"):
    """Appendix figure: monthly ERA5 conditions along the tracks at FL350 and FL410 (BAU, still air,
    RHi/0.97, outbound and return flight). Per flight, the CSV holds the median temperature and RHi
    over all waypoints; shown is their monthly mean, plus the share of waypoints with a persistent
    contrail. April-August is shaded (the warm months in the text).
    """
    df = load_csv()
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    panels = [("T_median", 1.0, "Temperature [K]"),
              ("rhi_median", 100.0, "RHi [%]"),
              ("pers", 100.0, "Persistent [%]")]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 1.8))
    for fl, col, mk in ((350, "#1f77b4", "o"), (410, "#d62728", "^")):
        rows = main_case(df, fl).copy()
        rows["month"] = rows["date"].dt.month
        g = rows.groupby("month")
        y = {"T_median": g["T_median"].mean(), "rhi_median": g["rhi_median"].mean(),
             "pers": g["n_wp_persistent"].sum() / g["n_wp"].sum()}
        for ax, (key, scale, _) in zip(axes, panels):
            ax.plot(y[key].index, y[key].to_numpy() * scale, color=col, lw=1.2, marker=mk,
                    ms=3, label=f"FL{fl}")
        warm = rows["month"].between(4, 8)
        print(f"FL{fl}: T Apr-Aug {rows.loc[warm, 'T_median'].mean():.1f} K, "
              f"Sep-Feb {rows.loc[rows['month'].isin([9, 10, 11, 12, 1, 2]), 'T_median'].mean():.1f} K")
    for ax, (_, _, label) in zip(axes, panels):
        ax.axvspan(3.5, 8.5, color="0.92", lw=0)
        ax.set_title(label, fontsize=8)
        ax.set_xticks(range(1, 13), [m[0] for m in months])
        ax.set_xlim(0.6, 12.4)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", color="0.85", lw=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout(w_pad=1.0)
    axes[1].legend(fontsize=7, ncol=2, frameon=False, loc="upper center",
                   bbox_to_anchor=(0.5, 1.45))
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else ROOT / "QAEI input data 19.11." / "QAEI input data"
    main_daily(d)
    main_days(d)
    main_met()
