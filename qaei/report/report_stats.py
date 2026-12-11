"""Numbers quoted in the report text of Section 1 (advanced method) that are NOT in numerical.dat:
ratios to the basic data, waypoint statistics, sensitivity ratios, sampling uncertainty (bootstrap
over days) and the sample-day CoCiP settings (cocip_sample_days.py).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from qaei import config
from qaei.T3_contrails import (load_monthly_ef, load_cocip_csv, select_case, COCIP_MAIN,
                               ef_to_co2eq_kg)
from qaei.report.monte_carlo import read_dat

ROOT = Path(__file__).resolve().parents[2]
N_BOOT, SEED = 10_000, 1


def case(df, fl, scenario="BAU", **change):
    return select_case(df, scenario, fl, **{**COCIP_MAIN, **change})


def bootstrap_days(rng, b, s=None):
    """90 % CI over days (resampling whole days, both legs): mean EF ratio to the sample mean and, if s
    (SAF rows) is given, the SAF factor.
    """
    eb = b.pivot(index="date", columns="direction", values="ef_J").sum(axis=1)
    idx = rng.integers(0, len(eb), (N_BOOT, len(eb)))
    m = eb.to_numpy()[idx].mean(axis=1) / eb.mean()
    out = {"mean": np.percentile(m, [5, 95])}
    if s is not None:
        es = s.pivot(index="date", columns="direction", values="ef_J").sum(axis=1)
        es = es.reindex(eb.index).to_numpy()
        f = es[idx].sum(axis=1) / eb.to_numpy()[idx].sum(axis=1)
        out["saf"] = np.percentile(f, [5, 95])
    ob = b.pivot(index="date", columns="direction", values="ef_J")
    r = ob["back"].to_numpy()[idx].mean(axis=1) / ob["out"].to_numpy()[idx].mean(axis=1)
    out["back_out"] = np.percentile(r, [5, 95])
    return out


def main(data_dir):
    dat = read_dat(ROOT / "Results_Advanced" / "numerical.dat")
    extra_fuel = dat["SAF vs BAU"]["Extra fuel cost of SAF"]
    non_contrail = (dat["SAF vs BAU"]["Avoided environmental damage (total)"]
                    - dat["SAF vs BAU"]["Avoided damage: Contrails"])
    n_flights = config.AIRLINE["flights_per_day"] * config.AIRLINE["days_per_year"]
    usd_per_J = ef_to_co2eq_kg(1.0) / 1e3 * config.SOCIAL_COST_OF_CARBON
    rng = np.random.default_rng(SEED)

    df = load_cocip_csv()
    ef, times, _, _ = load_monthly_ef(data_dir, "LONG")
    basic = pd.Series(ef, index=pd.to_datetime(times).normalize())
    main_rows = {fl: case(df, fl) for fl in (410, 350)}
    days = sorted(set(main_rows[410].date) & set(main_rows[350].date))
    on_days = lambda r: r[r.date.isin(days)]
    basic_days = basic[pd.to_datetime(days)].mean()
    print(f"days with both FLs complete: {len(days)} of 365; extra SAF fuel cost "
          f"{extra_fuel / 1e6:.3f} M, non-contrail benefit {non_contrail / 1e6:.3f} M")
    print(f"basic data: mean EF per flight {basic_days:.3e} J, flights with EF != 0 "
          f"{100 * (basic != 0).mean():.1f} %")

    for fl in (410, 350):
        b = on_days(main_rows[fl])
        s = on_days(case(df, fl, "SAF"))
        m = b.ef_J.mean()
        f = s.ef_J.sum() / b.ef_J.sum()
        cost = m * n_flights * usd_per_J
        bc = ((1 - f) * cost + non_contrail) / extra_fuel
        print(f"\nFL{fl}: EF/flight {m:.3e} J (x{m / basic_days:.3f} of basic), EF/km "
              f"{b.ef_J.sum() / b.dist_km.sum() / 1e9:.2f} GJ/km, CO2-eq "
              f"{ef_to_co2eq_kg(m * n_flights) / 1e3:,.0f} t, cost {cost / 1e6:.2f} M, "
              f"SAF factor {f:.3f}, B/C {bc:.3f}")
        print(f"  flights: warming {100 * (b.ef_J > 0).mean():.1f} %, cooling "
              f"{100 * (b.ef_J < 0).mean():.1f} %, persistent {100 * (b.ef_J != 0).mean():.1f} %")
        top = np.sort(b.ef_J.to_numpy())[::-1]
        print(f"  top 5 % of flights carry {100 * top[:len(top) // 20].sum() / top.sum():.0f} % "
              f"of the EF")
        ci = bootstrap_days(rng, b, s)
        bo = b[b.direction == "back"].ef_J.mean() / b[b.direction == "out"].ef_J.mean()
        print(f"  bootstrap 90 %: annual mean x{ci['mean'][0]:.2f}-{ci['mean'][1]:.2f}, "
              f"SAF factor {ci['saf'][0]:.3f}-{ci['saf'][1]:.3f}, back/out {bo:.2f} "
              f"({ci['back_out'][0]:.2f}-{ci['back_out'][1]:.2f})")
        mon = b.assign(m=pd.to_datetime(b.date).dt.month).groupby("m").ef_J.mean()
        print(f"  season: Sep-Feb / Apr-Aug EF per flight "
              f"{mon[[9, 10, 11, 12, 1, 2]].mean() / mon[[4, 5, 6, 7, 8]].mean():.1f}")
        print(f"  waypoints: SAC {b.n_wp_sac.sum() / b.n_wp.sum():.2f}, persistent "
              f"{b.n_wp_persistent.sum() / b.n_wp.sum():.3f}, median RHi {b.rhi_median.median():.3f}")
        print(f"  corr. with basic (daily) r = "
              f"{np.corrcoef(basic[pd.to_datetime(days)], b.groupby('date').ef_J.mean().to_numpy())[0, 1]:.2f}")
        for label, change, sc in [("RHi_adj 0.90", {"humidity": "const0.90"}, None),
                                  ("RHi_adj 1.00", {"humidity": "const1.00"}, None),
                                  ("teoh2022", {"humidity": "teoh2022"}, "SAF"),
                                  ("teoh_lat", {"humidity": "teoh_lat"}, None),
                                  ("nvPM x2", {"nvpm_factor": 2.0}, None),
                                  ("ERA5 wind", {"wind": True}, "SAF")]:
            r = on_days(case(df, fl, **change))
            ratio = r.ef_J.sum() / b.ef_J.sum()
            f_case = f
            if sc:
                rs = on_days(case(df, fl, "SAF", **change))
                f_case = rs.ef_J.sum() / r.ef_J.sum()
            bc_case = ((1 - f_case) * cost * ratio + non_contrail) / extra_fuel
            print(f"  {label:13s} EF x{ratio:.2f}  SAF factor {f_case:.3f}  B/C {bc_case:.2f}"
                  + ("" if sc else " (main-case SAF factor)"))

    w = case(df, 410, wind=True)
    still = case(df, 410)
    both = w.merge(still, on=["date", "direction"], suffixes=("", "_still"))
    rt = both.groupby("date").fuel_kg.sum() / both.groupby("date").fuel_kg_still.sum() - 1
    print(f"\nwind, FL410 round-trip fuel: mean {100 * rt.mean():+.1f} %, "
          f"range {100 * rt.min():+.1f} .. {100 * rt.max():+.1f} %; flight time "
          f"{w.flight_time_h.min():.1f}-{w.flight_time_h.max():.1f} h")
    sample_days(non_contrail, extra_fuel, n_flights, usd_per_J)


def sample_days(non_contrail, extra_fuel, n_flights, usd_per_J):
    """CoCiP settings tested on 12 sample days (qaei/cocip_sample_days.py)."""
    path = ROOT / "advanced_data" / "cocip_sample_days.csv"
    if not path.exists():
        print("\n(no sample-day results yet: python -m qaei.cocip.cocip_sample_days)")
        return
    sd = pd.read_csv(path)
    main = load_cocip_csv()
    print(f"\nsample days ({sd.date.nunique()}): EF ratio to the year-run settings, SAF factor")
    for fl in (410, 350):
        base = sd[(sd.fl == fl) & (sd.variant == "base")]
        ref = select_case(main, "BAU", fl, **COCIP_MAIN)
        chk = base[base.scenario == "BAU"].merge(ref, on=["date", "direction"], suffixes=("", "_y"))
        dev = (chk.ef_J - chk.ef_J_y).abs().max() / max(chk.ef_J_y.abs().max(), 1.0)
        print(f"  FL{fl}: base vs year run, max |diff| / max EF = {dev:.1e}; base EF/flight "
              f"{base[base.scenario == 'BAU'].ef_J.mean():.2e} J (year {ref.ef_J.mean():.2e})")
        for v in ("base", "age20h", "no_alt_cap", "lu2025", "all"):
            x = sd[(sd.fl == fl) & (sd.variant == v)]
            eb, es = x[x.scenario == "BAU"].ef_J.sum(), x[x.scenario == "SAF"].ef_J.sum()
            rb = eb / base[base.scenario == "BAU"].ef_J.sum()
            print(f"    {v:10s} EF x{rb:.2f}  SAF factor {es / eb:.3f}  "
                  f"NaN-EF waypoints {x.n_ef_nan.sum()}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "QAEI input data 19.11." / "QAEI input data")
