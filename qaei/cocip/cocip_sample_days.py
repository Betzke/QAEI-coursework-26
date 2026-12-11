"""Set 3 - Advanced: CoCiP settings that the year run keeps fixed, tested on 12 sample days."""

import sys
import time as _time

import pandas as pd

from qaei import config
from qaei.cocip import T3_cocip as tc

DAYS = [f"2019-{m:02d}-15" for m in range(1, 13)]
AGE_BASE_H, AGE_LONG_H = tc.MAX_AGE_H, 20
VARIANTS = {
    "base": {},
    "age20h": {"max_age": pd.Timedelta(hours=AGE_LONG_H)},
    "no_alt_cap": {"max_altitude_m": None},
    "lu2025": {"unterstrasser_ice_survival_fraction": True},
    "all": {"max_age": pd.Timedelta(hours=AGE_LONG_H), "max_altitude_m": None,
            "unterstrasser_ice_survival_fraction": True},
}
OUT_CSV = tc.ROOT / "advanced_data" / "cocip_sample_days.csv"


def run_variant(flight, met, rad, extra):
    """CoCiP with the year-run settings plus `extra`; EF of contrails that leave the met domain is NaN
    in CoCiP and counted separately.
    """
    from pycontrails.models.cocip import Cocip
    params = {"process_emissions": False, "verbose_outputs": True,
              "humidity_scaling": tc.humidity_scaler(tc.HUMIDITY_MAIN),
              "max_age": pd.Timedelta(hours=AGE_BASE_H), **extra}
    df = Cocip(met=met, rad=rad, params=params).eval(source=flight).dataframe
    ef = df["ef"]
    return {"ef_J": float(ef.fillna(0).sum()), "n_wp_persistent": int((ef.fillna(0) != 0).sum()),
            "n_ef_nan": int(ef.isna().sum())}


def run_day(day):
    t0 = _time.time()
    met, rad = tc.load_met(day)
    t_met = _time.time() - t0
    rows = []
    for direction in ("out", "back"):
        for fl in (410, 350):
            for sc in ("BAU", "SAF"):
                flight, dist_km = tc.prep_pycontrails_input(
                    config.AIRLINE, config.SCENARIOS[sc], f"{day} {tc.DEPARTURE_UTC[direction]}",
                    fl * 100 * 0.3048, direction)
                for label, extra in VARIANTS.items():
                    rows.append({"date": day, "direction": direction, "fl": fl, "scenario": sc,
                                 "variant": label, **run_variant(flight, met, rad, extra)})
    new = pd.DataFrame(rows)
    import fcntl
    with open(OUT_CSV.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        new.to_csv(OUT_CSV, mode="a", header=not OUT_CSV.exists(), index=False)
    for f in tc.MET_CACHE.glob("*.nc"):
        f.unlink()
    b = new[(new.variant == "base") & (new.fl == 410) & (new.scenario == "BAU")]
    print(f"{day}: met {t_met:.0f} s, total {_time.time() - t0:.0f} s | FL410 BAU base EF "
          + " / ".join(f"{e:.2e}" for e in b.ef_J), flush=True)


def summary():
    """Markdown table: EF relative to the year-run settings (BAU, sum over the
    sample days) and SAF factor per variant.
    """
    sd = pd.read_csv(OUT_CSV)
    lines = [f"{sd.date.nunique()} days (15th of each month), BAU unless stated, EF summed over "
             "all sample flights:", "",
             "| FL | Variant | EF vs. year-run settings | SAF factor | flights with persistent contrail (BAU) |",
             "|---|---|---|---|---|"]
    for fl in (410, 350):
        base = sd[(sd.fl == fl) & (sd.variant == "base") & (sd.scenario == "BAU")].ef_J.sum()
        for v in VARIANTS:
            x = sd[(sd.fl == fl) & (sd.variant == v)]
            b, s_ = x[x.scenario == "BAU"], x[x.scenario == "SAF"]
            lines.append(f"| {fl} | {v} | ×{b.ef_J.sum() / base:.2f} | {s_.ef_J.sum() / b.ef_J.sum():.3f} | "
                         f"{(b.ef_J != 0).sum()} of {len(b)} |")
    return "\n".join(lines)


def main(args):
    tc.MAX_AGE_H = AGE_LONG_H
    tc.MET_AREA = [85, -160, 15, 80]
    days = DAYS
    part = "all"
    if args[:1] == ["--part"]:
        k, n = map(int, args[1].split("/"))
        days, part = DAYS[k - 1::n], f"part{k}"
    tc.MET_CACHE = tc.ROOT / "advanced_data" / "met_cache_sample" / part
    tc.MET_CACHE.mkdir(parents=True, exist_ok=True)
    tc._drop_broken_met()
    done = set(pd.read_csv(OUT_CSV).date) if OUT_CSV.exists() else set()
    for day in days:
        if day in done:
            continue
        for attempt in range(1, 4):
            try:
                run_day(day)
                break
            except KeyboardInterrupt:
                raise
            except Exception as err:
                print(f"{day}: attempt {attempt} failed: {type(err).__name__}: {err}", flush=True)
                tc._drop_broken_met()
                _time.sleep(60 * attempt)
        else:
            print(f"{day}: SKIPPED after 3 attempts", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--summary"]:
        print(summary())
    else:
        main(sys.argv[1:])
