"""Set 3 - Advanced: pyContrails/CoCiP on our own flights (T3 slides 15-17)."""

import sys
import time as _time
from pathlib import Path

import numpy as np
import pandas as pd

from qaei import config, T1_emissions, T2_composition

MET_AREA = [85, -160, 15, 60]
PRESSURE_LEVELS = [400, 350, 300, 250, 225, 200, 175, 150]
DEPARTURE_UTC = {"out": "09:00", "back": "21:00"}
MAX_AGE_H = 10
MAX_FLIGHT_H = 15
WIND_CASES = [False, True]
FLIGHT_LEVELS_FT = [41000, 35000]
RHI_ADJ_MAIN = 0.97
HUMIDITY_MAIN = "const0.97"
HUMIDITY_SENS = ["const0.90", "const1.00"]
HUMIDITY_ALT = {"teoh2022": ("BAU", "SAF"), "teoh_lat": ("BAU",)}
NVPM_FACTOR_SENS = 2.0

ROOT = Path(__file__).resolve().parents[2]
OUT_CSV = ROOT / "advanced_data" / "cocip_2019_daily.csv"
MET_CACHE = ROOT / "advanced_data" / "met_cache"


def _era5_regional():
    """ERA5 class that adds 'area' to every CDS request (pycontrails has no area option)."""
    from pycontrails.datalib.ecmwf import ERA5

    class ERA5Regional(ERA5):
        def _set_cds(self):
            super()._set_cds()
            retrieve = self.cds.retrieve

            def retrieve_area(name, request, target=None):
                return retrieve(name, {**request, "area": MET_AREA}, target)
            self.cds.retrieve = retrieve_area
    return ERA5Regional


def _track_geometry(org, dst, n_dense=20001):
    """Dense great-circle track: position and unit direction (east, north) vs. fraction of distance
    flown. Used to march the aircraft along the route with variable ground speed.
    """
    lat, lon = T2_composition.calc_waypoints(org, dst, n_dense)
    lon = np.degrees(np.unwrap(np.radians(lon)))
    frac = np.linspace(0.0, 1.0, n_dense)
    dx = np.gradient(lon) * np.cos(np.radians(lat))
    dy = np.gradient(lat)
    norm = np.hypot(dx, dy)
    return frac, lat, lon, dx / norm, dy / norm


def prep_pycontrails_input(airline, scenario, departure, altitude_m, direction="out", met=None):
    """T3 slide 16: flight data structure from our T1 results, one waypoint per minute."""
    from pycontrails import Flight

    em = T1_emissions.compute_emissions(airline, scenario)
    n = em["numbers"]
    dist_m = n["Great-circle distance (one way)"][0] * 1e3
    m_end = n["Mass at end of cruise"][0]
    eta = n["Overall engine efficiency (from TSFC)"][0]
    T_cruise, _ = T1_emissions.isa(airline["cruise_altitude_m"])
    V = airline["cruise_mach"] * np.sqrt(config.GAMMA_AIR * config.R_UNIVERSAL * T_cruise
                                        / config.M_AIR)

    org = (airline["origin"]["lat"], airline["origin"]["lon"])
    dst = (airline["destination"]["lat"], airline["destination"]["lon"])
    if direction == "back":
        org, dst = dst, org
    frac_d, lat_d, lon_d, ex_d, ey_d = _track_geometry(org, dst)
    met_at = met_interpolator(met) if met is not None else None
    t_dep = pd.Timestamp(departure).timestamp()

    dt = 60.0
    t, s_flown = 0.0, 0.0
    ts, lats, lons, gss = [], [], [], []
    while True:
        f = s_flown / dist_m
        la, lo = np.interp(f, frac_d, lat_d), np.interp(f, frac_d, lon_d)
        if met_at is None:
            gs = V
        else:
            ex, ey = np.interp(f, frac_d, ex_d), np.interp(f, frac_d, ey_d)
            w = met_at(lo, la, altitude_m, t_dep + t)
            u, v = float(w["u"][0]), float(w["v"][0])
            w_along, w_cross = u * ex + v * ey, -u * ey + v * ex
            gs = np.sqrt(V ** 2 - w_cross ** 2) + w_along
        ts.append(t); lats.append(la); lons.append(lo); gss.append(gs)
        if s_flown + gs * dt >= dist_m:
            t += (dist_m - s_flown) / gs
            ts.append(t); lats.append(dst[0]); lons.append(lon_d[-1]); gss.append(gs)
            break
        s_flown += gs * dt
        t += dt
    t_s = np.array(ts)
    t_flight = t_s[-1]

    c = config.G / (airline["L_over_D"] * config.LHV_J_PER_KG * eta)
    mass = m_end * np.exp(c * V * (t_flight - t_s))
    lon_out = (np.array(lons) + 180.0) % 360.0 - 180.0

    data = pd.DataFrame({
        "longitude": lon_out, "latitude": lats, "altitude": np.full(len(t_s), altitude_m),
        "time": pd.Timestamp(departure) + pd.to_timedelta(t_s, unit="s"),
        "true_airspeed": V, "mach_number": airline["cruise_mach"],
        "aircraft_mass": mass, "fuel_flow": c * V * mass,
        "engine_efficiency": eta, "nvpm_ei_n": n["Cruise EI(nvPM number)"][0],
    })
    attrs = {"flight_id": f"{direction}-{pd.Timestamp(departure):%Y%m%d-%H%M}",
             "aircraft_type": "GLF6", "wingspan": airline["wingspan_m"],
             "flight_time_h": t_flight / 3600, "fuel_kg": mass[0] - m_end,
             "mean_gs_ms": dist_m / t_flight}
    return Flight(data=data, attrs=attrs), dist_m / 1e3


def load_met(day):
    """ERA5 met + rad from the outbound departure (09:00 UTC) until the return flight (21:00 UTC) has
    landed + MAX_AGE_H, i.e. day 09:00 -> next day 22:00 (cached per hour). Consecutive days overlap
    by 13 h; those hours are reused from the cache, so the download per day stays ~24 h of data.
    """
    from pycontrails.core import cache
    from pycontrails.models.cocip import Cocip

    ERA5Regional = _era5_regional()
    start = pd.Timestamp(f"{day} {DEPARTURE_UTC['out']}")
    end = pd.Timestamp(f"{day} {DEPARTURE_UTC['back']}") + pd.Timedelta(hours=MAX_FLIGHT_H
                                                                         + MAX_AGE_H)
    time_bounds = (start, end)
    cs = cache.DiskCacheStore(cache_dir=str(MET_CACHE), allow_clear=True)
    met = ERA5Regional(time=time_bounds, variables=Cocip.met_variables,
                       pressure_levels=PRESSURE_LEVELS, cachestore=cs).open_metdataset()
    rad = ERA5Regional(time=time_bounds, variables=Cocip.rad_variables,
                       cachestore=cs).open_metdataset()
    return met, rad


def met_interpolator(met, rhi_adj=RHI_ADJ_MAIN):
    """met_at(lon, lat, z, t) for T3_contrails.mature_contrail from a pycontrails MetDataset."""
    from scipy.interpolate import RegularGridInterpolator
    from pycontrails.physics import units

    ds = met.data
    lon, lat = ds["longitude"].values, ds["latitude"].values
    lev = ds["level"].values.astype(float)
    tt = ds["time"].values.astype("datetime64[s]").astype(float)
    grid = (lon, lat, lev, tt)
    f = {k: RegularGridInterpolator(grid, ds[v].transpose("longitude", "latitude", "level",
                                                         "time").values,
                                    bounds_error=False,
                                    fill_value=None)
         for k, v in [("T", "air_temperature"), ("q", "specific_humidity"),
                      ("u", "eastward_wind"), ("v", "northward_wind")]}

    def met_at(lon_, lat_, z, t):
        lon_, lat_, z, t = (np.ravel(x).astype(float) for x in
                            np.broadcast_arrays(lon_, lat_, z, t))
        p_hpa = np.ravel(units.m_to_pl(z))
        pts = np.column_stack([lon_, lat_, p_hpa, t])
        out = {k: fi(pts) for k, fi in f.items()}
        out["q"] = out["q"] / rhi_adj
        out["p"] = p_hpa * 100.0
        return out
    return met_at


def humidity_scaler(label):
    """pycontrails humidity scaling object for a label (see HUMIDITY_* above)."""
    from pycontrails.models import humidity_scaling as hs
    if label.startswith("const"):
        return hs.ConstantHumidityScaling(rhi_adj=float(label[5:]))
    if label == "teoh2022":
        return hs.ExponentialBoostHumidityScaling()
    if label == "teoh_lat":
        return hs.ExponentialBoostLatitudeCorrectionHumidityScaling()
    raise ValueError(label)


def run_cocip(flight, met, rad, humidity=HUMIDITY_MAIN):
    """Run CoCiP (notebook settings) and return summary numbers for one flight."""
    from pycontrails.models.cocip import Cocip

    params = {"process_emissions": False, "verbose_outputs": True,
              "humidity_scaling": humidity_scaler(humidity),
              "max_age": pd.Timedelta(hours=MAX_AGE_H)}
    df = Cocip(met=met, rad=rad, params=params).eval(source=flight).dataframe
    ef = df["ef"].fillna(0).to_numpy()
    return {"ef_J": ef.sum(), "n_wp": len(df), "n_wp_sac": int((df["sac"] > 0.5).sum()),
            "n_wp_persistent": int((ef != 0).sum()),
            "rhi_median": float(df["rhi"].median()), "T_median": float(df["air_temperature"].median())}


def _delete_old_met(day):
    """Keep the disk small: after 'day' is done, remove cached met hours the next day does not need
    (before next day 09:00 UTC). The overlap is kept and reused.
    """
    cutoff = pd.Timestamp(f"{day} {DEPARTURE_UTC['out']}") + pd.Timedelta(days=1)
    for f in MET_CACHE.glob("*-era5*.nc"):
        if pd.to_datetime(f.name[:11], format="%Y%m%d-%H") < cutoff:
            f.unlink()


def _drop_broken_met():
    """Delete cached met files that cannot be opened (e.g. download cut off by a kill)."""
    import xarray as xr
    for f in MET_CACHE.glob("*.nc"):
        try:
            xr.open_dataset(f).close()
        except Exception:
            print(f"removing broken met file {f.name}", flush=True)
            f.unlink()


KEY_COLS = ["date", "direction", "fl", "scenario", "humidity", "wind", "nvpm_factor"]


def _read_done():
    """Keys of rows already in the CSV. Rows from before the sensitivity columns existed are migrated
    in place (humidity = const<rhi_adj>, nvpm_factor = 1).
    """
    if not OUT_CSV.exists():
        return set()
    old = pd.read_csv(OUT_CSV)
    if "humidity" not in old:
        old.insert(4, "humidity", [f"const{r:.2f}" for r in old["rhi_adj"]])
        old.insert(7, "nvpm_factor", 1.0)
        old.to_csv(OUT_CSV, index=False)
    return set(map(tuple, old[KEY_COLS].astype(str).to_numpy().tolist()))


def day_cases():
    """All (direction, FL, scenario, humidity, wind, nvpm_factor) cases run for one day."""
    dirs, fls = ("out", "back"), FLIGHT_LEVELS_FT
    cases = [(d, fl, sc, HUMIDITY_MAIN, w, 1.0) for d in dirs for fl in fls
             for sc in ("BAU", "SAF") for w in WIND_CASES]
    cases += [(d, fl, "BAU", h, False, 1.0) for d in dirs for fl in fls
              for h in HUMIDITY_SENS]
    cases += [(d, fl, sc, h, False, 1.0) for h, scs in HUMIDITY_ALT.items()
              for d in dirs for fl in fls for sc in scs]
    cases += [(d, fl, "BAU", HUMIDITY_MAIN, False, NVPM_FACTOR_SENS)
              for d in dirs for fl in fls]
    return cases


def run_year(days):
    """Loop over days; append one CSV row per case (see day_cases). Resumable: each day is appended to
    the CSV when done; rows already there are skipped.
    """
    OUT_CSV.parent.mkdir(exist_ok=True)
    done = _read_done()
    airline = config.AIRLINE
    _drop_broken_met()

    for day in days:
        day = pd.Timestamp(day).strftime("%Y-%m-%d")
        cases = [c for c in day_cases()
                 if tuple(map(str, (day, c[0], c[1] // 100, c[2], c[3], c[4], c[5]))) not in done]
        if not cases:
            continue

        for attempt in range(1, 4):
            try:
                _run_day(day, cases, airline)
                break
            except KeyboardInterrupt:
                raise
            except Exception as err:
                print(f"{day}: attempt {attempt} failed: {type(err).__name__}: {err}", flush=True)
                _drop_broken_met()
                _time.sleep(60 * attempt)
        else:
            print(f"{day}: SKIPPED after 3 attempts - rerun the command later to fill it",
                  flush=True)


def _run_day(day, cases, airline):
    """All cases of one day; the CSV is only written once the whole day succeeded."""
    t0 = _time.time()
    met, rad = load_met(day)
    t_met = _time.time() - t0
    rows = []
    for direction, fl_ft, sc_name, humidity, wind, nvpm_f in cases:
        t1 = _time.time()
        flight, dist_km = prep_pycontrails_input(
            airline, config.SCENARIOS[sc_name], f"{day} {DEPARTURE_UTC[direction]}",
            fl_ft * 0.3048, direction, met=met if wind else None)
        if nvpm_f != 1.0:
            flight["nvpm_ei_n"] = flight["nvpm_ei_n"] * nvpm_f
        res = run_cocip(flight, met, rad, humidity)
        rows.append({"date": day, "direction": direction, "fl": fl_ft // 100,
                     "scenario": sc_name, "humidity": humidity,
                     "rhi_adj": float(humidity[5:]) if humidity.startswith("const")
                     else np.nan,
                     "wind": wind, "nvpm_factor": nvpm_f,
                     "dep_utc": DEPARTURE_UTC[direction], "dist_km": dist_km,
                     "flight_time_h": flight.attrs["flight_time_h"],
                     "fuel_kg": flight.attrs["fuel_kg"], **res,
                     "t_cocip_s": round(_time.time() - t1, 1)})
    new = pd.DataFrame(rows)
    import fcntl
    with open(OUT_CSV.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if OUT_CSV.exists():
            new = new[pd.read_csv(OUT_CSV, nrows=0).columns]
        new.to_csv(OUT_CSV, mode="a", header=not OUT_CSV.exists(), index=False)
    _delete_old_met(day)
    main = [r for r in rows if r["fl"] == 410 and r["scenario"] == "BAU"
            and r["humidity"] == HUMIDITY_MAIN and r["wind"] and r["nvpm_factor"] == 1.0]
    print(f"{day}: met {t_met:.0f} s, cocip {sum(r['t_cocip_s'] for r in rows):.0f} s "
          f"({len(rows)} runs) | FL410 BAU wind, out/back: "
          + " / ".join(f"{r['flight_time_h']:.2f} h, EF {r['ef_J']:.2e} J" for r in main),
          flush=True)


def status(width=40):
    """Progress of the year run: complete days in the CSV, speed and ETA from the log."""
    import re
    n_cases = len(day_cases())
    df = pd.read_csv(OUT_CSV) if OUT_CSV.exists() else pd.DataFrame(columns=["date"])
    per_day = df[df["date"].str.startswith("2019")].groupby("date").size()
    done = int((per_day >= n_cases).sum())
    bar = "#" * round(width * done / 365) + "-" * (width - round(width * done / 365))
    print(f"[{bar}] {done}/365 days ({100 * done / 365:.1f} %)")
    import subprocess
    n_run = len(subprocess.run(["pgrep", "-f", r"^[^ ]*python[^ ]* (-u )?-m qaei\.cocip\.T3_cocip( --part [0-9/]+)?$"],
                               capture_output=True).stdout.split())
    logs = sorted((ROOT / "advanced_data").glob("cocip_2019*.log"))
    if logs:
        text = "\n".join(l.read_text(errors="ignore") for l in logs)
        secs = [float(a) + float(b) for a, b in
                re.findall(r"^2019-\S+: met (\d+) s, cocip (\d+) s", text, re.M)]
        if secs:
            avg = np.mean(secs[-10:])
            eta = pd.Timedelta(seconds=avg * (365 - done) / max(1, n_run))
            print(f"last {min(len(secs), 10)} days: {avg / 60:.1f} min/day per worker -> ETA "
                  f"{eta.days} d {eta.seconds // 3600} h "
                  f"(~{(pd.Timestamp.now() + eta):%a %d %b %H:%M})")
        for l in logs:
            last = [x for x in l.read_text(errors="ignore").splitlines() if x.strip()][-1:]
            print(f"{l.name}: {(last or ['(empty)'])[0][-110:]}")
        bad = re.findall(r"^(2019-\S+): SKIPPED", text, re.M)
        if bad:
            print("skipped (rerun to fill):", ", ".join(bad))
    print(f"workers running: {n_run}")


def _remaining_days():
    """Days of 2019 that do not yet have all cases in the CSV."""
    n_cases = len(day_cases())
    per_day = (pd.read_csv(OUT_CSV).groupby("date").size() if OUT_CSV.exists()
               else pd.Series(dtype=int))
    days = pd.date_range("2019-01-01", "2019-12-31", freq="D").strftime("%Y-%m-%d")
    return [d for d in days if per_day.get(d, 0) < n_cases]


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--status"]:
        status()
        sys.exit()
    if args[:1] == ["--part"]:
        k, n = map(int, args[1].split("/"))
        todo = _remaining_days()
        size = -(-len(todo) // n)
        days = todo[(k - 1) * size: k * size]
        MET_CACHE = MET_CACHE / f"part{k}"
        MET_CACHE.mkdir(parents=True, exist_ok=True)
        print(f"part {k}/{n}: {len(days)} days {days[0] if days else '-'} .. "
              f"{days[-1] if days else '-'}", flush=True)
    elif args:
        days = pd.to_datetime(args)
    else:
        days = pd.date_range("2019-01-01", "2019-12-31", freq="D")
    run_year(days)
