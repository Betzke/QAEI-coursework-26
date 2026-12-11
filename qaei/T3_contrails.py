"""Set 3 - Contrails: energy forcing and warming/cooling statistics (Tutorial 3)."""

from pathlib import Path
import numpy as np
import pandas as pd

from qaei import config


def load_monthly_ef(data_dir, data_name):
    """Concatenate the 12 monthly files -> (ef [J per flight], times, distance_km, waypoints)."""
    efs, times = [], []
    for month in range(1, 13):
        with np.load(Path(data_dir) / "QAEI_Contrails" / f"{data_name}_{month:02d}.npz",
                     allow_pickle=True) as d:
            efs.append(d["ef"])
            times.append(d["time"])
            distance_km = float(d["distance_in_km"])
            waypoints = d["waypoints"]
    return np.concatenate(efs), np.concatenate(times), distance_km, waypoints


def flight_fractions(ef):
    """Percentage of flights with net warming (EF>0), net cooling (EF<0) and no persistent contrail
    (EF==0).
    """
    n = ef.size
    return (100 * np.sum(ef > 0) / n, 100 * np.sum(ef < 0) / n, 100 * np.sum(ef == 0) / n)


def annual_energy_forcing(ef, distance_km_data, distance_km_ours, n_flights, ef_factor=1.0):
    """Annual EF (J): mean EF per km (spec, App. B) x our route length x flights per year."""
    ef_per_km = ef.mean() / distance_km_data
    return ef_per_km * distance_km_ours * n_flights * ef_factor, ef_per_km


def ef_to_co2eq_kg(ef_J):
    """Contrail GWP100 in kg CO2-eq (Teoh et al. 2020; T3/T4):"""
    return (ef_J * config.CONTRAIL_ERF_RF
            / (config.AGWP100_CO2 * config.A_EARTH_M2 * config.SECONDS_PER_YEAR))


def p_sat_liquid(T):
    """T3 slide 5 (WMO): saturation vapour pressure over liquid water (Pa), T in K."""
    return 611.2 * np.exp((17.62 * T - 4812.9) / (T - 30.03))


def p_sat_ice(T):
    """T3 slide 5 (WMO): saturation vapour pressure over ice (Pa), T in K."""
    return 611.2 * np.exp((22.46 * T - 6134.9) / (T - 0.53))


def mixing_line(p, eta, ei_h2o=None, Q=None):
    """T3 slide 6: gradient of the plume mixing line in Pa/K"""
    ei_h2o = config.EI_H2O_KG_PER_KG if ei_h2o is None else ei_h2o
    Q = config.LHV_J_PER_KG if Q is None else Q
    return ei_h2o * config.CP_AIR * p / (config.EPSILON_H2O_AIR * Q * (1 - eta))


def estimate_critical_temperature(G, p_h2o):
    """T3 slide 7 (Gierens 2021, valid for G <= 2 Pa/K): threshold temperature T_LC (K)."""
    L = np.log(G - 0.053)
    T_LM = 226.69 + 9.43 * L + 0.720 * L ** 2
    return T_LM - (p_sat_liquid(T_LM) - p_h2o) / G


def contrail_forms_persists(T, p, rhi, eta, ei_h2o=None, Q=None):
    """Step 1 (slides 6-8)."""
    p_h2o = rhi * p_sat_ice(T)
    G = mixing_line(p, eta, ei_h2o, Q)
    dT_sac = T - estimate_critical_temperature(G, p_h2o)
    return dT_sac, dT_sac < 0, rhi > 1.0


def activation_fraction(dT_sac):
    """T3 slide 9: fraction of emitted soot particles that become ice crystals."""
    dT_sac = np.asarray(dT_sac, dtype=float)
    return np.where(dT_sac < 0, 1 - 0.661 * np.exp(np.minimum(dT_sac, 0)), 0.0)


def initial_ice_number(fuel_flow_engine, V, n_engines, ei_nvpm_num, dT_sac):
    """T3 slide 11: ice crystals per metre of flight path after activation (before vortex losses),
    soot-rich regime ("if soot only"):
    """
    return fuel_flow_engine / V * n_engines * ei_nvpm_num * activation_fraction(dT_sac)


LU2025 = {"beta0": 0.42, "beta1": 1.31, "alpha0": -1.0,
          "alpha_desc": 0.49, "alpha_atm": 1.27, "alpha_emit": 0.42, "gamma": 0.16,
          "kappa": 3.5, "gamma_d_K_per_km": 9.8, "R_v": 461.5,
          "N0_ref": 3.38e12, "b_ref": 60.3,
          "x_s": 0.2, "eta1": 6.0, "eta2": 0.15}
N_BV_DEFAULT = 1.15e-2


def _esat_ice_mk(T):
    """Saturation vapour pressure over ice (Pa), Murphy & Koop (2005), as used in LU2025."""
    return np.exp(9.550426 - 5723.265 / T + 3.53068 * np.log(T) - 0.00728332 * T)


def _z_buffer(T, rho_emit, s_i):
    """LU2025 Eqs. 6-7: adiabatic descent (m) until a parcel with ice supersaturation s_i plus emitted
    vapour rho_emit (kg/m^3) is just ice-saturated (bisection, as in the SI). rho_emit = 0 -> z_atm;
    s_i = 0 -> z_emit.
    """
    k, R_v = LU2025["kappa"], LU2025["R_v"]
    rho_tot = (1 + s_i) * _esat_ice_mk(T) / (R_v * T ** k) + rho_emit / T ** (k - 1)
    lo, hi = 0.0, 50.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if _esat_ice_mk(T + mid) / (R_v * (T + mid) ** k) >= rho_tot:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2 / LU2025["gamma_d_K_per_km"] * 1000.0


def vortex_circulation(mass_kg, rho_air, V, wingspan):
    """Initial wake vortex circulation (m^2/s): lift = weight carried by two vortices separated by b0 =
    pi/4 * b (elliptic loading):  Gamma_0 = M g / (rho V b0).
    """
    return mass_kg * config.G / (rho_air * V * np.pi / 4 * wingspan)


def survival_fraction(T, rhi, N0, fuel_per_m, wingspan, Gamma0, N_bv=N_BV_DEFAULT,
                      ei_h2o=None):
    """T3 slide 10 / LU2025: fraction f_Ns of ice crystals surviving the vortex phase, and the contrail
    depth H (m) after it (input for the mature plume, slide 12).
    """
    p = LU2025
    ei_h2o = config.EI_H2O_KG_PER_KG if ei_h2o is None else ei_h2o
    b0 = np.pi / 4 * wingspan
    A_p = 2 * np.pi * (0.4 * b0 + 1.5) ** 2
    rho_emit = fuel_per_m * ei_h2o / A_p
    s_i = rhi - 1.0

    z_desc = np.sqrt(8 * Gamma0 / (np.pi * N_bv))
    z_atm = _z_buffer(T, 0.0, s_i)
    z_emit = _z_buffer(T, rho_emit, 0.0)

    b0_ref = np.pi / 4 * p["b_ref"]
    n_ref = p["N0_ref"] / (2 * np.pi * (0.4 * b0_ref + 1.5) ** 2)
    psi = n_ref / (N0 / A_p)
    z_delta = psi ** p["gamma"] * (p["alpha_atm"] * z_atm + p["alpha_emit"] * z_emit) \
        - p["alpha_desc"] * z_desc

    def a_hat(z):
        return max(0.0, p["beta0"] + p["beta1"] / np.pi * np.arctan(p["alpha0"] + z / 100.0))

    f_ns = min(1.0, a_hat(z_delta))
    f_h = min(1.0, a_hat(z_delta + (1 - psi ** p["gamma"]) *
                         (p["alpha_atm"] * z_atm + p["alpha_emit"] * z_emit)))
    if f_h < p["x_s"]:
        H = z_desc * p["eta1"] * f_h
    else:
        H = z_desc * (p["eta2"] * f_h + (p["eta1"] - p["eta2"]) * p["x_s"])
    return f_ns, H, {"z_desc": z_desc, "z_atm": z_atm, "z_emit": z_emit, "z_delta": z_delta}


def predict_contrail(T, p, rhi, eta, fuel_flow_engine, V, n_engines, ei_nvpm_num,
                     mass_kg, wingspan, N_bv=N_BV_DEFAULT):
    """T3 slide 11: given met and aircraft parameters, decide whether a contrail forms and persists,
    then return the surviving ice crystals per metre (or zero):
    """
    dT_sac, forms, persists = contrail_forms_persists(T, p, rhi, eta)
    info = {"dT_sac": float(dT_sac), "forms": bool(forms), "persists": bool(persists)}
    if not (forms and persists):
        return 0.0, info
    N0 = float(initial_ice_number(fuel_flow_engine, V, n_engines, ei_nvpm_num, dT_sac))
    fuel_per_m = fuel_flow_engine * n_engines / V
    rho_air = p / (config.R_UNIVERSAL / config.M_AIR * T)
    Gamma0 = vortex_circulation(mass_kg, rho_air, V, wingspan)
    f_ns, H, scales = survival_fraction(T, rhi, N0, fuel_per_m, wingspan, Gamma0, N_bv)
    info.update(N0=N0, f_a=float(activation_fraction(dT_sac)), Gamma0=Gamma0,
                f_ns=f_ns, depth_m=H, **scales)
    return N0 * f_ns, info


RHO_ICE = 917.0
R_DRY = config.R_UNIVERSAL / config.M_AIR
SHEAR_DEFAULT = 2e-3


def q_sat_ice(T, p):
    """Specific humidity at ice saturation (kg/kg), from p_sat_ice (slide 5)."""
    e = p_sat_ice(T)
    eps = config.EPSILON_H2O_AIR
    return eps * e / (p - (1 - eps) * e)


def settling_velocity(r, T, p):
    """Terminal fall speed (m/s) of a spherical ice crystal of radius r (m): Stokes drag with
    Cunningham slip correction (mean free path at cruise ~0.3 um).
    """
    mu = 1.458e-6 * T ** 1.5 / (T + 110.4)
    mfp = 6.6e-8 * (101325.0 / p) * (T / 293.15)
    kn = mfp / np.maximum(r, 1e-9)
    cunningham = 1 + kn * (1.257 + 0.4 * np.exp(-1.1 / kn))
    return 2 * RHO_ICE * config.G * r ** 2 / (9 * mu) * cunningham


D_V_DEFAULT = 1.0
N_LOSS_RATE_DEFAULT = 7e-6
MIN_N_ICE_PER_M3 = 1e3


def mature_contrail(N_ice, depth0, wingspan, emitted_h2o_per_m, met_at, lon0, lat0, z0,
                    t0=0.0, dt=60.0, max_age_h=12.0, D_v=D_V_DEFAULT,
                    n_loss_rate=N_LOSS_RATE_DEFAULT, sin_a=None, cos_a=None):
    """T3 slides 12-14: simple mature plume ("box") model, following the air."""
    def excess(lon, lat, z, t):
        a = {k: float(np.ravel(v)[0]) for k, v in met_at(lon, lat, z, t).items()}
        return (a["q"] - q_sat_ice(a["T"], a["p"])) * a["p"] / (R_DRY * a["T"]), a

    W, H, N = 0.63 * wingspan, depth0, N_ice
    lon, lat, z_top, t = lon0, lat0, z0, 0.0
    ex0, _ = excess(lon, lat, z0 - H / 2, t0)
    m = W * H * ex0 + emitted_h2o_per_m
    out = {"t_h": [], "ice_kg_per_m": [], "width_m": [], "depth_m": [], "r_um": [],
           "n_ice_per_m": [], "lon": [], "lat": [], "z_base_m": []}
    dead = m <= 0
    while not dead and t <= max_age_h * 3600:
        r = (3 * (m / N) / (4 * np.pi * RHO_ICE)) ** (1 / 3)
        z_base, z_mid = z_top - H, z_top - H / 2
        for k, v in zip(out, (t / 3600, m, W, H, r * 1e6, N, lon, lat, z_base)):
            out[k].append(v)

        zs = np.array([z_base, z_mid, z_mid - 100.0, z_mid + 100.0])
        a = met_at(np.full(4, lon), np.full(4, lat), zs, np.full(4, t0 + t))
        Vs = settling_velocity(r, a["T"][0], a["p"][0])
        du_dz = (a["u"][3] - a["u"][2]) / 200.0
        dv_dz = (a["v"][3] - a["v"][2]) / 200.0
        if sin_a is None:
            s = np.hypot(du_dz, dv_dz)
        else:
            s = abs(-du_dz * sin_a + dv_dz * cos_a)
        s = s if s > 0 else SHEAR_DEFAULT

        dz = Vs * dt
        ex_b, _ = excess(lon, lat, z_base - dz / 2, t0 + t)
        m += W * ex_b * dz
        dH_diff = np.sqrt(H ** 2 + 16 * D_v * dt) - H
        dW = s * H * dt
        ex_m, _ = excess(lon, lat, z_mid, t0 + t)
        m += (H * dW + W * dH_diff) * ex_m
        H += dz + dH_diff
        W += dW
        dN = n_loss_rate * N * dt
        m -= m / N * dN
        N -= dN

        lat_r = np.radians(lat)
        lon += np.degrees(a["u"][1] * dt / (config.R_EARTH_M * np.cos(lat_r)))
        lat += np.degrees(a["v"][1] * dt / config.R_EARTH_M)
        t += dt
        dead = m <= 0 or N / (W * H) < MIN_N_ICE_PER_M3
    out = {k: np.array(v) for k, v in out.items()}
    out["lifetime_h"] = t / 3600 if dead else np.nan
    return out


def compute_contrails(data_dir, airline, scenario, em):
    """Called by main.py."""
    ef, times, dist_data, _ = load_monthly_ef(data_dir, airline["data_name"])
    warm, cool, none = flight_fractions(ef)
    n_flights = airline["flights_per_day"] * airline["days_per_year"]
    dist_ours = em["numbers"]["Great-circle distance (one way)"][0]
    ef_factor = config.SAF_CONTRAIL_EF_FACTOR if scenario["name"] == "SAF" else 1.0

    ef_year, ef_per_km = annual_energy_forcing(ef, dist_data, dist_ours, n_flights, ef_factor)
    co2eq_kg = ef_to_co2eq_kg(ef_year)

    numbers = {
        "Mean contrail EF per flight-km": (ef_per_km * ef_factor / 1e9, "GJ/km"),
        "Contrail EF factor vs BAU (assumed)": (ef_factor, "-"),
        "Annual contrail energy forcing": (ef_year, "J"),
        "Flights with net warming contrail": (warm, "%"),
        "Flights with net cooling contrail": (cool, "%"),
        "Flights with no persistent contrail": (none, "%"),
    }
    return {"numbers": numbers, "ef_annual_J": ef_year, "co2eq_kg": co2eq_kg,
            "ef_daily": ef, "times": times}


COCIP_CSV = Path(__file__).resolve().parent.parent / "advanced_data" / "cocip_2019_daily.csv"

COCIP_MAIN = {"humidity": "const0.97", "wind": False, "nvpm_factor": 1.0}
COCIP_SENS = {
    "FL350": {"fl": 350},
    "ERA5 wind along track": {"wind": True},
    "FL350 + ERA5 wind": {"fl": 350, "wind": True},
    "RHi scaling 0.90": {"humidity": "const0.90"},
    "RHi scaling 1.00": {"humidity": "const1.00"},
    "Teoh 2022 humidity": {"humidity": "teoh2022"},
    "FL350 + Teoh 2022 humidity": {"fl": 350, "humidity": "teoh2022"},
    "Teoh lat.-corrected humidity": {"humidity": "teoh_lat"},
    "FL350 + Teoh lat.-corrected": {"fl": 350, "humidity": "teoh_lat"},
    "nvPM x2": {"nvpm_factor": 2.0},
    "FL350 + nvPM x2": {"fl": 350, "nvpm_factor": 2.0},
}


def load_cocip_csv(path=COCIP_CSV):
    """Daily CoCiP results (one row per date/direction/FL/scenario/case)."""
    df = pd.read_csv(path)
    df["wind"] = df["wind"].astype(str).str.lower() == "true"
    df["nvpm_factor"] = df["nvpm_factor"].astype(float)
    return df


def select_case(df, scenario_name, fl, humidity, wind, nvpm_factor):
    """Rows of one case, keeping only dates where BOTH legs (out and back) exist."""
    sel = df[(df["scenario"] == scenario_name) & (df["fl"] == fl) & (df["humidity"] == humidity)
             & (df["wind"] == wind) & np.isclose(df["nvpm_factor"], nvpm_factor)]
    sel = sel.drop_duplicates(["date", "direction"], keep="last")
    complete = sel.groupby("date")["direction"].nunique() == 2
    return sel[sel["date"].isin(complete[complete].index)].sort_values(["date", "direction"])


def cocip_annual(rows, distance_km_ours, n_flights):
    """Annual EF (J) = mean EF per flight-km over all CoCiP flights x route length x flights/yr. Same
    scaling as the basic method, but out AND back legs are both simulated.
    """
    ef_per_km = np.mean(rows["ef_J"] / rows["dist_km"])
    return ef_per_km * distance_km_ours * n_flights, ef_per_km


def compute_contrails_advanced(data_dir, airline, scenario, em):
    """Called by main.py for the Advanced method. Falls back to the basic method (with a warning) if
    the CoCiP CSV is missing or has no complete day for this case.
    """
    fl = int(round(airline["cruise_altitude_m"] / 0.3048 / 100))
    name = scenario["name"]
    df = load_cocip_csv() if COCIP_CSV.exists() else None
    main = None if df is None else select_case(df, name, fl, **COCIP_MAIN)
    if main is None or main.empty:
        print(f"WARNING: no CoCiP results in {COCIP_CSV} for {name} FL{fl} - Advanced contrails "
              "falls back to the basic method. Create them with:  python -m qaei.cocip.T3_cocip")
        return compute_contrails(data_dir, airline, scenario, em)

    n_flights = airline["flights_per_day"] * airline["days_per_year"]
    dist_ours = em["numbers"]["Great-circle distance (one way)"][0]
    n_days = main["date"].nunique()
    if n_days < 365:
        print(f"NOTE: CoCiP results for {n_days} of 365 days of 2019 - annual values are "
              f"extrapolated from these days ({name}).")

    ef_year, ef_per_km = cocip_annual(main, dist_ours, n_flights)
    warm, cool, none = flight_fractions(main["ef_J"].to_numpy())
    numbers = {
        "CoCiP days of 2019 used (out + back each)": (n_days, "days"),
        "Mean contrail EF per flight-km": (ef_per_km / 1e9, "GJ/km"),
        "Annual contrail energy forcing": (ef_year, "J"),
        "Flights with net warming contrail": (warm, "%"),
        "Flights with net cooling contrail": (cool, "%"),
        "Flights with no persistent contrail": (none, "%"),
    }
    for leg in ("out", "back"):
        r = main[main["direction"] == leg]
        numbers[f"Mean contrail EF per flight ({leg})"] = (r["ef_J"].mean(), "J")

    if name == "SAF":
        for f in sorted({fl, 350}, reverse=True):
            saf, bau = (select_case(df, sc, f, **COCIP_MAIN) for sc in ("SAF", "BAU"))
            both = saf.merge(bau, on=["date", "direction"], suffixes=("", "_bau"))
            tot_bau = both["ef_J_bau"].sum()
            ratio = both["ef_J"].sum() / tot_bau if tot_bau != 0 else np.nan
            numbers[f"SAF/BAU contrail EF ratio, CoCiP (FL{f})"] = (ratio, "-")

    for label, change in COCIP_SENS.items():
        case = {"fl": fl, **COCIP_MAIN, **change}
        rows = select_case(df, name, **case)
        if rows.empty:
            continue
        ef_s, _ = cocip_annual(rows, dist_ours, n_flights)
        numbers[f"Sens. contrails {label}"] = (ef_to_co2eq_kg(ef_s) / 1e3, "tCO2 eq")

    alt = select_case(df, name, 350, **COCIP_MAIN)
    co2eq_fl350 = ef_to_co2eq_kg(cocip_annual(alt, dist_ours, n_flights)[0]) if len(alt) else np.nan

    return {"numbers": numbers, "ef_annual_J": ef_year, "co2eq_kg": ef_to_co2eq_kg(ef_year),
            "co2eq_kg_fl350": co2eq_fl350,
            "ef_daily": main["ef_J"].to_numpy(), "times": main["date"].to_numpy()}
