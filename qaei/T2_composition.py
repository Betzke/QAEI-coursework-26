"""Set 2 - Composition: ozone and PM2.5 response to the airline's NOx (Tutorial 2)."""

from pathlib import Path
import numpy as np
import xarray as xr

from qaei import config


def calc_waypoints(start, end, N):
    """T2 slides 3-5: N evenly spaced (lat, lon) waypoints along the great circle from start to end,
    using great circle navigation (node / azimuth form).
    """
    phi1, lam1 = np.radians(start)
    phi2, lam2 = np.radians(end)
    dlam = lam2 - lam1

    alpha1 = np.arctan2(np.cos(phi2) * np.sin(dlam),
                        np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlam))
    sigma12 = np.arctan2(
        np.hypot(np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlam),
                 np.cos(phi2) * np.sin(dlam)),
        np.sin(phi1) * np.sin(phi2) + np.cos(phi1) * np.cos(phi2) * np.cos(dlam))

    alpha0 = np.arctan2(np.sin(alpha1) * np.cos(phi1),
                        np.hypot(np.cos(alpha1), np.sin(alpha1) * np.sin(phi1)))
    sigma01 = np.arctan2(np.tan(phi1), np.cos(alpha1))
    lam0 = lam1 - np.arctan2(np.sin(alpha0) * np.sin(sigma01), np.cos(sigma01))

    sigma = sigma01 + np.linspace(0, 1, N) * sigma12
    lats = np.arctan2(np.cos(alpha0) * np.sin(sigma),
                      np.hypot(np.cos(sigma), np.sin(alpha0) * np.sin(sigma)))
    lons = np.arctan2(np.sin(alpha0) * np.sin(sigma), np.cos(sigma)) + lam0
    lons = (lons + np.pi) % (2 * np.pi) - np.pi
    return np.degrees(lats), np.degrees(lons)


def grid_mission(start, end, fuel_kg, altitude_m, N=50000):
    """Spread fuel_kg evenly along the route and bin it onto the 3-D grid required by the spec: 1° x 1°
    x 100 m (slide 25: "3D emiss."), altitude 0 - 15.6 km.
    """
    lats, lons = calc_waypoints(start, end, N)
    alts = np.full(N, altitude_m)
    lat_edges = np.arange(-90, 91, 1.0)
    lon_edges = np.arange(-180, 181, 1.0)
    alt_edges = np.arange(0, 15600 + 1, 100.0)
    fuel_grid, _ = np.histogramdd((alts, lats, lons), bins=(alt_edges, lat_edges, lon_edges),
                                  weights=np.full(N, fuel_kg / N))
    R_km = config.R_EARTH_M / 1e3
    band = np.sin(np.radians(lat_edges[1:])) - np.sin(np.radians(lat_edges[:-1]))
    area_km2 = (R_km ** 2 * np.radians(1.0) * band)[:, None] * np.ones((1, 360))
    return lat_edges, lon_edges, alt_edges, fuel_grid, area_km2


def calc_area(lat, lon):
    """Area (m^2) of each cell of a regular lat-lon grid given cell centres."""
    dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    lat_n = np.radians(np.clip(lat + dlat / 2, -90, 90))
    lat_s = np.radians(np.clip(lat - dlat / 2, -90, 90))
    band = config.R_EARTH_M ** 2 * np.radians(dlon) * (np.sin(lat_n) - np.sin(lat_s))
    return band[:, None] * np.ones((1, len(lon)))


def calc_total_emission(emissions_file):
    """Slide 13: total NOx (kg/yr, NO2 basis) in the emissions file used for the GEOS-Chem run. File
    holds kg m^-2 s^-1 on [time, lev, lat, lon].
    """
    with xr.open_dataset(emissions_file) as ds:
        nox_2d = np.sum(ds["nox"].values[0, ...], axis=0)
        area = calc_area(ds["lat"].values, ds["lon"].values)
    return np.sum(nox_2d * area) * 365.25 * 24 * 3600


def run_ctm(data_dir, data_name, nox_kg):
    """'Run' the chemistry-transport model (slides 6, 11, 13, 14):"""
    nox_sim_kg = calc_total_emission(Path(data_dir) / "Emissions" / f"{data_name}.nc")

    gc = Path(data_dir) / "GC_Output"
    case = np.load(gc / f"{data_name.lower()}_data_v2.npz")
    base = np.load(gc / "base_data_v2.npz")
    with xr.open_dataset(gc / "Population_2015_c48.nc") as ds:
        pop = ds["pop"].values[0].astype(float)

    f = nox_kg / nox_sim_kg

    def delta(key):
        return (case[key].astype(float) - base[key].astype(float)) * f

    def o3_vmr(d):
        """Data hold O3 mass per cell -> volume mixing ratio (mol O3 / mol air)."""
        return (d["mean_global_O3"].astype(float) / d["mean_global_air_mass"].astype(float)
                * config.M_AIR / config.M_O3)

    return {
        "d_o3_vmr": (o3_vmr(case) - o3_vmr(base)) * f,
        "air_mass_kg": case["mean_global_air_mass"].astype(float),
        "d_sfc_o3_pptv": delta("mean_sfc_O3") * 1e12,
        "d_sfc_pm_ngm3": delta("mean_sfc_PM") * 1e3,
        "area_m2": case["cs_area"].astype(float),
        "population": pop,
        "nox_sim_kg": nox_sim_kg,
        "scale_factor": f,
    }


def calc_burden(vv, air, mol_mass):
    """Slide 9: burden (kg) = [sum_i chi_x(i) * m_air(i)] * M_x / M_air"""
    return np.sum(vv * air) * mol_mass / config.M_AIR


def calc_column(vv, air, area_m2):
    """Slide 10: column density per surface cell in molec/cm^2"""
    molec = np.sum(vv * air, axis=0) * config.N_AVOGADRO / config.M_AIR
    return molec / (area_m2 * 1e4)


def calc_exposure(conc, population):
    """Population-weighted mean: sum(P * dC) / sum(P)  (T2 slide 22)."""
    return (population * conc).sum() / population.sum()


def process_atmos(ctm, nox_kg):
    """Slide 25: turn the scaled model output into the Set 2 metrics."""
    vv, air, area = ctm["d_o3_vmr"], ctm["air_mass_kg"], ctm["area_m2"]

    d_burden_kg = calc_burden(vv, air, config.M_O3)
    ope = (d_burden_kg / config.M_O3) / (nox_kg / config.M_NO2)

    col_molec_cm2 = calc_column(vv, air, area)
    col_du = col_molec_cm2 * 1e4 / config.N_AVOGADRO / config.DU_MOL_PER_M2
    mean_du = np.sum(col_du * area) / np.sum(area)

    numbers = {
        "Global ozone burden change": (d_burden_kg / 1e9, "Tg"),
        "Ozone production efficiency (burden / annual NOx)": (ope, "mol O3 per (mol NOx/yr)"),
        "Area-mean ozone column change": (mean_du * 1e3, "mDU"),
        "Max ozone column change": (col_du.max() * 1e3, "mDU"),
        "Pop-weighted surface O3 change":
            (calc_exposure(ctm["d_sfc_o3_pptv"], ctm["population"]), "pptv"),
        "Pop-weighted surface PM2.5 change":
            (calc_exposure(ctm["d_sfc_pm_ngm3"], ctm["population"]), "ng m-3"),
    }
    return numbers, col_du * 1e3


def compute_composition(data_dir, airline, em):
    """Called by main.py. Follows slide 25 top to bottom."""
    org = (airline["origin"]["lat"], airline["origin"]["lon"])
    dst = (airline["destination"]["lat"], airline["destination"]["lon"])

    fuel_grid = grid_mission(org, dst, em["fuel_kg"], airline["cruise_altitude_m"])
    ctm = run_ctm(data_dir, airline["data_name"], em["nox_kg"])
    numbers = {"Simulated NOx in Emissions file": (ctm["nox_sim_kg"] / 1e6, "Gg/yr"),
               "NOx scaling factor (our NOx / simulated NOx)": (ctm["scale_factor"], "-")}
    atmos_numbers, d_col_mdu = process_atmos(ctm, em["nox_kg"])
    numbers |= atmos_numbers

    return {"numbers": numbers, "fuel_grid": fuel_grid, "d_col_mdu": d_col_mdu,
            "d_sfc_o3_pptv": ctm["d_sfc_o3_pptv"], "d_sfc_pm_ngm3": ctm["d_sfc_pm_ngm3"],
            "population": ctm["population"]}
