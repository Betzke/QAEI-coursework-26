"""Set 1 - Emissions: fuel burn, NOx and nvPM for one year of cruise operations."""

import numpy as np


def dms_to_deg(d, m, s, hemisphere):
    """Convert 33°56'33"N style coordinates to signed decimal degrees."""
    deg = d + m / 60 + s / 3600
    if hemisphere.upper() in ("S", "W"):
        deg = -deg
    return deg


def isa(altitude_m):
    """ISA static temperature (K) and pressure (Pa) at a geopotential altitude."""
    from qaei import config
    T0, p0, lapse = 288.15, 101325.0, 0.0065
    R_air = config.R_UNIVERSAL / config.M_AIR
    h_trop = 11000.0
    T_trop = T0 - lapse * h_trop
    p_trop = p0 * (T_trop / T0) ** (config.G / (R_air * lapse))

    if altitude_m <= h_trop:
        T = T0 - lapse * altitude_m
        p = p0 * (T / T0) ** (config.G / (R_air * lapse))
    else:
        T = T_trop
        p = p_trop * np.exp(-config.G * (altitude_m - h_trop) / (R_air * T))
    return T, p


def cruise_mission(origin, destination, mach, altitude_m):
    """Slide 6: great-circle distance (m) and cruise time (s)."""
    from qaei import config
    lat1, lon1 = origin
    lat2, lon2 = destination
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dlam = np.radians(lon2 - lon1)

    angle = np.arccos(np.sin(phi1) * np.sin(phi2)
                      + np.cos(phi1) * np.cos(phi2) * np.cos(dlam))
    distance_m = config.R_EARTH_M * angle

    T, _ = isa(altitude_m)
    a = np.sqrt(config.GAMMA_AIR * config.R_UNIVERSAL * T / config.M_AIR)
    V = a * mach
    time_s = distance_m / V
    return distance_m, time_s


def eta_overall(tsfc, mach, altitude_m):
    """Overall engine efficiency from the measured cruise TSFC (replaces the "~0.3" of slide 7)."""
    from qaei import config
    T, _ = isa(altitude_m)
    V = mach * np.sqrt(config.GAMMA_AIR * config.R_UNIVERSAL * T / config.M_AIR)
    return V / (tsfc * config.LHV_J_PER_KG)


def cruise_fuel(L_over_D, distance_m, mass_final_kg):
    """Slide 7: Breguet range equation -> cruise fuel burn (kg)."""
    from qaei import config
    eta = eta_overall(config.TSFC_CRUISE_KG_PER_NS, config.TSFC_REF_MACH,
                      config.TSFC_REF_ALTITUDE_M)
    c = config.G / (L_over_D * config.LHV_J_PER_KG * eta)
    return mass_final_kg * (np.exp(c * distance_m) - 1)


def mass_end_of_cruise(airline):
    """Operating empty weight + payload + reserve fuel (slide 7)."""
    max_payload = airline["mass_per_pax_kg"] * airline["seats"]
    oew = airline["bow_kg"]
    payload = airline["load_factor"] * max_payload
    reserve = airline["reserve_fuel_frac"] * airline["fuel_capacity_kg"]
    return oew + payload + reserve, {"OEW": oew, "payload": payload, "reserve": reserve}


def _sl_fuel_flow(ff_h, mach, T, p):
    """BFFM2 box "In-flight to sea-level Fuel Flow correlation" (slides 9/11):"""
    theta, delta = T / 288.15, p / 101325.0
    return ff_h * theta ** 3.8 / delta * np.exp(0.2 * mach ** 2)


def _loglog_interp(x, xp, yp):
    """Linear interpolation in log-log space (xp need not be sorted)."""
    order = np.argsort(xp)
    lx, ly = np.log(np.asarray(xp)[order]), np.log(np.asarray(yp)[order])
    lxq = np.log(x)
    if lxq < lx[0]:
        slope = (ly[1] - ly[0]) / (lx[1] - lx[0])
        return np.exp(ly[0] + slope * (lxq - lx[0]))
    if lxq > lx[-1]:
        slope = (ly[-1] - ly[-2]) / (lx[-1] - lx[-2])
        return np.exp(ly[-1] + slope * (lxq - lx[-1]))
    return np.exp(np.interp(lxq, lx, ly))


def NOx_EI(ei_vec, ff_vec, mach, T, p, ff_cruise_per_engine, q=0.0):
    """Slides 9-11: BFFM2 cruise EI(NOx) in g/kg."""
    from qaei import config
    ff_lto = np.asarray(ff_vec) * np.asarray(config.BFFM2_INSTALLATION)
    ff_sl = _sl_fuel_flow(ff_cruise_per_engine, mach, T, p)
    ei_sl = _loglog_interp(ff_sl, ff_lto, ei_vec)

    theta, delta = T / 288.15, p / 101325.0
    H = -19.0 * (q - 0.0063)
    ei_alt = ei_sl * np.sqrt(delta ** 1.02 / theta ** 3.3) * np.exp(H)
    return ei_alt, {"ff_sl": ff_sl, "ei_sl": ei_sl}


def nvPM_EI(ei_mass_vec, ei_num_vec, ff_vec, mach, T, p, ff_cruise_per_engine):
    """Slides 12-13, basic: cruise nvPM EIs (mg/kg, #/kg)."""
    from qaei import config
    ff_lto = np.asarray(ff_vec) * np.asarray(config.BFFM2_INSTALLATION)
    ff_sl = _sl_fuel_flow(ff_cruise_per_engine, mach, T, p)
    ei_mass = _loglog_interp(ff_sl, ff_lto, ei_mass_vec)
    ei_num = _loglog_interp(ff_sl, ff_lto, ei_num_vec)
    return ei_mass, ei_num


def cruise_emissions(fuel_kg, time_s, airline, T, p, scenario):
    """Slide 14: cruise emissions for one flight. Calls NOx_EI and nvPM_EI, then applies the EIs (and
    the SAF factors) to the cruise fuel.
    """
    from qaei import config
    lto, mach = airline["lto"], airline["cruise_mach"]
    ff_engine = fuel_kg / time_s / airline["n_engines"]
    ei_nox, nox_dbg = NOx_EI(lto["ei_nox_g_kg"], lto["fuel_flow_kg_s"], mach, T, p, ff_engine,
                             q=config.CRUISE_HUMIDITY_Q)
    ei_mass, ei_num = nvPM_EI(lto["ei_nvpm_mass_mg_kg"], lto["ei_nvpm_num_kg"],
                              lto["fuel_flow_kg_s"], mach, T, p, ff_engine)
    ei_nox *= scenario["nox_factor"]
    ei_mass *= scenario["nvpm_factor"]
    ei_num *= scenario["nvpm_factor"]
    ei_so2 = config.S_TO_SO2_FRAC * scenario["fsc"] * config.M_SO2_OVER_S
    ei_so4 = config.S_TO_SO4_FRAC * scenario["fsc"] * config.M_SO4_OVER_S
    return {
        "CO2_kg": config.EI_CO2_KG_PER_KG * fuel_kg,
        "H2O_kg": config.EI_H2O_KG_PER_KG * fuel_kg,
        "SO2_kg": ei_so2 * fuel_kg,
        "SO4_kg": ei_so4 * fuel_kg,
        "NOx_kg": ei_nox * 1e-3 * fuel_kg,
        "nvPM_mass_kg": ei_mass * 1e-6 * fuel_kg,
        "nvPM_num": ei_num * fuel_kg,
        "EI": {"NOx": ei_nox, "nvPM_mass": ei_mass, "nvPM_num": ei_num,
               "ff_engine": ff_engine, "ff_sl": nox_dbg["ff_sl"]},
    }


def calc_LTO(ei_vec, fuel_flow_vec, times_s):
    """Slide 5: LTO total for ONE engine, summed over take-off, climb-out, approach and idle:  sum(ff_i
    * t_i * EI_i)   (unit: EI unit x kg fuel). With EI = 1 for every mode this is the LTO fuel burn
    in kg.
    """
    fuel = np.asarray(fuel_flow_vec) * np.asarray(times_s)
    return (fuel * np.asarray(ei_vec)).sum()


def LTO_fuel_emissions(airline, scenario):
    """Slide 14: one full LTO cycle for the whole aircraft. calc_LTO x4 = fuel, NOx, nvPM mass, nvPM
    number.
    """
    lto, n = airline["lto"], airline["n_engines"]
    ff, t = lto["fuel_flow_kg_s"], lto["times_s"]
    fuel = calc_LTO([1, 1, 1, 1], ff, t)
    nox_g = calc_LTO(lto["ei_nox_g_kg"], ff, t)
    mass_mg = calc_LTO(lto["ei_nvpm_mass_mg_kg"], ff, t)
    num = calc_LTO(lto["ei_nvpm_num_kg"], ff, t)
    return {
        "fuel_kg": n * fuel,
        "NOx_kg": n * nox_g * 1e-3 * scenario["nox_factor"],
        "nvPM_mass_kg": n * mass_mg * 1e-6 * scenario["nvpm_factor"],
        "nvPM_num": n * num * scenario["nvpm_factor"],
    }


def compute_emissions(airline, scenario):
    """Annual fuel burn and emissions for the airline (called by main.py). Follows slide 14 top to
    bottom.
    """
    from qaei import config
    org =(airline["origin"]["lat"], airline["origin"]["lon"])
    dst = (airline["destination"]["lat"], airline["destination"]["lon"])
    mach, alt = airline["cruise_mach"], airline["cruise_altitude_m"]

    lto = LTO_fuel_emissions(airline, scenario)
    distance_m, time_s = cruise_mission(org, dst, mach, alt)
    m_end, masses = mass_end_of_cruise(airline)
    fuel_flight = cruise_fuel(airline["L_over_D"], distance_m, m_end)
    if fuel_flight + masses["reserve"] > airline["fuel_capacity_kg"]:
        print(f"WARNING: trip + reserve fuel ({fuel_flight + masses['reserve']:.0f} kg) "
              f"exceeds tank capacity ({airline['fuel_capacity_kg']:.0f} kg)")
    if m_end + fuel_flight > airline["mtow_kg"]:
        print(f"WARNING: take-off mass ({m_end + fuel_flight:.0f} kg) exceeds MTOW "
              f"({airline['mtow_kg']:.0f} kg)")
    T, p = isa(alt)
    per_flight = cruise_emissions(fuel_flight, time_s, airline, T, p, scenario)
    ei = per_flight["EI"]

    n_flights = airline["flights_per_day"] * airline["days_per_year"]
    fuel_year = fuel_flight * n_flights
    annual = {k: v * n_flights for k, v in per_flight.items() if k != "EI"}

    numbers = {
        "LTO fuel per cycle (not in totals)": (lto["fuel_kg"], "kg"),
        "LTO NOx per cycle (not in totals)": (lto["NOx_kg"], "kg"),
        "LTO nvPM mass per cycle (not in totals)": (lto["nvPM_mass_kg"], "kg"),
        "LTO nvPM number per cycle (not in totals)": (lto["nvPM_num"], "#"),
        "Great-circle distance (one way)": (distance_m / 1e3, "km"),
        "Cruise time (one way)": (time_s / 3600, "h"),
        "Cruise altitude": (alt, "m"),
        "Mass at end of cruise": (m_end, "kg"),
        "Overall engine efficiency (from TSFC)": (
            eta_overall(config.TSFC_CRUISE_KG_PER_NS, config.TSFC_REF_MACH,
                        config.TSFC_REF_ALTITUDE_M), "-"),
        "Fuel burn per flight": (fuel_flight, "kg"),
        "Mean cruise fuel flow per engine": (ei["ff_engine"], "kg/s"),
        "Sea-level-equivalent fuel flow per engine": (ei["ff_sl"], "kg/s"),
        "Cruise EI(NOx)": (ei["NOx"], "g/kg"),
        "Cruise EI(nvPM mass)": (ei["nvPM_mass"], "mg/kg"),
        "Cruise EI(nvPM number)": (ei["nvPM_num"], "#/kg"),
        "Flights per year": (n_flights, "-"),
        "Annual fuel burn (cruise only)": (fuel_year, "kg"),
        "Annual CO2": (annual["CO2_kg"], "kg CO2"),
        "Annual NOx": (annual["NOx_kg"], "kg NOx (NO2 basis)"),
        "Annual nvPM mass": (annual["nvPM_mass_kg"], "kg"),
        "Annual nvPM number": (annual["nvPM_num"], "#"),
        "Fuel sulphur content": (scenario["fsc"] * 1e6, "ppm"),
        "Annual SO2 (not in GEOS-Chem response)": (annual["SO2_kg"], "kg"),
        "Annual SO4 (not in GEOS-Chem response)": (annual["SO4_kg"], "kg"),
    }
    return {"numbers": numbers, "fuel_kg": fuel_year, "co2_kg": annual["CO2_kg"],
            "nox_kg": annual["NOx_kg"]}
