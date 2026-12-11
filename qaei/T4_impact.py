"""Set 4 - Impact: climate (tCO2-eq), mortality and monetary value (Tutorial 4)."""

import numpy as np

from qaei import config


def _morts(d_conc, population, beta, baseline_rate):
    """dMort = sum over cells  P_i * y0 * (exp(beta * dC_i) - 1)   (T4 slide 6)."""
    return np.sum(population * baseline_rate * (np.exp(beta * d_conc) - 1))


def pm25_to_morts(d_pm_ngm3, population):
    """PM2.5: beta = ln(1.01) per ug/m3, adults 30+, all-cause mortality 0.7 %/yr."""
    beta = np.log(config.PM_RR_PER_UGM3)
    return _morts(d_pm_ngm3 * 1e-3, population * config.FRAC_POP_30PLUS,
                  beta, config.PM_BASELINE_MORT)


def o3_to_morts(d_o3_pptv, population):
    """Ozone: beta = ln(1.14)/10 per ppbv, respiratory mortality 490 per million (30+)."""
    beta = np.log(config.O3_RR_PER_10PPB) / 10.0
    return _morts(d_o3_pptv * 1e-3, population * config.FRAC_POP_30PLUS,
                  beta, config.O3_BASELINE_MORT)


def health_impact(comp):
    """Premature deaths per year from surface ozone and PM2.5 changes."""
    pop = comp["population"]
    return {"Ozone": o3_to_morts(comp["d_sfc_o3_pptv"], pop),
            "PM2.5": pm25_to_morts(comp["d_sfc_pm_ngm3"], pop)}


def aggregate_co2e(co2_kg, nox_kg, contrail_co2eq_kg):
    """GWP100-based CO2-eq in tonnes for each climate forcer."""
    return {"CO2": co2_kg / 1e3,
            "NOx": nox_kg * config.GWP100_NOX / 1e3,
            "Contrails": contrail_co2eq_kg / 1e3}


def calc_us_vsl():
    """VSL_2024 = VSL_2006 x (GDP_pc ratio)^elasticity x deflator ratio  (T4: ~$17.1 M; $17.0 M
    unrounded).
    """
    return (config.VSL_US_2006 * config.GDP_PC_2024_2006 ** config.INCOME_ELASTICITY
            * config.DEFLATOR_2024_2006)


def deaths_to_usd(deaths):
    return deaths * calc_us_vsl()


def co2e_to_usd(t_co2e):
    return t_co2e * config.SOCIAL_COST_OF_CARBON


def monetize_impacts(co2e, morts):
    """USD per category: climate via SCC, air quality via VSL."""
    usd = {k: co2e_to_usd(v) for k, v in co2e.items()}
    usd.update({k: deaths_to_usd(v) for k, v in morts.items()})
    return usd


def compute_impact(airline, scenario, em, comp, con):
    """Called by main.py: health_impact -> aggregate_co2e -> monetize_impacts."""
    morts = health_impact(comp)
    morts_o3, morts_pm = morts["Ozone"], morts["PM2.5"]
    co2e = aggregate_co2e(em["co2_kg"], em["nox_kg"], con["co2eq_kg"])
    usd = monetize_impacts(co2e, morts)
    climate = usd["CO2"] + usd["NOx"] + usd["Contrails"]
    air_quality = usd["Ozone"] + usd["PM2.5"]
    total = climate + air_quality
    fuel_cost = em["fuel_kg"] * config.JET_FUEL_PRICE * scenario["fuel_cost_factor"]

    n_flights = airline["flights_per_day"] * airline["days_per_year"]
    dist_km = em["numbers"]["Great-circle distance (one way)"][0]
    ask = airline["seats"] * dist_km * n_flights
    cur = config.CURRENCY

    numbers = {
        "Ozone mortalities (worldwide)": (morts_o3, "deaths/yr"),
        "PM2.5 mortalities (worldwide)": (morts_pm, "deaths/yr"),
        "Climate impact CO2": (co2e["CO2"], "tCO2 eq"),
        "Climate impact NOx (GWP100)": (co2e["NOx"], "tCO2 eq"),
        "Climate impact NOx + CO2": (co2e["CO2"] + co2e["NOx"], "tCO2 eq"),
        "Climate impact contrails (GWP100)": (co2e["Contrails"], "tCO2 eq"),
        "Value of statistical life": (calc_us_vsl(), cur),
        "Social cost of carbon": (config.SOCIAL_COST_OF_CARBON, f"{cur}/tCO2"),
        "Cost: climate - CO2": (usd["CO2"], cur),
        "Cost: climate - NOx": (usd["NOx"], cur),
        "Cost: climate - contrails": (usd["Contrails"], cur),
        "Cost: air quality - ozone": (usd["Ozone"], cur),
        "Cost: air quality - PM2.5": (usd["PM2.5"], cur),
        "Cost: climate total": (climate, cur),
        "Cost: air quality total": (air_quality, cur),
        "Cost: total environmental": (total, cur),
        "Climate share of environmental cost": (100 * climate / total, "%"),
        "Environmental cost per ASK": (total / ask, f"{cur}/seat-km"),
        "Annual fuel cost": (fuel_cost, cur),
    }
    return {"numbers": numbers, "usd": usd, "total_usd": total, "fuel_cost_usd": fuel_cost}


def compare_saf(bau_imp, saf_imp):
    """Environmental cost-benefit of switching to SAF (input for the recommendation)."""
    cur = config.CURRENCY
    avoided = {k: bau_imp["usd"][k] - saf_imp["usd"][k] for k in bau_imp["usd"]}
    benefit = bau_imp["total_usd"] - saf_imp["total_usd"]
    extra_fuel = saf_imp["fuel_cost_usd"] - bau_imp["fuel_cost_usd"]
    numbers = {f"Avoided damage: {k}": (v, cur) for k, v in avoided.items()}
    numbers.update({
        "Avoided environmental damage (total)": (benefit, cur),
        "Extra fuel cost of SAF": (extra_fuel, cur),
        "Net benefit of SAF (avoided - extra cost)": (benefit - extra_fuel, cur),
        "Benefit/cost ratio": (benefit / extra_fuel, "-"),
    })
    return numbers


def compare_saf_contrail_case(bau_imp, saf_imp, co2eq_bau_kg, co2eq_saf_kg, label):
    """SAF benefit/cost if the contrail CO2-eq of BAU/SAF were those of another case (e.g. CoCiP at
    FL350); all non-contrail terms unchanged.
    """
    cur = config.CURRENCY
    extra_fuel = saf_imp["fuel_cost_usd"] - bau_imp["fuel_cost_usd"]
    non_contrail = (bau_imp["total_usd"] - saf_imp["total_usd"]
                    - (bau_imp["usd"]["Contrails"] - saf_imp["usd"]["Contrails"]))
    cost_bau = co2e_to_usd(co2eq_bau_kg / 1e3)
    avoided = cost_bau - co2e_to_usd(co2eq_saf_kg / 1e3)
    return {
        f"{label}: contrail cost BAU": (cost_bau, cur),
        f"{label}: avoided contrail damage": (avoided, cur),
        f"{label}: benefit/cost ratio": ((non_contrail + avoided) / extra_fuel, "-"),
    }
