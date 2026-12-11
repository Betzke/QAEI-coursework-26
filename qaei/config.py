"""All input parameters in one place, each with its source."""

from qaei.T1_emissions import dms_to_deg

# --------------------------------------------------------------------------
# Airline: premium (charter), Gulfstream G650ER, Los Angeles <-> Mykonos
# --------------------------------------------------------------------------
AIRLINE = {
    "name": "Premium",
    "data_name": "LONG",          # name used in the QAEI dataset files
    "aircraft": "Gulfstream G650ER",
    "engine": "Rolls-Royce BR725",
    "n_engines": 2,
    "load_factor": 0.60,          # coursework spec

    # Route endpoints - T1 slide 22
    "origin": {"code": "LAX",
               "lat": dms_to_deg(33, 56, 33, "N"),
               "lon": dms_to_deg(118, 24, 29, "W")},
    "destination": {"code": "JMK",
                    "lat": dms_to_deg(37, 26, 6, "N"),
                    "lon": dms_to_deg(25, 20, 53, "E")},

    # Operations: one round trip per day - coursework spec
    "flights_per_day": 2,
    "days_per_year": 365.25,      # same convention as T2 slides 13-14 and SECONDS_PER_YEAR

    # Aircraft data card - T1 slide 18
    "mtow_kg": 47.0e3,
    "fuel_capacity_kg": 21.9e3,
    "cruise_mach": 0.88,
    "range_km": 13900,
    "ceiling_ft": 51000,
    "seats": 19,
    "L_over_D": 17,
    "wingspan_m": 30.35,
    "cruise_altitude_m": 41000 * 0.3048,  # FL410 = G650/G650ER initial cruise altitude (Aviation Week aircraft overview)
    # Basic operating weight INCLUDING 4 crew: 24,494 kg (54,000 lb), Gulfstream G650ER
    # spec (gulfstream.com/en/aircraft/gulfstream-g650er). Replaces the slide-7 estimate
    # MTOW - max payload - max fuel = 23.2 t, which ignores crew and outfitting.
    "bow_kg": 24494,
    "mass_per_pax_kg": 100,               # T1 slide 7
    "reserve_fuel_frac": 0.10,            # ASSUMPTION: reserve = 10% of fuel capacity (T1 slide 7 "NB: Reserve!")

    # Engine data card - T1 slide 20 (per engine, ICAO EDB UID 01P11BR016)
    # Order: take-off, climb-out, approach, idle
    "lto": {
        "thrust_frac": [1.00, 0.85, 0.30, 0.07],
        "fuel_flow_kg_s": [0.789, 0.650, 0.221, 0.085],
        "ei_nox_g_kg": [16.92, 13.32, 7.81, 3.38],
        "ei_nvpm_mass_mg_kg": [216.7, 227.3, 20.8, 22.4],
        "ei_nvpm_num_kg": [1.13e15, 1.65e15, 1.09e15, 1.34e15],
        "times_s": [0.7 * 60, 2.2 * 60, 4.0 * 60, 26.0 * 60],  # ICAO standard LTO cycle (Annex 16 Vol II)
    },
    "bypass_ratio": 4.4,
    "opr": 26.2,
    "rated_thrust_kN": 75.7,
}

# --------------------------------------------------------------------------
# Scenarios - coursework spec
# --------------------------------------------------------------------------
# fsc = fuel sulphur content (mass fraction). BAU: 600 ppm, implied by T1 slide 8
# (EI_SO2 = 0.98 * FSC * 2 = 1.176e-3 -> FSC = 6.0e-4); matches the ~600 ppm global
# average (Barrett et al. 2012; IPCC 1999: 400-600 ppm). SAF: sulphur-free (spec).
SCENARIOS = {
    "BAU": {"name": "BAU", "nox_factor": 1.00, "nvpm_factor": 1.00, "fuel_cost_factor": 1.0,
            "fsc": 600e-6},
    "SAF": {"name": "SAF", "nox_factor": 0.95, "nvpm_factor": 0.50, "fuel_cost_factor": 2.0,
            "fsc": 0.0},
}

# --------------------------------------------------------------------------
# Physical constants / emission indices
# --------------------------------------------------------------------------
EI_CO2_KG_PER_KG = 3.16       # T1 slide 8
EI_H2O_KG_PER_KG = 1.24       # T1 slide 8
# Sulphur (T1 slide 8): 98 % of fuel S leaves as SO2, 2 % as SO4 (sulphate)
S_TO_SO2_FRAC = 0.98
S_TO_SO4_FRAC = 0.02
M_SO2_OVER_S = 64.0 / 32.0    # kg SO2 per kg S
M_SO4_OVER_S = 96.0 / 32.0    # kg SO4 per kg S
LHV_J_PER_KG = 43.2e6         # T1 slide 7
# Overall engine efficiency is CALCULATED (T1_emissions.eta_overall), not assumed:
#   eta = V / (TSFC * LHV)   at the condition where the TSFC was measured.
# T1 slide 7 gives "~0.3" as an example; this gives 0.312 for the BR725.
# BR725 cruise TSFC: 0.657 lb/(lbf h) = 18.6 g/(kN s) at M0.85 / FL450
# (Wikipedia "Rolls-Royce BR700", citing Dubois 2010; secondary source, report Appendix A)
TSFC_CRUISE_KG_PER_NS = 18.6e-6      # kg/(N s)
TSFC_REF_MACH = 0.85
TSFC_REF_ALTITUDE_M = 45000 * 0.3048
G = 9.80665                   # m s^-2
R_EARTH_M = 6371e3            # mean Earth radius
GAMMA_AIR = 1.4
R_UNIVERSAL = 8.314           # J mol^-1 K^-1
M_AIR = 0.02897               # kg mol^-1
CRUISE_HUMIDITY_Q = 0.0       # ASSUMPTION: specific humidity at cruise ~0 (T1 slide 10 example)

# BFFM2 installation correction for ICAO LTO fuel flows (DuBois & Paynter 2006)
BFFM2_INSTALLATION = [1.010, 1.013, 1.020, 1.100]  # TO, CO, App, Idle


# --------------------------------------------------------------------------
# Composition (T2)
# --------------------------------------------------------------------------
M_O3 = 0.048                  # kg/mol
DU_MOL_PER_M2 = 4.4615e-4     # 1 Dobson unit in mol m^-2 (T2 "fixed conversion")
N_AVOGADRO = 6.02214076e23    # molec mol^-1 (T2 slide 10)
M_NO2 = 0.046                 # kg/mol - NOx is on an NO2 mass basis (T2 slide 11)

# --------------------------------------------------------------------------
# Climate (T2, T3/T4)
# --------------------------------------------------------------------------
GWP100_NOX = 34.7             # kg CO2-eq per kg NOx (NO2 basis), Lee et al. 2021 via T2
CONTRAIL_ERF_RF = 0.42        # effective/instantaneous RF ratio for contrails (Lee et al. 2021) - T3/T4
AGWP100_CO2 = 8.8e-14         # yr W m^-2 per kg CO2 (T3/T4)
A_EARTH_M2 = 5.1e14           # m^2 (T3/T4)
SECONDS_PER_YEAR = 365.25 * 24 * 3600
# ASSUMPTION: effect of 50 % fewer nvPM on contrail energy forcing in the SAF case.
# Soot-rich regime -> ice crystal number ~ soot number (T3: N_ice ~ EI_nvPM,#).
# Burkhardt et al. (2018, npj Clim. Atmos. Sci.): -50 % initial ice number -> ~-20 % contrail cirrus RF.
SAF_CONTRAIL_EF_FACTOR = 0.80

# Own contrail model (Advanced, T3 slides 3-14)
CP_AIR = 1004.0               # J kg^-1 K^-1, specific heat of air at constant pressure (T3 slide 6)
EPSILON_H2O_AIR = 0.622       # M_H2O / M_air (T3 slide 6)

# --------------------------------------------------------------------------
# Health (T4)
# --------------------------------------------------------------------------
PM_RR_PER_UGM3 = 1.01         # EPA: +1 % all-cause mortality per 1 ug/m3 (adults 30+)
PM_BASELINE_MORT = 0.007      # all-cause mortality rate, 30+ (per person per year)
O3_RR_PER_10PPB = 1.14        # T4 slide 7: +14 % respiratory mortality per 10 ppbv (Jerrett 2009 gives 1.040)
O3_BASELINE_MORT = 490e-6     # respiratory mortality (per person per year)
FRAC_POP_30PLUS = 0.65        # T4
# ASSUMPTION: annual-mean surface O3 used as proxy for annual MDA8 (only annual mean provided)

# --------------------------------------------------------------------------
# Valuation (T4) - all in USD 2024
# --------------------------------------------------------------------------
CURRENCY = "USD2024"
VSL_US_2006 = 7.4e6           # US EPA, USD2006
DEFLATOR_2024_2006 = 1.49     # GDP implicit price deflator ratio (FRED) - T4
GDP_PC_2024_2006 = 1.86       # real US GDP per capita ratio (FRED) - T4
INCOME_ELASTICITY = 0.7       # US EPA - T4
SOCIAL_COST_OF_CARBON = 226.0 # USD2024 per tCO2 (US EPA 2023, 2 % discount) - T4
# Jet fuel 2024 average USD 99/bbl (IATA press release 10 Dec 2024, 2024 = estimate);
# 1 bbl = 158.99 L x ~0.80 kg/L = 127 kg (ASTM D1655: 775-840 kg/m3)
JET_FUEL_PRICE_USD_PER_BBL = 99.0
KG_PER_BBL = 127.0
JET_FUEL_PRICE = JET_FUEL_PRICE_USD_PER_BBL / KG_PER_BBL   # USD2024 per kg (0.780)
