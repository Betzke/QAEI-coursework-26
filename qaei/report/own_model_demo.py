"""Own contrail model (T3_contrails.py, T3 slides 3-11): effect of SAF on the ice crystals."""

from qaei import config, T1_emissions, T3_contrails

FLIGHT_LEVELS_FT = (41000, 35000)
RHI = (1.05, 1.10, 1.20)
MASS_KG = 36e3


def main():
    airline = config.AIRLINE
    em = {sc: T1_emissions.compute_emissions(airline, config.SCENARIOS[sc])["numbers"]
          for sc in ("BAU", "SAF")}
    eta = em["BAU"]["Overall engine efficiency (from TSFC)"][0]
    ff_engine = em["BAU"]["Mean cruise fuel flow per engine"][0]
    print(f"G650ER, mass {MASS_KG / 1e3:.0f} t, eta {eta:.3f}, fuel flow {ff_engine:.3f} kg/s "
          f"per engine, ISA\n")
    print(f"{'FL':>5s} {'RHi':>5s} {'dT_SAC':>7s} | {'N0 BAU':>9s} {'f_Ns BAU':>8s} | "
          f"{'N0 SAF':>9s} {'f_Ns SAF':>8s} | {'SAF/BAU crystals':>16s}")
    for alt_ft in FLIGHT_LEVELS_FT:
        alt_m = alt_ft * 0.3048
        T, p = T1_emissions.isa(alt_m)
        V = airline["cruise_mach"] * (config.GAMMA_AIR * config.R_UNIVERSAL * T / config.M_AIR) ** 0.5
        for rhi in RHI:
            out = {}
            for sc in ("BAU", "SAF"):
                n_ice, info = T3_contrails.predict_contrail(
                    T, p, rhi, eta, ff_engine, V, airline["n_engines"],
                    em[sc]["Cruise EI(nvPM number)"][0], MASS_KG, airline["wingspan_m"])
                out[sc] = (n_ice, info)
            (nb, ib), (ns, is_) = out["BAU"], out["SAF"]
            if nb == 0:
                print(f"{alt_ft // 100:5d} {rhi:5.2f} {ib['dT_sac']:7.1f} | no persistent contrail")
                continue
            print(f"{alt_ft // 100:5d} {rhi:5.2f} {ib['dT_sac']:7.1f} | {ib['N0']:9.2e} "
                  f"{ib['f_ns']:8.3f} | {is_['N0']:9.2e} {is_['f_ns']:8.3f} | "
                  f"{ns / nb:10.2f} ({100 * (ns / nb - 1):+.0f} %)")


if __name__ == "__main__":
    main()
