"""Why is the contrail EF (almost) zero at FL410? Per-waypoint CoCiP diagnostics and the RHi section
along the route (figures/CoCiP_FL410_check_20190116.png). 2019-01-16, BAU,
still air, out 09:00 / back 21:00 UTC, RHi/0.97. Downloads one day of ERA5.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qaei import config, T3_contrails as t3
from qaei.cocip import T3_cocip as tc
from pycontrails.models.cocip import Cocip
from pycontrails.models.humidity_scaling import ConstantHumidityScaling

DAY, RHI_ADJ = "2019-01-16", 0.97
FIG = tc.ROOT / "figures" / "CoCiP_FL410_check_20190116.png"


def rhi_from(T, q, p):
    e = q * p / (config.EPSILON_H2O_AIR + q * (1 - config.EPSILON_H2O_AIR))
    return e / t3.p_sat_ice(T)


def main():
    met, rad = tc.load_met(DAY)
    met_at = tc.met_interpolator(met, RHI_ADJ)
    rows, curtains = [], {}
    for direction in ("out", "back"):
        for fl in (410, 350):
            fl_obj, _ = tc.prep_pycontrails_input(config.AIRLINE, config.SCENARIOS["BAU"],
                                                  f"{DAY} {tc.DEPARTURE_UTC[direction]}",
                                                  fl * 100 * 0.3048, direction)
            c = Cocip(met=met, rad=rad, params={"process_emissions": False, "verbose_outputs": True,
                      "humidity_scaling": ConstantHumidityScaling(rhi_adj=RHI_ADJ),
                      "max_age": pd.Timedelta(hours=10)})
            df = c.eval(source=fl_obj).dataframe
            sac = df["sac"] > 0.5
            issr = df["rhi"] > 1.0
            pers1 = df.get("persistent_1", pd.Series(0, index=df.index)).fillna(0) > 0.5
            ef = df["ef"].fillna(0)
            rows.append({"dir": direction, "FL": fl, "waypoints": len(df),
                         "SAC met": int(sac.sum()),
                         "RHi>1 at FL": int(issr.sum()),
                         "SAC & RHi>1": int((sac & issr).sum()),
                         "persistent after vortex": int(pers1.sum()),
                         "EF != 0": int((ef != 0).sum()),
                         "RHi max at FL": round(float(df["rhi"].max()), 3),
                         "RHi p99 at FL": round(float(df["rhi"].quantile(0.99)), 3),
                         "T median [K]": round(float(df["air_temperature"].median()), 1)})
            if fl == 410:
                t = pd.to_datetime(df["time"]).astype("int64").to_numpy() / 1e9
                zz = np.arange(7000, 14001, 100.0)
                LON, Z = np.meshgrid(df["longitude"].to_numpy(), zz)
                LAT, _ = np.meshgrid(df["latitude"].to_numpy(), zz)
                TT, _ = np.meshgrid(t, zz)
                m = met_at(LON.ravel(), LAT.ravel(), Z.ravel(), TT.ravel())
                R = rhi_from(m["T"], m["q"], m["p"]).reshape(Z.shape)
                Tm = m["T"].reshape(Z.shape)
                z_cold = zz[np.argmin(Tm, axis=0)]
                dist = np.cumsum(np.r_[0, np.hypot(
                    np.diff(df["longitude"]) * np.cos(np.radians(df["latitude"][1:])),
                    np.diff(df["latitude"]))]) * 111.2
                curtains[direction] = (dist, zz, R, sac.to_numpy(), z_cold)
                k410 = np.argmin(abs(zz - 12497))
                d_issr = []
                for j in range(R.shape[1]):
                    idx = np.where(R[:, j] > 1)[0]
                    d_issr.append(np.min(abs(zz[idx] - zz[k410])) if len(idx) else np.nan)
                d_issr = np.array(d_issr)
                rows[-1]["waypoints with ISSR anywhere 7-14 km"] = int(np.isfinite(d_issr).sum())
                rows[-1]["median vert. distance FL410 -> nearest ISSR [m]"] = (
                    float(np.nanmedian(d_issr)) if np.isfinite(d_issr).any() else np.nan)

    res = pd.DataFrame(rows).set_index(["dir", "FL"])
    pd.set_option("display.width", 250)
    print(res.T.to_string())

    f, axs = plt.subplots(2, 1, figsize=(12, 8), sharey=True)
    for a, direction in zip(axs, ("out", "back")):
        x, zz, R, sac, z_cold = curtains[direction]
        im = a.pcolormesh(x, zz / 1e3, R * 100, cmap="BrBG", vmin=0, vmax=140, shading="auto")
        a.contour(x, zz / 1e3, R, levels=[1.0], colors="k", linewidths=1.2)
        a.axhline(12.497, color="crimson", lw=1.5, label="FL410")
        a.axhline(35000 * 0.3048 / 1e3, color="royalblue", lw=1.5, ls="--", label="FL350")
        a.plot(x[sac], np.full(sac.sum(), 12.497), "|", color="crimson", ms=6, label="SAC met at FL410")
        a.plot(x, z_cold / 1e3, ":", color="0.3", label="coldest level (tropopause proxy)")
        a.set_ylabel("altitude [km]")
        a.set_title(f"{'LAX→JMK 09:00' if direction == 'out' else 'JMK→LAX 21:00'} UTC, 16 Jan 2019: "
                    "RHi along the flown track (ERA5, RHi_adj 0.97; black line = 100 %)", loc="left",
                    fontsize=10)
        a.legend(fontsize=7, loc="lower right", ncol=4)
    axs[1].set_xlabel("distance along track [km]")
    f.colorbar(im, ax=axs, label="RHi [%]", shrink=0.8)
    f.savefig(FIG, dpi=160, bbox_inches="tight")
    print("saved", FIG)


if __name__ == "__main__":
    main()
