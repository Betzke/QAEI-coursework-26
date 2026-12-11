"""Cover graphic: annual cruise fuel burn (BAU, 1 deg cells, as Fuelburn.png) on an orthographic globe.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np

from qaei import config, T1_emissions, T2_composition

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures" / "cover_route.png"


def main():
    org, dst = config.AIRLINE["origin"], config.AIRLINE["destination"]
    proj = ccrs.Orthographic(central_longitude=-45, central_latitude=48)
    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_subplot(projection=proj)
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor="#eef2f6")
    ax.add_feature(cfeature.LAND, facecolor="#d9d9d9", edgecolor="none")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor="#9a9a9a")
    ax.gridlines(linewidth=0.3, color="#c8c8c8")
    ax.spines["geo"].set_edgecolor("#9a9a9a")
    ax.spines["geo"].set_linewidth(0.6)
    em = T1_emissions.compute_emissions(config.AIRLINE, config.SCENARIOS["BAU"])
    lat_e, lon_e, _, fuel, area = T2_composition.grid_mission(
        (org["lat"], org["lon"]), (dst["lat"], dst["lon"]), em["fuel_kg"],
        config.AIRLINE["cruise_altitude_m"])
    data = np.ma.masked_less_equal(fuel.sum(axis=0) / area, 0)
    im = ax.pcolormesh(lon_e, lat_e, data, cmap="magma_r", vmin=0,
                       vmax=np.percentile(data.compressed(), 98), transform=ccrs.PlateCarree())
    for p, ha, dx in ((org, "right", -2), (dst, "left", 2)):
        ax.plot(p["lon"], p["lat"], "o", ms=4, color="#0000cd", transform=ccrs.PlateCarree())
        ax.text(p["lon"] + dx, p["lat"] - 3, p["code"], ha=ha, va="top", fontsize=10,
                color="#0000cd", fontweight="bold", transform=ccrs.PlateCarree())
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.55, pad=0.03, aspect=25,
                      extend="max")
    cb.set_label("Annual cruise fuel burn [kg km$^{-2}$]", fontsize=7)
    cb.ax.tick_params(labelsize=6, length=2)
    cb.outline.set_linewidth(0.4)
    fig.savefig(OUT, dpi=300, bbox_inches="tight", transparent=True)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
