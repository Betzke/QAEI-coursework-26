"""Maps required by the spec: Fuelburn.png, Ozone.png, PM.png (cartopy)."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs


def plot_sfc_cs(grid_data, plot_data, label: str = "Data"):
    """Plot a [6, N, N] cubed-sphere field (provided in the spec, Appendix C)."""
    cs_lons = grid_data["lon"].values
    cs_lats = grid_data["lat"].values
    vmax = np.nanmax(np.abs(plot_data))
    f, ax = plt.subplots(1, 1, figsize=(10, 6), subplot_kw={"projection": ccrs.PlateCarree()})
    im_vec = []
    for i_f in range(6):
        im = ax.pcolormesh(cs_lons[i_f, ...], cs_lats[i_f, ...], plot_data[i_f, ...],
                           cmap="RdBu_r", vmin=-vmax, vmax=vmax, transform=ccrs.PlateCarree())
        im_vec.append(im)
    ax.set_global()
    ax.coastlines(linewidth=0.5)
    cb = f.colorbar(im, ax=ax, orientation="horizontal", pad=0.05, shrink=0.8)
    cb.set_label(label)
    return f, ax, im_vec, cb


def plot_fuel_burn(lat_edges, lon_edges, fuel_kg_km2, out_path, title=""):
    """Fuelburn.png: regular 1x1 degree lat-lon field in kg km^-2."""
    import cartopy.feature as cfeature
    data = np.ma.masked_less_equal(fuel_kg_km2, 0)
    vmax = np.percentile(data.compressed(), 98)

    f = plt.figure(figsize=(10, 9))
    ax_g = f.add_subplot(2, 1, 1, projection=ccrs.Robinson())
    ax_z = f.add_subplot(2, 1, 2, projection=ccrs.PlateCarree())

    rows, cols = np.nonzero(~data.mask)
    extent = [lon_edges[cols.min()] - 10, lon_edges[cols.max() + 1] + 10,
              lat_edges[rows.min()] - 6, lat_edges[rows.max() + 1] + 6]

    for ax, panel in [(ax_g, "Global"), (ax_z, "Route detail (1°×1° cells)")]:
        ax.add_feature(cfeature.LAND, facecolor="0.93", zorder=0)
        ax.coastlines(linewidth=0.4, color="0.4")
        im = ax.pcolormesh(lon_edges, lat_edges, data, cmap="magma_r", vmin=0, vmax=vmax,
                           transform=ccrs.PlateCarree(), zorder=2)
        ax.set_title(panel, fontsize=10, loc="left")
    ax_g.set_global()
    ax_z.set_extent(extent, crs=ccrs.PlateCarree())
    gl = ax_z.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
    gl.top_labels = gl.right_labels = False

    cb = f.colorbar(im, ax=[ax_g, ax_z], orientation="horizontal", pad=0.06,
                    shrink=0.7, extend="max")
    cb.set_label("Annual cruise fuel burn [kg km$^{-2}$]")
    if title:
        f.suptitle(title, y=0.95)
    f.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(f)


def make_maps(data_dir, comp, out_dir):
    """Fuelburn.png, Ozone.png, PM.png (spec) in out_dir."""
    lat_edges, lon_edges, _, fuel_kg_3d, area_km2 = comp["fuel_grid"]
    fuel_kg = fuel_kg_3d.sum(axis=0)
    plot_fuel_burn(lat_edges, lon_edges, fuel_kg / area_km2, out_dir / "Fuelburn.png",
                   title="G650ER LAX–JMK, annual cruise fuel burn (BAU)")

    import xarray as xr
    grid = xr.open_dataset(data_dir / "GC_Output" / "c48_grid.nc4")
    for key, fname, label, title in [
            ("d_sfc_o3_pptv", "Ozone.png", "Δ surface O$_3$ [pptv]",
             "Annual-mean surface ozone change, G650ER LAX–JMK (BAU)"),
            ("d_sfc_pm_ngm3", "PM.png", "Δ surface PM$_{2.5}$ [ng m$^{-3}$]",
             "Annual-mean surface PM$_{2.5}$ change, G650ER LAX–JMK (BAU)")]:
        f, ax, _, _ = plot_sfc_cs(grid, comp[key], label)
        ax.set_title(title)
        f.savefig(out_dir / fname, dpi=200, bbox_inches="tight")
        plt.close(f)
