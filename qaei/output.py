"""Write numerical.dat with every output labelled and unit-tagged."""

from datetime import datetime

REQUIRED = [
    "Annual fuel burn (cruise only)", "Annual CO2", "Annual NOx", "Annual nvPM number",
    "Global ozone burden change",
    "Ozone mortalities (worldwide)", "PM2.5 mortalities (worldwide)",
    "Climate impact CO2", "Climate impact NOx (GWP100)", "Climate impact NOx + CO2",
    "Climate impact contrails (GWP100)",
    "Flights with net cooling contrail", "Flights with net warming contrail",
    "Cost: climate - CO2", "Cost: climate - NOx", "Cost: climate - contrails",
    "Cost: air quality - ozone", "Cost: air quality - PM2.5",
    "Cost: climate total", "Cost: air quality total", "Cost: total environmental",
    "Annual fuel cost",
]
REQUIRED_PREFIX_ADVANCED = ("Sens. contrails", "SAF/BAU contrail EF ratio")


def required_only(results, method):
    """Keep the required outputs per scenario (in spec order); comparison section unchanged."""
    out = {}
    for scenario, res in results.items():
        if scenario == "SAF vs BAU":
            out[scenario] = res
            continue
        keep = {k: res[k] for k in REQUIRED if k in res}
        if method == "Advanced":
            keep |= {k: v for k, v in res.items() if k.startswith(REQUIRED_PREFIX_ADVANCED)}
        out[scenario] = keep
    return out


def write_numerical(results, path, method, airline, notes=()):
    """results: {scenario: {label: (value, unit)}}; notes: extra header lines."""
    with open(path, "w") as f:
        f.write(f"# QAEI coursework 2026 - {airline['name']} airline ({airline['aircraft']}, "
                f"{airline['origin']['code']}-{airline['destination']['code']})\n")
        f.write(f"# Method: {method}\n")
        f.write(f"# Generated: {datetime.now():%Y-%m-%d %H:%M}\n")
        for note in notes:
            f.write(f"# {note}\n")
        for scenario, res in results.items():
            f.write(f"\n[{scenario}]\n")
            for label, (value, unit) in res.items():
                f.write(f"{label:<45s} {value:>15.6g}  {unit}\n")
