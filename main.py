"""QAEI coursework 2026 - airline impact assessment beyond CO2."""

import hashlib
import sys
import warnings
from pathlib import Path

from qaei import config, T1_emissions, T2_composition, T3_contrails, T4_impact, plotting, output

warnings.filterwarnings("ignore", "invalid value encountered in create_collection", RuntimeWarning)


def cocip_provenance():
    """Header lines for Results_Advanced: which CoCiP results were used."""
    csv = T3_contrails.COCIP_CSV
    if not csv.exists():
        return ["Contrails: CoCiP CSV missing -> basic contrail data used"]
    days = T3_contrails.load_cocip_csv()["date"].nunique()
    sha = hashlib.sha1(csv.read_bytes()).hexdigest()[:10]
    return [f"Contrails: own CoCiP runs, {csv.name} ({days} days of 2019, sha1 {sha})"]


def main(data_dir):
    airline = config.AIRLINE

    for method in ["Basic", "Advanced"]:
        out_dir = Path(f"Results_{method}")
        out_dir.mkdir(exist_ok=True)
        results, impacts, cons = {}, {}, {}

        for name, scenario in config.SCENARIOS.items():
            em = T1_emissions.compute_emissions(airline, scenario)
            comp = T2_composition.compute_composition(data_dir, airline, em)
            if method == "Basic":
                con = T3_contrails.compute_contrails(data_dir, airline, scenario, em)
            else:
                con = T3_contrails.compute_contrails_advanced(data_dir, airline, scenario, em)
            imp = T4_impact.compute_impact(airline, scenario, em, comp, con)

            results[name] = em["numbers"] | comp["numbers"] | con["numbers"] | imp["numbers"]
            impacts[name] = imp
            cons[name] = con
            if name == "BAU":
                plotting.make_maps(data_dir, comp, out_dir)

        results["SAF vs BAU"] = T4_impact.compare_saf(impacts["BAU"], impacts["SAF"])
        if method == "Advanced" and "co2eq_kg_fl350" in cons["BAU"]:
            results["SAF vs BAU"] |= T4_impact.compare_saf_contrail_case(
                impacts["BAU"], impacts["SAF"], cons["BAU"]["co2eq_kg_fl350"],
                cons["SAF"]["co2eq_kg_fl350"], "Sens. CoCiP FL350")
        notes = cocip_provenance() if method == "Advanced" else ["Contrails: basic data (LONG_MM.npz)"]
        output.write_numerical(output.required_only(results, method), out_dir / "numerical.dat",
                               method=method, airline=airline, notes=notes)
        sup_dir = Path("supporting_output")
        sup_dir.mkdir(exist_ok=True)
        output.write_numerical(results, sup_dir / f"{method}_full.dat", method=method,
                               airline=airline, notes=notes)


if __name__ == "__main__":
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        sys.exit("usage: python3 main.py path/to/data   (folder with Emissions/ and GC_Output/)")
    main(Path(sys.argv[1]))
