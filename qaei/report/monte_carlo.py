"""Monte Carlo of the SAF benefit/cost ratio (Section 2.4 of the report)."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
N = 100_000
SEED = 1


def read_dat(path):
    """numerical.dat -> {section: {name: value}}."""
    out, sec = {}, None
    for line in Path(path).read_text().splitlines():
        if line.startswith("["):
            sec = line.strip("[] ")
            out[sec] = {}
        elif sec and line.strip():
            parts = line.split()
            for i in range(len(parts) - 1, 0, -1):
                try:
                    out[sec][" ".join(parts[:i])] = float(parts[i])
                    break
                except ValueError:
                    continue
    return out


def sample(rng, n):
    """Input distributions (5-95 % ranges in comments)."""
    ln = lambda s: rng.lognormal(0.0, s, n)
    return {
        "SCC": ln(0.35),
        "VSL": ln(0.35),
        "O3 RR": np.log(rng.uniform(1.04, 1.14, n)) / np.log(1.14),
        "PM RR": np.clip(rng.normal(1.0, 0.2, n), 0.0, None),
        "fuel price": ln(0.2),
        "SAF price": rng.uniform(1.5, 2.5, n),
        "contrail EF": ln(0.5),
        "contrail age": rng.uniform(1.0, 1.5, n),
        "SAF contrail factor": rng.uniform(0.0, 1.0, n),
    }


def run(dat, contrail_cost_bau, f_range, cocip, p):
    f_saf = f_range[0] + (f_range[1] - f_range[0]) * p["SAF contrail factor"]
    ef = p["contrail EF"] * (p["contrail age"] if cocip else 1.0)
    av = dat["SAF vs BAU"]
    fuel = dat["BAU"]["Annual fuel cost"]
    avoided = (p["SCC"] * (av["Avoided damage: NOx"]
                           + contrail_cost_bau * ef * (1 - f_saf))
               + p["VSL"] * (av["Avoided damage: Ozone"] * p["O3 RR"]
                             + av["Avoided damage: PM2.5"] * p["PM RR"]))
    extra = fuel * p["fuel price"] * (p["SAF price"] - 1)
    return avoided / extra


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return np.corrcoef(rx, ry)[0, 1]


def main():
    rng = np.random.default_rng(SEED)
    p = sample(rng, N)
    basic = read_dat(ROOT / "Results_Basic" / "numerical.dat")
    adv = read_dat(ROOT / "Results_Advanced" / "numerical.dat")
    cases = {
        "Basic method": (basic, basic["BAU"]["Cost: climate - contrails"], (0.7, 0.9), False),
        "Own CoCiP, FL410": (adv, adv["BAU"]["Cost: climate - contrails"], (0.6, 0.85), True),
        "Own CoCiP, FL350": (adv, adv["SAF vs BAU"]["Sens. CoCiP FL350: contrail cost BAU"],
                             (0.55, 0.7), True),
    }
    print(f"Monte Carlo, N = {N}, all inputs varied together\n")
    print(f"{'case':18s} {'median':>7s} {'5 %':>6s} {'95 %':>6s} {'P(B/C>1)':>9s}")
    for name, (dat, c, f_range, cocip) in cases.items():
        bc = run(dat, c, f_range, cocip, p)
        q5, q50, q95 = np.percentile(bc, [5, 50, 95])
        print(f"{name:18s} {q50:7.2f} {q5:6.2f} {q95:6.2f} {100 * (bc > 1).mean():8.1f} %")
        top = sorted(((abs(spearman(v, bc)), spearman(v, bc), k) for k, v in p.items()
                      if cocip or k != "contrail age"),
                     reverse=True)[:3]
        print("    rank corr.: " + ", ".join(f"{k} {r:+.2f}" for _, r, k in top))


if __name__ == "__main__":
    main()
