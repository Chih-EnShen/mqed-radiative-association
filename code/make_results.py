"""Recompute every number used in the paper and write results/*.csv and results/key_numbers.json.

Usage: python make_results.py      (about 5 min on 2 cores; levels are cached in results/)
"""
import json
import os
import numpy as np
import yaml
import sio_model as sm
from layered_sphere import decay_factors, HBARC_EV_NM

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, OUT = os.path.join(HERE, "..", "data"), os.path.join(HERE, "..", "results")
EV_UM = 1.239841984
E = sm.BINS
USE = np.where((E > 0.65) & (E < 7.6))[0]      # Ag, Au data start at 0.64 eV


def metal(name):
    with open(os.path.join(DATA, name)) as f:
        rows = yaml.safe_load(f)["DATA"][0]["data"].strip().splitlines()
    q = np.array([[float(v) for v in s.split()] for s in rows])
    en = EV_UM / q[:, 0]
    o = np.argsort(en)
    return np.interp(E, en[o], q[o, 1]) + 1j * np.interp(E, en[o], q[o, 2])


def nacl():      # Li, J. Phys. Chem. Ref. Data 5, 329 (1976); data to 6.2 eV, extrapolated above
    lam2 = (EV_UM / E) ** 2
    with open(os.path.join(DATA, "NaCl_Li1976.yml")) as f:
        c = [float(v) for v in yaml.safe_load(f)["DATA"][0]["coefficients"].split()]
    return np.sqrt(1 + c[0] + sum(b * lam2 / (lam2 - q**2) for b, q in zip(c[1::2], c[2::2])) + 0j)


def silica():    # Malitson, J. Opt. Soc. Am. 55, 1205 (1965); data to 5.9 eV
    lam2 = (EV_UM / E) ** 2
    with open(os.path.join(DATA, "SiO2_Malitson1965.yml")) as f:
        c = [float(v) for v in yaml.safe_load(f)["DATA"][0]["coefficients"].split()]
    return np.sqrt(1 + c[0] + sum(b * lam2 / (lam2 - q**2) for b, q in zip(c[1::2], c[2::2])) + 0j)


def factors(m, a, r, shell=None, t=0.0):
    f = np.ones((2, sm.NB))
    for i in USE:
        f[:, i] = decay_factors(E[i], m[i], a, r, shell[i] if t else None, t)
    return f


def levels():
    path = os.path.join(OUT, "levels_cache.npz")
    if os.path.exists(path):
        z = np.load(path)
        return float(z["life"]), [z[k] for k in ("j", "e", "g", "a")]
    life, lv = sm.solve(range(1, 300))
    np.savez_compressed(path, life=life, j=lv[0], e=lv[1], g=lv[2], a=lv[3])
    return life, lv


def write(name, header, rows):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(v if isinstance(v, str) else f"{v:.6g}" for v in r) + "\n")


def main():
    key = {}
    life, lv = levels()
    vac = sm.Vacuum(lv)
    key["A_v0_lifetime_ns"] = life * 1e9
    lte = lambda t: (2.08233 * (400 / t) ** 0.420491 + t**-1.5 * 481.186 * np.exp(-1.37764 / t)) * 1e-16
    low = lambda t: (0.222128 * (400 / t) ** -0.161335 + t**-1.5 * 5.71969 * np.exp(-14.09 / t)) * 1e-16
    temps = [100, 200, 300, 500, 700, 1000, 1500, 2000, 3000]
    write("vacuum_rates.csv", ["T_K", "k_equilibrium", "k_low_density", "published_equilibrium", "published_low_density"],
          [(t, vac.rates(t)[0], vac.rates(t, equilibrium=False)[0], lte(t), low(t)) for t in temps])

    ag, au, al, agh = metal("Ag_Johnson1972.yml"), metal("Au_Johnson1972.yml"), metal("Al_Rakic1995.yml"), metal("Ag_Hagemann1975.yml")
    salt, sio2 = nacl(), silica()
    T = 1000
    k0, k0n = vac.rates(T)[0], vac.rates(T, equilibrium=False)[0]
    key.update(k0_1000K=k0, k0_low_1000K=k0n, k0_300K=vac.rates(300)[0])
    s0 = vac.spectrum(T)
    c = np.cumsum(s0) / s0.sum()
    key["photon_eV_5_50_95"] = [float(E[np.searchsorted(c, q)]) for q in (0.05, 0.5, 0.95)]
    key["photon_share_above_6.2eV"] = float(s0[E > 6.2].sum() / s0.sum())

    def ratios(f, eq=True):
        kt, kr = vac.rates(T, f[0], f[1], eq)
        ref = k0 if eq else k0n
        return kt / ref, kr / ref

    # 1. distance scan, bare spheres of radius 20 nm
    rows = []
    for d in np.geomspace(2, 200, 25):
        row = [d]
        for m in (ag, au, al):
            row += ratios(factors(m, 20, 20 + d))
        row += ratios(factors(ag, 20, 20 + d), False)
        rows.append(row)
    write("distance_scan_a20.csv", ["gap_nm", "Ag_total", "Ag_far", "Au_total", "Au_far", "Al_total", "Al_far",
                                     "Ag_total_low_density", "Ag_far_low_density"], rows)

    # 2. spectrum and escape fraction, Ag radius 20 nm, gap 10 nm
    f = factors(ag, 20, 30)
    f5 = factors(ag, 500, 510)
    write("spectrum_and_escape.csv", ["E_eV", "vacuum_spectrum_per_eV", "escape_a20_gap10", "escape_a500_gap10"],
          [(E[i], s0[i] / s0.sum() / sm.DE, f[1, i] / f[0, i], f5[1, i] / f5[0, i]) for i in USE])

    # 3. selected points: photon count against rate, inversion, alternative Ag data, 300 K
    rows = []
    for a, d in ((20, 2), (20, 5), (20, 10), (20, 20), (100, 10), (500, 10), (500, 20)):
        f = factors(ag, a, a + d)
        kt, kr = ratios(f)
        far = s0 * f[1]
        inv = np.sum(far * f[0] / f[1]) / k0
        mean = np.sum(far * E) / far.sum()
        single = kr / np.interp(mean, E, f[1] / f[0])
        h = ratios(factors(agh, a, a + d))
        kl = ratios(f, False)
        t3 = vac.rates(300, *f)
        rows.append((a, d, kt, kr, kt / kr, inv, single, *kl, *h, t3[0] / vac.rates(300)[0]))
    write("selected_points.csv", ["radius_nm", "gap_nm", "total", "far", "total_over_far", "from_spectrum",
                                  "from_mean_energy", "total_low_density", "far_low_density", "total_Hagemann",
                                  "far_Hagemann", "total_300K"], rows)

    # 4. radius scan, volume average over gaps 10-30 nm
    x, w = np.polynomial.legendre.leggauss(8)

    def shell_mean(fun, a, lo, hi):
        r = a + (lo + hi) / 2 + (hi - lo) / 2 * x
        v = np.array([fun(q) for q in r])
        g = w * r**2
        return (g[:, None] * v).sum(0) / g.sum()

    rows = []
    for a in (2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500):
        def fun(r):
            f = factors(ag, a, r)
            return (*ratios(f), *ratios(f, False))
        rows.append((a, *shell_mean(fun, a, 10, 30)))
    write("radius_scan.csv", ["radius_nm", "total", "far", "total_low_density", "far_low_density"], rows)

    # 5. NaCl thickness scan, volume average 1-20 nm outside the salt
    rows = []
    for a in (20, 100, 500):
        for t in (2, 3, 5, 7, 10, 14, 20):
            def fun(r):
                f = factors(ag, a, r, salt, t)
                return (*ratios(f), *ratios(f, False))
            rows.append((a, t, *shell_mean(fun, a, t + 1, t + 20)))
    write("nacl_thickness_scan.csv", ["radius_nm", "nacl_nm", "total", "far", "total_low_density", "far_low_density"], rows)

    # 6. fixed position, 12 nm from the silver, with and without 10 nm of coating
    rows = []
    for a in (20, 100, 500):
        for name, sh, t in (("none", None, 0), ("NaCl", salt, 10), ("SiO2", sio2, 10)):
            rows.append((a, name, *ratios(factors(ag, a, a + 12, sh, t))))
    write("fixed_position_coating.csv", ["radius_nm", "coating", "total", "far"], rows)

    # 7. checks of the electrodynamics
    i = int(np.argmin(abs(E - 5)))
    m = ag[i]
    kz = 0.5
    key["checks"] = {
        "shell_index_1_equals_bare": [decay_factors(5., m, 20, 32, 1 + 0j, 10), decay_factors(5., m, 20, 32)],
        "shell_of_core_metal_equals_larger_sphere": [decay_factors(5., m, 20, 32, m, 10), decay_factors(5., m, 30, 32)],
        "lossless_total_equals_far": decay_factors(5., 1.5 + 0j, 20, 32, 1.79 + 0j, 10),
        "far_distance": decay_factors(5., m, 20, 20000),
        "8um_sphere_vs_plane_1.5754": decay_factors(5., np.sqrt(-10 + 1j), 8000, 8000 + kz * HBARC_EV_NM / 5)[0],
    }
    peak = vac.a[(vac.e > 0)].sum(1).max()
    key["largest_vacuum_emission_rate_per_s"] = float(peak)
    with open(os.path.join(OUT, "key_numbers.json"), "w") as f:
        json.dump(key, f, indent=1, default=float)
    print(json.dumps(key, indent=1, default=float))


if __name__ == "__main__":
    main()
