"""Recompute every number used in the paper and write results/*.csv and results/key_numbers.json.

Usage: python make_results.py      (about 8 min on 2 cores; levels are cached in results/)
"""
import json
import os
import numpy as np
import yaml
import sio_model as sm
from layered_sphere import decay_factors, decay_tensor, HBARC_EV_NM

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


def tensor(m, a, r, shell=None, t=0.0, extra=False):
    """(F_perp, F_par, Frad_perp, Frad_par) on BINS; extra adds the two level shifts."""
    f = np.ones((6, sm.NB))
    f[4:] = 0
    for i in USE:
        f[:, i] = decay_tensor(E[i], m[i], a, r, shell[i] if t else None, t)
    return f if extra else f[:4]


def mean(f):
    return (f[0] + 2 * f[1]) / 3, (f[2] + 2 * f[3]) / 3


def levels():
    path = os.environ.get("SIO_CACHE", os.path.join(OUT, "levels_cache.npz"))
    if os.path.exists(path):
        z = np.load(path)
        return float(z["life"]), [z[f"f{k}"] for k in range(3)], [z[f"q{k}"] for k in range(6)]
    life, free, quasi = sm.solve(range(1, 300))
    np.savez_compressed(path, life=life, **{f"f{k}": v for k, v in enumerate(free)},
                        **{f"q{k}": v for k, v in enumerate(quasi)})
    return life, free, quasi


def write(name, header, rows):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(v if isinstance(v, str) else f"{v:.6g}" for v in r) + "\n")


def main():
    key = {}
    life, free, quasi = levels()
    sio = sm.Rates(free, quasi)
    key["A_v0_lifetime_ns"] = life * 1e9
    published_eq = lambda t: (2.08233 * (400 / t) ** 0.420491 + t**-1.5 * 481.186 * np.exp(-1.37764 / t)) * 1e-16
    published_low = lambda t: (0.222128 * (400 / t) ** -0.161335 + t**-1.5 * 5.71969 * np.exp(-14.09 / t)) * 1e-16
    rows = []
    for t in (100, 200, 300, 500, 700, 1000, 1500, 2000, 3000):
        rows.append((t, sio.rates(t)[0], sio.rates(t, equilibrium=True)[0], published_low(t), published_eq(t),
                     sio.free_spectrum(t).sum()))
    write("vacuum_rates.csv", ["T_K", "k_isolated_pairs", "k_equilibrium", "published_isolated", "published_equilibrium",
                               "k_direct_part"], rows)

    ag, au, al, agh = metal("Ag_Johnson1972.yml"), metal("Au_Johnson1972.yml"), metal("Al_Rakic1995.yml"), metal("Ag_Hagemann1975.yml")
    salt, sio2 = nacl(), silica()
    T = 1000
    ref = {eq: sio.rates(T, equilibrium=eq)[0] for eq in (False, True)}
    s0 = sio.far_field_spectrum(T)                       # isolated pairs in vacuum
    seq = sio.free_spectrum(T) + sio.quasi_spectrum_equilibrium(T)
    s_n = s0 / s0.sum()
    c = np.cumsum(s_n)
    g0 = 0.5 * (quasi[3] + quasi[4] + quasi[5]).sum(1)   # mean vacuum emission rate of quasibound levels
    wq = sio._w(T, sio.jq, sio.eq) * (2 * sio.jq + 1)
    key.update(k0_isolated_1000K=ref[False], k0_equilibrium_1000K=ref[True],
               quasibound_levels=int(len(g0)), quasibound_slower_than_emission=int((sio.tun < g0).sum()),
               equilibrium_share_of_levels_with_tun_below_emission=float((wq * g0)[sio.tun < g0].sum() / ref[True]),
               equilibrium_share_of_all_quasibound=float((wq * g0).sum() / ref[True]),
               isolated_share_of_quasibound=float(1 - sio.free_spectrum(T).sum() / ref[False]),
               spectrum_sum_check=float(s0.sum() / ref[False]),
               photon_eV_5_50_95=[float(E[np.searchsorted(c, q)]) for q in (0.05, 0.5, 0.95)],
               photon_share_above_6p2eV=float(s_n[E > 6.2].sum()),
               largest_vacuum_emission_rate_per_s=float(max(g0.max(), free[2].sum(1).max())))

    def ratios(f, eq=False, **kw):
        kt, kr = sio.rates(T, f, equilibrium=eq, **kw)
        return kt / ref[eq], kr / ref[eq]

    def drifting(f):
        """Isolated pairs that cross the near field too fast to be depleted there: the
        populations of the vacuum, emission rates of the surroundings."""
        fm, fr = mean(f)
        return s0 @ fm / ref[False], s0 @ fr / ref[False]

    # 1. distance scan, bare spheres of radius 20 nm
    rows = []
    for d in np.geomspace(2, 200, 25):
        row = [d]
        for m in (ag, au, al):
            f = tensor(m, 20, 20 + d)
            row += ratios(f)
            if m is ag:
                eq = ratios(f, True)
        rows.append(row + list(eq))
    write("distance_scan_a20.csv", ["gap_nm", "Ag_total", "Ag_far", "Au_total", "Au_far", "Al_total", "Al_far",
                                     "Ag_total_equilibrium", "Ag_far_equilibrium"], rows)

    # 2. spectra and escape fractions at 10 nm
    f20, f500 = mean(tensor(ag, 20, 30)), mean(tensor(ag, 500, 510))
    write("spectrum_and_escape.csv", ["E_eV", "isolated_pairs_per_eV", "equilibrium_per_eV", "escape_a20_gap10", "escape_a500_gap10"],
          [(E[i], s_n[i] / sm.DE, seq[i] / seq.sum() / sm.DE, f20[1][i] / f20[0][i], f500[1][i] / f500[0][i]) for i in USE])

    # 3. photon counts against reaction rates; inversion of the far-field spectrum
    rows = []
    for a, d in ((20, 2), (20, 5), (20, 10), (20, 20), (100, 10), (500, 10), (500, 20)):
        f = tensor(ag, a, a + d)
        kt, kr = ratios(f)
        fm, fr = mean(f)
        far = sio.far_field_spectrum(T, f)
        inv = np.sum(far * fm / fr) / ref[False]
        em = np.sum(far * E) / far.sum()
        single = kr / np.interp(em, E, fr / fm)
        t3 = sio.rates(300, f)[0] / sio.rates(300)[0]
        rows.append((a, d, kt, kr, kt / kr, inv, single, ratios(f, averaged=True)[0], *ratios(f, True),
                     *ratios(tensor(agh, a, a + d)), t3, far.sum() / ref[False], *drifting(f)))
    write("selected_points.csv", ["radius_nm", "gap_nm", "total", "far", "total_over_far", "from_spectrum", "from_mean_energy",
                                  "total_orientation_averaged", "total_equilibrium", "far_equilibrium", "total_Hagemann",
                                  "far_Hagemann", "total_300K", "far_from_spectrum_check", "total_drifting", "far_drifting"], rows)

    x, w = np.polynomial.legendre.leggauss(8)

    def shell_mean(fun, a, lo, hi):
        r = a + (lo + hi) / 2 + (hi - lo) / 2 * x
        v = np.array([fun(q) for q in r])
        g = w * r**2
        return (g[:, None] * v).sum(0) / g.sum()

    def dye(f):          # photons per excitation of an emitter with the same spectrum and unit intrinsic yield
        fm, fr = mean(f)
        return (s_n @ fr) / (s_n @ fm)

    # 4. radius scan, volume average over gaps 10-30 nm
    rows = []
    for a in (2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500):
        def fun(r):
            f = tensor(ag, a, r)
            return (*ratios(f), *ratios(f, True), dye(f), *drifting(f))
        rows.append((a, *shell_mean(fun, a, 10, 30)))
    write("radius_scan.csv", ["radius_nm", "total", "far", "total_equilibrium", "far_equilibrium", "dye_photons", "total_drifting", "far_drifting"], rows)

    # 5. NaCl thickness scan, volume average 1-20 nm outside the salt
    rows = []
    for a in (20, 100, 500):
        for t in (2, 3, 5, 7, 10, 14, 20):
            def fun(r):
                f = tensor(ag, a, r, salt, t)
                return (*ratios(f), *ratios(f, True), dye(f), *drifting(f))
            rows.append((a, t, *shell_mean(fun, a, t + 1, t + 20)))
    write("nacl_thickness_scan.csv", ["radius_nm", "nacl_nm", "total", "far", "total_equilibrium", "far_equilibrium", "dye_photons", "total_drifting", "far_drifting"], rows)

    # 6. fixed position, 12 nm from the silver, with and without 10 nm of coating
    rows = []
    for a in (20, 100, 500):
        for name, sh, t in (("none", None, 0), ("NaCl", salt, 10), ("SiO2", sio2, 10)):
            rows.append((a, name, *ratios(tensor(ag, a, a + 12, sh, t))))
    write("fixed_position_coating.csv", ["radius_nm", "coating", "total", "far"], rows)

    # 7. every quasibound level 2 nm outside a 5 nm NaCl shell on a 500 nm sphere
    f = tensor(ag, 500, 507, salt, 5, extra=True)
    k, kr = sio.quasi_levels(f[:4])
    v, _ = sio.quasi_levels()
    fm, fr = mean(f)
    a = 0.5 * (sio.p + sio.q + sio.r)
    ok = v > 0
    write("level_crossover.csv", ["J", "E_K", "tunnelling_per_s", "vacuum_emission_per_s", "product_ratio", "photon_ratio",
                                  "F_level", "Frad_level"],
          [(sio.jq[i], sio.eq[i] / sm.KB, sio.tun[i], g0[i], k[i] / v[i], kr[i] / v[i],
            a[i] @ fm / g0[i], a[i] @ fr / g0[i]) for i in np.where(ok)[0]])
    shift = (f[4] + 2 * f[5]) / 3
    key["shift_over_hbar_Gamma0_at_that_point_5.6eV"] = float(np.interp(5.6, E, shift))
    key["F_at_that_point_5.6eV"] = float(np.interp(5.6, E, fm))

    # 8. checks of the electrodynamics
    i = int(np.argmin(abs(E - 5)))
    m, kz = ag[i], 0.5
    key["checks"] = {
        "shell_index_1_equals_bare": [decay_factors(5., m, 20, 32, 1 + 0j, 10), decay_factors(5., m, 20, 32)],
        "shell_of_core_metal_equals_larger_sphere": [decay_factors(5., m, 20, 32, m, 10), decay_factors(5., m, 30, 32)],
        "lossless_total_equals_far": decay_factors(5., 1.5 + 0j, 20, 32, 1.79 + 0j, 10),
        "far_distance": decay_factors(5., m, 20, 20000),
        "8um_sphere_vs_plane_1.5754": decay_factors(5., np.sqrt(-10 + 1j), 8000, 8000 + kz * HBARC_EV_NM / 5)[0],
    }
    with open(os.path.join(OUT, "key_numbers.json"), "w") as f:
        json.dump(key, f, indent=1, default=float)
    print(json.dumps(key, indent=1, default=float))


if __name__ == "__main__":
    main()
