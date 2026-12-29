"""Vacuum radiative association Si(3P) + O(3P) -> SiO(X 1Sigma+) + photon through A 1Pi.

Potentials and transition dipole: points read from the vector graphics of Fig. 1 of
Cairnie, Forrey, Babb, Stancil, McLaughlin, MNRAS 471, 2481 (2017) (see data/).
"""
import os
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh

HARTREE_EV = 27.211386
KB = 3.1668116e-6            # hartree/K
AU_TIME = 2.4188843e-17      # s
BOHR_CM = 5.29177211e-9
ALPHA = 1 / 137.035999
MU = 27.9769265 * 15.9949146 / (27.9769265 + 15.9949146) * 1822.888486
P_STAT = 2 / 81              # A 1Pi statistical weight over 9 x 9 atomic states
C5_X, C6 = 25.5, 53.67       # long-range coefficients (a.u.) quoted in the same paper
DE = 0.02                    # photon-energy bin, eV
NB = 450
BINS = (np.arange(NB) + 0.5) * DE

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def _potential(r, v_ev, tail):
    s = CubicSpline(r, np.asarray(v_ev) / HARTREE_EV)
    a, b = r[0], r[-1]
    slope, curv = s(a, 1), s(a, 2)
    beta = min(max(-curv / slope if curv > 0 else 3.0, 1.0), 6.0)

    def v(x):
        x = np.asarray(x, float)
        out = s(np.clip(x, a, b))
        wall = s(a) - slope / beta * (np.exp(np.minimum(beta * (a - x), 6)) - 1)
        return np.where(x < a, wall, np.where(x > b, tail(x, b, s(b), s(b, 1)), out))
    return v


def _tail_x(x, b, v, d):
    lr = lambda q: -C5_X / q**5 - C6 / q**6
    dlr = 5 * C5_X / b**6 + 6 * C6 / b**7
    e = v - lr(b)
    g = max((d - dlr) / (-e), 0.5) if e < 0 else 2.0
    return lr(x) + e * np.exp(-g * (x - b))


def _tail_a(x, b, v, d):
    lr = lambda q: -C6 / q**6
    return lr(x) + (v - lr(b)) * np.exp(-2.0 * (x - b))


def load_curves():
    x = np.loadtxt(os.path.join(DATA, "SiO_X_potential.csv"), delimiter=",", skiprows=1).T
    a = np.loadtxt(os.path.join(DATA, "SiO_A_potential.csv"), delimiter=",", skiprows=1).T
    d = np.loadtxt(os.path.join(DATA, "SiO_XA_dipole.csv"), delimiter=",", skiprows=1).T
    vx, va = _potential(*x, _tail_x), _potential(*a, _tail_a)
    s = CubicSpline(*d)
    lo, hi = d[0][0], d[0][-1]
    decay = -s(hi, 1) / s(hi)

    def dip(q):
        q = np.asarray(q, float)
        return np.where(q < lo, s(lo) + s(lo, 1) * (q - lo),
                        np.where(q > hi, s(hi) * np.exp(-decay * (q - hi)), s(np.clip(q, lo, hi))))
    return vx, va, dip


def _sine_dvr(dr, rmax, rmin=2.0):
    n = int(round((rmax - rmin) / dr))
    i = np.arange(1, n)
    ii, jj = np.meshgrid(i, i, indexing="ij")
    c = np.pi**2 / (4 * MU * (rmax - rmin) ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = c * (-1.0) ** (ii - jj) * (1 / np.sin(np.pi * (ii - jj) / (2 * n)) ** 2
                                       - 1 / np.sin(np.pi * (ii + jj) / (2 * n)) ** 2)
    t[np.diag_indices_from(t)] = c * ((2 * n * n + 1) / 3 - 1 / np.sin(np.pi * i / n) ** 2)
    return rmin + i * dr, t


def solve(j_values, dr=0.025, rmax=20.0, emax=0.16):
    """Unbound (E > 0) levels u of A 1Pi for each J: J, energy, tunnelling rate (1/s) and
    spontaneous emission rate into bound X levels, binned by photon energy."""
    vx, va, dip = load_curves()
    r, t = _sine_dvr(dr, rmax)
    m, ea, ex = dip(r), va(r), vx(r)
    rf = np.linspace(2.0, 60.0, 12000)
    vf0, h = va(rf), rf[1] - rf[0]
    cache, out, lifetime = {}, [], None

    def bound_x(j):
        if j not in cache:
            cache[j] = eigh(t + np.diag(ex + j * (j + 1) / (2 * MU * r**2)),
                            subset_by_value=(-1.0, 0.0), driver="evr")
        return cache[j]

    for j in j_values:
        cen = (j * (j + 1) - 1) / (2 * MU)
        e, c = eigh(t + np.diag(ea + cen / r**2), subset_by_value=(-1.0, emax), driver="evr")
        a_bin = np.zeros((len(e), NB))
        for jp, hl in ((j - 1, (j + 1) / (2 * (2 * j + 1))), (j, 0.5), (j + 1, j / (2 * (2 * j + 1)))):
            ef, cf = bound_x(jp)
            if len(ef) == 0:
                continue
            w = e[:, None] - ef[None]
            a = 4 / 3 * ALPHA**3 * np.where(w > 0, w, 0) ** 3 * ((c * m[:, None]).T @ cf) ** 2 * hl / AU_TIME
            b = np.clip((w * HARTREE_EV / DE).astype(int), 0, NB - 1)
            for i in range(len(e)):
                a_bin[i] += np.bincount(b[i], a[i], NB)
        if j == 1:
            lifetime = 1 / a_bin[0].sum()
        for old in [q for q in cache if q < j - 1]:
            del cache[old]
        up = e > 0
        e, c, a_bin = e[up], c[:, up], a_bin[up]
        vf = vf0 + cen / rf**2
        ib = np.argmax(np.where(rf > 3.1, vf, -9))
        rate = np.full(len(e), np.inf)          # inf: free or above the barrier
        for i, en in enumerate(e):
            if en < vf[ib] and (c[r < rf[ib], i] ** 2).sum() > 0.5:
                inside = (rf < rf[ib]) & (vf < en)
                barrier = (rf >= rf[np.where(inside)[0][-1]]) & (vf > en)
                period = 2 * MU * np.sum(h / np.sqrt(2 * MU * np.maximum(en - vf[inside], 1e-7)))
                rate[i] = np.exp(-2 * np.sum(h * np.sqrt(2 * MU * (vf[barrier] - en)))) / period / AU_TIME
        out.append((np.full(len(e), j), e, rate, a_bin))
    return lifetime, [np.concatenate([o[k] for o in out]) for k in range(4)]


class Vacuum:
    """Thermal rates; f and frad are decay factors on BINS (None = vacuum)."""

    def __init__(self, levels, j_step=1):
        self.j, self.e, self.tun, self.a = levels
        self.step = j_step

    def _weights(self, temp):
        qt = (MU * KB * temp / (2 * np.pi)) ** 1.5
        return self.step * P_STAT * BOHR_CM**3 / qt * (2 * self.j + 1) * np.exp(-self.e / (KB * temp))

    def spectrum(self, temp):
        return self._weights(temp) @ self.a       # equilibrium spectrum per bin, cm^3/s

    def rates(self, temp, f=None, frad=None, equilibrium=True):
        """(k_total, k_far) in cm^3/s."""
        one = np.ones(NB)
        f = one if f is None else f
        frad = one if frad is None else frad
        w = self._weights(temp)
        if not equilibrium:
            with np.errstate(divide="ignore", over="ignore"):   # tun = 0 or inf are valid limits
                w = w / (1 + (self.a @ f) / self.tun)
        s = w @ self.a
        return s @ f, s @ frad
