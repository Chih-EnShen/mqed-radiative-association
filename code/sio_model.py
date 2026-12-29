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
    """Unbound (E > 0) levels of A 1Pi and their emission into bound X levels.

    Returns (lifetime of v=0, free, quasi).
    free  = (J, E, A)          levels that reach the continuum freely; A is the emission rate
                               per photon-energy bin, averaged over the two parity components
    quasi = (J, E, tun, P, Q, R) levels behind a centrifugal barrier with tunnelling rate tun;
                               P, Q, R are emission rates to J-1, J, J+1. The e parity component
                               emits P + R, the f component Q, each with total Honl-London weight 1.
    """
    vx, va, dip = load_curves()
    r, t = _sine_dvr(dr, rmax)
    m, ea, ex = dip(r), va(r), vx(r)
    rf = np.linspace(2.0, 60.0, 12000)
    vf0, h = va(rf), rf[1] - rf[0]
    cache, free, quasi, lifetime = {}, [], [], None

    def bound_x(j):
        if j not in cache:
            cache[j] = eigh(t + np.diag(ex + j * (j + 1) / (2 * MU * r**2)),
                            subset_by_value=(-1.0, 0.0), driver="evr")
        return cache[j]

    for j in j_values:
        cen = (j * (j + 1) - 1) / (2 * MU)
        e, c = eigh(t + np.diag(ea + cen / r**2), subset_by_value=(-1.0, emax), driver="evr")
        branch = np.zeros((3, len(e), NB))
        for k, (jp, hl) in enumerate(((j - 1, (j + 1) / (2 * j + 1)), (j, 1.0), (j + 1, j / (2 * j + 1)))):
            ef, cf = bound_x(jp)
            if len(ef) == 0:
                continue
            w = e[:, None] - ef[None]
            a = 4 / 3 * ALPHA**3 * np.where(w > 0, w, 0) ** 3 * ((c * m[:, None]).T @ cf) ** 2 * hl / AU_TIME
            b = np.clip((w * HARTREE_EV / DE).astype(int), 0, NB - 1)
            for i in range(len(e)):
                branch[k, i] = np.bincount(b[i], a[i], NB)
        if j == 1:
            lifetime = 2 / branch[:, 0].sum()
        for old in [q for q in cache if q < j - 1]:
            del cache[old]
        up = e > 0
        e, c, branch = e[up], c[:, up], branch[:, up]
        vf = vf0 + cen / rf**2
        ib = np.argmax(np.where(rf > 3.1, vf, -9))
        for i, en in enumerate(e):
            if en < vf[ib] and (c[r < rf[ib], i] ** 2).sum() > 0.5:
                inside = (rf < rf[ib]) & (vf < en)
                barrier = (rf >= rf[np.where(inside)[0][-1]]) & (vf > en)
                period = 2 * MU * np.sum(h / np.sqrt(2 * MU * np.maximum(en - vf[inside], 1e-7)))
                tun = np.exp(-2 * np.sum(h * np.sqrt(2 * MU * (vf[barrier] - en)))) / period / AU_TIME
                quasi.append((j, en, tun, *branch[:, i].astype(np.float32)))
            else:
                free.append((j, en, (0.5 * branch[:, i].sum(0)).astype(np.float32)))
    pack = lambda rows, n: tuple(np.array([q[k] for q in rows]) for k in range(n))
    return lifetime, pack(free, 3), pack(quasi, 6)


class Rates:
    """Thermal rate constants of SiO formation, in cm^3/s.

    Surroundings enter as tensors (f_perp, f_par, frad_perp, frad_par) on BINS, with one
    symmetry axis (the radial direction of a sphere). None means vacuum.
    """

    def __init__(self, free, quasi, j_step=1):
        self.jf, self.ef, self.af = free
        self.jq, self.eq, self.tun, self.p, self.q, self.r = quasi
        self.step = j_step
        j = self.jq[:, None].astype(float)
        m = np.arange(0, int(self.jq.max()) + 1)[None].astype(float)
        self.wm = np.where(m > j, 0.0, np.where(m == 0, 1.0, 2.0))       # +-M are equivalent
        # share of the emission of level J, M that is polarised along the axis, by branch
        self.zp = np.clip((j**2 - m**2) / (j * (2 * j - 1)), 0, None)
        self.zq = m**2 / (j * (j + 1))
        self.zr = ((j + 1) ** 2 - m**2) / ((j + 1) * (2 * j + 3))

    def _w(self, temp, j, e):
        qt = (MU * KB * temp / (2 * np.pi)) ** 1.5
        return self.step * P_STAT * BOHR_CM**3 / qt * np.exp(-e / (KB * temp))

    def free_spectrum(self, temp):
        return (self._w(temp, self.jf, self.ef) * (2 * self.jf + 1)) @ self.af

    def quasi_spectrum_equilibrium(self, temp):
        return (self._w(temp, self.jq, self.eq) * (2 * self.jq + 1)) @ (0.5 * (self.p + self.q + self.r))

    def _level_widths(self, perp, par):
        """Emission rates of every quasibound level and |M|, for the e and f components."""
        g = []
        for a, z in ((self.p, self.zp), (self.q, self.zq), (self.r, self.zr)):
            g.append((a @ perp)[:, None] * z + (a @ par)[:, None] * (1 - z))
        return g[0] + g[2], g[1]

    def quasi_levels(self, tensor=None, averaged=False):
        """Per level: M-averaged effective product and far-field rates (1/s),
        tun*G/(tun+G) and tun*G_rad/(tun+G)."""
        one = np.ones(NB)
        fp, fl, rp, rl = (one, one, one, one) if tensor is None else tensor
        if averaged:
            fp = fl = (fp + 2 * fl) / 3
            rp = rl = (rp + 2 * rl) / 3
        tun = np.maximum(self.tun, 1e-300)[:, None]
        k = krad = 0.0
        for g, grad in zip(self._level_widths(fp, fl), self._level_widths(rp, rl)):
            k = k + 0.5 * (self.wm * tun * g / (tun + g)).sum(1)
            krad = krad + 0.5 * (self.wm * tun * grad / (tun + g)).sum(1)
        n = 2 * self.jq + 1
        return k / n, krad / n

    def rates(self, temp, tensor=None, equilibrium=False, averaged=False):
        """(reaction rate, far-field photon rate). equilibrium=False: isolated pairs."""
        one = np.ones(NB)
        t = (one, one, one, one) if tensor is None else tensor
        f, frad = (t[0] + 2 * t[1]) / 3, (t[2] + 2 * t[3]) / 3
        s = self.free_spectrum(temp)
        if equilibrium:
            s = s + self.quasi_spectrum_equilibrium(temp)
            return s @ f, s @ frad
        w = self._w(temp, self.jq, self.eq) * (2 * self.jq + 1)
        k, krad = self.quasi_levels(t, averaged)
        return s @ f + w @ k, s @ frad + w @ krad

    def far_field_spectrum(self, temp, tensor=None):
        """Far-field photon spectrum per bin for isolated pairs."""
        one = np.ones(NB)
        fp, fl, rp, rl = (one, one, one, one) if tensor is None else tensor
        out = self.free_spectrum(temp) * (rp + 2 * rl) / 3
        w = self._w(temp, self.jq, self.eq)
        tun = np.maximum(self.tun, 1e-300)[:, None]
        ge, gf = self._level_widths(fp, fl)
        for a, z, g in ((self.p, self.zp, ge), (self.r, self.zr, ge), (self.q, self.zq, gf)):
            pop = 0.5 * self.wm * tun / (tun + g)                  # M-resolved populations
            out = out + ((w * (pop * z).sum(1)) @ a) * rp + ((w * (pop * (1 - z)).sum(1)) @ a) * rl
        return out
