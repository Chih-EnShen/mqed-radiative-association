"""Electromagnetic decay factors for a point dipole in vacuum outside a sphere with an
optional shell (exact Mie series).

F_i     = (6 pi c / w) Im G_ii(r0, r0, w)     for a dipole along i (1 in vacuum)
F       = (F_perp + 2 F_par) / 3              orientation average
F_rad   = part of F carried by photons to the far field
F - F_rad = part absorbed by the particle
S_i     = -(3 pi c / w) Re G_ii(scattered)    resonant level shift in units of hbar*Gamma_0

Riccati-Bessel functions are handled through logarithmic derivatives and ratios,
so that thousands of multipoles can be summed without overflow.
"""
import numpy as np

HBARC_EV_NM = 197.3269804


def _dlog_psi(z, n):
    """psi_l'(z)/psi_l(z), l = 0..n, by downward recurrence."""
    start = n + int(abs(z)) + 60
    d = np.zeros(start + 1, complex)
    for l in range(start, 0, -1):
        d[l - 1] = l / z - 1 / (d[l] + l / z)
    return d[: n + 1]


def _dlog_xi(z, n):
    """xi_l'(z)/xi_l(z), l = 0..n, by upward recurrence (stable for xi)."""
    g = np.zeros(n + 1, complex)
    g[0] = 1j
    for l in range(1, n + 1):
        g[l] = -l / z + 1 / (l / z - g[l - 1])
    return g


def _xi_ratio(z2, z1, g2, g1):
    """xi_l(z2)/xi_l(z1) from the logarithmic derivatives at both arguments."""
    l = np.arange(1, len(g1))
    steps = (l / z2 - g2[:-1]) / (l / z1 - g1[:-1])
    return np.exp(1j * (z2 - z1)) * np.r_[1, np.cumprod(steps)]


def decay_tensor(energy_ev, m_core, radius, r, m_shell=None, shell=0.0):
    """Return (F_perp, F_par, Frad_perp, Frad_par, S_perp, S_par) for a dipole at
    distance r (nm) from the centre; perp = radial, par = tangential.

    m_core, m_shell: complex refractive indices; radius, shell: core radius and
    shell thickness in nm.
    """
    k = energy_ev / HBARC_EV_NM
    outer = radius + shell
    if r <= outer:
        raise ValueError("the dipole must lie outside the particle")
    x, y = k * outer, k * r
    m_out = m_shell if shell > 0 else m_core
    n = int(min(40000, max(40, 1.3 * abs(m_out * x) + 40,
                          1.3 * abs(m_core * k * radius) + 40,
                          12 / (1 - outer / r) + 40)))
    l = np.arange(n + 1)
    d_core = _dlog_psi(m_core * k * radius, n)
    if shell > 0:
        u, v = m_shell * k * radius, m_shell * k * outer
        du, gu, dv, gv = _dlog_psi(u, n), _dlog_xi(u, n), _dlog_psi(v, n), _dlog_xi(v, n)
        m_rel = m_core / m_shell
        # psi*xi = i/(xi'/xi - psi'/psi) (Wronskian)
        s = (1j / (gu - du)) / (1j / (gv - dv)) * _xi_ratio(v, u, gv, gu) ** 2
        ra = (d_core / m_rel - du) / (d_core / m_rel - gu) * s
        rb = (m_rel * d_core - du) / (m_rel * d_core - gu) * s
        h_a, h_b = (dv - ra * gv) / (1 - ra), (dv - rb * gv) / (1 - rb)
    else:
        h_a = h_b = d_core
    dx, dy, gx, gy = _dlog_psi(x, n), _dlog_psi(y, n), _dlog_xi(x, n), _dlog_xi(y, n)
    psixi_x, psixi_y = 1j / (gx - dx), 1j / (gy - dy)
    q = _xi_ratio(y, x, gy, gx)
    a_xi2 = (h_a / m_out - dx) / (h_a / m_out - gx) * psixi_x * q * q   # a_l xi_l(y)^2
    b_xi2 = (m_out * h_b - dx) / (m_out * h_b - gx) * psixi_x * q * q   # b_l xi_l(y)^2
    w, ll = 2 * l + 1, l * (l + 1)
    c_perp = 1.5 * np.sum((w * ll * a_xi2)[1:]) / y**4
    c_par = 0.75 * np.sum((w * (a_xi2 * gy**2 + b_xi2))[1:]) / y**2
    log_xi = np.r_[0, np.cumsum(np.log(l[1:] / y - gy[:-1]))] + 1j * y - 0.5j * np.pi
    xi = np.exp(np.clip(log_xi.real, None, 600) + 1j * log_xi.imag)
    psi = psixi_y / xi
    e1, e2, h1 = psi - a_xi2 / xi, psi * dy - a_xi2 / xi * gy, psi - b_xi2 / xi
    # written as 1 + (change), so that far distances converge quickly
    d_perp = 1.5 * np.sum((w * ll * (abs(e1) ** 2 - abs(psi) ** 2))[1:]) / y**4
    d_par = 0.75 * np.sum((w * (abs(e2) ** 2 - abs(psi * dy) ** 2
                                + abs(h1) ** 2 - abs(psi) ** 2))[1:]) / y**2
    return (1 - c_perp.real, 1 - c_par.real, 1 + d_perp, 1 + d_par,
            -0.5 * c_perp.imag, -0.5 * c_par.imag)


def decay_factors(*args, **kwargs):
    """Orientation-averaged (F, F_rad)."""
    f = decay_tensor(*args, **kwargs)
    return (f[0] + 2 * f[1]) / 3, (f[2] + 2 * f[3]) / 3
