"""One-dimensional test of the field-eliminated rate formula (Fig. 2).

A particle on a grid reaches a well behind a barrier through one open channel, which is
attached exactly at the right end of the grid. It emits into bound levels of a second
potential. hbar = m = 1. Writes results/model_*.csv.
"""
import os
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
DX, N = 0.05, 130
X = np.arange(1, N + 1) * DX
T = 1 / (2 * DX**2)


def ham(v):
    return np.diag(2 * T + v) - T * (np.eye(N, k=1) + np.eye(N, k=-1))


HA = ham(5.0 * np.exp(-((X - 3.6) ** 2) / 0.35))
EG, CG = np.linalg.eigh(ham(-12 * np.exp(-((X - 1.6) ** 2))))
BOUND = EG < -1
EG, CG = EG[BOUND], CG[:, BOUND]
D = CG * np.exp(-((X - 1.8) ** 2))[:, None]          # mu |f>
DD = D @ D.T


def lead(e):
    k = np.arccos(1 - e / (2 * T) + 0j)
    k = k if k.real > 0 else -k
    return -T * np.exp(1j * k)


def column(e, sigma):
    """Width of the open channel and the last column of G = (E - H - Sigma)^-1."""
    m = (e * np.eye(N) - HA - sigma).astype(complex)
    s = lead(e)
    m[-1, -1] -= s
    return -2 * s.imag, np.linalg.solve(m, np.eye(N)[:, -1].astype(complex))


def probability(e, sigma, gamma_b=None):
    """Trace formula Tr[Gamma_r G Gamma_B G+] and 1 - |S|^2."""
    w, c = column(e, sigma)
    gam = 1j * (sigma - sigma.conj().T) if gamma_b is None else gamma_b
    return (w * (c.conj() @ gam @ c)).real, 1 - abs(1 - 1j * w * c[-1]) ** 2


def golden(e, gamma):
    w, c = column(e, np.zeros((N, N), complex))
    return (w * (c.conj() @ gamma @ c)).real


def resonance(z=0.5 + 0j):
    for _ in range(60):
        a = HA.astype(complex)
        a[-1, -1] += lead(z)
        ev, vec = np.linalg.eig(a)
        i = np.argmin(abs(ev - z))
        done, z = abs(ev[i] - z) < 1e-13, ev[i]
        if done:
            break
    v = vec[:, i]
    return z, v / np.sqrt((abs(v[:72]) ** 2).sum())


def main():
    z, v = resonance()
    gam = -2 * z.imag
    ov = abs(D[:72].T @ v[:72]) ** 2
    print("resonance energy", z.real, "tunnelling width", gam)

    # (a) one resonance, emission width equal to the tunnelling width
    g = gam / ov.sum()
    x = np.linspace(-6, 6, 241)
    rows = [(q, golden(z.real + q * gam, g * DD), *probability(z.real + q * gam, -0.5j * g * DD)) for q in x]
    np.savetxt(os.path.join(OUT, "model_resonance.csv"), rows, delimiter=",", fmt="%.8g", comments="",
               header="detuning_over_gamma,golden_rule,trace_formula,one_minus_S2")
    print("largest |trace - (1-|S|^2)|", max(abs(r[2] - r[3]) for r in rows))

    # (b) crossover: fixed vacuum emission width G0 = 0.01 gamma, far-field factor 1, rising absorption
    th = np.linspace(-1.45, 1.45, 1201)
    def area(fun, width):
        e = z.real + width / 2 * np.tan(th)
        return np.trapezoid([fun(q) for q in e], e)
    eps = 0.01
    g0 = eps * gam / ov.sum()
    ref = area(lambda q: probability(q, -0.5j * g0 * DD)[0], gam * (1 + eps))
    rows = []
    for f in np.geomspace(1, 1e4, 17):
        s, w = -0.5j * g0 * f * DD, gam * (1 + eps * f)
        k = area(lambda q: probability(q, s)[0], w) / ref
        kr = area(lambda q: probability(q, s, g0 * DD)[0], w) / ref
        rows.append((f, eps * f, k, kr, f * (1 + eps) / (1 + eps * f), (1 + eps) / (1 + eps * f)))
    np.savetxt(os.path.join(OUT, "model_crossover.csv"), rows, delimiter=",", fmt="%.8g", comments="",
               header="F,emission_over_tunnelling,product,photons,product_formula,photons_formula")

    # (c) structured field: one damped mode, eliminated (Sigma) and kept explicitly in the Hilbert space
    nb, kap = len(EG), 5 * gam
    f = int(np.argmax(ov))
    wc = z.real - EG[f]
    x = np.linspace(-4, 4, 401)
    out = [x]
    for gk in (0.1, 0.5, 1.5):
        g = gk * kap / np.sqrt(ov[f])
        def sigma(q):
            return sum(g * g / (q - EG[j] - wc + 0.5j * kap) * np.outer(D[:, j], D[:, j]) for j in range(nb))
        def explicit(q):
            m = np.zeros((N + nb, N + nb), complex)
            m[:N, :N] = q * np.eye(N) - HA
            m[N:, N:] = np.diag(q - EG - wc + 0.5j * kap)
            m[:N, N:], m[N:, :N] = -g * D, -g * D.T
            s = lead(q)
            m[N - 1, N - 1] -= s
            c = np.linalg.solve(m, np.eye(N + nb)[:, N - 1].astype(complex))
            return -2 * s.imag * kap * (abs(c[N:]) ** 2).sum()
        def rule(q):
            gm = sum(g * g * kap / ((q - EG[j] - wc) ** 2 + kap**2 / 4) * np.outer(D[:, j], D[:, j]) for j in range(nb))
            return golden(q, gm)
        e = z.real + x * kap
        a = [probability(q, sigma(q))[0] for q in e]
        b = [explicit(q) for q in e]
        print("g/kappa", gk, "largest difference eliminated - explicit", max(abs(np.array(a) - b)))
        out += [a, b, [rule(q) for q in e]]
    np.savetxt(os.path.join(OUT, "model_field_mode.csv"), np.array(out).T, delimiter=",", fmt="%.8g", comments="",
               header="detuning_over_kappa," + ",".join(f"{n}_{q}" for q in ("g0.1", "g0.5", "g1.5")
                                                          for n in ("trace", "explicit", "golden")))


if __name__ == "__main__":
    main()
