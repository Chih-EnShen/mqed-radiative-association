"""Draw the figures of the paper from results/*.csv into paper/figures/*.pdf."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
import sio_model as sm

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "..", "results"), os.path.join(HERE, "..", "paper", "figures")
ONE, TWO = 3.37, 6.9        # AIP column widths, inches
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "dejavusans",
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "xtick.major.width": 0.7,
    "ytick.major.width": 0.7, "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 1.5, "lines.markersize": 4})
BLUE, ORANGE, GREEN, GREY = "#1F4E79", "#C77C11", "#2A9D8F", "#6B6B6B"


def load(name):
    return np.genfromtxt(os.path.join(RES, name), delimiter=",", names=True, dtype=None, encoding="utf-8")


def letter(ax, s, x=-0.16, y=1.03):
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def ticks(ax, x=None, y=None):
    for vals, setter, lab in ((x, ax.set_xticks, ax.set_xticklabels), (y, ax.set_yticks, ax.set_yticklabels)):
        if vals is not None:
            setter(vals)
            lab([f"{v:g}" for v in vals])
    ax.minorticks_off()


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(RES, name + ".png"), dpi=200)
    plt.close(fig)


def fig1():
    vx, va, _ = sm.load_curves()
    fig, (a, b) = plt.subplots(1, 2, figsize=(TWO, 2.75), layout="constrained", width_ratios=[1, 1.15])
    r = np.linspace(2.1, 7.5, 500)
    ev = sm.HARTREE_EV
    a.plot(r, vx(r) * ev, color=GREY)
    a.plot(r, va(r) * ev, color=BLUE)
    a.plot([2.42, 7.5], [0.35, 0.35], color="k", lw=0.8, ls="--")
    a.text(7.5, 0.55, "Si + O collision, energy E", ha="right", va="bottom", fontsize=7)
    lev = -5.2
    a.plot([2.43, 3.87], [lev, lev], color=GREY, lw=1)
    a.annotate("", xy=(3.05, lev), xytext=(3.05, 0.35), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.6))
    a.text(3.16, -4.1, r"$\hbar\omega_f$", color="#8A5200", fontsize=8.5, va="center")
    a.text(3.5, -1.15, r"A$\,^1\Pi$", color=BLUE, fontsize=8)
    a.text(5.1, -2.75, r"X$\,^1\Sigma^+$", color=GREY, fontsize=8)
    a.text(3.98, lev, "bound SiO level", fontsize=7, va="center")
    a.set(xlim=(2.1, 7.5), ylim=(-9, 1.8), xlabel="Si–O distance (bohr)", ylabel="Energy (eV)")
    letter(a, "a")
    b.set_aspect("equal")
    b.set(xlim=(-3.3, 5.6), ylim=(-3.0, 3.35))
    b.axis("off")
    b.add_patch(Circle((-0.9, -0.2), 2.1, fc="#CFE3F1", ec=BLUE, lw=0.8))
    b.add_patch(Circle((-0.9, -0.2), 1.6, fc="#B9BDC4", ec=GREY, lw=0.8))
    b.text(-0.9, -0.25, "Ag\n(absorbs)", ha="center", va="center", fontsize=8)
    b.annotate("NaCl shell", xy=(-2.25, 1.13), xytext=(-3.2, 2.55), fontsize=7.5, arrowprops=dict(arrowstyle="-", lw=0.6, color=GREY))
    mol = (2.35, -0.2)
    b.plot([mol[0] - 0.17], [mol[1]], "o", color=ORANGE, ms=7)
    b.plot([mol[0] + 0.17], [mol[1]], "o", color="#8A5200", ms=5)
    b.text(mol[0] + 0.05, mol[1] - 0.42, "Si + O → SiO", ha="left", va="top", fontsize=8)
    b.add_patch(FancyArrowPatch((2.05, 0.05), (0.35, 0.55), connectionstyle="arc3,rad=0.3", arrowstyle="-|>", mutation_scale=10, color="#A23B2A", lw=1.6))
    b.text(0.95, 1.5, "dark channel:\nheat in the metal", color="#A23B2A", ha="left", va="bottom", fontsize=7.5)
    x = np.linspace(0, 2.1, 200)
    b.plot(3.0 + x * 0.9, 0.12 + x * 0.42 + 0.13 * np.sin(2 * np.pi * x / 0.42), color=BLUE, lw=1.1)
    b.annotate("", xy=(5.25, 1.17), xytext=(4.86, 0.99), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.1))
    b.text(5.55, 1.4, "photon to\nthe far field", color=BLUE, ha="right", va="bottom", fontsize=7.5)
    b.annotate("", xy=(2.2, -2.6), xytext=(-0.9, -2.6), arrowprops=dict(arrowstyle="<|-|>", color="k", lw=0.8, shrinkA=0, shrinkB=0))
    b.plot([-0.9, -0.9], [-2.75, -0.95], color="k", lw=0.5, ls=":")
    b.plot([2.2, 2.2], [-2.75, -1.15], color="k", lw=0.5, ls=":")
    b.text(0.65, -2.68, "r", ha="center", va="top", fontsize=9, style="italic")
    letter(b, "b", x=0.0)
    save(fig, "fig1_channels")


def fig2():
    v, s = load("vacuum_rates.csv"), load("spectrum_and_escape.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(TWO, 2.5), layout="constrained")
    t = np.geomspace(100, 3000, 200)
    lte = (2.08233 * (400 / t) ** 0.420491 + t**-1.5 * 481.186 * np.exp(-1.37764 / t)) * 1e-16
    low = (0.222128 * (400 / t) ** -0.161335 + t**-1.5 * 5.71969 * np.exp(-14.09 / t)) * 1e-16
    a.loglog(t, lte, color=BLUE, label="Equilibrium, published")
    a.loglog(v["T_K"], v["k_equilibrium"], "o", color=BLUE, label="Equilibrium, this work")
    a.loglog(t, low, "--", color=ORANGE, label="Low density, published")
    a.loglog(v["T_K"], v["k_low_density"], "s", color=ORANGE, mfc="white", label="Low density, this work")
    ticks(a, [100, 300, 1000, 3000])
    a.set(xlabel="Temperature (K)", ylabel="Vacuum rate constant (cm$^3$ s$^{-1}$)", ylim=(1e-17, 2.2e-15))
    a.legend(loc="upper right", ncols=2, columnspacing=1, handlelength=1.8)
    letter(a, "a", x=-0.2)
    e = s["E_eV"]
    fill = b.fill_between(e, s["vacuum_spectrum_per_eV"], color="#C9D6E4", lw=0)
    b.plot(e, s["vacuum_spectrum_per_eV"], color=BLUE, lw=0.9)
    b.set(xlim=(2.5, 7), ylim=(0, 1), xlabel="Photon energy (eV)", ylabel="Vacuum spectrum (eV$^{-1}$)")
    c = b.twinx()
    c.spines["right"].set_visible(True)
    l1, = c.plot(e, s["escape_a20_gap10"], color=ORANGE)
    l2, = c.plot(e, s["escape_a500_gap10"], "--", color=ORANGE)
    c.set(ylim=(0, 0.6), ylabel=r"Escape fraction, $F_\mathrm{rad}/F$")
    c.legend([fill, l1, l2], ["Vacuum spectrum", "Escape, $a$ = 20 nm", "Escape, $a$ = 500 nm"],
             loc="upper left", bbox_to_anchor=(0.2, 1.0))
    letter(b, "b", x=-0.17)
    save(fig, "fig2_vacuum")


def fig3():
    d = load("distance_scan_a20.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(TWO, 2.6), layout="constrained")
    g = d["gap_nm"]
    a.loglog(g, d["Ag_total"], color=BLUE, label="Reaction, equilibrium")
    a.loglog(g, d["Ag_far"], "--", color=BLUE, label="Far-field photons, equilibrium")
    a.loglog(g, d["Ag_total_low_density"], color=ORANGE, lw=1.1, label="Reaction, low density")
    a.loglog(g, d["Ag_far_low_density"], "--", color=ORANGE, lw=1.1, label="Far-field photons, low density")
    b_ = [("Ag", BLUE, "o"), ("Au", ORANGE, "s"), ("Al", GREEN, "^")]
    for n, c, m in b_:
        b.loglog(g, d[n + "_total"], color=c, marker=m, markevery=4, label=n + ", reaction")
    for n, c, m in b_:
        b.loglog(g, d[n + "_far"], "--", color=c, marker=m, mfc="white", markevery=4, lw=1.1, label=n + ", far-field photons")
    for ax, s in ((a, "a"), (b, "b")):
        ax.axhline(1, color=GREY, lw=0.7, ls=":")
        ax.set(xlabel="Gap to the metal, $r-a$ (nm)", ylabel="Rate / rate in vacuum", ylim=(0.6, 3000), xlim=(1.8, 220))
        ticks(ax, [2, 5, 10, 20, 50, 100, 200], [1, 10, 100, 1000])
        ax.legend(loc="upper right")
        letter(ax, s)
    save(fig, "fig3_distance")


def fig4():
    d = load("radius_scan.csv")
    fig, a = plt.subplots(figsize=(ONE, 2.5), layout="constrained")
    x = d["radius_nm"]
    a.fill_between(x, d["far"], d["total"], color="#EBC9A0", alpha=0.6, lw=0)
    a.semilogx(x, d["total"], "-o", color=BLUE, label="Reaction")
    a.semilogx(x, d["far"], "--s", color=BLUE, mfc="white", label="Far-field photons")
    a.axhline(1, color=GREY, lw=0.7, ls=":")
    a.text(95, 1.85, "absorbed by Ag", ha="center", fontsize=7)
    ticks(a, [2, 5, 10, 20, 50, 100, 200, 500], [0, 1, 2, 3, 4])
    a.set(xlabel="Silver radius, $a$ (nm)", ylabel="Mean rate / rate in vacuum", ylim=(0, 4.2), xlim=(1.7, 620))
    a.legend(loc="upper left")
    save(fig, "fig4_radius")


def fig5():
    d = load("nacl_thickness_scan.csv")
    fig, a = plt.subplots(figsize=(ONE, 3.0), layout="constrained")
    st = {500: (BLUE, "o"), 100: (GREEN, "^"), 20: (ORANGE, "s")}
    for col, ls, lab in (("total", "-", "reaction"), ("far", "--", "far-field photons")):
        for r, (c, m) in st.items():
            q = d["radius_nm"] == r
            a.loglog(d["nacl_nm"][q], d[col][q], ls, color=c, marker=m, mfc=c if ls == "-" else "white",
                     lw=1.5 if ls == "-" else 1.1, label=f"{r} nm, {lab}")
    a.axhline(1, color=GREY, lw=0.7, ls=":")
    ticks(a, [2, 3, 5, 10, 20], [0.5, 1, 2, 5, 10, 20, 50])
    a.set(xlabel="NaCl thickness, $t$ (nm)", ylabel="Mean rate / rate in vacuum", ylim=(0.4, 55), xlim=(1.8, 22))
    fig.legend(loc="outside lower center", ncols=2, columnspacing=1.2)
    save(fig, "fig5_nacl")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    for f in (fig1, fig2, fig3, fig4, fig5):
        f()
