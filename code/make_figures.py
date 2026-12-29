"""Draw the figures of the paper from results/*.csv into paper/figures/*.pdf."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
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
    fig = plt.figure(figsize=(TWO, 5.0), layout="constrained")
    top, low = fig.subfigures(2, 1, height_ratios=[2.75, 2.1])
    a, b = top.subplots(1, 2, width_ratios=[1, 1.15])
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
    c, d = low.subplots(1, 2)
    red = "#A23B2A"
    for ax in (c, d):
        ax.set(xlim=(0, 10), ylim=(0, 6.2))
        ax.axis("off")

    def box(ax, x, y, s, w, fc="#F2F3F5", ec=GREY):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - 0.52), w, 1.04, boxstyle="round,pad=0.08", fc=fc, ec=ec, lw=0.8))
        ax.text(x, y, s, ha="center", va="center", fontsize=8)

    def arrow(ax, p, q, color="k", style="-|>"):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle=style, color=color, lw=1.3, shrinkA=0, shrinkB=0))

    c.text(0, 6.1, "Fluorescence: one quantum to share", fontsize=8.5, va="top")
    box(c, 1.6, 3.0, "M*", 1.6)
    box(c, 7.6, 4.3, "M + photon", 3.4, "#DCE8F3", BLUE)
    box(c, 7.6, 1.7, "M + heat", 3.4, "#F5DEDA", red)
    arrow(c, (2.6, 3.25), (5.7, 4.3), BLUE)
    arrow(c, (2.6, 2.75), (5.7, 1.7), red)
    c.text(4.0, 4.05, r"$\Gamma_0F_\mathrm{rad}$", color=BLUE, fontsize=8, ha="right", va="bottom")
    c.text(4.0, 1.95, r"$\Gamma_0F_\mathrm{abs}$", color=red, fontsize=8, ha="right", va="top")
    c.text(5.0, 0.12, r"photons per M* = $F_\mathrm{rad}/F$ : absorption takes photons", fontsize=7.5, ha="center")
    d.text(0, 6.1, "Radiative association: each loss makes product", fontsize=8.5, va="top")
    box(d, 1.1, 3.0, "A + B", 1.9)
    box(d, 4.35, 3.0, "(AB)*", 1.7)
    box(d, 8.2, 4.3, "AB + photon", 3.2, "#DCE8F3", BLUE)
    box(d, 8.2, 1.7, "AB + heat", 3.2, "#F5DEDA", red)
    arrow(d, (2.2, 3.17), (3.38, 3.17))
    arrow(d, (3.38, 2.83), (2.2, 2.83))
    d.text(2.8, 3.42, r"$\gamma$", fontsize=9, ha="center", va="bottom")
    arrow(d, (5.35, 3.25), (6.45, 4.2), BLUE)
    arrow(d, (5.35, 2.75), (6.45, 1.8), red)
    d.text(5.75, 4.05, r"$\Gamma_0F_\mathrm{rad}$", color=BLUE, fontsize=8, ha="right", va="bottom")
    d.text(5.75, 1.95, r"$\Gamma_0F_\mathrm{abs}$", color=red, fontsize=8, ha="right", va="top")
    d.text(5.0, 0.12, r"$\gamma\gg\Gamma_0F$ : photons $\propto F_\mathrm{rad}$, product $\propto F$", fontsize=7.5, ha="center")
    letter(c, "c", x=-0.075, y=0.92)
    letter(d, "d", x=-0.075, y=0.92)
    save(fig, "fig1_channels")


def fig2():
    """One-dimensional test of the trace formula."""
    r, x, m = load("model_resonance.csv"), load("model_crossover.csv"), load("model_field_mode.csv")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(TWO, 2.55), layout="constrained")
    d = r["detuning_over_gamma"]
    a.plot(d, r["golden_rule"], "--", color=ORANGE, label="Golden rule")
    a.plot(d, r["trace_formula"], color=BLUE, label="Trace formula")
    a.plot(d[::12], r["one_minus_S2"][::12], "o", color=BLUE, mfc="white", ms=3.5, label=r"$1-|S|^2$")
    a.axhline(1, color=GREY, lw=0.7, ls=":")
    a.text(-3.9, 1.06, "unitarity limit", fontsize=7, color=GREY, va="bottom")
    a.set(xlabel=r"$(E-E_u)/\gamma$", ylabel="Association probability", ylim=(0, 5.2), xlim=(-4, 4))
    a.legend(loc="upper left", handlelength=1.6, borderaxespad=0.1)
    q = x["emission_over_tunnelling"]
    b.loglog(q, x["product_formula"], color=BLUE)
    b.loglog(q, x["photons_formula"], "--", color=BLUE)
    b.loglog(q, x["product"], "o", color=BLUE)
    b.loglog(q, x["photons"], "s", color=BLUE, mfc="white")
    b.loglog(q, x["F"], ":", color=ORANGE, lw=1.2)
    b.text(6, 1500, "$F$ alone", color="#8A5200", fontsize=7, ha="right")
    b.text(0.13, 34, "product", color=BLUE, fontsize=7.5, ha="right")
    b.text(0.4, 0.28, "photons", color=BLUE, fontsize=7.5, ha="right")
    ticks(b, [0.01, 0.1, 1, 10, 100], [0.01, 0.1, 1, 10, 100, 1000])
    b.set(xlabel=r"$\Gamma/\gamma$", ylabel="Resonance yield / yield at $F$ = 1", ylim=(0.006, 4000), xlim=(0.008, 130))
    d = m["detuning_over_kappa"]
    for g, col, s in (("01", GREY, "0.1"), ("05", GREEN, "0.5"), ("15", BLUE, "1.5")):
        c.plot(d, m["trace_g" + g], color=col, lw=1.2, label=s)
        c.plot(d[::20], m["explicit_g" + g][::20], "o", color=col, mfc="white", ms=3)
    c.set(xlabel=r"$(E-E_u)/\kappa$", ylabel="Association probability", ylim=(0, 0.86), xlim=(-4, 4))
    ticks(c, None, [0, 0.2, 0.4, 0.6])
    c.legend(title=r"$g/\kappa$", title_fontsize=7, loc="upper center", ncols=3, columnspacing=1.2, handlelength=1.2, handletextpad=0.5, borderaxespad=0.0)
    for ax, s in ((a, "a"), (b, "b"), (c, "c")):
        letter(ax, s, x=-0.24)
    save(fig, "fig2_model")


def fig3():
    v, s = load("vacuum_rates.csv"), load("spectrum_and_escape.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(TWO, 2.5), layout="constrained")
    t = np.geomspace(100, 3000, 200)
    eq = (2.08233 * (400 / t) ** 0.420491 + t**-1.5 * 481.186 * np.exp(-1.37764 / t)) * 1e-16
    low = (0.222128 * (400 / t) ** -0.161335 + t**-1.5 * 5.71969 * np.exp(-14.09 / t)) * 1e-16
    a.loglog(t, low, color=BLUE, label="Isolated pairs, published")
    a.loglog(v["T_K"], v["k_isolated_pairs"], "o", color=BLUE, label="Isolated pairs, this work")
    a.loglog(t, eq, "--", color=ORANGE, label="Equilibrium, published")
    a.loglog(v["T_K"], v["k_equilibrium"], "s", color=ORANGE, mfc="white", label="Equilibrium, this work")
    ticks(a, [100, 300, 1000, 3000])
    a.set(xlabel="Temperature (K)", ylabel="Vacuum rate constant (cm$^3$ s$^{-1}$)", ylim=(1e-17, 2.2e-15))
    a.legend(loc="upper right", ncols=2, columnspacing=1, handlelength=1.8)
    letter(a, "a", x=-0.2)
    e = s["E_eV"]
    fill = b.fill_between(e, s["isolated_pairs_per_eV"], color="#C9D6E4", lw=0)
    b.plot(e, s["isolated_pairs_per_eV"], color=BLUE, lw=0.9)
    b.set(xlim=(3.3, 7.0), ylim=(0, 2.4), xlabel="Photon energy (eV)", ylabel="Vacuum spectrum (eV$^{-1}$)")
    c = b.twinx()
    c.spines["right"].set_visible(True)
    l1, = c.plot(e, s["escape_a20_gap10"], color=ORANGE)
    l2, = c.plot(e, s["escape_a500_gap10"], "--", color=ORANGE)
    c.set(ylim=(0, 0.6), ylabel=r"Escape fraction, $F_\mathrm{rad}/F$")
    c.legend([fill, l1, l2], ["Vacuum spectrum", "Escape, $a$ = 20 nm", "Escape, $a$ = 500 nm"],
             loc="upper left", bbox_to_anchor=(0.08, 1.0))
    letter(b, "b", x=-0.17)
    save(fig, "fig3_vacuum")


def fig4():
    d = load("distance_scan_a20.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(TWO, 2.6), layout="constrained")
    g = d["gap_nm"]
    a.loglog(g, d["Ag_total"], color=BLUE, label="Reaction, isolated pairs")
    a.loglog(g, d["Ag_far"], "--", color=BLUE, label="Far-field photons, isolated pairs")
    a.loglog(g, d["Ag_total_equilibrium"], color=ORANGE, lw=1.1, label="Reaction, equilibrium")
    a.loglog(g, d["Ag_far_equilibrium"], "--", color=ORANGE, lw=1.1, label="Far-field photons, equilibrium")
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
    save(fig, "fig4_distance")


def fig5():
    d = load("radius_scan.csv")
    fig, a = plt.subplots(figsize=(ONE, 2.5), layout="constrained")
    x = d["radius_nm"]
    a.fill_between(x, d["far"], d["total"], color="#EBC9A0", alpha=0.6, lw=0)
    a.semilogx(x, d["total"], "-o", color=BLUE, label="Reaction")
    a.semilogx(x, d["far"], "--s", color=BLUE, mfc="white", label="Far-field photons")
    a.axhline(1, color=GREY, lw=0.7, ls=":")
    a.text(120, 1.6, "absorbed by Ag", ha="center", fontsize=7)
    ticks(a, [2, 5, 10, 20, 50, 100, 200, 500], [0, 1, 2, 3, 4])
    a.set(xlabel="Silver radius, $a$ (nm)", ylabel="Mean rate / rate in vacuum", ylim=(0, 3.9), xlim=(1.7, 620))
    a.legend(loc="upper left")
    save(fig, "fig5_radius")


def fig6():
    d, q = load("nacl_thickness_scan.csv"), load("level_crossover.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(TWO, 3.0), layout="constrained")
    s = d["radius_nm"] == 500
    x = d["nacl_nm"][s]
    a.loglog(x, d["total"][s], "-o", color=BLUE)
    a.loglog(x, d["far"][s], "--s", color=BLUE, mfc="white")
    a.loglog(x, d["dye_photons"][s], "--^", color=ORANGE, mfc="white")
    a.axhline(1, color=GREY, lw=0.7, ls=":")
    a.text(6.2, 11.5, "reaction", color=BLUE, fontsize=7.5)
    a.text(2.0, 0.56, "photons from the association", color=BLUE, fontsize=7.5, va="bottom")
    a.text(5.4, 0.083, "photons from an\nexcited fluorophore", color="#8A5200", fontsize=7.5, va="center")
    ticks(a, [2, 3, 5, 10, 20], [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50])
    a.set(xlabel="NaCl thickness, $t$ (nm)", ylabel="Mean rate or yield / vacuum", ylim=(0.05, 60), xlim=(1.8, 22))
    y = q["tunnelling_per_s"] / q["vacuum_emission_per_s"]
    show = (y > 1e-5) & (y < 1e7)
    b.loglog(y[show], q["product_ratio"][show], ".", color=BLUE, ms=2.2, alpha=0.5, mew=0, rasterized=True)
    b.loglog(y[show], q["photon_ratio"][show], ".", color=ORANGE, ms=2.2, alpha=0.5, mew=0, rasterized=True)
    f, fr = np.median(q["F_level"][y > 1]), np.median(q["Frad_level"][y > 1])
    print("fast levels: median F, Frad", f, fr)
    z = np.geomspace(1e-5, 1e7, 300)
    b.loglog(z, f * (1 + z) / (f + z), color=BLUE, lw=1.1)
    b.loglog(z, fr * (1 + z) / (f + z), "--", color="#8A5200", lw=1.1)
    b.axhline(1, color=GREY, lw=0.7, ls=":")
    b.text(2e-5, 2.0, "product", color=BLUE, fontsize=7.5)
    b.text(2e-5, 0.028, "photons", color="#8A5200", fontsize=7.5)
    ticks(b, None, [0.01, 0.1, 1, 10, 100])
    b.set(xlabel=r"Tunneling rate / vacuum emission rate, $\gamma_u/\Gamma_{0u}$", ylabel="Rate of one level / vacuum",
          xlim=(1e-5, 1e7), ylim=(0.005, 300))
    b.set_xticks([1e-4, 1e-2, 1, 1e2, 1e4, 1e6])
    letter(a, "a", x=-0.17)
    letter(b, "b", x=-0.17)
    save(fig, "fig6_nacl")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f()
