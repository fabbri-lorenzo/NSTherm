"""Figure of the example fit: posterior of log10 f_a and the data with model curves.

usage: python3 examples/axion_fit/plot.py [sigma_tag]   (default 0.05)
Reads samples_<tag>.tsv and curves.tsv; writes fit_<tag>.png.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TAG = sys.argv[1] if len(sys.argv) > 1 else "0.05"

# thesis Table 2.3 (as in NSTherm.thesis_sources): name, age (kind, lo, centre, hi), log Ts, sigma-, sigma+
F = np.log10(3.0)
SRC = [
    ("J2043", ("u", 6.1 - F, 6.1, 6.1 + F), 5.64, 0.08, 0.08),
    ("B1055", ("u", 5.7 - F, 5.7, 5.7 + F), 5.88, 0.08, 0.08),
    ("J0357", ("u", 5.7 - F, 5.7, 5.7 + F), 5.62, 0.08, 0.09),
    ("J1741", ("u", 5.6 - F, 5.6, 5.6 + F), 5.85, 0.02, 0.03),
    ("Geminga", ("u", 5.5 - F, 5.5, 5.5 + F), 5.71, 0.01, 0.01),
    ("J1740", ("u", 5.1 - F, 5.1, 5.1 + F), 6.04, 0.01, 0.01),
    ("B0656", ("u", 5.0 - F, 5.0, 5.0 + F), 5.81, 0.01, 0.01),
    ("B2334", ("u", 4.6 - F, 4.6, 4.6 + F), 5.70, 0.20, 0.20),
    ("J0538", ("u", 4.3, 4.55, 4.8), 6.02, 0.02, 0.02),
    ("XMMU J1732", ("u", 4.0, 4.3, 4.6), 6.25, 0.01, 0.01),
    ("B1706", ("u", 4.2 - F, 4.2, 4.2 + F), 5.80, 0.13, 0.13),
    ("Vela", ("n", 3.97 - 0.24, 3.97, 3.97 + 0.23), 5.83, 0.02, 0.02),
    ("J1357", ("u", 3.9 - F, 3.9, 3.9 + F), 5.88, 0.04, 0.03),
    ("Puppis A", ("n", 3.57 - 0.05, 3.57, 3.57 + 0.04), 6.24, 0.04, 0.04),
    ("J1119", ("u", 3.2 - F, 3.2, 3.2 + F), 6.09, 0.08, 0.08),
]


def read_tsv(path):
    with open(path) as f:
        rows = [r for r in csv.reader(f, delimiter="\t") if r and not r[0].startswith("#")]
    head, data = rows[0], np.array(rows[1:], dtype=float)
    return {h: data[:, i] for i, h in enumerate(head)}


def main():
    s = read_tsv(HERE / f"samples_{TAG}.tsv")
    lfa = s["log10_fa"]
    q05 = np.quantile(lfa, 0.05)
    c = read_tsv(HERE / "curves.tsv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.6]})
    for ch in np.unique(s["chain"]):
        a.hist(lfa[s["chain"] == ch], bins=40, range=(7, 11), histtype="step", density=True, lw=1.2,
               label=f"chain {int(ch)}")
    a.axvline(q05, color="k", ls="--", lw=1)
    a.text(q05 + 0.05, a.get_ylim()[1] * 0.9, f"5 %: {q05:.2f}", fontsize=8)
    a.set_xlabel(r"$\log_{10}(f_a/\mathrm{GeV})$ (KSVZ)")
    a.set_ylabel("posterior density")
    sig, young = TAG.split("_")[0], TAG.endswith("young")
    a.set_title(rf"posterior, $\sigma_\mathrm{{sys}}$ = {sig} dex; "
                + ("8 stars < 1e5 yr" if young else "15 stars") + "; flat prior on [7, 11]", fontsize=9)
    a.legend(fontsize=8)
    x = c["log10_age"]
    keys = [k for k in c if k != "log10_age"]
    lfas = sorted({k.split("|")[0] for k in keys}, key=lambda v: float(v.split("=")[1]))
    colors = ["#c0392b", "#2c3e50", "#2980b9"]
    for lf, col in zip(lfas, colors):
        for M, ls in (("1.0", ":"), ("1.4", "-"), ("1.8", "--")):
            lo, hi = c[f"{lf}|M={M}|leta=-18"], c[f"{lf}|M={M}|leta=-7"]
            b.fill_between(x, lo, hi, color=col, alpha=0.12 if M == "1.4" else 0.0)
            b.plot(x, lo, color=col, ls=ls, lw=0.9)
            b.plot(x, hi, color=col, ls=ls, lw=0.9,
                   label=f"{lf.replace('lfa=', 'log f_a = ')}, M = {M}" if True else None)
    for name, (kind, lo, cen, hi), lT, sm, sp in SRC:
        used = not (young and cen >= 5.0)
        b.errorbar([cen], [lT], xerr=[[cen - lo], [hi - cen]], yerr=[[sm], [sp]], fmt="o" if used else "o",
                   ms=3, color="k" if used else "0.6", mfc="k" if used else "white", capsize=2, lw=0.8)
        b.annotate(name, (cen, lT), xytext=(3, 3), textcoords="offset points", fontsize=6)
    b.set_xlim(2.5, 6.8)
    b.set_ylim(5.2, 6.5)
    b.set_xlabel(r"$\log_{10}$(age/yr)")
    b.set_ylabel(r"$\log_{10} T_s^\infty$ [K]")
    b.set_title("Yanagi thesis Table 2.3" + (" (grey: not used)" if young else "")
                + "; reduced-model curves for η = 1e-18 (lower) and 1e-7 (upper)\n"
                "APR, SFB/Gaussian ³P₂ (5.5e8 K)/CCDK; solid 1.4, dotted 1.0, dashed 1.8 M☉", fontsize=8)
    b.legend(fontsize=6, ncol=2, loc="lower left")
    for ax in (a, b):
        ax.tick_params(direction="in", top=True, right=True)
    fig.tight_layout()
    fig.savefig(HERE / f"fit_{TAG}.png", dpi=130)


if __name__ == "__main__":
    main()
