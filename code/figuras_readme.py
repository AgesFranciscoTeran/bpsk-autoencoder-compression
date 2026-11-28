#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figures for the README (English), built only from the data in data/.

    python3 code/figuras_readme.py          # -> figs/readme/*.png (light + dark)

Each figure is written twice, `<name>.png` for light pages and
`<name>_dark.png` for dark pages; the README picks one with <picture>.

What is plotted was fixed before looking at the reproduced results:
  - viability map: the wide MLP in `direct` mode (one dedicated model per
    rate, the main comparison of the sweep), the narrow ladder with RBM
    pretraining (rbm_stack.py, sources where it was run), the best classical
    baseline (Lloyd-Max) and the Shannon lower bound. Mean over seeds, bars
    are one standard deviation.
  - masked-bit inference: fraction of the achievable inference recovered,
    p = 0.10, RBM-initialised arm of the factorial (the arm that does not
    collapse on `code`).
  - scale instability: validation BER per epoch for the four bottlenecks of
    gate_test3.py.
Palette: the first four categorical slots of the dataviz reference palette,
validated for both modes (CVD and normal-vision separation).
"""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(RAIZ, "data")
OUT = os.path.join(RAIZ, "figs", "readme")

TEMAS = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7",
                  axis="#c2c2c2", s=["#257de0", "#f47230", "#00b894", "#f2a600"]),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030",
                 axis="#474747", s=["#338ced", "#e76624", "#00a888", "#d28e05"]),
}
FUENTES = ["oversamp", "markov", "lowdim", "code", "random"]
NOMBRE = {"oversamp": "oversampled (×4)", "markov": "Markov (p = 0.05)",
          "lowdim": "sign(Wz), z ∈ ℝ³²", "code": "block code (degree-3 checks)",
          "random": "i.i.d. bits (control)"}
PISO = 1.5e-4     # where an exact zero is drawn on a log axis


def estilo(t):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"],
        "savefig.facecolor": t["surface"], "text.color": t["ink"],
        "axes.labelcolor": t["ink2"], "axes.edgecolor": t["axis"],
        "xtick.color": t["ink2"], "ytick.color": t["ink2"],
        "axes.grid": True, "grid.color": t["grid"], "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 10, "axes.titlecolor": t["ink"],
        "legend.frameon": False, "legend.labelcolor": t["ink2"],
        "lines.linewidth": 2, "lines.markersize": 6,
    })


def guarda(fig, nombre, modo):
    os.makedirs(OUT, exist_ok=True)
    ruta = os.path.join(OUT, f"{nombre}{'' if modo == 'light' else '_dark'}.png")
    fig.savefig(ruta, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("[saved]", os.path.relpath(ruta, RAIZ))


def piso(v):
    return np.maximum(np.asarray(v, float), PISO)


def barras(m, sd):
    """+/- sd on a log axis, with the lower arm cut at the floor (a mean of
       ~0 minus its sd would otherwise run off the axis)."""
    y = piso(m); sd = np.nan_to_num(np.asarray(sd, float))
    return y, np.vstack([np.minimum(sd, y - PISO * 0.999), sd])


# --------------------------------------------------------------------------- 1
def fig_viabilidad(modo):
    t = TEMAS[modo]; estilo(t)
    cot = pd.read_csv(os.path.join(D, "cotas_teoricas.csv"))
    var = pd.read_csv(os.path.join(D, "baselines_clasicos.csv"))
    bar = pd.read_json(os.path.join(D, "barrido", "v4_resultados.jsonl"), lines=True)
    bar = (bar[bar.train_mode == "direct"].groupby(["regime", "latent_bits"])
           .test_ber.agg(["mean", "std", "count"]).reset_index())
    rbm = pd.read_csv(os.path.join(D, "rbm_stack", "rbm_stack.csv"))
    rbm = (rbm[rbm.arm == "stacked_rbm"].groupby(["fuente", "L"])
           .ber_test.agg(["mean", "std", "count"]).reset_index())

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.7), sharey=True)
    for i, (ax, f) in enumerate(zip(axes, FUENTES)):
        c = cot[cot.fuente == f].sort_values("latente_bits")
        v = var[var.fuente == f].sort_values("latente_bits")
        b = bar[bar.regime == f].sort_values("latent_bits")
        r = rbm[rbm.fuente == f].sort_values("L")
        ax.axhline(1e-2, color=t["ink2"], lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.plot(c.latente_bits, piso(c.ber_minimo), color=t["ink2"], lw=1.6,
                ls=":", label="Shannon lower bound", zorder=2)
        ax.plot(v.latente_bits, piso(v.ber_baseline), "s-", color=t["s"][1],
                label="best classical (PCA + Lloyd-Max, decimation, oracle)", zorder=3)
        if len(b):
            y, e = barras(b["mean"], b["std"])
            ax.errorbar(b.latent_bits, y, yerr=e, fmt="o-", color=t["s"][0], capsize=0,
                        elinewidth=1.2, label="autoencoder, wide MLP", zorder=4)
        if len(r):
            y, e = barras(r["mean"], r["std"])
            ax.errorbar(r.L, y, yerr=e, fmt="D-", color=t["s"][2], capsize=0,
                        elinewidth=1.2, markersize=5.5,
                        label="autoencoder, narrow ladder + RBM pretraining", zorder=5)
            if f == "markov":
                p = r[r.L == 250].iloc[0]
                ax.annotate(f"{p['mean']:.4f}", (250, p["mean"]), xytext=(-6, -14),
                            textcoords="offset points", ha="right", color=t["ink"],
                            fontsize=8.5)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([35, 70, 125, 250]); ax.set_xticklabels(["35", "70", "125", "250"])
        ax.minorticks_off()
        ax.set_ylim(PISO * 0.7, 0.6)
        h = c.H_sobre_n.iloc[0]
        ax.set_title(f"{NOMBRE[f]}\nH = {h * 500:.0f} bits", loc="left")
        ax.set_xlabel("latent bits L (of 500)")
        if i == 0:
            ax.set_ylabel("bit error rate (test)")
            ax.text(36, 1.12e-2, "10⁻² (correctable by FEC)", color=t["ink2"], fontsize=8)
            ax.text(36, PISO * 1.15, "0 (exact)", color=t["ink2"], fontsize=8)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.09), fontsize=9)
    fig.tight_layout()
    guarda(fig, "viability", modo)


# --------------------------------------------------------------------------- 2
def fig_tapados(modo):
    t = TEMAS[modo]; estilo(t)
    d = json.load(open(os.path.join(D, "varas_tapados.json")))
    c = pd.DataFrame(d["comparacion"])
    c = c[(c.origen == "factorial") & (c.arm == "stacked_rbm") & (c.p == 0.1)]
    g = c.groupby(["fuente", "L"]).fraccion.mean().reset_index()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    orden = [("markov", "Markov (correlation)", 0), ("lowdim", "sign(Wz) (geometry)", 2),
             ("code", "block code (algebra)", 1)]
    for f, nombre, k in orden:
        x = g[g.fuente == f].sort_values("L")
        ax.plot(x.L, x.fraccion * 100, "o-", color=t["s"][k], label=nombre)
        ult = x.iloc[-1]
        ax.annotate(f"{nombre}  {ult.fraccion * 100:.1f} %", (ult.L, ult.fraccion * 100),
                    xytext=(8, 0), textcoords="offset points", va="center",
                    color=t["ink"], fontsize=9)
    ax.set_xscale("log"); ax.set_xticks([35, 70, 125, 250])
    ax.set_xticklabels(["35", "70", "125", "250"]); ax.minorticks_off()
    ax.set_xlim(30, 600); ax.set_ylim(-5, 105)
    ax.set_xlabel("latent bits L")
    ax.set_ylabel("masked-bit inference recovered\n(% of the achievable, p = 0.10)")
    ax.legend(loc="center", bbox_to_anchor=(0.42, 0.42), fontsize=8.5)
    fig.tight_layout()
    guarda(fig, "masked_inference", modo)


# --------------------------------------------------------------------------- 3
def fig_escala(modo):
    t = TEMAS[modo]; estilo(t)
    ruta = os.path.join(D, "calibracion", "gate_test3_s0.json")
    r = json.load(open(ruta))["resultados"]
    # color follows the variant, fixed here; the validated one takes slot 1
    nombres = {"batchnorm_sinafin": ("BatchNorm, no affine", 0), "tanh": ("tanh", 1),
               "layernorm_sinafin": ("LayerNorm, no affine", 2),
               "layernorm": ("LayerNorm, affine", 3)}
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for v in sorted(r, key=lambda v: nombres[v["variante"]][1]):
        nombre, k = nombres[v["variante"]]
        cu = pd.DataFrame(v["curva"])
        ax.plot(cu.ep, piso(cu.ber), "-", color=t["s"][k],
                label=f"{nombre}: final BER {v['final_test']:.4f}, "
                      f"max |pre-act.| {v['final_pre_max']:.1f}")
    ax.set_yscale("log"); ax.set_ylim(PISO * 0.7, 0.8)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation BER")
    ax.text(5, PISO * 1.15, "0 (exact)", color=t["ink2"], fontsize=8)
    ax.set_title("oversampled source, 250 latent bits for 125 bits of entropy: BER = 0 is reachable",
                 loc="left", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8.5)
    fig.tight_layout()
    guarda(fig, "scale_instability", modo)


if __name__ == "__main__":
    for modo in ("light", "dark"):
        for f in (fig_viabilidad, fig_tapados, fig_escala):
            try:
                f(modo)
            except FileNotFoundError as e:
                print(f"[skip] {f.__name__}: falta {e.filename}")
