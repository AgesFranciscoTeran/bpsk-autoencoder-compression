#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Every results table of the documentation, computed from data/ and printed as
Markdown. The docs are written by copying from this output, never by hand:
a number in the text that this script does not print has no source.

    python3 code/tablas_resultados.py > data/tablas_resultados.md

Conventions: mean over seeds, ± one standard deviation across seeds, and
`k/n` = seeds in which that configuration beats the classical baseline. A
configuration "wins" only with n/n, for an architecture fixed in advance.
"""
import glob, json, os
import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(R, "data")
FEC = 1e-2


def ms(s, nd=4):
    s = pd.Series(s, dtype=float)
    sd = s.std(ddof=1) if len(s) > 1 else 0.0
    return f"{s.mean():.{nd}f} ± {sd:.{nd}f}"


def tabla(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def titulo(t):
    print(f"\n\n## {t}\n")


def varas():
    v = pd.read_csv(os.path.join(D, "baselines_clasicos.csv"))
    return {(r.fuente, int(r.latente_bits)): float(r.ber_baseline) for r in v.itertuples()}


V = varas()
BAR = pd.read_json(os.path.join(D, "barrido", "v4_resultados.jsonl"), lines=True)
RBM = pd.read_csv(os.path.join(D, "rbm_stack", "rbm_stack.csv"))


def gana(s, vara):
    return f"{int((pd.Series(s) < vara).sum())}/{len(s)}"


# --------------------------------------------------------------------------- 1
def t_viabilidad():
    titulo("1. Viability against the FEC threshold (main sweep, wide MLP, mode `direct`)")
    d = BAR[BAR.train_mode == "direct"].groupby(["regime", "latent_bits"]).test_ber.mean()
    n = len(d)
    filas = [("good without FEC", "BER < 10⁻³", int((d < 1e-3).sum())),
             ("usable with FEC", "BER < 10⁻²", int((d < 1e-2).sum())),
             ("marginal", "BER < 10⁻¹", int((d < 1e-1).sum())),
             ("unusable", "BER ≥ 10⁻¹", int((d >= 1e-1).sum()))]
    print(tabla(pd.DataFrame([(a, b, f"{c}/{n}") for a, b, c in filas],
                             columns=["category", "criterion", "points (cumulative)"])))
    bajo = d[d < 1e-2]
    print(f"\nBelow 10⁻²: {', '.join(f'{r} L={L} ({v:.4f})' for (r, L), v in bajo.items())}")


# --------------------------------------------------------------------------- 2
def candidatos():
    """Every architecture fixed in advance, per (source, L): list of seed BERs."""
    c = {}
    for (f, L, t), g in BAR.groupby(["regime", "latent_bits", "train_mode"]):
        c.setdefault((f, int(L)), {})[f"wide MLP ({t})"] = g.sort_values("seed").test_ber.values
    nombre = {"ladder_random": "ladder, random init", "stacked_ae": "ladder + AE pretraining",
              "stacked_rbm": "ladder + RBM pretraining"}
    for (f, L, a), g in RBM.groupby(["fuente", "L", "arm"]):
        c.setdefault((f, int(L)), {})[nombre[a]] = g.sort_values("seed").ber_test.values
    return c


def t_victorias():
    titulo("2. Where an autoencoder beats the classical baseline (n/n seeds)")
    c = candidatos()
    filas = []
    for (f, L), arqs in sorted(c.items()):
        if f == "random":
            continue
        vara = V[(f, L)]
        ganan = {a: s for a, s in arqs.items() if (s < vara).all()}
        a0, s0 = min(arqs.items(), key=lambda kv: kv[1].mean())
        if vara == 0 and s0.mean() < 1e-3:
            filas.append((f"`{f}`", L, f"{s0.mean():.4f} ± {s0.std(ddof=1):.4f}", a0,
                          f"{vara:.4f}", "—", "tie at ≈ 0", 0))
        elif ganan:
            a, s = min(ganan.items(), key=lambda kv: kv[1].mean())
            filas.append((f"`{f}`", L, f"**{s.mean():.4f}** ± {s.std(ddof=1):.4f}", a,
                          f"{vara:.4f}", f"{vara - s.mean():+.4f}",
                          f"{(vara - s.mean()) / vara * 100:.0f} %", len(ganan)))
        else:
            a, s = min(arqs.items(), key=lambda kv: kv[1].mean())
            filas.append((f"`{f}`", L, f"{s.mean():.4f} ± {s.std(ddof=1):.4f}", a,
                          f"{vara:.4f}", f"{vara - s.mean():+.4f}", "loses", 0))
    print(tabla(pd.DataFrame(filas, columns=["source", "L", "best autoencoder", "architecture",
                                             "baseline", "margin", "relative",
                                             "architectures winning n/n"])))
    print("\n'best autoencoder' is the lowest mean among the architectures that win in every "
          "seed; if none does, the lowest mean overall.")


def t_por_arquitectura():
    titulo("2b. Every architecture, every point (mean ± sd, k/n seeds beating the baseline)")
    c = candidatos()
    arqs = sorted({a for d in c.values() for a in d})
    filas = []
    for (f, L), d in sorted(c.items()):
        fila = [f"`{f}`", L, f"{V[(f, L)]:.4f}"]
        for a in arqs:
            s = d.get(a)
            fila.append("—" if s is None else f"{s.mean():.4f} ({gana(s, V[(f, L)])})")
        filas.append(fila)
    print(tabla(pd.DataFrame(filas, columns=["source", "L", "baseline"] + arqs)))


# --------------------------------------------------------------------------- 3
def t_umbral():
    titulo("3. The point closest to the threshold: Markov L=250, ladder + RBM")
    u = pd.DataFrame(json.load(open(os.path.join(D, "umbral", "umbral.json"))))
    filas = []
    for lr, g in u.groupby("lr", sort=False):
        filas.append((f"`lr = {lr:g}`", ms(g.ber), ms(g.ber_top90), ms(g.ber_top50),
                      f"{int((g.ber < FEC).sum())}/{len(g)}",
                      f"{int((g.ber_top90 < FEC).sum())}/{len(g)}",
                      f"{g.step.median():.0f}"))
    print(tabla(pd.DataFrame(filas, columns=["fine-tuning", "BER", "BER top 90 %",
                                             "BER top 50 %", "BER < 10⁻²",
                                             "top 90 % < 10⁻²", "best step (median)"])))
    g = u[u.lr == u.lr.max()]
    resto = (g.ber - 0.9 * g.ber_top90) / 0.1
    print(f"\nLeast-confident 10 % of bits (lr = {u.lr.max():g}): BER ≈ {resto.mean():.3f}")


# --------------------------------------------------------------------------- 4
def t_preentrenamiento():
    titulo("4. Layer-wise pretraining (narrow ladder, 4 seeds)")
    filas = []
    for (f, L), g in RBM.groupby(["fuente", "L"]):
        p = g.pivot(index="seed", columns="arm", values="ber_test")
        rel = lambda c: (p.ladder_random.mean() - p[c].mean()) / p.ladder_random.mean() * 100
        filas.append((f"`{f}`", L, f"{p.ladder_random.mean():.4f}",
                      f"{p.stacked_ae.mean():.4f} ({rel('stacked_ae'):+.1f} %, "
                      f"{int((p.stacked_ae < p.ladder_random).sum())}/{len(p)})",
                      f"{p.stacked_rbm.mean():.4f} ({rel('stacked_rbm'):+.1f} %, "
                      f"{int((p.stacked_rbm < p.ladder_random).sum())}/{len(p)})",
                      f"{V[(f, L)]:.4f}"))
    print(tabla(pd.DataFrame(filas, columns=["source", "L", "random init",
                                             "AE pretraining (vs random, seeds better)",
                                             "RBM pretraining (vs random, seeds better)",
                                             "baseline"])))
    est = RBM.assign(d=RBM.ber_test_final - RBM.ber_test)
    print(f"\nfinal − best checkpoint, ladder_random: max {est[est.arm == 'ladder_random'].d.max():+.4f}"
          f" (lowdim/markov: {est[(est.arm == 'ladder_random') & (est.fuente != 'code')].d.max():+.4f})")


# --------------------------------------------------------------------------- 5
def t_confundido():
    titulo("5. Architecture × rate: wide MLP vs narrow ladder, identical protocol")
    c = pd.DataFrame(json.load(open(os.path.join(D, "confundido", "confundido.json"))))
    filas = []
    for (f, L), g in c.groupby(["fuente", "L"], sort=False):
        a = g[g.modelo == "ancho"]; e = g[g.modelo == "escalera"]
        filas.append((f"`{f}`", L, f"{V[(f, L)]:.4f}", f"{a.mejor.mean():.4f} ({gana(a.mejor, V[(f, L)])})",
                      f"{e.mejor.mean():.4f} ({gana(e.mejor, V[(f, L)])})",
                      f"{a.inestabilidad.max():+.4f}", f"{e.inestabilidad.max():+.4f}",
                      f"{a.step.median():.0f} / {e.step.median():.0f}"))
    print(tabla(pd.DataFrame(filas, columns=["source", "L", "baseline", "wide MLP (wins)",
                                             "ladder (wins)", "wide: final − best (max)",
                                             "ladder: final − best (max)",
                                             "best step, wide / ladder"])))


# --------------------------------------------------------------------------- 6
def t_code():
    titulo("6. The negative result on algebraic redundancy (`code`)")
    d = BAR[(BAR.regime == "code") & (BAR.latent_bits == 250)]
    filas = [("copy the 250 systematic bits, guess the parity", "0.2500", "—")]
    for t, g in d.groupby("train_mode"):
        filas.append((f"autoencoder, wide MLP (`{t}`)", ms(g.test_ber),
                      f"{(0.25 - g.test_ber.mean()) / 0.25 * 100:.0f} %"))
    r = RBM[(RBM.fuente == "code") & (RBM.L == 250)]
    for a, g in r.groupby("arm"):
        filas.append((f"autoencoder, ladder `{a}`", ms(g.ber_test),
                      f"{(0.25 - g.ber_test.mean()) / 0.25 * 100:.0f} %"))
    filas.append(("oracle that knows the parity matrix", "0.0000", "100 %"))
    print(tabla(pd.DataFrame(filas, columns=["strategy at L = 250", "BER",
                                             "share of the way from trivial to optimal"])))
    pr = pd.DataFrame(json.load(open(os.path.join(D, "cierre", "paridad.json"))))
    print("\nSupervised parity diagnostic (test accuracy; 0.5 = chance):\n")
    p = pr.pivot(index="grado", columns="n_in", values="acc_test")
    p.columns = [f"n_in = {c}" for c in p.columns]
    print(tabla(p.reset_index().rename(columns={"grado": "degree"}).round(4)))
    f = BAR[BAR.train_mode == "direct"].groupby(["regime", "latent_bits"]).agg(
        b=("test_ber", "mean"), t=("ber_top90", "mean"))
    fc = (f.b / f.t)
    print(f"\nBER / BER-top90, direct: code {fc['code'].min():.2f}–{fc['code'].max():.2f}×, "
          f"markov {fc['markov'].min():.2f}–{fc['markov'].max():.2f}×")


# --------------------------------------------------------------------------- 7
def t_tapados():
    titulo("7. Masked-bit inference against its achievable ceiling (p = 0.10)")
    d = json.load(open(os.path.join(D, "varas_tapados.json")))
    c = pd.DataFrame(d["comparacion"])
    c = c[(c.origen == "factorial") & (c.p == 0.1) & (c.fuente != "random")]
    v = pd.DataFrame(d["varas"]); v = v[v.p == 0.1].set_index("fuente")
    filas = []
    for (f, a), g in c.groupby(["fuente", "arm"]):
        s = g.set_index("L").sort_index()
        filas.append([f"`{f}`", a, f"{v.loc[f, 'vara']:.4f} ({v.loc[f, 'tipo']})"] +
                     [f"{s.loc[L, 'fraccion'] * 100:.1f} %" if L in s.index else "—"
                      for L in (35, 70, 125, 250)])
    print(tabla(pd.DataFrame(filas, columns=["source", "arm", "ceiling (ber_tapados)",
                                             "L=35", "L=70", "L=125", "L=250"])))


# --------------------------------------------------------------------------- 8
def t_conv():
    titulo("8. Convolutional encoder vs MLP (4 seeds)")
    c = pd.read_json(os.path.join(D, "cierre", "conv.jsonl"), lines=True)
    filas = []
    for (f, L), g in c.groupby(["fuente", "L"], sort=False):
        mej = (g.ber_mlp - g.ber_conv) / g.ber_mlp.clip(lower=1e-12) * 100
        filas.append((f"`{f}`", L, ms(g.ber_mlp), ms(g.ber_conv),
                      f"{mej.mean():+.1f} %" if g.ber_mlp.mean() > 1e-3 else "both ≈ 0",
                      f"{int((g.ber_conv < g.ber_mlp).sum())}/{len(g)}", f"{V[(f, L)]:.4f}",
                      gana(g.ber_conv, V[(f, L)])))
    print(tabla(pd.DataFrame(filas, columns=["source", "L", "MLP", "conv", "conv vs MLP",
                                             "conv better", "baseline", "conv wins"])))


# --------------------------------------------------------------------------- 9
def t_escala():
    titulo("9. Scale instability of binary latents (oversamp, L = 250)")
    r = json.load(open(os.path.join(D, "calibracion", "gate_test3_s0.json")))["resultados"]
    nombres = {"tanh": "tanh", "layernorm": "LayerNorm, affine",
               "layernorm_sinafin": "LayerNorm, no affine",
               "batchnorm_sinafin": "BatchNorm, no affine"}
    filas = [(nombres[v["variante"]], f"{v['final_pre_max']:.1f}", f"{v['final_test']:.4f}",
              f"{v['mejor_test']:.4f} @ epoch {v['mejor_ep']}") for v in
             sorted(r, key=lambda v: v["final_pre_max"])]
    print(tabla(pd.DataFrame(filas, columns=["bottleneck", "final max |pre-activation|",
                                             "final BER", "best BER"])))


# --------------------------------------------------------------------------- 10
def t_anidar_entropia_datos():
    titulo("10. Cost of nesting (nested − direct), median over seeds")
    p = BAR.pivot_table(index=["regime", "latent_bits", "seed"], columns="train_mode",
                        values="test_ber")
    c = p.nested - p.direct
    print(f"Overall median {c.median():+.4f}, mean {c.mean():+.4f}, 90th percentile "
          f"{c.quantile(.9):+.4f} (n = {len(c)})\n")
    t = c.groupby(level=["regime", "latent_bits"]).median().unstack().round(4)
    t.columns = [f"L={L}" for L in t.columns]
    print(tabla(t.reset_index().rename(columns={"regime": "source"})))
    s = BAR.groupby(["regime", "train_mode", "latent_bits"]).test_ber.std().groupby("train_mode").max()
    print(f"\nLargest seed-to-seed sd per mode: " + ", ".join(f"{k} {v:.4f}" for k, v in s.items()))

    titulo("11. Redundancy left in the latent (autoregressive model, Fano check)")
    filas = []
    for ruta in sorted(glob.glob(os.path.join(D, "entropia_latente", "*.json"))):
        d = json.load(open(ruta))
        filas.append((f"`{d['fuente']}`", d["L"], f"{d['L_sobre_H']:.2f}",
                      f"{min(d['H_ar_lineal'], d['H_ar_gru']):.1f}",
                      f"{d['cota_fano']:.1f}", f"{d['redundancia_pct']:.1f} %"))
    filas.sort(key=lambda r: -float(r[2]))
    print(tabla(pd.DataFrame(filas, columns=["source", "L", "L / H(source)",
                                             "entropy upper bound (bits)",
                                             "Fano lower bound (bits)", "redundancy"])))

    titulo("12. Data saturation (lowdim L = 70, 30 000 fixed steps)")
    d = pd.read_json(os.path.join(D, "cierre", "datos.jsonl"), lines=True)
    t = d.groupby("n_train").ber.apply(ms).reset_index()
    t["n_train"] = t.n_train.map(lambda n: f"{n // 1000}k")
    print(tabla(t.rename(columns={"ber": "BER"})))


if __name__ == "__main__":
    print("# Results tables, generated by code/tablas_resultados.py from data/")
    for f in (t_viabilidad, t_victorias, t_por_arquitectura, t_umbral, t_preentrenamiento,
              t_confundido, t_code, t_tapados, t_conv, t_escala, t_anidar_entropia_datos):
        try:
            f()
        except FileNotFoundError as e:
            print(f"\n> missing {os.path.relpath(e.filename, R)}: table skipped")
