#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Verificacion post-corrida del barrido principal (ae_telecom_v4.py).

    python3 code/check_v4.py data/barrido

Revisa, en orden, lo que invalidaria todo antes de mirar ningun resultado:

  1. Completitud: todas las (fuente, modo, semilla) con sus 4 escalones; sin NaN.
  2. Controles de sanidad:
       - ninguna fila por debajo de la cota de Shannon (si pasa, hay fuga);
       - 'random' no comprime y su brecha train/test es positiva;
       - monotonia: mas bits nunca da mas BER (por fuente, modo y semilla);
       - calibracion: 'oversamp' L>=125, donde BER ~ 0 es alcanzable.
  3. Resultado principal CON EL MODO FIJO. Elegir el mejor modo por semilla y
     luego promediar es seleccion posterior (bitacora, 25-08-2026): aqui cada
     modo se compara contra la vara por separado, semilla a semilla.
  4. Costo de anidar (nested - direct), por mediana: robusta a una semilla
     colapsada.
  5. Estructura de confianza (BER / BER del 90 % mas confiable).
  6. Estabilidad: cuanto se degrada el modelo entre el mejor checkpoint y el
     final, y en que paso llega el mejor.

La vara es la vigente (Lloyd-Max), leida de data/baselines_clasicos.csv.
Sale con codigo 1 si falla un control de la seccion 1 o 2.
"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ae_telecom_v4 import cargar_varas, LADDER   # noqa: E402

REGIMES = ["random", "oversamp", "markov", "lowdim", "code"]
OK, BAD, WARN = "  OK  ", " FALLA", " AVISO"


def load(outdir):
    rp = os.path.join(outdir, "v4_resultados.jsonl")
    if not os.path.exists(rp) or os.path.getsize(rp) == 0:
        sys.exit(f"[!] falta o esta vacio: {rp}")
    res = pd.read_json(rp, lines=True)
    m = res.merge(cargar_varas(), on=["regime", "latent_bits"], how="left")
    m["sobre_slb"] = m.test_ber - m.slb_ber
    m["gana_vara"] = m.test_ber < m.vara
    m["gap"] = m.test_ber - m.train_ber
    m["degradacion"] = m.test_ber_final - m.test_ber
    return m


def sec(t):
    print("\n" + "=" * 78); print(t); print("=" * 78)


def main(outdir):
    m = load(outdir)
    fallas = 0
    modos = sorted(m.train_mode.unique())
    seeds = sorted(m.seed.unique())

    # ---------------------------------------------------------------- 1
    sec("1. COMPLETITUD")
    print(f"  modos={modos}  semillas={seeds}  filas={len(m)}")
    dup = m.duplicated(["regime", "train_mode", "seed", "latent_bits"]).sum()
    if dup:
        print(f"{BAD} {dup} filas duplicadas (misma fuente, modo, semilla y escalon)")
        fallas += 1
    faltan = [(r, t, s) for r in REGIMES for t in modos for s in seeds
              if len(m[(m.regime == r) & (m.train_mode == t) & (m.seed == s)]) != len(LADDER)]
    if faltan:
        print(f"{WARN} {len(faltan)} combinaciones incompletas (corrida en curso o caida):")
        for r, t, s in faltan[:20]:
            print(f"         {r:9s} {t:8s} s{s}")
    else:
        print(f"{OK} {len(REGIMES)} fuentes x {len(modos)} modos x {len(seeds)} semillas completas")
    nan = m[m.test_ber.isna() | m.train_ber.isna()]
    print(f"{BAD if len(nan) else OK} filas con NaN: {len(nan)}")
    fallas += int(len(nan) > 0)

    # ---------------------------------------------------------------- 2
    sec("2. CONTROLES DE SANIDAD  (si algo falla aqui, el resto no vale)")
    viol = m[m.sobre_slb < -1e-4]
    if len(viol):
        print(f"{BAD} {len(viol)} filas VIOLAN la cota de Shannon: fuga train/test.")
        print(viol[["regime", "train_mode", "seed", "latent_bits", "test_ber", "slb_ber"]]
              .to_string(index=False))
        fallas += 1
    else:
        print(f"{OK} ninguna fila viola la cota de Shannon")

    r = m[m.regime == "random"]
    if len(r):
        peor = r.groupby("latent_bits").test_ber.min()
        mal = [L for L in peor.index if peor[L] < 0.05]
        print(f"{BAD if mal else OK} 'random' " + ("COMPRIME en L=%s: imposible" % mal if mal
                                                    else "no comprime (control negativo)"))
        fallas += int(bool(mal))
        print(f"         brecha train/test media en 'random': {r.gap.mean():+.4f} "
              f"({'memoriza, esperado' if r.gap.mean() > 0 else 'REVISAR'})")

    viol_mono = []
    for (reg, t, s), g in m.groupby(["regime", "train_mode", "seed"]):
        b = g.sort_values("latent_bits").test_ber.values
        if any(b[i + 1] > b[i] + 1e-3 for i in range(len(b) - 1)):
            viol_mono.append((reg, t, s, np.round(b, 4)))
    if viol_mono:
        print(f"{WARN} {len(viol_mono)} violaciones de monotonia (mas bits, mas BER):")
        for v in viol_mono:
            print(f"         {v[0]:9s} {v[1]:8s} s{v[2]}  {v[3]}")
    else:
        print(f"{OK} monotonia en todas las (fuente, modo, semilla)")

    # La calibracion es la del arnes: un autoencoder extremo a extremo (direct,
    # nested). La cascada `stacked` comprime codigos binarios etapa por etapa y
    # puede perder informacion por diseno; se informa, pero no es la prueba.
    cal = m[(m.regime == "oversamp") & (m.latent_bits >= 125)]
    for t in modos:
        c = cal[cal.train_mode == t]
        if c.empty:
            continue
        mx = c.test_ber.max()
        if t in ("direct", "nested"):
            print(f"{OK if mx < 0.005 else BAD} calibracion oversamp L>=125, {t}: "
                  f"BER max {mx:.2e} (debe ser ~0: al AE le sobra capacidad)")
            fallas += int(mx >= 0.005)
        else:
            print(f"  info calibracion oversamp L>=125, {t}: BER max {mx:.2e} "
                  f"(cascada, no es la prueba del arnes)")

    # ---------------------------------------------------------------- 3
    sec("3. RESULTADO PRINCIPAL, MODO FIJO: AE vs vara (Lloyd-Max) vs cota")
    g = (m.groupby(["regime", "train_mode", "latent_bits"])
          .agg(ber=("test_ber", "mean"), sd=("test_ber", "std"), n=("seed", "nunique"),
               gana=("gana_vara", "sum"), vara=("vara", "first"), slb=("slb_ber", "first"))
          .reset_index())
    print(f"{'fuente':9s} {'L':>4s} " + " ".join(f"{t:>17s}" for t in modos)
          + f" {'vara':>8s} {'SLB':>7s}")
    for (reg, L), h in g.groupby(["regime", "latent_bits"]):
        celdas = []
        for t in modos:
            x = h[h.train_mode == t]
            celdas.append("—".rjust(17) if x.empty else
                          f"{x.ber.iloc[0]:.4f}±{np.nan_to_num(x.sd.iloc[0]):.4f} {int(x.gana.iloc[0])}/{x.n.iloc[0]}")
        print(f"{reg:9s} {L:4d} " + " ".join(celdas)
              + f" {h.vara.iloc[0]:8.4f} {h.slb.iloc[0]:7.4f}")
    print("\n  'k/n' = semillas en las que ese modo gana a la vara. Una victoria se")
    print("  afirma solo con n/n en un modo fijado de antemano.")
    for t in modos:
        x = g[(g.train_mode == t) & (g.regime != "random")]
        print(f"  {t:8s}: gana en todas las semillas en {int((x.gana == x.n).sum())}/{len(x)} "
              f"puntos no triviales")

    # ---------------------------------------------------------------- 4
    sec("4. COSTO DE LA ANIDACION (nested - direct), por semilla")
    if {"nested", "direct"} <= set(modos):
        piv = m.pivot_table(index=["regime", "latent_bits", "seed"], columns="train_mode",
                            values="test_ber")
        c = (piv["nested"] - piv["direct"]).dropna()
        print(f"  mediana {c.median():+.4f}  media {c.mean():+.4f}  "
              f"p10 {c.quantile(.1):+.4f}  p90 {c.quantile(.9):+.4f}  (n={len(c)})")
        por = c.groupby(level=["regime", "latent_bits"]).median().unstack()
        print(por.round(4).to_string())
    else:
        print(f"{WARN} faltan modos para comparar")

    # ---------------------------------------------------------------- 5
    sec("5. ESTRUCTURA DE CONFIANZA  (BER / BER del 90 % mas confiable)")
    f = (m[(m.test_ber > 1e-4) & (m.regime != "random")]
         .groupby(["regime", "train_mode", "latent_bits"])
         .agg(ber=("test_ber", "mean"), top90=("ber_top90", "mean")).reset_index())
    f["factor"] = f.ber / f.top90.clip(lower=1e-9)
    print(f.round(4).to_string(index=False))
    print("\n  factor >> 1: los errores se concentran en bits que el propio decoder")
    print("  marca como dudosos -> favorable a FEC de decision blanda. ~1: repartidos.")

    # ---------------------------------------------------------------- 6
    sec("6. ESTABILIDAD  (final - mejor checkpoint; paso del mejor)")
    e = (m.groupby(["regime", "train_mode"])
          .agg(degr_mediana=("degradacion", "median"), degr_max=("degradacion", "max"),
               paso_mediano=("best_step", "median"), paso_min=("best_step", "min"))
          .reset_index())
    print(e.round(4).to_string(index=False))

    out = os.path.join(outdir, "v4_revision.csv")
    m.sort_values(["regime", "train_mode", "seed", "latent_bits"]).to_csv(out, index=False)
    print(f"\n[guardado] {out}")
    print(f"\n{'TODOS LOS CONTROLES PASAN' if fallas == 0 else f'{fallas} CONTROL(ES) FALLAN'}")
    return 1 if fallas else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "data/barrido"))
