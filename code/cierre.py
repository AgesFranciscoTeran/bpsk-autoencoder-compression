#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CIERRE DEL PROYECTO -- tres experimentos.

  --stage paridad   Convierte en demostracion la hipotesis de por que falla 'code'.
                    Separa DOS dificultades que hasta ahora estaban mezcladas:
                    (a) aprender XOR de grado d, y (b) encontrar el subconjunto
                    correcto entre n_in bits. Variando n_in se aisla cual manda.

  --stage conv      Encoder convolucional 1D frente al MLP. Prediccion:
                    debe ganar en 'oversamp' (periodo 4) y 'markov' (correlacion
                    local), y NO cambiar nada en 'lowdim' ni 'code' (W y P son
                    matrices aleatorias: no hay localidad que explotar). Esas dos
                    ultimas son el CONTROL del experimento.

  --stage datos     Escalado de datos en lowdim L=70. Con PASOS FIJOS, no epocas
                    fijas: si se fijan epocas, mas datos = mas pasos y no se
                    distingue el efecto de los datos del de la optimizacion.

Config validada del proyecto: BatchNorm1d(affine=False) + lr=1e-3, pasos fijos,
validacion separada y mejor checkpoint (el bucle `entrena` de ae_telecom_v4.py,
compartido con el barrido principal). La vara se lee de data/baselines_clasicos.csv.

Uso:
    python3 code/cierre.py --stage paridad --device cuda
    python3 code/cierre.py --stage conv    --device cuda --seeds 0 1 2 3
    python3 code/cierre.py --stage datos   --device cuda
    python3 code/cierre.py --stage all     --device cuda      # -> data/cierre/
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ae_telecom_v4 as A


# =========================================================================== #
# ETAPA 1: DIAGNOSTICO DE PARIDAD
# =========================================================================== #
def stage_paridad(cfg, out):
    """
    Entrena un MLP para predecir el XOR (producto de signos) de un subconjunto
    de d bits, entre n_in bits de entrada.

    La clave del diseno: variar n_in separa dos cosas.
      - Si falla en d=3 incluso con n_in=10, el problema es la PARIDAD.
      - Si aprende con n_in=10 pero falla con n_in=500, el problema es la
        BUSQUEDA del subconjunto.
    El AE sobre 'code' enfrenta las dos a la vez, con n_in=500 y d=3.
    """
    dev = cfg["device"]
    print(f"\n{'='*74}\nETAPA 1 - PARIDAD: que impide aprender XOR de grado d?\n{'='*74}")
    print(f"{'n_in':>6s} {'d':>3s} {'acc_train':>10s} {'acc_test':>9s}  veredicto")
    filas = []
    for n_in in cfg["par_nin"]:
        for d in cfg["par_grados"]:
            rng = np.random.default_rng(cfg["seed"])
            sub = rng.choice(n_in, size=d, replace=False)
            def gen(n):
                B = 2.0 * rng.integers(0, 2, (n, n_in)).astype(np.float32) - 1.0
                y = (B[:, sub].prod(1) > 0).astype(np.float32)
                return torch.from_numpy(B), torch.from_numpy(y)
            Xtr, ytr = gen(cfg["par_train"]); Xte, yte = gen(20000)
            Xtr, ytr, Xte, yte = Xtr.to(dev), ytr.to(dev), Xte.to(dev), yte.to(dev)

            torch.manual_seed(cfg["seed"])
            net = nn.Sequential(nn.Linear(n_in, 512), nn.ReLU(),
                                nn.Linear(512, 512), nn.ReLU(),
                                nn.Linear(512, 1)).to(dev)
            n, bs = Xtr.shape[0], 1024
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
            sch = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=1e-3, total_steps=cfg["par_epochs"] * max(1, n // bs),
                pct_start=0.1)
            for ep in range(cfg["par_epochs"]):
                perm = torch.randperm(n, device=dev)
                for i in range(0, n - bs + 1, bs):
                    idx = perm[i:i + bs]
                    loss = F.binary_cross_entropy_with_logits(
                        net(Xtr[idx]).squeeze(1), ytr[idx])
                    opt.zero_grad(set_to_none=True); loss.backward()
                    opt.step(); sch.step()
            with torch.no_grad():
                atr = ((net(Xtr).squeeze(1) > 0).float() == ytr).float().mean().item()
                ate = ((net(Xte).squeeze(1) > 0).float() == yte).float().mean().item()
            v = "APRENDE" if ate > 0.95 else ("parcial" if ate > 0.6 else "FALLA (azar)")
            memo = " [memoriza]" if atr - ate > 0.15 else ""
            print(f"{n_in:6d} {d:3d} {atr:10.4f} {ate:9.4f}  {v}{memo}")
            filas.append(dict(n_in=n_in, grado=d, acc_train=atr, acc_test=ate))
            del Xtr, ytr, Xte, yte
            if dev == "cuda": torch.cuda.empty_cache()

    json.dump(filas, open(os.path.join(out, "paridad.json"), "w"), indent=1)

    print("\n  INTERPRETACION:")
    for d in cfg["par_grados"]:
        acc = {r["n_in"]: r["acc_test"] for r in filas if r["grado"] == d}
        chico = acc.get(min(cfg["par_nin"]), 0); grande = acc.get(max(cfg["par_nin"]), 0)
        if d == 1: continue
        if chico > 0.95 and grande < 0.6:
            print(f"    d={d}: aprende con n_in chico, falla con n_in grande "
                  f"-> el cuello es la BUSQUEDA del subconjunto")
        elif chico < 0.6:
            print(f"    d={d}: falla incluso con n_in chico -> el cuello es la PARIDAD misma")
        elif grande > 0.95:
            print(f"    d={d}: aprende siempre -> este grado NO es una barrera")
    return filas


# =========================================================================== #
# ETAPA 2: ENCODER CONVOLUCIONAL
# =========================================================================== #
class ConvAE(nn.Module):
    """500 -> 250 -> 125 -> 63 (canales 64/128/256) -> Linear -> latente binario."""
    def __init__(self, dim, latent, ch=(64, 128, 256)):
        super().__init__()
        c1, c2, c3 = ch
        self.enc = nn.Sequential(
            nn.Conv1d(1, c1, 7, 2, 3), nn.BatchNorm1d(c1), nn.GELU(),
            nn.Conv1d(c1, c2, 5, 2, 2), nn.BatchNorm1d(c2), nn.GELU(),
            nn.Conv1d(c2, c3, 5, 2, 2), nn.BatchNorm1d(c3), nn.GELU())
        self.enc_fc = nn.Linear(63 * c3, latent)
        self.enc_norm = nn.BatchNorm1d(latent, affine=False)   # config validada
        self.dec_fc = nn.Linear(latent, 63 * c3)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(c3, c2, 5, 2, 2, output_padding=0),
            nn.BatchNorm1d(c2), nn.GELU(),
            nn.ConvTranspose1d(c2, c1, 5, 2, 2, output_padding=1),
            nn.BatchNorm1d(c1), nn.GELU(),
            nn.ConvTranspose1d(c1, 1, 7, 2, 3, output_padding=1))
        self.c3 = c3

    def encode(self, x):
        h = self.enc(x.unsqueeze(1)).flatten(1)
        return A.BinarizeSTE.apply(self.enc_norm(self.enc_fc(h)))

    def decode(self, z):
        h = self.dec_fc(z).view(-1, self.c3, 63)
        return self.dec(h).squeeze(1)

    def forward(self, x):
        return self.decode(self.encode(x))


def entrena(model, Xtr, Xva, Xte, cfg, pasos=None):
    """El bucle validado del arnes: pasos fijos, mejor checkpoint por
       validacion. Devuelve el BER de test en ese checkpoint y la info."""
    model = model.to(cfg["device"])
    c = dict(cfg, steps=pasos or cfg["steps"])
    model, _, info = A.entrena(
        model, lambda m, xb: A.bce(m(xb), xb),
        lambda m: A.ber_hard(A.logits_por_bloques(m, Xva), Xva), Xtr, c)
    return A.ber_hard(A.logits_por_bloques(model, Xte), Xte), info


def particion(fuente, n_train, cfg, seed):
    """train / val / test con la misma fuente; val decide el checkpoint."""
    dev = cfg["device"]
    Xtr, Xrest, meta, _ = A.build_dataset(fuente, n_train, cfg["n_val"] + cfg["n_test"],
                                          500, cfg, seed)
    return (Xtr.to(dev), Xrest[:cfg["n_val"]].to(dev), Xrest[cfg["n_val"]:].to(dev), meta)


def leer_jsonl(ruta):
    if not os.path.exists(ruta):
        return []
    return [json.loads(l) for l in open(ruta) if l.strip()]


def stage_conv(cfg, out):
    dev = cfg["device"]
    print(f"\n{'='*74}\nETAPA 2 - ENCODER CONVOLUCIONAL vs MLP\n{'='*74}")
    print("  Prediccion: gana en oversamp (periodo 4) y markov (correlacion local).")
    print("  CONTROL: no debe cambiar nada en lowdim ni code (W y P son aleatorias,")
    print("  no hay localidad que explotar). Si cambia ahi, algo esta mal.\n")
    print(f"{'fuente':9s} {'L':>4s} {'s':>2s} {'MLP':>9s} {'Conv':>9s} {'vara':>9s} {'mejora':>9s}")
    ruta = os.path.join(out, "conv.jsonl")
    hechos = {(r["fuente"], r["L"], r["seed"]) for r in leer_jsonl(ruta)}
    for seed in cfg["seeds"]:
        for fuente in cfg["conv_fuentes"]:
            if all((fuente, L, seed) in hechos for L in cfg["conv_latentes"]):
                continue
            Xtr, Xva, Xte, _ = particion(fuente, cfg["n_train"], cfg, seed)
            for L in cfg["conv_latentes"]:
                if (fuente, L, seed) in hechos:
                    continue
                torch.manual_seed(seed)
                b1, i1 = entrena(A.PlainAE(500, L, 500, cfg["hidden"], cfg["depth"]),
                                 Xtr, Xva, Xte, cfg)
                torch.manual_seed(seed)
                b2, i2 = entrena(ConvAE(500, L), Xtr, Xva, Xte, cfg)
                vara = cfg["varas"].get((fuente, L), float("nan"))
                mej = (b1 - b2) / max(b1, 1e-12) * 100
                print(f"{fuente:9s} {L:4d} {seed:2d} {b1:9.4f} {b2:9.4f} {vara:9.4f} {mej:8.1f}%",
                      flush=True)
                A.append_fsync(ruta, [dict(fuente=fuente, L=L, seed=seed, ber_mlp=b1,
                                           ber_conv=b2, vara=vara, mejora_pct=mej,
                                           best_step_mlp=i1["best_step"],
                                           best_step_conv=i2["best_step"])])
                if dev == "cuda": torch.cuda.empty_cache()
            del Xtr, Xva, Xte
            if dev == "cuda": torch.cuda.empty_cache()
    filas = leer_jsonl(ruta)

    print("\n  Mejora media de la convolucion por fuente (media sobre L y semillas):")
    for f in cfg["conv_fuentes"]:
        r = [x["mejora_pct"] for x in filas if x["fuente"] == f]
        if r:
            print(f"    {f:9s} {np.mean(r):+6.1f}%  (n={len(r)})")
    return filas


# =========================================================================== #
# ETAPA 3: ESCALADO DE DATOS
# =========================================================================== #
def stage_datos(cfg, out):
    """
    PASOS FIJOS, datos variables. Si se fijaran epocas, mas datos daria mas
    pasos y no se podria separar el efecto de los datos del de la optimizacion.
    """
    dev = cfg["device"]
    print(f"\n{'='*74}\nETAPA 3 - ESCALADO DE DATOS (lowdim L=70), pasos FIJOS\n{'='*74}")
    print(f"  pasos fijos = {cfg['pasos_fijos']} en todas las corridas\n")
    print(f"{'n_train':>10s} {'s':>2s} {'BER':>9s} {'@step':>7s} {'epocas eq':>10s}")
    ruta = os.path.join(out, "datos.jsonl")
    hechos = {(r["n_train"], r["seed"]) for r in leer_jsonl(ruta)}
    for seed in cfg["seeds"]:
        for n_tr in cfg["datos_n"]:
            if (n_tr, seed) in hechos:
                continue
            Xtr, Xva, Xte, _ = particion("lowdim", n_tr, cfg, seed)
            torch.manual_seed(seed)
            m = A.PlainAE(500, 70, 500, cfg["hidden"], cfg["depth"])
            b, info = entrena(m, Xtr, Xva, Xte, cfg, pasos=cfg["pasos_fijos"])
            eq = cfg["pasos_fijos"] * cfg["batch"] / n_tr
            print(f"{n_tr:10d} {seed:2d} {b:9.4f} {info['best_step']:7d} {eq:10.1f}", flush=True)
            A.append_fsync(ruta, [dict(n_train=n_tr, seed=seed, ber=b, pasos=cfg["pasos_fijos"],
                                       epocas_equiv=eq, **info)])
            del Xtr, Xva, Xte, m
            if dev == "cuda": torch.cuda.empty_cache()
    filas = leer_jsonl(ruta)
    for n_tr in cfg["datos_n"]:
        b = [f["ber"] for f in filas if f["n_train"] == n_tr]
        if b:
            sd = np.std(b, ddof=1) if len(b) > 1 else 0.0
            print(f"  n_train={n_tr:8d}: {np.mean(b):.4f} +/- {sd:.4f}  (n={len(b)})")
    return filas


# =========================================================================== #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "paridad", "conv", "datos"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--outdir", default=os.path.join(A.RAIZ, "data", "cierre"))
    ap.add_argument("--seed", type=int, default=0, help="semilla de la etapa paridad")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3],
                    help="semillas de las etapas conv y datos")
    ap.add_argument("--quick", action="store_true",
                    help="humo: pasos cortos; escribe en <outdir>_smoke por construccion")
    a = ap.parse_args()
    dev = a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu"
    if a.quick:
        a.outdir = a.outdir.rstrip("/") + "_smoke"
    os.makedirs(a.outdir, exist_ok=True)
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    v = A.cargar_varas()
    cfg = dict(
        dim=500, k=32, markov_p=0.05, oversample=4, device=dev, seed=a.seed,
        seeds=a.seeds, hidden=1536, depth=4, batch=4096, lr=1e-3, wd=1e-4,
        steps=30000, n_train=400000, n_val=20000, n_test=40000,
        # etapa 1
        par_nin=[10, 100, 500], par_grados=[1, 2, 3, 4],
        par_train=400000, par_epochs=60,
        # etapa 2
        conv_fuentes=["oversamp", "markov", "lowdim", "code"],
        conv_latentes=[70, 125],
        varas={(r.regime, int(r.latent_bits)): float(r.vara) for r in v.itertuples()},
        # etapa 3
        datos_n=[200000, 400000, 800000, 1600000], pasos_fijos=30000,
    )
    if a.quick:
        cfg.update(steps=200, pasos_fijos=200, n_train=20000, par_train=20000, par_epochs=1,
                   par_nin=[10], datos_n=[20000, 40000], seeds=a.seeds[:1])
    print(f"[device] {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else ""))
    t0 = time.time()
    if a.stage in ("all", "paridad"): stage_paridad(cfg, a.outdir)
    if a.stage in ("all", "conv"):    stage_conv(cfg, a.outdir)
    if a.stage in ("all", "datos"):   stage_datos(cfg, a.outdir)
    print(f"\nTiempo total: {time.time()-t0:.0f}s  (salidas en {a.outdir})")


if __name__ == "__main__":
    main()
