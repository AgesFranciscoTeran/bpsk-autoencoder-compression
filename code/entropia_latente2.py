#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ENTROPIA DEL LATENTE v2 -- estimador correcto.

CORRIGE un error de la v1: la aproximacion H_conjunta ~ H_marginal - sum I(i;j)
solo vale para dependencias en arbol. Con 250 bits (31125 pares) sobrecuenta la
informacion compartida y produce resultados imposibles (0 bits para un latente
que reconstruye una fuente de 125 bits).

Metodo correcto (el de la compresion aprendida, Balle et al. 2017): entrenar un
modelo AUTOREGRESIVO sobre los bits del latente. Su entropia cruzada de test es
la longitud de codigo realmente alcanzable, y es una cota SUPERIOR valida de
H(z) que se aprieta segun mejore el modelo.

Se reportan:
  H_marginal   suma de entropias por bit (cota superior burda)
  H_lineal     modelo autoregresivo LINEAL causal (captura dependencias lineales)
  H_gru        modelo autoregresivo GRU (captura no lineales)
  cota inferior de Fano:  H(z) >= H(x) - n*Hb(BER)

La cota inferior es la verificacion de cordura: cualquier estimacion por debajo
de ella es imposible y el script lo marca.

Uso:
    python3 code/entropia_latente2.py --device cuda             # los 5 puntos
    python3 code/entropia_latente2.py --puntos markov:250       # uno
    # -> data/entropia_latente/entropia_<fuente>_L<L>_s<seed>.json
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ae_telecom_v4 as A


def Hb(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


class ARLineal(nn.Module):
    """Predice el bit i a partir de los bits < i con una matriz triangular."""
    def __init__(self, L):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(L, L))
        self.b = nn.Parameter(torch.zeros(L))
        self.register_buffer("mask", torch.tril(torch.ones(L, L), diagonal=-1))

    def forward(self, B):                      # B en {0,1}, (n, L)
        x = 2.0 * B - 1.0
        return x @ (self.W * self.mask).t() + self.b


class ARGru(nn.Module):
    """GRU causal: el estado tras el bit i-1 predice el bit i."""
    def __init__(self, L, h=256):
        super().__init__()
        self.emb = nn.Linear(1, 32)
        self.gru = nn.GRU(32, h, batch_first=True)
        self.out = nn.Linear(h, 1)
        self.h0 = nn.Parameter(torch.zeros(1, 1, h))

    def forward(self, B):
        n, L = B.shape
        x = (2.0 * B - 1.0).unsqueeze(-1)
        e = self.emb(x[:, :-1])                       # entradas: bits 0..L-2
        h0 = self.h0.expand(-1, n, -1).contiguous()
        y, _ = self.gru(e, h0)
        lg = self.out(y).squeeze(-1)                  # predice bits 1..L-1
        p0 = torch.zeros(n, 1, device=B.device)       # bit 0: sin contexto
        return torch.cat([p0, lg], 1)


def entropia_ar(modelo, Btr, Bte, dev, epochs=60, lr=3e-3, bs=1024):
    modelo = modelo.to(dev)
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=1e-5)
    n = Btr.shape[0]
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(epochs):
        modelo.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n - bs + 1, bs):
            b = Btr[perm[i:i + bs]]
            loss = F.binary_cross_entropy_with_logits(modelo(b), b)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sch.step()
    modelo.eval()
    with torch.no_grad():
        # entropia cruzada en BITS por vector = longitud de codigo alcanzable
        ce = F.binary_cross_entropy_with_logits(modelo(Bte), Bte, reduction="sum")
        return float(ce.item() / Bte.shape[0] / np.log(2))


PUNTOS = [("oversamp", 250), ("markov", 250), ("markov", 70), ("lowdim", 70), ("lowdim", 35)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--puntos", nargs="*", default=[f"{f}:{L}" for f, L in PUNTOS],
                    help="fuente:L, p.ej. markov:250")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--ar-epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default=os.path.join(A.RAIZ, "data", "entropia_latente"))
    a = ap.parse_args()
    dev = a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu"
    os.makedirs(a.outdir, exist_ok=True)
    for punto in a.puntos:
        fuente, L = punto.split(":")
        r = un_punto(fuente, int(L), a, dev)
        ruta = os.path.join(a.outdir, f"entropia_{fuente}_L{L}_s{a.seed}.json")
        json.dump(r, open(ruta, "w"), indent=1)
        print(f"  [guardado] {ruta}\n")


def un_punto(fuente, latent, a, dev):
    """Entrena el AE con el protocolo validado y estima la entropia de su latente."""
    cfg = dict(dim=500, k=32, markov_p=0.05, oversample=4, device=dev, seed=a.seed,
               hidden=1536, depth=4, batch=4096, lr=1e-3, wd=1e-4, steps=a.steps)
    # train / val (checkpoint) / test; el test se parte despues en dos mitades
    # para entrenar y evaluar el modelo autoregresivo sobre el latente
    Xtr, Xrest, meta, _ = A.build_dataset(fuente, 200000, 60000, 500, cfg, a.seed)
    Xva, Xte = Xrest[:20000].to(dev), Xrest[20000:].to(dev)
    Xtr = Xtr.to(dev)

    print("=" * 74)
    print(f"ENTROPIA DEL LATENTE v2 | {fuente} (H fuente = {meta['entropy_bits']:.1f} bits)")
    print(f"latente = {latent} bits | pasos AE = {a.steps}")
    print("=" * 74)

    # --- entrenar el AE (bucle validado del arnes) ---
    torch.manual_seed(a.seed)
    m = A.PlainAE(500, latent, 500, cfg["hidden"], cfg["depth"]).to(dev)
    t0 = time.time()
    m, _, info = A.entrena(m, lambda mm, xb: A.bce(mm(xb), xb),
                           lambda mm: A.ber_hard(A.logits_por_bloques(mm, Xva), Xva), Xtr, cfg)
    with torch.no_grad():
        ber = A.ber_hard(A.logits_por_bloques(m, Xte), Xte)
        Z = A.logits_por_bloques(m.encode, Xte)
    print(f"\n  BER de test: {ber:.6f}  @step {info['best_step']}  (AE en {time.time()-t0:.0f}s)")
    a.latent = latent

    B = (Z > 0).float()
    Btr, Bte = B[:20000], B[20000:]
    p = B.mean(0).cpu().numpy()
    Hm = float(Hb(p).sum())

    # --- cota inferior de Fano (verificacion de cordura) ---
    Hx = meta["entropy_bits"]
    piso = max(0.0, Hx - 500 * float(Hb(max(ber, 1e-12))))

    print(f"  bits muertos: {int(((p < 0.01) | (p > 0.99)).sum())} de {a.latent}")
    print(f"\n  estimando modelos autoregresivos ({a.ar_epochs} epocas)...", flush=True)
    torch.manual_seed(0)
    Hl = entropia_ar(ARLineal(a.latent), Btr, Bte, dev, a.ar_epochs)
    torch.manual_seed(0)
    Hg = entropia_ar(ARGru(a.latent), Btr, Bte, dev, a.ar_epochs)
    Hbest = min(Hl, Hg)

    print(f"\n  {'medida':<34s} {'bits':>8s} {'tasa':>8s}")
    print(f"  {'-'*52}")
    print(f"  {'nominal (L)':<34s} {a.latent:8d} {a.latent/500:8.3f}")
    print(f"  {'H marginal (cota sup. burda)':<34s} {Hm:8.1f} {Hm/500:8.3f}")
    print(f"  {'H con modelo AR lineal':<34s} {Hl:8.1f} {Hl/500:8.3f}")
    print(f"  {'H con modelo AR GRU':<34s} {Hg:8.1f} {Hg/500:8.3f}")
    print(f"  {'cota INFERIOR de Fano':<34s} {piso:8.1f} {piso/500:8.3f}")
    print(f"  {'entropia de la fuente':<34s} {Hx:8.1f} {Hx/500:8.3f}")

    print()
    if Hbest < piso - 0.5:
        print(f"  [!!] IMPOSIBLE: la estimacion ({Hbest:.1f}) esta por debajo de la")
        print(f"       cota de Fano ({piso:.1f}). El modelo AR esta sobreajustando")
        print("       o hay un error. NO usar este numero.")
    else:
        ahorro = (a.latent - Hbest) / a.latent * 100
        print(f"  Mejor cota superior valida: {Hbest:.1f} bits (tasa {Hbest/500:.3f})")
        print(f"  Ahorro por codificacion entropica: {ahorro:.1f}% ({a.latent-Hbest:.0f} bits)")
        if ahorro > 10:
            print("  -> La tasa nominal SOBREESTIMA el coste. Vale la pena regraficar")
            print("     el mapa de viabilidad con la tasa efectiva.")
        else:
            print("  -> El latente ya es casi incompresible. La tasa nominal es honesta.")

    return dict(fuente=fuente, L=a.latent, seed=a.seed, H_fuente=Hx,
                L_sobre_H=a.latent / Hx, ber_test=ber, best_step=info["best_step"],
                H_marginal=Hm, H_ar_lineal=Hl, H_ar_gru=Hg, H_mejor=Hbest,
                cota_fano=piso, redundancia_pct=(a.latent - Hbest) / a.latent * 100,
                fano_violada=bool(Hbest < piso - 0.5),
                bits_muertos=int(((p < 0.01) | (p > 0.99)).sum()))


if __name__ == "__main__":
    main()
