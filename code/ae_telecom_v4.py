#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 AUTOENCODERS PARA SENALES BPSK (+/-1, dim 500)  --  ARNES v4, CONFIG VALIDADA
================================================================================
Barrido principal: 5 fuentes x modos de entrenamiento x escalera de 4 escalones
(35 | 70 | 125 | 250 bits), sobre varias semillas.

Protocolo (el mismo de rbm_stack.py, confundido.py, denoising.py, combinado.py):

  * Latente binario con straight-through. Antes de binarizar,
    BatchNorm1d(affine=False): controla la inestabilidad de escala que destruia
    la solucion con tanh (gate_test3.py). `--cuello tanh` reproduce la version
    original de v4 y queda solo como referencia historica.
  * AdamW + OneCycle, lr = 1e-3, PASOS FIJOS (30 000 en modo full).
  * Validacion SEPARADA de test. Se guarda el mejor checkpoint segun
    validacion y se reporta su BER de test (y el BER final, para medir cuanto
    se degrada el entrenamiento despues del pico).
  * Semillas: cada semilla fija a la vez la instancia de la fuente (W, P) y la
    inicializacion del modelo.

La vara clasica NO se calcula aqui. Se lee de data/baselines_clasicos.csv, que
generan vara_definitiva.py + consolidar_varas.py (Lloyd-Max). La version
anterior de este archivo calculaba PCA con un cuantizador min/max cuyo rango
crece con el numero de muestras: era la vara retractada, y se elimino para que
no pueda volver.

Modos de entrenamiento:
  nested   un solo modelo; cualquier prefijo del latente es decodificable
           (refinamiento sucesivo, codec compatible en tasa).
  direct   un autoencoder independiente por escalon (control).
  stacked  cascada de compresores binarios 500->250->125->70->35. NO es la
           receta de Hinton y Salakhutdinov (2006); la reproduccion fiel esta
           en rbm_stack.py. Se conserva como referencia historica.

Uso:
    python3 code/ae_telecom_v4.py --mode smoke --device cpu      # segundos
    CUDA_VISIBLE_DEVICES=1 python3 code/ae_telecom_v4.py --mode full \
        --shard 0 --num-shards 2 --outdir data/barrido &
    CUDA_VISIBLE_DEVICES=2 python3 code/ae_telecom_v4.py --mode full \
        --shard 1 --num-shards 2 --outdir data/barrido &
    wait
    python3 code/ae_telecom_v4.py --report --outdir data/barrido
    python3 code/check_v4.py data/barrido
================================================================================
"""

import argparse, copy, hashlib, json, math, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

LADDER = [35, 70, 125, 250]          # escalones (bits), de grueso a fino
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARAS_CSV = os.path.join(RAIZ, "data", "baselines_clasicos.csv")


# =========================================================================== #
# 0. TEORIA
# =========================================================================== #
def Hb(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def Hb_inv(h):
    h = float(np.clip(h, 0.0, 1.0)); lo, hi = 0.0, 0.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if Hb(mid) < h: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)


def slb_ber(rate, H_over_n):
    """Cota inferior de Shannon, fuente binaria + distorsion de Hamming:
       R(D) >= H/n - Hb(D)   =>   D >= Hb^{-1}(H/n - R).
       Vale para CUALQUIER fuente estacionaria binaria (no solo i.i.d.)."""
    return Hb_inv(max(0.0, H_over_n - rate))


def log2_regions(n, k):
    """log2 C(n,k) = log2( 2 * sum_{i<k} binom(n-1,i) ): entropia de 'lowdim'."""
    logs = [math.lgamma(n) - math.lgamma(i + 1) - math.lgamma(n - i) for i in range(k)]
    mx = max(logs)
    tot = mx + math.log(sum(math.exp(l - mx) for l in logs))
    return (tot + math.log(2.0)) / math.log(2.0)


# =========================================================================== #
# 1. FUENTES
# =========================================================================== #
def build_dataset(regime, n_train, n_test, dim, cfg, seed):
    """La fuente (W, P) es la MISMA en train y test; los simbolos son frescos."""
    rng = np.random.default_rng(seed)
    side = {}

    if regime == "random":
        f = lambda n: 2.0 * rng.integers(0, 2, (n, dim)).astype(np.float32) - 1.0
        Xtr, Xte = f(n_train), f(n_test)
        H = float(dim)

    elif regime == "oversamp":
        m = cfg["oversample"]; k = dim // m
        f = lambda n: np.repeat(
            2.0 * rng.integers(0, 2, (n, k)).astype(np.float32) - 1.0, m, axis=1)
        Xtr, Xte = f(n_train), f(n_test)
        H = float(k)

    elif regime == "markov":
        p = cfg["markov_p"]
        def f(n):
            fl = (rng.random((n, dim)) < p).astype(np.int8)
            fl[:, 0] = rng.integers(0, 2, n).astype(np.int8)
            return (2.0 * (np.cumsum(fl, 1) % 2) - 1.0).astype(np.float32)
        Xtr, Xte = f(n_train), f(n_test)
        H = float(1 + (dim - 1) * Hb(p))

    elif regime == "lowdim":
        k = cfg["k"]
        W = rng.standard_normal((dim, k)).astype(np.float32) / np.sqrt(k)
        def f(n):
            z = rng.standard_normal((n, k)).astype(np.float32)
            x = np.sign(z @ W.T).astype(np.float32); x[x == 0.0] = 1.0
            return x
        Xtr, Xte = f(n_train), f(n_test)
        H = log2_regions(dim, k); side = {"W": W}

    elif regime == "code":
        k = dim // 2
        P = np.zeros((k, k), dtype=np.int32)
        for j in range(k):
            P[rng.choice(k, size=3, replace=False), j] = 1
        def f(n):
            u = rng.integers(0, 2, (n, k)).astype(np.int8)
            par = (u.astype(np.int32) @ P) % 2
            return 2.0 * np.concatenate([u, par.astype(np.int8)], 1).astype(np.float32) - 1.0
        Xtr, Xte = f(n_train), f(n_test)
        H = float(k); side = {"P": P}

    else:
        raise ValueError(regime)

    meta = {"entropy_bits": H, "H_over_n": H / dim}
    return torch.from_numpy(Xtr), torch.from_numpy(Xte), meta, side


# =========================================================================== #
# 2. MODELO: latente binario
# =========================================================================== #
class BinarizeSTE(torch.autograd.Function):
    """sign(u) hacia adelante; hacia atras, identidad recortada (|u|<=1).
       El recorte evita que gradientes de unidades ya saturadas sigan
       empujando: es el straight-through estandar (Bengio et al. 2013)."""
    @staticmethod
    def forward(ctx, u):
        ctx.save_for_backward(u)
        s = torch.sign(u); s[s == 0] = 1.0
        return s

    @staticmethod
    def backward(ctx, g):
        (u,) = ctx.saved_tensors
        return g * (u.abs() <= 1.0).to(g.dtype)


def mlp(sizes, out_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or out_act:
            layers += [nn.LayerNorm(sizes[i + 1]), nn.GELU()]
    return nn.Sequential(*layers)


CUELLOS = ("batchnorm", "tanh")


def make_cuello(kind, L):
    """Lo que entra al binarizador.
       batchnorm  BatchNorm1d(affine=False): normaliza cada bit sobre el batch,
                  realimentacion negativa por dimension. Config validada.
       tanh       la version original de v4. La perdida es ciega a la escala
                  (sign() en el forward) y los pesos crecen hasta matar el
                  gradiente: gate_test3.py documenta el colapso."""
    if kind == "batchnorm":
        return nn.BatchNorm1d(L, affine=False)
    if kind == "tanh":
        return nn.Tanh()
    raise ValueError(kind)


class NestedAE(nn.Module):
    """
    Encoder -> L_max bits binarios. Para el escalon L se ANULAN los bits > L
    (puncturing) y el decoder reconstruye desde el prefijo.
    Un indicador de tasa (one-hot del escalon) se concatena al decoder para
    que sepa cuantos bits recibio realmente.
    """
    def __init__(self, dim, ladder, hidden=1024, depth=3, cuello="batchnorm"):
        super().__init__()
        self.ladder = list(ladder); self.Lmax = max(ladder); self.dim = dim
        enc_sizes = [dim] + [hidden] * depth + [self.Lmax]
        dec_sizes = [self.Lmax + len(ladder)] + [hidden] * depth + [dim]
        self.enc = mlp(enc_sizes)
        self.cuello = make_cuello(cuello, self.Lmax)
        self.dec = mlp(dec_sizes)

    def encode(self, x):
        return BinarizeSTE.apply(self.cuello(self.enc(x)))

    def decode(self, z, rung_idx):
        L = self.ladder[rung_idx]
        mask = torch.zeros(self.Lmax, device=z.device, dtype=z.dtype)
        mask[:L] = 1.0
        tag = torch.zeros(z.shape[0], len(self.ladder), device=z.device, dtype=z.dtype)
        tag[:, rung_idx] = 1.0
        return self.dec(torch.cat([z * mask, tag], dim=1))

    def forward(self, x, rung_idx):
        return self.decode(self.encode(x), rung_idx)


class PlainAE(nn.Module):
    """AE de un solo escalon (modo direct / etapas del modo stacked)."""
    def __init__(self, dim_in, latent, dim_out=None, hidden=1024, depth=3,
                 cuello="batchnorm"):
        super().__init__()
        dim_out = dim_out or dim_in
        self.latent = latent
        self.enc = mlp([dim_in] + [hidden] * depth + [latent])
        self.cuello = make_cuello(cuello, latent)
        self.dec = mlp([latent] + [hidden] * depth + [dim_out])

    def encode(self, x): return BinarizeSTE.apply(self.cuello(self.enc(x)))
    def decode(self, z): return self.dec(z)
    def forward(self, x): return self.decode(self.encode(x))


# =========================================================================== #
# 3. METRICAS
# =========================================================================== #
def ber_hard(logits, x):
    h = torch.sign(logits); h[h == 0] = -1.0
    return (h != x).float().mean().item()


def ber_by_confidence(logits, x, fracs=(0.5, 0.9, 1.0)):
    """
    BER restringido a la fraccion q de bits MAS confiables (|LLR| alto).
    Si BER(q=0.9) << BER(q=1.0), los errores viven en bits que el decoder
    ya marca como dudosos -> un FEC de decision blanda los corrige.
    """
    h = torch.sign(logits); h[h == 0] = -1.0
    err = (h != x).flatten()
    conf = logits.abs().flatten()
    order = torch.argsort(conf, descending=True)
    e = err[order].float()
    n = e.numel()
    return {f"ber_top{int(q*100)}": e[:max(1, int(q * n))].mean().item() for q in fracs}


@torch.no_grad()
def logits_por_bloques(fn, X, bs=16384):
    return torch.cat([fn(X[i:i + bs]).float() for i in range(0, X.shape[0], bs)], 0)


# =========================================================================== #
# 4. ENTRENAMIENTO  (pasos fijos, validacion separada, mejor checkpoint)
# =========================================================================== #
def bce(logits, x):
    return F.binary_cross_entropy_with_logits(logits, (x + 1.0) * 0.5)


def entrena(model, perdida, ber_val, Xtr, cfg):
    """
    Bucle comun. `perdida(model, xb)` devuelve la perdida de un minilote;
    `ber_val(model)` el BER de validacion que decide el checkpoint.
    Devuelve el modelo en el MEJOR checkpoint y un resumen del entrenamiento.
    """
    dev = cfg["device"]
    n, bs, steps = Xtr.shape[0], cfg["batch"], cfg["steps"]
    amp = (dev == "cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"],
                                              total_steps=steps, pct_start=0.1)
    eval_every = max(1, steps // 40)
    best = dict(val=float("inf"), step=0, estado=copy.deepcopy(model.state_dict()))
    t0 = time.time()
    for step in range(steps):
        model.train()
        idx = torch.randint(0, n, (bs,), device=dev)
        xb = Xtr[idx]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss = perdida(model, xb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()
        if (step + 1) % eval_every == 0 or step == steps - 1:
            model.eval()
            v = ber_val(model)
            if v < best["val"]:
                best = dict(val=v, step=step + 1, estado=copy.deepcopy(model.state_dict()))
            if cfg.get("progreso", True):
                print(f"      paso {step + 1:6d}/{steps}  val {v:.4f}  mejor {best['val']:.4f}"
                      f"@{best['step']}  ({time.time() - t0:.0f}s)", flush=True)
    estado_final = copy.deepcopy(model.state_dict())
    model.load_state_dict(best["estado"])
    model.eval()
    return model, estado_final, dict(ber_val=best["val"], best_step=best["step"])


def fila(lg_te, Xte, lg_fin, lg_tr, Xtr_ev, L, dim, info):
    return dict(latent_bits=L, rate=L / dim,
                test_ber=ber_hard(lg_te, Xte),
                test_ber_final=ber_hard(lg_fin, Xte),
                train_ber=ber_hard(lg_tr, Xtr_ev),
                **ber_by_confidence(lg_te, Xte), **info)


def train_nested(Xtr, Xva, Xte, cfg):
    """UN modelo valido en los 4 escalones. El checkpoint se elige por el BER
       de validacion medio sobre los escalones: un solo modelo, cuatro puntos
       de operacion."""
    dim = Xtr.shape[1]
    model = NestedAE(dim, LADDER, cfg["hidden"], cfg["depth"], cfg["cuello"]).to(cfg["device"])
    R = range(len(LADDER))
    perdida = lambda m, xb: sum(bce(m(xb, r), xb) for r in R)
    ber_val = lambda m: float(np.mean(
        [ber_hard(logits_por_bloques(lambda x: m(x, r), Xva), Xva) for r in R]))
    model, est_final, info = entrena(model, perdida, ber_val, Xtr, cfg)

    Xtr_ev = Xtr[:Xte.shape[0]]
    fin = NestedAE(dim, LADDER, cfg["hidden"], cfg["depth"], cfg["cuello"]).to(cfg["device"])
    fin.load_state_dict(est_final); fin.eval()
    out = []
    for r, L in enumerate(LADDER):
        lg_te = logits_por_bloques(lambda x: model(x, r), Xte)
        lg_fin = logits_por_bloques(lambda x: fin(x, r), Xte)
        lg_tr = logits_por_bloques(lambda x: model(x, r), Xtr_ev)
        out.append(fila(lg_te, Xte, lg_fin, lg_tr, Xtr_ev, L, dim, info))
    return out


def train_direct(Xtr, Xva, Xte, cfg):
    """Un AE independiente por escalon (control: cuanto cuesta anidar)."""
    dim = Xtr.shape[1]
    Xtr_ev = Xtr[:Xte.shape[0]]
    out = []
    for L in LADDER:
        torch.manual_seed(cfg["seed"] * 1000 + L)
        mk = lambda: PlainAE(dim, L, dim, cfg["hidden"], cfg["depth"], cfg["cuello"]).to(cfg["device"])
        model = mk()
        perdida = lambda m, xb: bce(m(xb), xb)
        ber_val = lambda m: ber_hard(logits_por_bloques(m, Xva), Xva)
        model, est_final, info = entrena(model, perdida, ber_val, Xtr, cfg)
        fin = mk(); fin.load_state_dict(est_final); fin.eval()
        out.append(fila(logits_por_bloques(model, Xte), Xte,
                        logits_por_bloques(fin, Xte),
                        logits_por_bloques(model, Xtr_ev), Xtr_ev, L, dim, info))
        del model, fin
    return out


def train_stacked(Xtr, Xva, Xte, cfg):
    """
    Cascada de compresores binarios: la etapa j comprime el CODIGO BINARIO de
    la etapa j-1 (500 -> 250 -> 125 -> 70 -> 35), y luego ajuste fino extremo
    a extremo por profundidad. No es Hinton & Salakhutdinov (ver rbm_stack.py).
    Cada etapa y cada ajuste fino usan el mismo bucle validado (mitad de pasos
    para el preentrenamiento de cada etapa).
    """
    dim = Xtr.shape[1]
    chain = list(reversed(LADDER))              # [250, 125, 70, 35]
    stages, cur_tr, cur_va, cur_dim = [], Xtr, Xva, dim
    cfg_pre = dict(cfg, steps=max(1, cfg["steps"] // 2))
    for L in chain:                             # --- preentrenamiento greedy ---
        ae = PlainAE(cur_dim, L, cur_dim, cfg["hidden"], cfg["depth"], cfg["cuello"]).to(cfg["device"])
        va = cur_va
        ae, _, _ = entrena(ae, lambda m, xb: bce(m(xb), xb),
                           lambda m: ber_hard(logits_por_bloques(m, va), va), cur_tr, cfg_pre)
        with torch.no_grad():                   # codigo de entrada de la siguiente etapa
            cur_tr = logits_por_bloques(ae.encode, cur_tr)
            cur_va = logits_por_bloques(ae.encode, cur_va)
        stages.append(ae); cur_dim = L

    class Cascada(nn.Module):
        def __init__(self, etapas, depth):
            super().__init__()
            self.etapas = nn.ModuleList(etapas[:depth]); self.depth = depth
        def forward(self, x):
            z = x
            for j in range(self.depth):
                z = self.etapas[j].encode(z)
            for j in reversed(range(self.depth)):
                lg = self.etapas[j].decode(z)
                z = BinarizeSTE.apply(torch.tanh(lg)) if j > 0 else lg
            return z                            # logits en el espacio original

    Xtr_ev = Xtr[:Xte.shape[0]]
    out = []
    for depth in range(1, len(chain) + 1):      # --- ajuste fino e2e por profundidad ---
        m = Cascada(copy.deepcopy(stages), depth)
        m, est_final, info = entrena(m, lambda mm, xb: bce(mm(xb), xb),
                                     lambda mm: ber_hard(logits_por_bloques(mm, Xva), Xva),
                                     Xtr, cfg)
        fin = Cascada(copy.deepcopy(stages), depth); fin.load_state_dict(est_final); fin.eval()
        out.append(fila(logits_por_bloques(m, Xte), Xte, logits_por_bloques(fin, Xte),
                        logits_por_bloques(m, Xtr_ev), Xtr_ev, chain[depth - 1], dim, info))
    return out


TRAINERS = {"nested": train_nested, "direct": train_direct, "stacked": train_stacked}


# =========================================================================== #
# 5. ORQUESTACION (reanudable + sharding)
# =========================================================================== #
def job_key(j): return hashlib.md5(json.dumps(j, sort_keys=True).encode()).hexdigest()[:12]


def done_keys(path):
    if not os.path.exists(path): return set()
    return {json.loads(l)["key"] for l in open(path) if l.strip()}


def append_fsync(path, rows):
    """Una celda perdida por cache del sistema ya costo 41 celdas (bitacora,
       15-09-2026). Se sincroniza a disco despues de cada trabajo."""
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush(); os.fsync(f.fileno())


def run(cfg, args):
    os.makedirs(cfg["outdir"], exist_ok=True)
    res_path = os.path.join(cfg["outdir"], "v4_resultados.jsonl")
    done = done_keys(res_path)

    jobs = [{"regime": r, "train": t, "seed": s, "cuello": cfg["cuello"],
             "steps": cfg["steps"], "mode": cfg["mode"]}
            for s in cfg["seeds"] for r in cfg["regimes"] for t in cfg["trainers"]]
    jobs = [j for i, j in enumerate(jobs) if i % args.num_shards == args.shard]
    print(f"[shard {args.shard}/{args.num_shards}] {len(jobs)} trabajos", flush=True)

    print(f"\n{'fuente':10s} {'H(bits)':>8s} {'H/n':>6s} | cota SLB por escalon")
    for r in cfg["regimes"]:
        _, _, meta, _ = build_dataset(r, 8, 8, cfg["dim"], cfg, 0)
        cs = " ".join(f"L{L}:{slb_ber(L/cfg['dim'], meta['H_over_n']):.4f}" for L in LADDER)
        print(f"{r:10s} {meta['entropy_bits']:8.1f} {meta['H_over_n']:6.3f} | {cs}")

    for job in jobs:
        key = job_key(job)
        if key in done:
            print(f"  [skip] {job['regime']} {job['train']} seed={job['seed']}", flush=True)
            continue
        t0 = time.time()
        Xtr, Xrest, meta, _ = build_dataset(job["regime"], cfg["n_train"],
                                            cfg["n_val"] + cfg["n_test"], cfg["dim"], cfg,
                                            job["seed"])
        dev = cfg["device"]
        Xva, Xte = Xrest[:cfg["n_val"]].to(dev), Xrest[cfg["n_val"]:].to(dev)
        Xtr = Xtr.to(dev)
        torch.manual_seed(job["seed"])
        c = dict(cfg, seed=job["seed"])
        rows = TRAINERS[job["train"]](Xtr, Xva, Xte, c)
        append_fsync(res_path, [{"key": key, "regime": job["regime"],
                                 "train_mode": job["train"], "seed": job["seed"],
                                 "cuello": cfg["cuello"], "steps": cfg["steps"],
                                 "entropy_bits": meta["entropy_bits"],
                                 "slb_ber": slb_ber(row["rate"], meta["H_over_n"]),
                                 "segundos": round(time.time() - t0, 1),
                                 **row} for row in rows])
        print(f"  [ok] {job['regime']:9s} {job['train']:8s} s{job['seed']} "
              f"({time.time()-t0:6.1f}s) | " +
              " ".join(f"L{r['latent_bits']}:{r['test_ber']:.4f}@{r['best_step']}"
                       for r in rows), flush=True)
        del Xtr, Xva, Xte, Xrest
        if dev == "cuda": torch.cuda.empty_cache()


def cargar_varas(path=VARAS_CSV):
    v = pd.read_csv(path)
    return v.rename(columns={"fuente": "regime", "latente_bits": "latent_bits",
                             "ber_baseline": "vara", "metodo": "vara_metodo"}
                    )[["regime", "latent_bits", "vara", "vara_metodo"]]


def report(outdir):
    res = pd.read_json(os.path.join(outdir, "v4_resultados.jsonl"), lines=True)
    m = res.merge(cargar_varas(), on=["regime", "latent_bits"], how="left")
    m["gana_vara"] = m.test_ber < m.vara
    m.to_csv(os.path.join(outdir, "v4_tabla.csv"), index=False)

    g = (m.groupby(["regime", "train_mode", "latent_bits"])
          .agg(ber=("test_ber", "mean"), sd=("test_ber", "std"), n=("seed", "nunique"),
               gana=("gana_vara", "sum"), vara=("vara", "first"),
               slb=("slb_ber", "first"), top90=("ber_top90", "mean"))
          .reset_index())
    g.to_csv(os.path.join(outdir, "v4_resumen.csv"), index=False)
    print("\n=== BER de test (mejor checkpoint), media +/- sd sobre semillas ===")
    for _, r in g.iterrows():
        print(f"{r.regime:9s} {r.train_mode:8s} L={r.latent_bits:3d}  "
              f"{r.ber:.4f} +/- {0 if np.isnan(r.sd) else r.sd:.4f}  "
              f"vara {r.vara:.4f}  gana {int(r.gana)}/{r.n}  SLB {r.slb:.4f}")
    print(f"\n[guardado] {os.path.join(outdir, 'v4_tabla.csv')}, v4_resumen.csv")


# =========================================================================== #
# 6. CONFIG / MAIN
# =========================================================================== #
def get_cfg(a):
    c = dict(dim=500, k=32, markov_p=0.05, oversample=4, lr=1e-3, wd=1e-4,
             device=a.device, outdir=a.outdir, cuello=a.cuello, mode=a.mode,
             seeds=a.seeds, regimes=a.regimes, trainers=a.trainers)
    if a.mode == "smoke":
        c.update(n_train=2000, n_val=500, n_test=1000, steps=60, batch=256,
                 hidden=128, depth=2, regimes=["oversamp", "code"], seeds=a.seeds[:1])
    elif a.mode == "quick":
        c.update(n_train=50000, n_val=5000, n_test=10000, steps=3000, batch=2048,
                 hidden=512, depth=3)
    else:  # full (H200)
        c.update(n_train=400000, n_val=20000, n_test=50000, steps=30000, batch=4096,
                 hidden=1536, depth=4)
    if a.steps:
        c["steps"] = a.steps
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "quick", "full"], default="quick")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--outdir", default=os.path.join(RAIZ, "data", "barrido"))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--regimes", nargs="*",
                    default=["random", "oversamp", "markov", "lowdim", "code"])
    ap.add_argument("--trainers", nargs="*", default=["nested", "direct"],
                    choices=list(TRAINERS))
    ap.add_argument("--cuello", choices=CUELLOS, default="batchnorm")
    ap.add_argument("--steps", type=int, default=0, help="0 = el del modo")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()

    if a.report:
        report(a.outdir); return

    if a.device == "cuda" and not torch.cuda.is_available():
        print("[aviso] CUDA no disponible -> CPU"); a.device = "cpu"
    if a.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"[gpu] {torch.cuda.get_device_name(0)}")
    else:
        # maquina compartida: todos los nucleos saturan el servidor y,
        # con matrices pequenas, ademas van mas lento
        torch.set_num_threads(min(8, os.cpu_count() or 1))

    cfg = get_cfg(a)
    print(f"[cfg] mode={cfg['mode']} cuello={cfg['cuello']} steps={cfg['steps']} "
          f"lr={cfg['lr']} seeds={cfg['seeds']} trainers={cfg['trainers']}")
    t0 = time.time()
    run(cfg, a)
    print(f"\nTiempo total: {time.time()-t0:.1f}s  (salidas en {cfg['outdir']})")


if __name__ == "__main__":
    main()
