# When can an autoencoder compress a bit stream better than classical methods?

**Learned compression of 500-symbol BPSK vectors, measured against the Shannon rate–distortion
bound and the strongest classical baseline at the same number of bits.**

An autoencoder that maps 500 symbols to a binary code and back can always reach a low bit error
rate (BER): give it 500 latent bits and it learns the identity. A BER on its own therefore says
nothing. This project treats compression as a pair **(rate, BER)** and asks where, on that plane,
a trained autoencoder lands relative to two references: the **floor**, the Shannon lower bound
below which no method can go, and the **bar**, the best classical method (PCA with an optimal
quantizer, decimation, or an oracle that knows the source) given exactly the same bits.

The answer depends on the source, not on the network. The study uses five synthetic sources, each
with a different kind of redundancy and an **exact** entropy, so that every result can be placed
against its own floor:

| source | redundancy | entropy of 500 symbols |
|---|---|---|
| `oversamp` | repetition: 125 symbols, each sent 4 times | 125.0 bits |
| `markov` | correlation: binary Markov chain, flip probability 0.05 | 143.9 bits |
| `lowdim` | geometry: sign(Wz) with z ∈ ℝ³², one-bit measurements | 164.9 bits (Cover's count) |
| `code` | algebra: systematic rate-½ code, each parity bit the XOR of 3 bits | 250.0 bits |
| `random` | none (negative control) | 500.0 bits |

---

## At a glance

| | |
|---|---|
| Operating points | 5 sources × 4 latent sizes (35, 70, 125, 250 bits; rate 0.07–0.5) |
| Statistics | 4 independent seeds per point; each seed draws a new source instance and a new initialization |
| Main sweep | wide MLP, 3 training modes (dedicated per rate, nested, cascaded), 240 runs |
| Follow-up experiments | layer-wise pretraining (RBM / autoencoder), architecture × rate, threshold, masked-input denoising, convolutional encoder, latent entropy, parity diagnostic |
| Best non-trivial point | `markov`, 250 bits: **BER 0.0107 ± 0.0001**; the 90 % most confident bits at **0.0011** |
| Beats the best classical method in every seed | **7 operating points**: all four rates of `markov`, the two extremes of `lowdim`, `oversamp` at 70 bits |
| Never beats it | the algebraic source `code`, at any rate, with any architecture |
| Reproduction | every number below regenerated in November 2026 from a clean run of this code (~17 GPU-hours on 3 × H200); raw per-seed outputs in [`data/`](data/) |

---

## Results

### 1. Viability map

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/readme/viability_dark.png">
  <img alt="BER against latent size for the five sources: Shannon bound, best classical method and two autoencoder architectures" src="figs/readme/viability.png">
</picture>

*Mean test BER over 4 seeds (bars: one standard deviation; exact zeros drawn at the bottom of the
axis). The dotted line is the Shannon lower bound for that source; the dashed line is 10⁻², the
pre-decoding BER that a modern LDPC or turbo code cleans up.*

- **Autoencoders are not a link-quality compressor at aggressive rates.** In the main sweep only 2
  of 20 operating points reach BER < 10⁻², and both are `oversamp` at or above its entropy, where a
  three-line sample-and-hold does the same. 13 of 20 stay above 10⁻¹.
- **They do win, narrowly, where the redundancy is correlational or geometric** and the
  architecture suits the rate:

| source | bits | best autoencoder | architecture | best classical | margin |
|---|---|---|---|---|---|
| `markov` | 35 | **0.1418** ± 0.0004 | ladder + AE pretraining | 0.1529 (decimation) | 7 % |
| `markov` | 70 | **0.0838** ± 0.0006 | ladder + AE pretraining | 0.0915 (decimation) | 8 % |
| `markov` | 125 | **0.0441** ± 0.0002 | ladder + RBM pretraining | 0.0490 (decimation) | 10 % |
| `markov` | 250 | **0.0107** ± 0.0001 | ladder + RBM pretraining | 0.0250 (decimation) | 57 % |
| `lowdim` | 35 | **0.1833** ± 0.0003 | ladder + AE pretraining | 0.1932 (PCA + Lloyd-Max) | 5 % |
| `lowdim` | 250 | **0.0369** ± 0.0002 | ladder + RBM pretraining | 0.0403 (PCA + Lloyd-Max) | 8 % |
| `oversamp` | 70 | **0.2198** ± 0.0000 | wide MLP | 0.2277 (PCA + Lloyd-Max) | 3 % |

  Every row wins in 4 of 4 seeds. In the middle of `lowdim` (70 and 125 bits), a source that is
  almost linear, PCA with an optimal quantizer beats every architecture tried.

- **The best point is also the most useful one.** At `markov`, 250 bits, the errors are
  concentrated: the 90 % of bits the decoder is most confident about have BER 0.0011, and the
  remaining 10 % have BER ≈ 0.097, flagged as unreliable by their own log-likelihood ratio. Total
  BER misses 10⁻² (0.0107, in 4 of 4 seeds); with soft decisions it clears it by an order of
  magnitude. The defensible claim is *viable with soft-decision FEC, in a narrow band*, not
  *reaches 10⁻²*: no post-FEC simulation was run.

### 2. The negative result: algebraic redundancy is invisible to reconstruction

The block code is 2× compressible **without loss**: an oracle that knows the parity matrix sends the
250 systematic bits and reaches BER exactly 0 at rate ½. At that rate, the trivial strategy (copy
half, guess the rest) gives 0.2500, and the best autoencoder 0.1867–0.1938, about a fifth of the
way. PCA is just as blind: over 10 seeds its BER on `code` and on pure noise agree within one
standard deviation at every rate.

The obstacle is **not** learnability. A supervised MLP learns a degree-3 parity among 500 inputs to
test accuracy 1.0000 (degree 4: 0.4995, chance). What differs is the objective: the reconstruction
loss offers no gradient path to 250 simultaneous parity functions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/readme/masked_inference_dark.png">
  <img alt="Fraction of the achievable masked-bit inference recovered by the autoencoder, per source and latent size" src="figs/readme/masked_inference.png">
</picture>

*Masked-input training (Vincent et al., 2008), 10 % of inputs hidden. For each source the ceiling
is the best error achievable by someone who knows the structure: exact Bayes for `markov`
(forward–backward) and `code` (rank over GF(2)), a maximum-margin estimator for `lowdim`.*

Masking measures the mechanism directly. On correlational and geometric structure the
autoencoder recovers 97 % and 87 % of the inference that is available. On the block code, whose
hidden bits are the **most** recoverable of the three (97.7 % determined exactly by rank), it
recovers 4.8 %, two orders of magnitude less, at a size where the latent holds exactly the source
entropy, so the rate is not the binding constraint.

### 3. Findings about the method

**Binary latents have a scale instability.** With `sign()` in the forward pass, scaling the
pre-activations does not change the output, so the loss cannot see their scale; the backward pass
can. Weights grow along that degenerate direction until they kill their own gradient. On a
calibration source where BER 0 is reachable, a `tanh` bottleneck reaches 10⁻⁴ and then destroys
its solution. Of four bottlenecks, only `BatchNorm1d(affine=False)`, which applies negative
feedback to each latent bit across the batch, keeps the pre-activations small (max 3.8) and the BER
at 0; the other three end with pre-activations of 13.6–29.0 and BER 0.06–0.17 (not monotonically
ordered among themselves).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/readme/scale_instability_dark.png">
  <img alt="Validation BER per epoch for four bottlenecks; only BatchNorm without affine parameters stays at zero" src="figs/readme/scale_instability.png">
</picture>

**Architecture interacts with rate.** Under an identical protocol, a wide MLP (4 × 1536) beats a
narrow ladder (500→250→125→70→35) at 35 bits and loses at 125 and 250. The wide MLP also degrades
after its best checkpoint (up to +0.012 BER); the ladder does not move. Selecting the checkpoint
on a validation split is required, not optional.

**Layer-wise pretraining helps, against the prediction registered before running it.** In a
faithful reproduction of Hinton & Salakhutdinov (2006), greedy RBM pretraining with contrastive
divergence beats random initialization of the same narrow ladder in all 8 cells of `markov` and
`lowdim` (4 rates each), in every seed, by 4–27 %. Pretraining each layer as a shallow
autoencoder instead wins in 5 of 8: it is the better objective at low rates (up to 30 % at 35
bits) and loses to random initialization at 250 bits. On `code`, no initialization brings any
architecture close to the baseline, at any rate.

**A nested code is cheap at low rates, not everywhere.** One model whose every prefix is decodable
(successive refinement, a rate-compatible codec with four operating points) costs a median
+0.0012 BER over four dedicated models; at 250 bits the cost reaches +0.017 on `markov` and +0.11
on `code`.

---

## Key design decisions

1. **Count bits.** The latent is binary, trained with the straight-through estimator, so the rate
   is exactly L/500. A 50-dimensional `float32` latent is 1600 bits, more than the input: the
   first version of this project reported "10× compression" from such a latent before the
   mistake was caught.
2. **Sources with exact entropy.** Each source admits a closed-form entropy, so the Shannon bound
   can be drawn under every curve, and a BER below it is treated as a bug. `lowdim` needs care:
   its entropy is not 32 bits (the dimension of z) but log₂ of the number of sign patterns that
   hyperplanes in ℝ³² can produce (Cover, 1965), 164.9 bits.
3. **The bar is the strongest classical method, attacked as hard as the model.** PCA was first
   quantized with a min/max range that widens with the sample size, so the baseline got *worse*
   with more data. Recomputed with a Lloyd-Max quantizer per component (and checked against
   least-squares synthesis, which changes nothing), it removed two published wins, including one
   reported at 216 σ.
4. **Calibrate before measuring.** On `oversamp` with twice the bits it needs, BER ≈ 0 is the
   known answer. The first full sweep failed it (BER 0.5000, a frozen latent), which invalidated
   every number in that sweep and led to the scale-instability finding. `check_v4.py` now fails
   any run that does not pass it.
5. **Predictions are written down before the run.** Five registered predictions were refuted
   (among them: that gradient descent cannot learn degree-3 parity, and that layer-wise
   pretraining would not help); the refutations are reported as results.
6. **Fixed comparisons only.** A win is claimed for an architecture chosen in advance and only if
   it holds in every seed. An earlier analysis that picked the best mode per seed before
   averaging produced a win that did not exist.
7. **One protocol, one implementation.** Every experiment trains through the same loop in
   [`code/ae_telecom_v4.py`](code/ae_telecom_v4.py) (fixed steps, separate validation split,
   best checkpoint), and every table in the documentation is printed from `data/` by
   [`code/tablas_resultados.py`](code/tablas_resultados.py).

## Corrections the project made to itself

The [lab notebook](docs/00-bitacora.md) records, with dates, what was believed, what broke it and
what changed. The ones that moved conclusions:

| correction | what it changed |
|---|---|
| continuous latent → binary latent | "10× compression" was an expansion |
| sample-and-hold decimation added to nearest-neighbour | a model that tied the baseline had looked like a winner |
| min/max quantizer → Lloyd-Max | two of eight wins removed |
| fixed number of steps when scaling data | the apparent gain from more data was more updates |
| parity diagnostic rerun with 8× the budget | "SGD cannot learn degree-3 XOR" was undertraining |
| `stacked` relabelled | the cascade of binary compressors had been mislabelled as Hinton & Salakhutdinov |
| clean reproduction (Nov. 2026) | the published sweep came from a script that was not in the repository; rerun from the published code, see below |
| "pretraining wins in 16 of 16 cells" | there are 8 cells; with the objective fixed in advance, RBM wins 8/8 and the autoencoder objective 5/8 |
| "pre-activation size predicts final BER monotonically" | only the bounded case (BatchNorm) is separated; the three failures are not ordered |

**Reproduction.** In November 2026 every GPU experiment was rerun from this repository with one
validated harness. Pretraining, the threshold experiment, the parity diagnostic and the BER of
the scale-instability test reproduced to the fourth decimal. Three secondary claims changed and are corrected in
the docs: the wide MLP improves with the validated bottleneck (`markov` 250 bits: 0.0344 →
0.0304), which restores its win at `markov` 35 bits and gives it `oversamp` 70; the convolutional
encoder no longer helps `oversamp` or `code`; and nesting turned out to be costly at 250 bits.
The original sweep was produced by `ae2.py`, a server-only variant never committed, whose
bottleneck at the time cannot be established.

## Limitations

- **Synthetic sources.** They make exact bounds possible; a real signal (standard LDPC codewords,
  public RF recordings) is the natural next test.
- **No post-FEC simulation.** "Favourable to soft-decision FEC" is a statement about the
  confidence structure, not a post-decoding BER.
- **Architecture is chosen per operating point** among a small, fixed set, and each choice is
  validated over 4 seeds. That is a form of tuning and is reported as such.
- **The classical quantizer is MSE-optimal, not BER-optimal.** A BER-optimal one could strengthen
  the bar further; the evidence (min/max → percentiles → Lloyd-Max → least squares: large, small,
  zero) suggests diminishing returns.
- **`code` is a random degree-3 parity code,** chosen because degree 3 is too high for any
  reasonable classical baseline and low enough for supervised gradient descent; a structured or
  LDPC code was not tested. Flip-noise denoising on `code`, the most adversarial test of the
  negative result, is implemented and not run.

---

## Running it

```bash
pip install -r requirements.txt

# Level 1, CPU only, seconds: bounds, classical baselines, the PCA blindness result
python3 code/generar_tablas.py
python3 code/vara_definitiva.py && python3 code/consolidar_varas.py --verificar

# Levels 2-3, GPU: every experiment, three queues on three GPUs, resumable (~6-7 h on H200)
bash code/reproducir_gpu.sh
python3 code/check_v4.py data/barrido          # Shannon, calibration, monotonicity, fixed modes

# Tables and figures, from data/
python3 code/tablas_resultados.py
python3 code/figuras_readme.py
```

Requirements: Python 3.11, NumPy, pandas, matplotlib; PyTorch 2.x with CUDA for levels 2–3. The
GPU runs used H200s with bf16 autocast. Details: [reproduction guide](docs/05-reproducir.md).

## Repository

```
code/ae_telecom_v4.py     validated harness: sources, binary-latent models, training loop, main sweep
code/check_v4.py          post-run checks of the sweep
code/rbm_stack.py         layer-wise pretraining (RBM with CD-1, per-layer autoencoders)
code/confundido.py        wide MLP vs narrow ladder under an identical protocol
code/umbral.py            the soft-decision threshold experiment
code/denoising.py         masked-input training and the masked-bit metric
code/combinado.py         2 × 3 factorial: initialization × masking
code/cierre.py            parity diagnostic, convolutional encoder, data scaling
code/vara_*.py            classical baselines (Lloyd-Max) and masked-bit ceilings
code/reproducir_gpu.sh    every GPU experiment, one command
code/historico/           earlier CPU harnesses (v1-v3), kept because two of their conclusions
                          were later reversed
data/                     raw per-seed results (JSON / JSONL / CSV) and run logs
docs/                     theory, method, results, bibliography, glossary, lab notebook
presentacion/             21-page slide deck (PDF)
```

Documentation: [theory](docs/01-teoria.md) · [method](docs/02-metodologia.md) ·
[results](docs/03-resultados.md) · [bibliography](docs/04-bibliografia.md) ·
[reproduction](docs/05-reproducir.md) · [glossary](docs/06-glosario.md) ·
[lab notebook](docs/00-bitacora.md) · [toward a paper](docs/07-hacia-paper.md). The code,
comments and detailed notes are in Spanish; this page and the [technical
report](docs/technical-report.md) are in English.

## Authorship

Designed and carried out by **Francisco Terán** (Applied Mathematics and Computing, Universidad
San Francisco de Quito), under the supervision of **Prof. Henry Carvajal** (USFQ). Code and documentation were written with the help of an AI coding
assistant (Anthropic's Claude), under the author's direction; problem framing, experimental
design, predictions and the evaluation protocol are the author's.

Released under the [MIT License](LICENSE).

*Status: November 2026.*
