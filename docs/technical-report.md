---
layout: default
title: Technical report
---

# Autoencoders for compressing BPSK symbol streams: a technical report

*Francisco Terán · Universidad San Francisco de Quito · November 2026*

This report states the problem, the method and every result of the project in one place, in
English. The detailed notes, the lab notebook and the code comments are in Spanish; links point to
them where they add detail. Every number here is printed from the raw results in `data/` by
[`code/tablas_resultados.py`](../code/tablas_resultados.py), after a full reproduction of all GPU
experiments in November 2026 (section 7).

---

## 1. Problem

A source emits vectors x ∈ {−1, +1}ⁿ, n = 500 (BPSK symbols). An encoder f maps x to a binary code
z = f(x) ∈ {−1, +1}ᴸ and a decoder g reconstructs x̂ = g(z). The **rate** is R = L / n bits per
symbol and the **distortion** is the bit error rate,

  BER = (1/n) Σᵢ 𝟙[sign(x̂ᵢ) ≠ xᵢ].

A BER alone is meaningless: with L = n the identity gives BER 0 without compressing. Every claim
is therefore a pair (R, BER), judged against two references at the same rate:

- **The floor.** For a stationary binary source with entropy H(X) per vector and Hamming
  distortion, the Shannon lower bound on the rate–distortion function gives
  R(D) ≥ H(X)/n − H_b(D), i.e.
  **BER ≥ H_b⁻¹(H(X)/n − R)**, with H_b the binary entropy and its inverse taken on [0, ½]
  (Shannon, 1959; Cover & Thomas, 2006). A measured BER below the floor is treated as a bug.
- **The bar.** The best classical method given exactly L bits (section 3). An autoencoder adds
  nothing unless it beats the bar.

The operational threshold is a pre-decoding BER of 10⁻², which a modern LDPC or turbo code corrects
to essentially error-free. Because the decoder outputs logits that act as log-likelihood ratios,
the report also gives the BER restricted to the q most confident bits (q = 50 %, 90 %): if errors
concentrate in low-confidence bits, a soft-decision decoder can exploit it.

The latent sizes L ∈ {35, 70, 125, 250} were chosen because they cut the source entropies: at
L = 250 lossless compression is possible for four of the five sources, and below 125 for none.

## 2. Sources

Every source produces vectors in {−1, +1}⁵⁰⁰ and has an exact entropy, so the floor can be drawn
under every result. The structure (W, P) is the same in the training and test splits; the symbols
are fresh. Each seed draws a new structure.

| source | definition | H (bits) | H/n |
|---|---|---|---|
| `random` | i.i.d. uniform bits (negative control) | 500.0 | 1.000 |
| `code` | 250 uniform bits u and 250 parity bits uP mod 2; each column of P has weight 3 | 250.0 | 0.500 |
| `lowdim` | sign(Wz), z ~ N(0, I₃₂), W ∈ ℝ⁵⁰⁰ˣ³² Gaussian | 164.9 | 0.330 |
| `markov` | binary Markov chain, uniform start, flip probability p = 0.05 | 1 + 499·H_b(0.05) = 143.9 | 0.288 |
| `oversamp` | 125 uniform symbols, each repeated 4 times | 125.0 | 0.250 |

**`lowdim`.** The entropy is not 32 bits. The number of distinct sign vectors that 500 hyperplanes
in general position can produce from z ∈ ℝ³² is C(500, 32) = 2 Σ_{i<32} binom(499, i) (Cover,
1965), and log₂ C = 164.9 bits. The generator is the one-bit measurement model y = sign(Ax)
(Boufounos & Baraniuk, 2008), the regime of one-bit ADCs in massive MIMO (Li et al., 2017); by the
random-hyperplane identity (Charikar, 2002) the BER on this source measures angular error in ℝ³².

**`code`, and why degree 3.** In ±1 notation XOR is a product, so for any check of degree ≥ 2 all
pairwise correlations vanish and the covariance is the identity: PCA cannot see the code (section
5.4). Degree 2 would fall to a quadratic feature map, a classical baseline easy to defend; degree 4
is not learned even with direct supervision (section 5.4), so a failure would not be
interpretable. Degree 3 is the one value too high for a reasonable classical baseline and low
enough for supervised gradient descent, so a failure can be attributed to the training objective.
P is random rather than a structured code so that only parity, not cyclic or field structure, is
available, and so that `code` serves as a no-locality control for the convolutional encoder.

Details and the alternatives that were rejected: [methodology](02-metodologia.md) (Spanish).

## 3. Classical baselines

All baselines use exactly L bits and are computed without a neural network
([`vara_definitiva.py`](../code/vara_definitiva.py)).

- **PCA + scalar quantization.** All splits d · b = L (d components, b bits each); each component is
  quantized with a Lloyd-Max quantizer fitted on the training projections (Lloyd, 1982; Max, 1960),
  synthesis by the transpose or by least squares, whichever is better. The first version used a
  uniform quantizer over the min/max range of the training projections; that range grows with the
  number of samples, so the baseline worsened with more data (0.1772 at 20 000 samples, 0.1866 at
  400 000, for `lowdim` L = 70). Lloyd-Max gives 0.0977. Least-squares synthesis improves no cell,
  as expected with an orthonormal basis.
- **Decimation** (sources with locality): send 1 of every m symbols and reconstruct by
  sample-and-hold or nearest neighbour. On `oversamp` at 125 bits hold gives BER 0 and nearest
  neighbour 0.1241; using only the latter would have overstated the autoencoder.
- **Oracles.** For `code`, send the systematic bits and recompute the parity: BER 0 at R = ½.

For masked-input training (section 5.5) a separate ceiling is computed for the BER on masked
positions: exact Bayes for `random`, `oversamp`, `markov` (forward–backward) and `code` (a masked
bit is determined iff its functional lies in the span of the visible ones over GF(2)); for `lowdim`
a maximum-margin estimator that knows W, an achievable ceiling rather than a proven optimum
([`vara_tapados.py`](../code/vara_tapados.py)).

## 4. Models and protocol

**Binary latent.** z = sign(u) in the forward pass; in the backward pass the straight-through
estimator with clipping, ∂z/∂u = 𝟙[|u| ≤ 1] (Bengio et al., 2013). u is the encoder output after
`BatchNorm1d(affine=False)` (Ioffe & Szegedy, 2015); section 5.9 explains why.

**Architectures.**
- *Wide MLP*: encoder and decoder with 4 hidden layers of 1536 units (Linear, LayerNorm, GELU).
- *Narrow ladder*: 500 → 250 → 125 → 70 → 35 with sigmoid units, truncated at L, mirrored decoder.
- *Convolutional encoder*: three strided 1-D convolutions (64, 128, 256 channels) and a linear
  layer to L bits, with a transposed-convolution decoder.

**Training modes of the wide MLP.** `direct`: one model per L. `nested`: one model with L = 250
whose bits beyond L are zeroed for the smaller rungs; a one-hot rate tag is given to the decoder,
and the loss sums all four rungs, so every prefix is decodable (successive refinement, Equitz &
Cover, 1991). `stacked`: a cascade 500 → 250 → 125 → 70 → 35 in which each stage compresses the
*binary code* of the previous one, then end-to-end fine-tuning. This cascade was originally labelled
as Hinton & Salakhutdinov (2006); it is not.

**Layer-wise pretraining** of the narrow ladder, the faithful version of Hinton & Salakhutdinov
(2006): per layer either a binary RBM trained with CD-1 and momentum (Hinton, 2002) or a shallow
autoencoder, 10 000 steps each, on the continuous activations of the previous layer; the stack is
unrolled with the decoder initialised to the transposed weights and fine-tuned end to end.

**Common protocol** (one implementation, `entrena` in
[`ae_telecom_v4.py`](../code/ae_telecom_v4.py), reused by every experiment): binary cross-entropy
on the logits; AdamW (weight decay 10⁻⁴), one-cycle schedule with peak learning rate 10⁻³; 30 000
steps of batch 4096; 400 000 training vectors, 20 000 validation and 20 000–50 000 test, all from
the same source instance; validation BER every 750 steps and the test BER reported at the **best
validation checkpoint**, together with the final one. Four seeds; each draws a new source instance
and a new initialization. bf16 autocast on H200 GPUs.

**Controls**, checked by [`check_v4.py`](../code/check_v4.py) before any result is read: no BER
below the Shannon floor; `random` does not compress and shows a positive train/test gap; BER is
non-increasing in L for every (source, mode, seed); and the **calibration**: on `oversamp` with
L ≥ 125 (at least the source entropy) the end-to-end modes must reach BER ≈ 0.

**Claims.** A win is reported only for an architecture fixed in advance, and only if it beats the
bar in every seed.

---

## 5. Results

### 5.1 Viability against the threshold

Main sweep, wide MLP, mode `direct`, mean over 4 seeds (20 operating points):

| category | criterion | points (cumulative) |
|---|---|---|
| good without FEC | BER < 10⁻³ | 2/20 |
| usable with FEC | BER < 10⁻² | 2/20 |
| marginal | BER < 10⁻¹ | 7/20 |
| unusable | BER ≥ 10⁻¹ | 13/20 |

The two points below 10⁻² are `oversamp` at 125 and 250 bits (BER 0.0000 and 0.0001), where
sample-and-hold decimation also reaches 0. The controls pass: no point is below its floor, `random`
does not compress (train/test gap +0.0102), BER is monotone in L in all 60 (source, mode, seed)
series, and the calibration gives at most 3.8 × 10⁻⁴ (`direct`) and 8.9 × 10⁻⁴ (`nested`). The
`stacked` cascade reaches 0.0168 at `oversamp` L = 125: it loses information by construction and is
reported, not used as the calibration.

### 5.2 Where an autoencoder beats the classical baseline

Every architecture at every point (mean BER; in brackets, seeds in which it beats the baseline):

| source | L | baseline | wide MLP `direct` | wide MLP `nested` | wide MLP `stacked` | ladder, random init | ladder + AE pretraining | ladder + RBM pretraining |
|---|---|---|---|---|---|---|---|---|
| `markov` | 35 | 0.1529 | 0.1474 (4/4) | 0.1475 (4/4) | 0.2340 (0/4) | 0.1979 (0/4) | **0.1418 (4/4)** | 0.1732 (0/4) |
| `markov` | 70 | 0.0915 | 0.0881 (4/4) | 0.0954 (0/4) | 0.1237 (0/4) | 0.1010 (0/4) | **0.0838 (4/4)** | 0.0891 (4/4) |
| `markov` | 125 | 0.0490 | 0.0510 (0/4) | 0.0685 (0/4) | 0.0723 (0/4) | 0.0464 (4/4) | 0.0456 (4/4) | **0.0441 (4/4)** |
| `markov` | 250 | 0.0250 | 0.0304 (0/4) | 0.0472 (0/4) | 0.0345 (0/4) | 0.0135 (4/4) | 0.0143 (4/4) | **0.0107 (4/4)** |
| `lowdim` | 35 | 0.1932 | 0.1860 (4/4) | 0.1949 (0/4) | 0.2733 (0/4) | 0.2610 (0/4) | **0.1833 (4/4)** | 0.1911 (4/4) |
| `lowdim` | 70 | 0.0977 | 0.1057 (0/4) | 0.1240 (0/4) | 0.1834 (0/4) | 0.1376 (0/4) | 0.1140 (0/4) | 0.1146 (0/4) |
| `lowdim` | 125 | 0.0513 | 0.0596 (0/4) | 0.0889 (0/4) | 0.1006 (0/4) | 0.0854 (0/4) | 0.0720 (0/4) | 0.0710 (0/4) |
| `lowdim` | 250 | 0.0403 | 0.0526 (0/4) | 0.0509 (0/4) | 0.0505 (0/4) | 0.0386 (4/4) | 0.0394 (4/4) | **0.0369 (4/4)** |
| `oversamp` | 35 | 0.3200 | 0.3454 (0/4) | 0.3598 (0/4) | 0.4428 (0/4) | — | — | — |
| `oversamp` | 70 | 0.2277 | **0.2198 (4/4)** | 0.2200 (4/4) | 0.2926 (0/4) | — | — | — |
| `oversamp` | 125 | 0.0000 | 0.0000 | 0.0006 | 0.0168 | — | — | — |
| `oversamp` | 250 | 0.0000 | 0.0001 | 0.0006 | 0.0000 | — | — | — |
| `code` | 35 | 0.4143 | 0.4187 (0/4) | 0.4189 (0/4) | 0.4860 (0/4) | 0.4343 (0/4) | 0.4257 (0/4) | 0.4408 (0/4) |
| `code` | 70 | 0.3772 | 0.3832 (0/4) | 0.3838 (0/4) | 0.4444 (0/4) | 0.4050 (0/4) | 0.3931 (0/4) | 0.4131 (0/4) |
| `code` | 125 | 0.3317 | 0.3427 (0/4) | 0.3440 (0/4) | 0.3769 (0/4) | 0.3440 (0/4) | 0.3449 (0/4) | 0.3673 (0/4) |
| `code` | 250 | 0.0000 | 0.1938 (0/4) | 0.3065 (0/4) | 0.1867 (0/4) | 0.2477 (0/4) | 0.2499 (0/4) | 0.2460 (0/4) |

Baselines: decimation for `markov`; PCA + Lloyd-Max for `lowdim`, `oversamp` L ≤ 70 and `code`
L ≤ 125; decimation (hold) for `oversamp` L ≥ 125; the parity oracle for `code` L = 250. The
`random` control loses at every point (e.g. `direct` 0.2502 against 0.2471 at L = 250).

**Pattern.** On correlational structure (`markov`) some architecture wins at all four rates; on
geometric structure (`lowdim`) only at the extremes; in the middle of `lowdim`, an almost linear
source, PCA with an optimal quantizer beats everything tried (Baldi & Hornik, 1989). Choosing the
architecture per operating point is a form of tuning: the set is small and fixed, and each entry is
validated over 4 seeds.

### 5.3 The point closest to the threshold

`markov`, L = 250, narrow ladder with RBM pretraining:

| fine-tuning | BER | BER top 90 % | BER top 50 % | BER < 10⁻² | top 90 % < 10⁻² | best step (median) |
|---|---|---|---|---|---|---|
| `lr = 10⁻³` | 0.0107 ± 0.0001 | 0.0011 ± 0.0000 | 0.0001 ± 0.0000 | 0/4 | 4/4 | 27 000 |
| `lr = 10⁻⁴` | 0.0186 ± 0.0001 | 0.0029 ± 0.0000 | 0.0004 ± 0.0000 | 0/4 | 4/4 | 28 875 |

The least-confident 10 % of bits has BER ≈ 0.097: nine bits in ten arrive clean and the tenth is
flagged by its own LLR. This is a statement about the confidence structure, not a post-FEC BER.
The lower learning rate, predicted to help, undertrains: at this rate the model is still improving
at the end.

### 5.4 Algebraic redundancy

| strategy at L = 250 | BER | share of the way from trivial to optimal |
|---|---|---|
| copy the 250 systematic bits, guess the parity | 0.2500 | — |
| wide MLP, `direct` | 0.1938 ± 0.0068 | 22 % |
| wide MLP, `stacked` | 0.1867 ± 0.0041 | 25 % |
| wide MLP, `nested` | 0.3065 ± 0.0008 | worse than trivial |
| narrow ladder (random / AE / RBM init) | 0.2477 / 0.2499 / 0.2460 | 0–2 % |
| oracle that knows P | 0.0000 | 100 % |

PCA is equally blind: over 10 seeds its BER on `code` and on `random` agree within one standard
deviation at all four rates (largest difference 0.0003, sd ≈ 0.0007;
[`data/pca_code_vs_random.csv`](../data/pca_code_vs_random.csv)). Soft decisions would not help:
BER / BER-top-90 is 1.02–1.21 on `code` against 1.27–4.77 on `markov`.

**Learnability is not the obstacle.** A two-hidden-layer MLP trained *with the parity as its label*:

| check degree | n_in = 10 | n_in = 100 | n_in = 500 |
|---|---|---|---|
| 1 | 1.0000 | 1.0000 | 1.0000 |
| 2 | 1.0000 | 1.0000 | 1.0000 |
| 3 | 1.0000 | 1.0000 | 1.0000 |
| 4 | 1.0000 | 1.0000 | 0.4995 |

(test accuracy; 0.5 is chance; with degree 4 and 500 inputs it reaches training accuracy 1.0 and
memorizes). An earlier pilot with one eighth of the training steps had found degree 3 at chance
and was read as "gradient descent cannot learn degree-3 parity" (Shalev-Shwartz et al., 2017); it
was undertraining. The source uses degree 3. What the autoencoder lacks is supervision: the
reconstruction loss must discover 250 parity functions at once as a by-product of compression.

### 5.5 Masked-input training measures the mechanism

Denoising autoencoder training (Vincent et al., 2008): a fraction p of inputs is hidden and all
500 are reconstructed. The new metric is the BER on the hidden positions only, normalised against
the ceiling of section 3 (fraction of the achievable inference recovered, p = 0.10, 4 seeds):

| source | ceiling (BER on masked bits) | init | L = 35 | L = 70 | L = 125 | L = 250 |
|---|---|---|---|---|---|---|
| `markov` | 0.0506 (exact Bayes) | random | 64.0 % | 84.5 % | 94.9 % | 95.0 % |
| `markov` | | RBM | 69.4 % | 87.1 % | 94.2 % | 97.1 % |
| `lowdim` | 0.0566 (achievable) | random | 52.4 % | 74.3 % | 85.0 % | 87.2 % |
| `lowdim` | | RBM | 63.8 % | 79.7 % | 86.1 % | 87.3 % |
| `code` | 0.0231 (exact Bayes) | random | 1.3 % | 0.0 % | 0.0 % | 0.0 % |
| `code` | | RBM | 1.1 % | 0.8 % | 3.0 % | 4.8 % |

`random` sits where its ceiling says it must (0.5002 ± 0.0003 against 0.5). On `code` the hidden
bits are the *most* recoverable of the three sources (97.7 % determined exactly), yet the model
recovers under 5 % of that, against 87–97 % on the other two. The randomly initialised ladder
collapses on `code` (best checkpoint at step 1 500 of 30 000, before the learning rate peaks);
the RBM-initialised one trains to the end and gives the same verdict, so the result does not rest
on the collapse. Masking does not improve the overall BER on `code` (0.2477 at p = 0 against 0.2481
at p = 0.5, L = 250). Masking and RBM pretraining do not compose: in a 2 × 3 factorial over 13
operating points their interaction is positive (worse than additive) in 11
([`analizar_combinado.py`](../code/analizar_combinado.py)).

These two experiments (`denoising.py`, `combinado.py`) were run in September 2026 with the same
protocol and were not rerun; their raw per-seed outputs are in `data/denoising/` and
`data/combinado/`.

### 5.6 Layer-wise pretraining

Narrow ladder, 4 seeds; in brackets the change against random initialization and the number of
seeds in which the pretrained model is better:

| source | L | random init | AE pretraining | RBM pretraining | baseline |
|---|---|---|---|---|---|
| `lowdim` | 35 | 0.2610 | 0.1833 (+29.8 %, 4/4) | 0.1911 (+26.8 %, 4/4) | 0.1932 |
| `lowdim` | 70 | 0.1376 | 0.1140 (+17.2 %, 4/4) | 0.1146 (+16.8 %, 4/4) | 0.0977 |
| `lowdim` | 125 | 0.0854 | 0.0720 (+15.8 %, 4/4) | 0.0710 (+16.9 %, 4/4) | 0.0513 |
| `lowdim` | 250 | 0.0386 | 0.0394 (−2.0 %, 0/4) | 0.0369 (+4.4 %, 4/4) | 0.0403 |
| `markov` | 35 | 0.1979 | 0.1418 (+28.3 %, 4/4) | 0.1732 (+12.5 %, 4/4) | 0.1529 |
| `markov` | 70 | 0.1010 | 0.0838 (+17.1 %, 4/4) | 0.0891 (+11.8 %, 4/4) | 0.0915 |
| `markov` | 125 | 0.0464 | 0.0456 (+1.6 %, 3/4) | 0.0441 (+5.0 %, 4/4) | 0.0490 |
| `markov` | 250 | 0.0135 | 0.0143 (−5.8 %, 0/4) | 0.0107 (+20.8 %, 4/4) | 0.0250 |

The prediction registered before the run was that pretraining would not help, because modern
optimization already solves what it solved in 2006. It was refuted: RBM pretraining beats random
initialization in all 8 cells and every seed. The two objectives are not equivalent: the
per-layer autoencoder is better at low rates and worse than random initialization at 250 bits.
On `code` all three initializations stay far from the baseline.

### 5.7 Architecture interacts with rate

Same protocol (`rbm_stack.finetune`) for both models, 4 seeds:

| source | L | baseline | wide MLP (wins) | narrow ladder (wins) | final − best, wide (max) | final − best, ladder (max) | best step, wide / ladder |
|---|---|---|---|---|---|---|---|
| `markov` | 35 | 0.1529 | **0.1471 (4/4)** | 0.1979 (0/4) | +0.0033 | +0.0001 | 4 875 / 29 250 |
| `markov` | 125 | 0.0490 | 0.0502 (0/4) | **0.0464 (4/4)** | +0.0011 | +0.0004 | 21 750 / 29 250 |
| `markov` | 250 | 0.0250 | 0.0308 (0/4) | **0.0135 (4/4)** | +0.0036 | +0.0001 | 11 250 / 29 250 |
| `lowdim` | 250 | 0.0403 | 0.0526 (0/4) | **0.0386 (4/4)** | +0.0118 | +0.0000 | 6 000 / 28 500 |

At an aggressive rate capacity helps; when the rate is generous the wide model finds worse
solutions and degrades after its best checkpoint, while the ladder, which already compresses in its
first layer, keeps improving to the end. Without checkpoint selection the wide MLP would look worse
than it is.

### 5.8 Convolutional encoder

A 1-D convolutional encoder against the wide MLP, same protocol, two rates, 4 seeds:

| source | locality | L | MLP | conv | conv vs MLP | conv better | conv beats baseline |
|---|---|---|---|---|---|---|---|
| `oversamp` | yes (period 4) | 70 | 0.2198 | 0.2202 | −0.2 % | 0/4 | 4/4 |
| `oversamp` | | 125 | 0.0001 | 0.0000 | both ≈ 0 | 4/4 | tie at 0 |
| `markov` | yes (local correlation) | 70 | 0.0884 | 0.0880 | +0.5 % | 3/4 | 4/4 |
| `markov` | | 125 | 0.0502 | 0.0465 | +7.3 % | 4/4 | 4/4 |
| `lowdim` | no (W random) | 70 | 0.1049 | 0.1194 | −13.8 % | 0/4 | 0/4 |
| `lowdim` | | 125 | 0.0589 | 0.0744 | −26.4 % | 0/4 | 0/4 |
| `code` | no (P random) | 70 | 0.3833 | 0.4256 | −11.0 % | 0/4 | 0/4 |
| `code` | | 125 | 0.3430 | 0.3591 | −4.7 % | 0/4 | 0/4 |

A convolution is not a superset of the MLP but a restricted architecture: without locality to
exploit it loses global mixing. It hurts on both sources whose structure is global (`lowdim` and
`code`, the latter acting as a no-locality control because P is random), helps on correlational
structure where the MLP leaves room (`markov` at 125 bits, which it also wins against the
baseline), and changes nothing on `oversamp`, where the MLP with the validated bottleneck already
reaches the same point. The September version (one seed, the earlier wide MLP) reported +10.3 % on
`oversamp` and +2.4 % on `code`; neither survives four seeds and the validated baseline model.

### 5.9 Scale instability of binary latents

With sign() in the forward pass, scaling the pre-activations leaves the output unchanged, so the
loss is blind to their scale; the backward pass is not, because the clipped straight-through
gradient vanishes for |u| > 1. There is a degenerate direction along which weights grow without
penalty while killing their own gradient. On the calibration problem (`oversamp`, L = 250, twice
the entropy), 600 epochs, one seed:

| bottleneck before sign() | final max pre-activation | final BER | best BER |
|---|---|---|---|
| BatchNorm, no affine | 3.8 | 0.0000 | 0.0000 at epoch 450 |
| LayerNorm, no affine | 13.6 | 0.0640 | 0.0278 at epoch 30 |
| tanh | 17.3 | 0.1706 | 0.0001 at epoch 90 |
| LayerNorm, affine | 29.0 | 0.1167 | 0.0289 at epoch 30 |

`tanh` reaches 10⁻⁴ and then destroys the solution. Only BatchNorm without affine parameters,
which normalises each latent dimension over the batch and so feeds back on every bit separately,
keeps the scale bounded and the BER at 0. LayerNorm normalises each sample against its own
dimensions and controls none in particular. Among the three that fail, final scale and final BER
are not monotonically ordered. Even with BatchNorm, best-checkpoint selection remains necessary:
in the main sweep the end-to-end models on `oversamp` lose up to 0.096 BER between their best and
final checkpoint.

### 5.10 Cost of nesting

`nested` − `direct`, median over seeds: overall +0.0012 (mean +0.0142, 90th percentile +0.0328,
n = 80).

| source | L = 35 | L = 70 | L = 125 | L = 250 |
|---|---|---|---|---|
| `markov` | +0.0004 | +0.0071 | +0.0175 | +0.0168 |
| `lowdim` | +0.0091 | +0.0178 | +0.0294 | −0.0017 |
| `oversamp` | +0.0143 | +0.0003 | +0.0006 | +0.0006 |
| `code` | +0.0001 | +0.0006 | +0.0013 | +0.1141 |
| `random` | +0.0002 | +0.0006 | +0.0006 | +0.0562 |

A single rate-compatible model with four operating points is nearly free at the lowest rate and on
`oversamp`, and costs 0.02–0.03 BER in the middle of `markov` and `lowdim`; at 250 bits it fails on
`code` and `random`, where the dedicated models are themselves near the trivial solution. The
nested model is the most reproducible mode (largest seed-to-seed sd 0.0013, against 0.0068 for
`direct` and 0.0214 for the cascade).

### 5.11 Redundancy left in the latent

An autoregressive model over the latent bits gives an upper bound on their entropy (its test
cross-entropy), checked against the Fano lower bound H(z) ≥ H(x) − n·H_b(BER):

| source | L | L / H(source) | latent entropy, upper bound | Fano lower bound | redundancy |
|---|---|---|---|---|---|
| `oversamp` | 250 | 2.00 | 158.6 bits | 125.0 bits | 36.6 % |
| `markov` | 250 | 1.74 | 164.2 bits | 31.6 bits | 34.3 % |
| `markov` | 70 | 0.49 | 59.5 bits | 0.0 bits | 15.1 % |
| `lowdim` | 70 | 0.42 | 66.3 bits | 0.0 bits | 5.3 % |
| `lowdim` | 35 | 0.21 | 34.5 bits | 0.0 bits | 1.3 % |

Redundancy is spare capacity: it grows with L / H. At the low rates where the autoencoder wins,
the latent is nearly incompressible, so entropy coding would not move those points. A first
estimator (marginal entropy minus pairwise mutual information) gave 0 bits for a latent that
reconstructs a 125-bit source and was discarded by this Fano check.

### 5.12 Data saturation

`lowdim`, L = 70, 30 000 fixed steps (so that more data does not also mean more updates), 4 seeds:

| training vectors | BER |
|---|---|
| 200 000 | 0.1082 ± 0.0011 |
| 400 000 | 0.1049 ± 0.0011 |
| 800 000 | 0.1047 ± 0.0002 |
| 1 600 000 | 0.1049 ± 0.0007 |

Flat from 400 000, the size used everywhere. An earlier analysis with a fixed number of epochs
attributed a 14.5 % gain to doubling the data; it came from doubling the number of steps.

---

## 6. Corrections made during the project

The [lab notebook](00-bitacora.md) (Spanish) records each one with its date. In order:

1. A continuous latent was reported as "10× compression"; it was an expansion (50 floats = 1600
   bits). The latent became binary.
2. Decimation by nearest neighbour only understated the baseline on `oversamp`; sample-and-hold was
   added.
3. The first full sweep failed calibration (BER 0.5000 on `oversamp` with spare capacity); the
   cause was the scale instability (5.9).
4. Picking the best mode per seed before averaging created a win; modes are now fixed.
5. The degree-3 parity "barrier" was undertraining (5.4).
6. The `stacked` mode was not Hinton & Salakhutdinov; the faithful version reverses the conclusion
   (5.6).
7. "Autoencoders never win at R ≥ 0.25" was an artifact of one architecture (5.7).
8. The min/max quantizer weakened the PCA baseline; Lloyd-Max removed two wins, one reported at
   216 σ (section 3).
9. A smoke-test run leaked into a real results file and was caught by comparing against saved
   partial results; smoke runs now write elsewhere by construction.
10. The retracted baseline survived in a regenerating script, a hard-coded constant and a data
    column after the text was corrected; all three were removed (November 2026).
11. The masked-bit metric was reported for two weeks without a ceiling; section 3 now gives one.

## 7. Reproduction (November 2026)

The four-seed main sweep had been produced by `ae2.py`, a variant of the harness that lived only
on the server and was never committed; three analysis scripts imported it and could not run from
the repository. In November 2026 the validated configuration was made the published harness, every
script was pointed at it, and every GPU experiment except the two in 5.5 was rerun from a clean
state with [`reproducir_gpu.sh`](../code/reproducir_gpu.sh) (about 17 GPU-hours on three H200s).
Raw per-seed outputs and logs are in `data/`.

**Reproduced exactly** (to the fourth decimal): layer-wise pretraining (5.6), the threshold
experiment (5.3), the parity diagnostic (5.4), the BER values of the scale-instability test (5.9).
**Reproduced in substance**: viability counts (5.1), the win pattern on `markov` and `lowdim`
(5.2), the cost of nesting in the median (5.10), latent redundancy (5.11), data saturation (5.12).

**Changed**, and corrected in the documentation:
- The wide MLP improves with the validated bottleneck (`markov` L = 250: 0.0344 → 0.0304). Its
  win at `markov` L = 35, previously downgraded as protocol-sensitive (0.1564 against a baseline
  of 0.1531), holds in 4/4 seeds (0.1474), and it wins at `oversamp` L = 70, which previously only
  the convolutional encoder did.
- The convolutional encoder no longer helps on `oversamp` or `code`; it still hurts on `lowdim`
  and helps on `markov` (5.8).
- Nesting is cheap in the median but not at 250 bits (5.10).
- Two statements were stronger than their data: "pretraining wins in 16 of 16 cells" (there are 8;
  with the objective fixed, RBM wins 8/8 and the autoencoder objective 5/8), and "the final
  pre-activation scale predicts the final BER monotonically" (it separates only the bounded case).

The bottleneck used by `ae2.py` in September cannot be established: the only patch in the
repository ([`historico/aplicar_fixes.py`](../code/historico/aplicar_fixes.py)) switches it to
LayerNorm, not to the BatchNorm validated by the calibration.

## 8. Limitations and open questions

- All sources are synthetic, which is what makes exact bounds possible. Real signals (standard
  LDPC codewords, public RF datasets) are the obvious next test.
- No post-FEC simulation: 5.3 shows a favourable confidence structure, not an operational BER.
- The PCA quantizer is MSE-optimal, not BER-optimal.
- The convolutional encoder was tested at two rates.
- `code` is a random degree-3 code. Running the harness on degree 2 would locate the frontier of
  the reconstruction objective; flip noise (rather than masking) on `code`, which turns denoising
  into syndrome decoding, is implemented and not run; an auxiliary objective that supervises the
  algebraic structure is the most direct follow-up.
- The masked-bit ceiling for `lowdim` is an achievable method, not the Bayes optimum.

## References

- Baldi, P., & Hornik, K. (1989). Neural networks and principal component analysis: Learning from
  examples without local minima. *Neural Networks*, 2(1), 53–58.
- Bengio, Y., Léonard, N., & Courville, A. (2013). Estimating or propagating gradients through
  stochastic neurons for conditional computation. arXiv:1308.3432.
- Boufounos, P. T., & Baraniuk, R. G. (2008). 1-bit compressive sensing. *42nd Annual Conference on
  Information Sciences and Systems (CISS)*, 16–21.
- Charikar, M. (2002). Similarity estimation techniques from rounding algorithms. *Proceedings of
  the 34th ACM Symposium on Theory of Computing (STOC)*, 380–388.
- Cover, T. M. (1965). Geometrical and statistical properties of systems of linear inequalities
  with applications in pattern recognition. *IEEE Transactions on Electronic Computers*, EC-14(3),
  326–334.
- Cover, T. M., & Thomas, J. A. (2006). *Elements of Information Theory* (2nd ed.). Wiley.
- Equitz, W. H. R., & Cover, T. M. (1991). Successive refinement of information. *IEEE Transactions
  on Information Theory*, 37(2), 269–275.
- Hinton, G. E. (2002). Training products of experts by minimizing contrastive divergence. *Neural
  Computation*, 14(8), 1771–1800.
- Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural
  networks. *Science*, 313(5786), 504–507.
- Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by
  reducing internal covariate shift. *Proceedings of ICML*.
- Li, Y., Tao, C., Seco-Granados, G., Mezghani, A., Swindlehurst, A. L., & Liu, L. (2017). Channel
  estimation and performance analysis of one-bit massive MIMO systems. *IEEE Transactions on Signal
  Processing*, 65(15), 4075–4089.
- Lloyd, S. P. (1982). Least squares quantization in PCM. *IEEE Transactions on Information
  Theory*, 28(2), 129–137.
- Max, J. (1960). Quantizing for minimum distortion. *IRE Transactions on Information Theory*, 6(1),
  7–12.
- Shalev-Shwartz, S., Shamir, O., & Shammah, S. (2017). Failures of gradient-based deep learning.
  *Proceedings of ICML*.
- Shannon, C. E. (1959). Coding theorems for a discrete source with a fidelity criterion. *IRE
  National Convention Record*.
- Vincent, P., Larochelle, H., Bengio, Y., & Manzagol, P.-A. (2008). Extracting and composing robust
  features with denoising autoencoders. *Proceedings of ICML*.
