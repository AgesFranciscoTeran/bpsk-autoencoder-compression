---
layout: default
title: Reproducir los experimentos
---

# Reproducir los experimentos

El proyecto se reproduce en **tres niveles independientes**. El nivel 1 no
necesita GPU ni PyTorch y valida la parte teórica y los baselines clásicos; el
nivel 2 necesita GPU y reproduce el barrido principal de autoencoders; el nivel
3 son los experimentos posteriores al barrido, cada uno con su propio script.
Los niveles 2 y 3 se lanzan juntos con un solo comando.

Todo esto se ejecutó desde un clon limpio en noviembre de 2026: los datos de
`data/` salen de esa corrida (ver la [bitácora](00-bitacora.md)).

---

## Nivel 1 — sin GPU, en segundos

Regenera las cotas de Shannon, los baselines clásicos y el hallazgo de que PCA
es ciego a la redundancia algebraica. Es lo que respalda todos los resultados
marcados como verificados.

```bash
cd ruta/al/repositorio
pip install -r requirements.txt

python3 code/generar_tablas.py     # cotas + baselines históricos
python3 code/vara_definitiva.py    # la vara vigente (Lloyd-Max)
python3 code/consolidar_varas.py   # -> data/baselines_clasicos.csv
python3 code/generar_figuras.py    # escribe figs/*.png
```

**Tres scripts y no uno, a propósito.** `generar_tablas.py` usa el cuantizador
uniforme min/max, que es la vara **retractada**: su rango crece con el número de
muestras, así que el baseline empeoraba cuantos más datos se le daban. Escribía
`baselines_clasicos.csv`, el mismo archivo que hoy guarda la vara buena, de modo
que ejecutar el nivel 1 deshacía la corrección en silencio y arrastraba a las
figuras y a la presentación, que leen de ahí.

Ahora escribe `baselines_minmax_historico.csv` y no toca la vara vigente. Lo que
sigue produciendo es válido: las cotas de Shannon y la evidencia de que PCA es
ciego al código.

Salida esperada al final de `generar_tablas.py`:

```
PCA sobre 'code' vs 'random' (si son iguales, PCA es ciego al codigo):
      L     code   random      dif
     35   0.4153   0.4161  -0.0008
     70   0.3794   0.3789  +0.0005
    125   0.3350   0.3354  -0.0004
    250   0.2529   0.2536  -0.0007
```

Si esos cuatro números se reproducen, el hallazgo de que PCA es ciego al
código queda confirmado en tu máquina. Las semillas están fijadas (`SEED = 0`,
`numpy.random.default_rng`), así que los valores deben coincidir dígito a
dígito. El hallazgo no depende del cuantizador, porque se aplica el mismo a
`code` y a `random`; la **vara** sí depende, y esa se regenera aparte.

### La vara vigente, en dos pasos

Un script **calcula** y otro **formatea**. La separación es deliberada: el
segundo no tiene ninguna decisión científica dentro, así que se puede releer en
un minuto y no hay dos sitios donde el mismo número pueda divergir.

```bash
python3 code/vara_definitiva.py     # -> data/varas_definitivas.json
python3 code/consolidar_varas.py    # -> data/baselines_clasicos.csv
```

`vara_definitiva.py` prueba, para cada fuente y escalón, cuantización uniforme
frente a Lloyd-Max, síntesis por transpuesta frente a mínimos cuadrados,
decimación donde aplica y el oráculo de paridad en `code`, y se queda con la
mejor. Tarda varios minutos y no necesita GPU.

`consolidar_varas.py` escribe una fila por (fuente, escalón) con la vara
vigente y, al lado, las alternativas que perdieron —incluida la columna
`ber_minmax_historico`, la retractada— para que el recálculo quede auditable
desde el propio CSV. Comprueba además que no falte ninguna fuente: el CSV
anterior había perdido las cuatro filas de `code` sin que nadie lo notara, y los
consumidores se quedaban con la vara en blanco.

```bash
python3 code/consolidar_varas.py --verificar   # no escribe; compara CSV y JSON
```

Ese modo es el que conviene dejar en cualquier comprobación previa a publicar:
falla si el CSV en disco no es exactamente lo que el JSON implica.

### La vara de `ber_tapados`

`ber_tapados` —el BER medido solo en las posiciones enmascaradas— se reportó
durante dos semanas contra 0.5 y contra nada más. `vara_tapados.py` calcula el
techo: el mejor valor alcanzable por alguien que conoce la estructura de la
fuente.

```bash
python3 code/vara_tapados.py                 # -> data/varas_tapados.json
python3 code/vara_tapados.py --sin-comparar  # solo la vara, sin leer el nivel 3
```

Tarda unos 25 segundos y no necesita GPU. Cuatro de las cinco fuentes admiten el
óptimo de Bayes en forma cerrada —`random` analítico, `oversamp` por
combinatoria de bloques, `markov` por forward-backward y `code` por rango sobre
GF(2)— y son **pisos exactos**. `lowdim` no: ahí la posterior es una gaussiana
restringida a un cono, así que se usa el estimador de margen máximo conociendo
*W*, que es una **vara alcanzable**, no un óptimo demostrado. La salida etiqueta
cada fila con su tipo, y conviene conservar la distinción al citarla.

Si existen `data/denoising/denoising_resumen.csv` o
`data/combinado/combinado.csv`, imprime además medido contra vara y la fracción
del camino realmente alcanzable. Las dos corridas salen etiquetadas por origen y
no se fusionan: son experimentos distintos, y mezclarlos en una misma fila ya
costó una corrección.

### Qué comprobar

| Comprobación | Criterio |
|---|---|
| `random` alcanza el BER mínimo | ninguna fila con `ber_minimo` < cota |
| `code` a 250 bits | `oraculo 250/250` con BER 0.0000 |
| `oversamp` a 125 bits | `decimacion m=4 (hold)` con BER 0.0000 |
| PCA sobre `code` ≈ PCA sobre `random` | diferencia < 0.001 en los 4 escalones |
| vara de `ber_tapados` sobre `random` | 0.5000 con sd 0.0000 en las tres *p* |

---

## Nivel 2 y 3 — experimentos con GPU

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
bash code/reproducir_gpu.sh            # GPUs 0,1,2;  GPUS=1,2,3 para otras
```

Un solo comando corre **todos** los experimentos con GPU, en tres colas
paralelas, y deja los datos crudos en `data/`. Referencia: unas 6–7 horas de
reloj en tres H200 (~17 h-GPU). Todo es reanudable: si algo se cae, se relanza
el mismo comando y cada script salta lo que ya está en disco. Antes de tocar la
GPU corre un humo del arnés en CPU.

Todos los experimentos usan **la misma configuración validada**, implementada
una sola vez en `ae_telecom_v4.py` (`entrena`) y reutilizada por los demás:
`BatchNorm1d(affine=False)` antes del binarizador, AdamW + OneCycle con
`lr = 1e-3`, 30 000 pasos fijos, validación separada de test y mejor checkpoint
por validación. Cada semilla fija a la vez la instancia de la fuente y la
inicialización. La vara se lee de `data/baselines_clasicos.csv`; ningún script
la calcula ni la lleva escrita a mano.

| script | qué responde | escribe |
|---|---|---|
| `ae_telecom_v4.py` | barrido principal: 5 fuentes × 3 modos × 4 escalones × 4 semillas | `data/barrido/` |
| `check_v4.py` | controles del barrido: Shannon, calibración, monotonía, modo fijo | `data/barrido/v4_revision.csv` |
| `gate_test3.py` | inestabilidad de escala: cuatro cuellos sobre `oversamp` L=250 | `data/calibracion/` |
| `rbm_stack.py` | preentrenamiento fiel a Hinton frente a escalera aleatoria | `data/rbm_stack/` |
| `confundido.py` | MLP ancho frente a escalera con protocolo idéntico | `data/confundido/` |
| `umbral.py` | si `markov` L=250 cruza 10⁻² con salida blanda | `data/umbral/` |
| `cierre.py` | paridad, convolución (4 semillas) y saturación de datos | `data/cierre/` |
| `entropia_latente2.py` | redundancia del latente (modelo autoregresivo, cota de Fano) | `data/entropia_latente/` |
| `denoising.py` | si el enmascarado abre el camino de gradiente | `data/denoising/` |
| `combinado.py` | factorial inicialización × ruido | `data/combinado/` |

`denoising.py` y `combinado.py` no están en el lanzador: sus datos crudos por
semilla ya están en el repositorio y su protocolo es el mismo. Para
re-ejecutarlos:

```bash
python3 code/denoising.py                  # rejilla completa, ~4 h
python3 code/denoising.py --solo-resumen   # sin GPU: rehace el resumen desde los JSON
python3 code/combinado.py                  # factorial completo, ~5 h
python3 code/analizar_combinado.py         # rehace la estadística, segundos
```

### Calibración primero

El barrido incluye su propia prueba de calibración, y `check_v4.py` falla si no
la pasa: `oversamp` con 125 y 250 bits de latente para 125 bits de entropía. Al
autoencoder le sobra capacidad, así que la respuesta correcta es BER ≈ 0. Si no
la alcanza, cualquier otro número mide defectos del arnés y no autoencoders.
Para correrla sola, en ~8 minutos:

```bash
python3 code/ae_telecom_v4.py --mode full --regimes oversamp --trainers direct --seeds 0
```

### Modos del arnés

```bash
python3 code/ae_telecom_v4.py --mode smoke --device cpu   # segundos, valida que corre
python3 code/ae_telecom_v4.py --mode quick                # ~minutos en una GPU
python3 code/ae_telecom_v4.py --mode full                 # el barrido del proyecto
python3 code/ae_telecom_v4.py --report                    # tabla y resumen
python3 code/check_v4.py data/barrido                     # controles
```

`--cuello tanh` reproduce la versión original de v4, la que colapsaba; queda
solo como referencia histórica. Los modos `--quick` de `cierre.py`,
`denoising.py` y `combinado.py` escriben en un directorio aparte por
construcción, para que una prueba de humo no pueda mezclarse con una corrida
real.

---

## Estructura del repositorio

```
.
├── README.md                  resumen en inglés (portafolio)
├── index.md                   página principal del sitio (español)
├── docs/                      teoría, metodología, resultados, bibliografía, bitácora
├── code/
│   ├── generar_tablas.py      nivel 1: cotas y baselines históricos (sin GPU)
│   ├── vara_definitiva.py     nivel 1: calcula la vara vigente (Lloyd-Max)
│   ├── consolidar_varas.py    nivel 1: JSON de varas -> baselines_clasicos.csv
│   ├── vara_tapados.py        nivel 1: vara de ber_tapados (Bayes + margen máximo)
│   ├── generar_figuras.py     nivel 1: figuras del sitio
│   ├── figuras_readme.py      figuras del README, desde data/
│   ├── reproducir_gpu.sh      niveles 2 y 3: todo lo que necesita GPU
│   ├── ae_telecom_v4.py       arnés validado y barrido principal
│   ├── check_v4.py            controles del barrido
│   ├── gate_test*.py          calibración del arnés (el 3 es el definitivo)
│   ├── rbm_stack.py           preentrenamiento fiel a Hinton
│   ├── confundido.py          checkpoint frente a arquitectura
│   ├── umbral.py              cruzar 10⁻² con decisión blanda
│   ├── cierre.py              paridad, convolución, datos
│   ├── entropia_latente2.py   entropía del latente
│   ├── denoising.py           enmascarado de entrada
│   ├── combinado.py           factorial inicialización × ruido
│   ├── analizar_combinado.py  análisis separado de la corrida
│   ├── build_presentacion.py  regenera el PDF de la presentación
│   └── historico/             arneses v1–v3 y parches antiguos, solo referencia
├── data/                      resultados crudos (JSON/JSONL/CSV) y logs de cada corrida
├── figs/                      figuras regenerables
└── presentacion/              PDF de la presentación y su página de incrustación
```

## Entorno de referencia

Los experimentos con GPU se ejecutaron en noviembre de 2026 sobre H200 (bf16),
Python 3.11, PyTorch 2.6 + CUDA 12.4, NumPy 2.0, pandas 2.2. El nivel 1 no
depende del hardware.

## Publicar este sitio

El repositorio está listo para GitHub Pages con Jekyll:

1. Sube el contenido a un repositorio público.
2. Settings → Pages → Source: *Deploy from a branch*, rama `main`, carpeta `/`.
3. El sitio queda en `https://USUARIO.github.io/REPO/`.

Si el repositorio es privado, GitHub Pages requiere plan de pago; en ese caso
los archivos markdown se leen igual directamente en GitHub sin activar Pages.
