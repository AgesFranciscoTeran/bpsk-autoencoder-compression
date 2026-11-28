# Datos

Todos los resultados del proyecto, crudos y por semilla. Las tablas de la
documentación las imprime `code/tablas_resultados.py` a partir de estos
archivos; ninguna cifra del texto se escribe a mano.

Los experimentos con GPU se reprodujeron completos el 28-11-2026 con
`code/reproducir_gpu.sh` (salvo `denoising/` y `combinado/`, de septiembre). Los
logs de cada corrida, con la curva de validación de cada modelo, están en
`logs/`.

## Nivel 1 (NumPy, sin GPU)

| archivo | qué es | lo genera |
|---|---|---|
| `cotas_teoricas.csv` | entropía de cada fuente y cota de Shannon por escalón | `generar_tablas.py` |
| `baselines_clasicos.csv` | **la vara vigente** (Lloyd-Max) y las alternativas que perdieron | `vara_definitiva.py` → `consolidar_varas.py` |
| `varas_definitivas.json` | el detalle de la vara: cada método probado por fuente y escalón | `vara_definitiva.py` |
| `baselines_minmax_historico.csv` | la vara **retractada** (cuantizador min/max), solo como registro | `generar_tablas.py` |
| `pca_code_vs_random.csv`, `pca_multisemilla.csv`, `pca_vs_random.csv` | PCA es ciego al código, 10 semillas | `generar_tablas.py`, `verificar_robustez.py` |
| `varas_tapados.json` | techo alcanzable de `ber_tapados` y la comparación con lo medido | `vara_tapados.py` |
| `procedencia.json` | fecha, semillas, versiones y hash de la verificación de robustez | `verificar_robustez.py` |

## Niveles 2 y 3 (GPU)

| carpeta | experimento | archivos | lo genera |
|---|---|---|---|
| `barrido/` | barrido principal: 5 fuentes × 3 modos × 4 escalones × 4 semillas | `v4_resultados.jsonl` (crudo), `v4_tabla.csv`, `v4_resumen.csv`, `v4_revision.csv` | `ae_telecom_v4.py`, `check_v4.py` |
| `calibracion/` | inestabilidad de escala: cuatro cuellos, curva por época | `gate_test3_s0.json` | `gate_test3.py` |
| `rbm_stack/` | preentrenamiento por capas (RBM, AE) frente a inicialización aleatoria | `rbm_stack.csv`, un JSON por fuente y semilla | `rbm_stack.py` |
| `confundido/` | MLP ancho frente a escalera con protocolo idéntico | `confundido.json` | `confundido.py` |
| `umbral/` | `markov` L=250 con salida blanda, dos tasas de ajuste | `umbral.json` | `umbral.py` |
| `cierre/` | paridad supervisada, encoder convolucional, saturación de datos | `paridad.json`, `conv.jsonl`, `datos.jsonl` | `cierre.py` |
| `entropia_latente/` | entropía del latente con modelo autoregresivo y cota de Fano | un JSON por punto | `entropia_latente2.py` |
| `denoising/` | enmascarado de entrada, `ber_tapados` (septiembre de 2026) | un JSON por fuente y semilla, `denoising_resumen.csv` | `denoising.py` |
| `combinado/` | factorial inicialización × ruido, 312 celdas (septiembre de 2026) | `combinado.jsonl`, `combinado.csv` | `combinado.py` |
| `v1/`, `v2_v3/` | arneses previos en CPU, solo como registro | ver su `LEEME.md` | `code/historico/` |

Convenciones: `ber_test` / `test_ber` es el BER de test **en el mejor checkpoint
por validación**; `*_final` es el del último paso; `best_step` / `mejor_step` el
paso de ese checkpoint. `vara` es siempre la de `baselines_clasicos.csv`.
