# Preentrenamiento por capas

Salida de `code/rbm_stack.py`, reproducida el 28-11-2026 (log en
`data/logs/rbm_stack_*.log`).

Tres brazos sobre la misma escalera estrecha (500 → 250 → 125 → 70 → 35,
sigmoides intermedias, `BatchNorm1d(affine=False)` + STE en el cuello), mismo
ajuste fino (30 000 pasos, mejor checkpoint por validación), 4 semillas:

- `ladder_random` — inicialización aleatoria, extremo a extremo (control)
- `stacked_ae` — voraz por capas con un autoencoder superficial sobre
  activaciones continuas, luego ajuste fino
- `stacked_rbm` — voraz por capas con RBM binaria-binaria (CD-1), encoder `W`,
  decoder `Wᵀ`, luego ajuste fino (Hinton y Salakhutdinov, 2006)

## Archivos

- `rbm_stack.csv` — una fila por (fuente, semilla, brazo, L): `ber_test` (mejor
  checkpoint), `ber_test_final`, `ber_val`, `mejor_step` y `vara` (la vigente).
- `rbm_stack_<fuente>_s<semilla>.json` — las mismas filas más el log del
  preentrenamiento (error de reconstrucción y tiempo de cada etapa).
- `rbm_stack_cfg.json` — la configuración de la corrida.

Las tablas resumidas están en `docs/03-resultados.md` y en
`docs/technical-report.md` (sección 5.6); las imprime
`code/tablas_resultados.py`. Los experimentos que reutilizan este protocolo
escriben en sus propias carpetas: `data/confundido/`, `data/umbral/`,
`data/denoising/`, `data/combinado/`.

*Las tablas que tenía este archivo en septiembre se quitaron: llevaban varas
anteriores al recálculo con Lloyd-Max (`lowdim` L=70: 0.1861 en vez de 0.0977).*
