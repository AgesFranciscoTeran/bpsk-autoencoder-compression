#!/usr/bin/env bash
# =============================================================================
# Reproduce todos los experimentos con GPU del proyecto (niveles 2 y 3), con la
# configuracion validada, y deja los datos crudos en data/.
#
#   bash code/reproducir_gpu.sh            # GPUs 0,1,2 (por defecto)
#   GPUS=1,2,3 bash code/reproducir_gpu.sh
#
# Tres colas en paralelo, una por GPU. Todo es reanudable: si algo se cae, se
# relanza el mismo comando y cada script salta lo que ya esta en disco.
# Referencia: ~6-7 h de reloj en 3 x H200 (~17 h-GPU).
#
# No re-ejecuta denoising.py ni combinado.py: sus datos crudos por semilla ya
# estan en data/denoising/ y data/combinado/.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."
IFS=',' read -ra G <<< "${GPUS:-0,1,2}"
[ "${#G[@]}" -ge 3 ] || { echo "hacen falta 3 GPUs (GPUS=a,b,c)"; exit 1; }
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8     # servidor compartido
mkdir -p data/logs
SELLO=$(date +%Y%m%d_%H%M)

paso() {   # paso <gpu> <nombre> <comando...>
  local gpu=$1 nombre=$2; shift 2
  local log="data/logs/${nombre}_${SELLO}.log"
  echo "[$(date +%H:%M)] GPU $gpu  inicia  $nombre  -> $log"
  if CUDA_VISIBLE_DEVICES=$gpu python3 -u "$@" > "$log" 2>&1; then
    echo "[$(date +%H:%M)] GPU $gpu  termina $nombre"
  else
    echo "[$(date +%H:%M)] GPU $gpu  FALLA   $nombre (ver $log)"
  fi
}

echo "[*] humo en CPU del arnes antes de gastar GPU"
python3 code/ae_telecom_v4.py --mode smoke --device cpu --outdir /tmp/ae_smoke_$$ \
    --trainers nested direct stacked > /dev/null || { echo "el humo falla"; exit 1; }

# --- cola A: barrido principal, mitad 0; despues el 2x2 checkpoint/arquitectura
(
  paso "${G[1]}" barrido_shard0 code/ae_telecom_v4.py --mode full --device cuda \
       --trainers nested direct stacked --shard 0 --num-shards 2
  paso "${G[1]}" confundido code/confundido.py --device cuda
) &

# --- cola B: barrido principal, mitad 1; calibracion de escala; encoder conv
(
  paso "${G[2]}" barrido_shard1 code/ae_telecom_v4.py --mode full --device cuda \
       --trainers nested direct stacked --shard 1 --num-shards 2
  paso "${G[2]}" gate_test3 code/gate_test3.py --device cuda
  paso "${G[2]}" cierre_conv code/cierre.py --stage conv --device cuda
) &

# --- cola C: preentrenamiento por capas, umbral, entropia, paridad y datos
(
  paso "${G[0]}" rbm_stack code/rbm_stack.py --device cuda
  paso "${G[0]}" umbral code/umbral.py --device cuda
  paso "${G[0]}" entropia code/entropia_latente2.py --device cuda
  paso "${G[0]}" cierre_paridad code/cierre.py --stage paridad --device cuda
  paso "${G[0]}" cierre_datos code/cierre.py --stage datos --device cuda
) &

wait
echo "[*] consolidando el barrido"
python3 code/ae_telecom_v4.py --report --outdir data/barrido > "data/logs/barrido_reporte_${SELLO}.log" 2>&1
python3 code/check_v4.py data/barrido | tee "data/logs/check_v4_${SELLO}.log"
echo "[*] listo: $(date)"
