#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit

server="${RADIX_SERVER:-./build-strix-rocmfp4/bin/radix-server}"
model="${MODEL:-/home/usuario/models/CHADROCK-35B-Ace-Saber-MTP-ROCmFPX-MoEQuality-7.07BPW.gguf}"
host="${HOST:-0.0.0.0}"
port="${PORT:-18190}"
ctx_size="${CTX_SIZE:-8192}"
parallel="${PARALLEL:-4}"
ngl="${NGL:-999}"

# Cargar las .so de la misma carpeta del binario. Su RUNPATH (DT_RUNPATH) apunta a
# build-strix-rocmfp4/bin, que puede tener libs recompiladas e incompatibles con este
# binario si se copia a otro lado luego. LD_LIBRARY_PATH tiene precedencia sobre
# DT_RUNPATH, así que esto fuerza las libs locales y consistentes.
lib_dir="$(cd "$(dirname "${server}")" && pwd)"
export LD_LIBRARY_PATH="${lib_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-11.5.1}"
export GGML_HIP_ENABLE_UNIFIED_MEMORY="${GGML_HIP_ENABLE_UNIFIED_MEMORY:-1}"

# radix-server (RadixKV, ver SPEC.md) es un binario mínimo: a propósito NO
# tiene la mayoría de las flags de llama-server. No hay --jinja (la plantilla
# de chat siempre se aplica), --reasoning*, -dev, -fa, -b/-ub, -t/-tb,
# -ctk/-ctv, --temp/--top-p/--top-k/--seed (la temperatura es por-request, va
# en el body JSON de /message), --mmproj, ni --cache-prompt (SPEC.md §2.2 lo
# elimina a propósito, junto con el modelo de slots). Tampoco hay
# --spec-draft-* (MTP/speculative decoding no es parte del diseño de
# RadixKV). Sus propias perillas están documentadas en SPEC.md §10.5.
exec "${server}" \
  -m "${model}" \
  --host "${host}" \
  --port "${port}" \
  -c "${ctx_size}" \
  -np "${parallel}" \
  -ngl "${ngl}" \
  --kv-fragment-size 64 \
  --state-slots 16 \
  --max-nodes 4096
