#!/usr/bin/env bash
# radix-prompt.sh: envía un mensaje a radix-server (POST /message, SPEC.md §6.1).
#
# Ejemplos:
#   # Nueva conversación (system prompt), guardarla y quedarme solo con el branch_id:
#   BID=$(./scripts/radix-prompt.sh --commit --role system --quiet "Eres un asistente que...")
#
#   # Continuar desde esa rama, pedir algo y guardar la respuesta:
#   ./scripts/radix-prompt.sh --commit --branch-id "$BID" --decode "Buscame en la libreria el codigo de..."
#
#   # Sin razonamiento (equivalente a --reasoning off en llama-server):
#   ./scripts/radix-prompt.sh --commit --branch-id "$BID" --decode --no-think "Respondeme directo, sin pensar en voz alta."
#
# Variables de entorno: RADIX_HOST (default 127.0.0.1), RADIX_PORT (default 18190).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=radix-cli-lib.sh
source "$SCRIPT_DIR/radix-cli-lib.sh"

commit=false
decode=false
branch_id=""
role="user"
max_tokens=""
temperature=""
enable_thinking=""
tools=""
tool_choice=""
parallel_tool_calls=""
quiet=false

usage() {
    cat <<'EOF'
Uso: radix-prompt.sh [opciones] "mensaje"

Opciones:
  --commit             Confirma la rama resultante (permanente, devuelve branch_id)
  --branch-id ID       Continúa desde esta rama (si se omite, crea una raíz nueva)
  --decode             Genera una respuesta del modelo
  --no-decode          Solo hace prefill del mensaje, no genera respuesta (default)
  --role ROLE          Rol del mensaje: system|user|assistant|tool (default: user)
  --max-tokens N       Límite de tokens a generar
  --temperature F      Temperatura de sampling (default del server: 0.0)
  --think              Habilita el razonamiento/thinking del modelo (<think>...</think>)
  --no-think           Desactiva el razonamiento del modelo (equivalente a --reasoning off)
  --tools JSON|@FILE   Array de herramientas (formato OpenAI, ver SPEC.md §6.1).
                       @FILE lee el JSON desde un archivo.
  --tool-choice C      auto|none|required (default: auto)
  --parallel-tool-calls B  true|false; si se omite usa la capacidad del template
  -q, --quiet          Imprime solo el branch_id (vacío si no se confirmó)
  -h, --help           Muestra esta ayuda

Variables de entorno: RADIX_HOST (default 127.0.0.1), RADIX_PORT (default 18190)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --commit)
            commit=true
            shift
            ;;
        --branch-id)
            [[ $# -ge 2 ]] || { echo "error: --branch-id requiere un valor" >&2; exit 1; }
            [[ -n "$2" ]] || { echo "error: --branch-id no puede estar vacío (¿una variable sin capturar?)" >&2; exit 1; }
            branch_id="$2"
            shift 2
            ;;
        --decode)
            decode=true
            shift
            ;;
        --no-decode)
            decode=false
            shift
            ;;
        --role)
            [[ $# -ge 2 ]] || { echo "error: --role requiere un valor" >&2; exit 1; }
            role="$2"
            shift 2
            ;;
        --max-tokens)
            [[ $# -ge 2 ]] || { echo "error: --max-tokens requiere un valor" >&2; exit 1; }
            max_tokens="$2"
            shift 2
            ;;
        --temperature)
            [[ $# -ge 2 ]] || { echo "error: --temperature requiere un valor" >&2; exit 1; }
            temperature="$2"
            shift 2
            ;;
        --think)
            enable_thinking=true
            shift
            ;;
        --no-think)
            enable_thinking=false
            shift
            ;;
        --tools)
            [[ $# -ge 2 ]] || { echo "error: --tools requiere un valor" >&2; exit 1; }
            tools="$2"
            shift 2
            ;;
        --tool-choice)
            [[ $# -ge 2 ]] || { echo "error: --tool-choice requiere un valor" >&2; exit 1; }
            tool_choice="$2"
            shift 2
            ;;
        --parallel-tool-calls)
            [[ $# -ge 2 ]] || { echo "error: --parallel-tool-calls requiere un valor" >&2; exit 1; }
            parallel_tool_calls="$2"
            shift 2
            ;;
        -q|--quiet)
            quiet=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            break
            ;;
        -*)
            echo "error: opción desconocida '$1'" >&2
            usage >&2
            exit 1
            ;;
        *)
            break
            ;;
    esac
done

if [[ $# -lt 1 ]]; then
    echo "error: falta el mensaje" >&2
    usage >&2
    exit 1
fi
message="$1"

# --tools @FILE: leer el JSON de herramientas desde un archivo.
if [[ "$tools" == @* ]]; then
    tools="$(cat "${tools#@}")"
fi

query="commit=${commit}&decode=${decode}"
if [[ -n "$branch_id" ]]; then
    query="branch_id=${branch_id}&${query}"
fi

body="$(radix_build_message_body "$role" "$message" "$max_tokens" "$temperature" "$enable_thinking" "$tools" "$tool_choice" "$parallel_tool_calls")"

echo "[radix-prompt] Sending request at $(date +%s%N)" >&2
response="$(radix_post "/message?${query}" "$body")"
echo "[radix-prompt] Response received at $(date +%s%N)" >&2

if [[ "$quiet" == "true" ]]; then
    python3 -c 'import json,sys; print(json.load(sys.stdin).get("branch_id",""))' <<<"$response"
else
    echo "$response"
fi
