#!/usr/bin/env bash
# radix-delete.sh: borra una rama (con sus descendientes) o todo el cache
# (POST /message/delete, SPEC.md §6.2, §7.2).
#
# Ejemplos:
#   ./scripts/radix-delete.sh --branch-id 54     # borra la rama 54 y su subárbol
#   ./scripts/radix-delete.sh --all              # borra TODO el cache (irreversible)
#
# Variables de entorno: RADIX_HOST (default 127.0.0.1), RADIX_PORT (default 18190).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=radix-cli-lib.sh
source "$SCRIPT_DIR/radix-cli-lib.sh"

branch_id=""
delete_all=false
yes=false

usage() {
    cat <<'EOF'
Uso:
  radix-delete.sh --branch-id ID [-y]   Borra esa rama y todo su subárbol
  radix-delete.sh --all [-y]            Borra TODO el cache (irreversible)

Opciones:
  --branch-id ID   Rama a borrar (en cascada, incluye descendientes)
  --all            Borra todas las raíces del bosque (reset completo)
  -y, --yes        No pedir confirmación antes de --all
  -h, --help       Muestra esta ayuda

Variables de entorno: RADIX_HOST (default 127.0.0.1), RADIX_PORT (default 18190)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --branch-id)
            [[ $# -ge 2 ]] || { echo "error: --branch-id requiere un valor" >&2; exit 1; }
            [[ -n "$2" ]] || { echo "error: --branch-id no puede estar vacío (¿una variable sin capturar?)" >&2; exit 1; }
            branch_id="$2"
            shift 2
            ;;
        --all)
            delete_all=true
            shift
            ;;
        -y|--yes)
            yes=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: opción desconocida '$1'" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ -n "$branch_id" && "$delete_all" == "true" ]]; then
    echo "error: usá --branch-id o --all, no ambos" >&2
    exit 1
fi

if [[ -z "$branch_id" && "$delete_all" != "true" ]]; then
    echo "error: hace falta --branch-id ID o --all" >&2
    usage >&2
    exit 1
fi

if [[ "$delete_all" == "true" && "$yes" != "true" ]]; then
    read -r -p "Esto borra TODO el cache de radix-server (todas las conversaciones guardadas). ¿Confirmás? [y/N] " reply
    case "$reply" in
        y|Y|yes|YES) ;;
        *) echo "cancelado" >&2; exit 1 ;;
    esac
fi

if [[ -n "$branch_id" ]]; then
    radix_post "/message/delete?branch_id=${branch_id}"
else
    radix_post "/message/delete"
fi
