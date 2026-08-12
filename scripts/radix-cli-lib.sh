#!/usr/bin/env bash
# Funciones compartidas por radix-prompt.sh y radix-delete.sh.
# No se ejecuta directamente: se importa con `source`. Requiere curl y python3.

RADIX_HOST="${RADIX_HOST:-127.0.0.1}"
RADIX_PORT="${RADIX_PORT:-18190}"

# radix_post <path-con-query> [body-json]
# Hace POST a radix-server. Si el status HTTP es 2xx imprime el body de la
# respuesta en stdout; si no, imprime un error en stderr y retorna 1.
radix_post() {
    local path="$1"
    local body="${2:-}"
    local url="http://${RADIX_HOST}:${RADIX_PORT}${path}"
    local response status content

    local curl_start curl_end curl_elapsed
    curl_start=$(date +%s%N)

    if [[ -n "$body" ]]; then
        response="$(curl -sS -w '\n%{http_code}' -X POST "$url" \
            -H "Content-Type: application/json" -d "$body")" || {
            echo "error: no se pudo conectar a ${url}" >&2
            return 1
        }
    else
        response="$(curl -sS -w '\n%{http_code}' -X POST "$url")" || {
            echo "error: no se pudo conectar a ${url}" >&2
            return 1
        }
    fi

    curl_end=$(date +%s%N)
    curl_elapsed=$(( (curl_end - curl_start) / 1000000 ))
    echo "[radix-cli] curl POST ${path} completed in ${curl_elapsed}ms" >&2

    status="${response##*$'\n'}"
    content="${response%$'\n'*}"

    if [[ "$status" -lt 200 || "$status" -ge 300 ]]; then
        echo "error: ${url} devolvió HTTP ${status}: ${content}" >&2
        return 1
    fi

    echo "$content"
}

# radix_build_message_body <role> <content> [max_tokens] [temperature] [enable_thinking: true|false|""] [tools: json|""] [tool_choice: auto|none|required|""] [parallel_tool_calls: true|false|""]
# tools recibe un array JSON de herramientas (formato OpenAI, ver SPEC.md §6.1)
# tal cual; se parsea con json.loads para preservar el anidamiento.
radix_build_message_body() {
    python3 -c '
import json, sys
role, content, max_tokens, temperature, enable_thinking, tools, tool_choice, parallel_tool_calls = sys.argv[1:9]
body = {"messages": [{"role": role, "content": content}]}
if max_tokens:
    body["max_tokens"] = int(max_tokens)
if temperature:
    body["temperature"] = float(temperature)
if enable_thinking:
    body["enable_thinking"] = enable_thinking == "true"
if tools:
    body["tools"] = json.loads(tools)
if tool_choice:
    body["tool_choice"] = tool_choice
if parallel_tool_calls:
    body["parallel_tool_calls"] = parallel_tool_calls == "true"
print(json.dumps(body))
' "$1" "$2" "${3:-}" "${4:-}" "${5:-}" "${6:-}" "${7:-}" "${8:-}"
}
