# RadixKV API — Documentación de Uso

> **Servidor:** `radix-server`  
> **Host por defecto:** `127.0.0.1`  
> **Puerto por defecto:** `18190`  
> **Variables de entorno:** `RADIX_HOST`, `RADIX_PORT`

---

## Tabla de Contenidos

1. [Resumen](#1-resumen)
2. [Conceptos Clave](#2-conceptos-clave)
3. [Endpoints](#3-endpoints)
   - [3.1 `POST /message`](#31-post-message)
   - [3.2 `POST /message/delete`](#32-post-messagedelete)
4. [CLI Helpers](#4-cli-helpers)
   - [4.1 `radix-prompt.sh`](#41-radix-promptsh)
   - [4.2 `radix-delete.sh`](#42-radix-deletesh)
5. [Flujo de Trabajo Típico](#5-flujo-de-trabajo-típico)
6. [Ejemplos con `curl`](#6-ejemplos-con-curl)
7. [Referencia Rápida](#7-referencia-rápida)

---

## 1. Resumen

RadixKV es un servidor de inferencia orientado a **harnesses de agentes** que exploran múltiples ramas de razonamiento. A diferencia de los servidores de chat tradicionales (que modelan la inferencia como una secuencia lineal), RadixKV usa un **bosque radix** donde cada nodo es un checkpoint de inferencia (KV cache + estado del modelo).

El harness controla completamente desde qué rama continúa y qué respuestas confirma. Lo no confirmado se descarta automáticamente, ahorrando VRAM.

### Analogía con Git

| Concepto Git | Equivalente RadixKV |
|---|---|
| `commit` | `branch_id` confirmado (checkpoint estable) |
| `working tree` | Decode temporal (no confirmado) |
| `git checkout` | `POST /message?branch_id=N` |
| `git branch` | `POST /message?branch_id=N&commit=true` |
| `git checkout -b` | `POST /message?commit=true` (raíz nueva) |
| `git branch -D` | `POST /message/delete?branch_id=N` |
| `git reset --hard` | `POST /message/delete` (sin branch_id) |

---

## 2. Conceptos Clave

### branch_id

Un **branch_id** es un entero que identifica un nodo en el bosque radix. Cada nodo representa un checkpoint de inferencia con su propio KV cache y (opcionalmente) estado recurrente del modelo.

- **Raíces** (`parent_id = -1`): Cada `POST /message` **sin** `branch_id` crea una nueva raíz (nueva conversación / system prompt distinto).
- **Nodos hijos**: Cada `POST /message` **con** `branch_id=N` crea un nodo hijo bajo la rama `N`.

### commit (confirmar una rama)

- **`commit=true`**: La rama resultante se vuelve **permanente**. La respuesta incluye un `branch_id` nuevo que puedes usar para reanudar después.
- **`commit=false`** (default): La rama es **temporal**. Su KV cache se libera automáticamente al terminar la generación. No hay nada que reanudar.

### decode (generar respuesta)

- **`decode=true`** (default): Tras el prefill, genera la siguiente respuesta del LLM token a token.
- **`decode=false`**: Solo hace prefill de los mensajes (útil para "precalentar" un prefijo largo sin generar).

### Thinking / Razonamiento

El modelo puede producir razonamiento en voz alta (`<think>...<\think>`). Se controla con:

| Flag CLI | `enable_thinking` | Efecto |
|---|---|---|
| `--think` | `true` | Habilita el razonamiento |
| `--no-think` | `false` | Desactiva el razonamiento |
| (ninguno) | no incluido | Usa el default del servidor |

---

## 3. Endpoints

### 3.1 `POST /message`

Prefill + decode + (opcionalmente) commit.

```
POST /message?branch_id=N&commit=true&decode=true
Content-Type: application/json
```

#### Query Parameters

| Parámetro | Tipo | Default | Descripción |
|---|---|---|---|
| `branch_id` | int | ninguno | Rama desde donde continuar. Si se **omite**, se crea una **raíz nueva**. |
| `decode` | bool | `true` | Si `true`, genera la respuesta del LLM. Si `false`, solo prefill. |
| `commit` | bool | `false` | Si `true`, la rama se vuelve permanente y se devuelve un `branch_id`. |

#### Request Body

```json
{
  "messages": [
    { "role": "user", "content": "¿Este código tiene bugs?" }
  ],
  "max_tokens": 256,
  "temperature": 0.0,
  "enable_thinking": true
}
```

| Campo | Tipo | Default | Descripción |
|---|---|---|---|
| `messages` | array | **requerido** | Lista de `{role, content}`. Roles: `system`, `user`, `assistant`, `tool`. |
| `max_tokens` | int | sin límite | Límite de tokens a generar. |
| `temperature` | float | `0.0` | Temperatura de sampling. |
| `enable_thinking` | bool | no incluido | Habilita/desactiva el razonamiento/thinking del modelo. |

#### Respuestas

**Con `decode=true` y `commit=true`:**

```json
{
  "branch_id": 54,
  "committed": true,
  "message": {
    "role": "assistant",
    "content": "Sí: hay una inyección SQL en la línea 12..."
  },
  "tokens_generated": 47,
  "usage": {
    "prefill_tokens": 812,
    "fragments_allocated": 4
  }
}
```

**Con `decode=true` y `commit=false`:**

```json
{
  "committed": false,
  "message": {
    "role": "assistant",
    "content": "Sí: hay una inyección SQL en la línea 12..."
  },
  "tokens_generated": 47,
  "usage": {
    "prefill_tokens": 812,
    "fragments_allocated": 4
  }
}
```

> Con `commit=false`, la respuesta **no** trae `branch_id` (o lo trae `null`): no hay nada que reanudar porque el KV se descarta.

**Con `decode=false` y `commit=true`:**

```json
{
  "branch_id": 70,
  "committed": true,
  "tokens_prefilled": 812
}
```

#### Combinaciones de Query Params

| `branch_id` | `decode` | `commit` | Efecto |
|---|---|---|---|
| omitido | `true` | `true` | Nueva conversación, generar, guardar |
| `N` | `true` | `false` | Continuar desde N, generar, NO guardar (exploración) |
| `N` | `false` | `true` | Continuar desde N, solo prefill, guardar caliente |
| `N` | `true` | `true` | Continuar desde N, generar, guardar |
| omitido | `false` | `true` | Nueva raíz, solo prefill, guardar |

---

### 3.2 `POST /message/delete`

Borrado en cascada de ramas.

```
POST /message/delete?branch_id=51
```

| Parámetro | Tipo | Default | Descripción |
|---|---|---|---|
| `branch_id` | int | ninguno | Rama a borrar. Si se **omite**, borra **todo el cache**. |

#### Respuesta

```json
{
  "deleted_branches": [51, 52],
  "freed_fragments": 6,
  "freed_vram_bytes": 2147483648
}
```

---

## 4. CLI Helpers

Se encuentran en `scripts/`. Requieren `curl` y `python3`.

### 4.1 `radix-prompt.sh`

Envía un mensaje a `radix-server` (POST `/message`).

#### Uso

```bash
./scripts/radix-prompt.sh [opciones] "mensaje"
```

#### Opciones

| Opción | Descripción |
|---|---|
| `--commit` | Confirma la rama resultante (permanente, devuelve `branch_id`) |
| `--branch-id ID` | Continúa desde esta rama (si se omite, crea una raíz nueva) |
| `--decode` | Genera una respuesta del modelo |
| `--no-decode` | Solo prefill, no genera respuesta (default) |
| `--role ROLE` | Rol del mensaje: `system` \| `user` \| `assistant` \| `tool` (default: `user`) |
| `--max-tokens N` | Límite de tokens a generar |
| `--temperature F` | Temperatura de sampling (default del server: `0.0`) |
| `--think` | Habilita el razonamiento/thinking del modelo (`<think>...<\think>`) |
| `--no-think` | Desactiva el razonamiento del modelo (equivalente a `--reasoning off`) |
| `-q, --quiet` | Imprime solo el `branch_id` (vacío si no se confirmó) |
| `-h, --help` | Muestra esta ayuda |

#### Ejemplos

```bash
# Nueva conversación (system prompt), guardarla y quedarme solo con el branch_id:
BID=$(./scripts/radix-prompt.sh --commit --role system --quiet "Eres un asistente que...")

# Continuar desde esa rama, pedir algo y guardar la respuesta:
./scripts/radix-prompt.sh --commit --branch-id "$BID" --decode "Buscame en la libreria el codigo de..."

# Sin razonamiento:
./scripts/radix-prompt.sh --commit --branch-id "$BID" --decode --no-think "Respondeme directo, sin pensar en voz alta."
```

### 4.2 `radix-delete.sh`

Borra una rama (con sus descendientes) o todo el cache.

#### Uso

```bash
./scripts/radix-delete.sh --branch-id ID [-y]   # Borra esa rama y su subárbol
./scripts/radix-delete.sh --all [-y]             # Borra TODO el cache (irreversible)
```

#### Opciones

| Opción | Descripción |
|---|---|
| `--branch-id ID` | Rama a borrar (en cascada, incluye descendientes) |
| `--all` | Borra todas las raíces del bosque (reset completo) |
| `-y, --yes` | No pedir confirmación antes de `--all` |
| `-h, --help` | Muestra esta ayuda |

#### Ejemplos

```bash
# Borra la rama 54 y su subárbol:
./scripts/radix-delete.sh --branch-id 54

# Borra TODO el cache (pide confirmación):
./scripts/radix-delete.sh --all

# Sin pedir confirmación:
./scripts/radix-delete.sh --all -y
```

---

## 5. Flujo de Trabajo Típico

### Paso 1: Iniciar una conversación

```bash
# System prompt + código Python. Guardar como checkpoint caliente.
BID=$(./scripts/radix-prompt.sh --commit --role system --quiet "Eres un asistente...")
# → HTTP: POST /message?commit=true&decode=false
# → branch_id: 50
```

### Paso 2: Exploración desechable

```bash
# Preguntar "¿Es seguro?" SIN guardar (exploración):
./scripts/radix-prompt.sh --branch-id "$BID" --decode "¿Es seguro?"
# → committed: false, message: {...}
# → KV liberado al terminar
```

### Paso 3: Guardar una respuesta útil

```bash
# Preguntar "¿Tiene bugs?" y GUARDAR la respuesta:
./scripts/radix-prompt.sh --commit --branch-id "$BID" --decode "¿Tiene bugs?"
# → branch_id: 54, message: {...}
```

### Paso 4: Continuar desde la respuesta guardada

```bash
./scripts/radix-prompt.sh --commit --branch-id 54 --decode "Corrige el bug"
# → HTTP: POST /message?branch_id=54&decode=true&commit=true
# → branch_id: 56
```

### Paso 5: Limpieza

```bash
# El harness decide que el subárbol 54 ya no sirve:
./scripts/radix-delete.sh --branch-id 54

# Limpiar TODO entre sesiones:
./scripts/radix-delete.sh --all
```

---

## 6. Ejemplos con `curl`

### Nueva conversación, generar y guardar

```bash
curl -sS -X POST "http://127.0.0.1:18190/message?commit=true&decode=true" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      { "role": "system", "content": "Eres un asistente de código." },
      { "role": "user", "content": "¿Este código tiene bugs?" }
    ],
    "max_tokens": 256,
    "temperature": 0.0
  }'
```

### Continuar desde una rama (exploración, no guardar)

```bash
curl -sS -X POST "http://127.0.0.1:18190/message?branch_id=50&decode=true" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      { "role": "user", "content": "¿Es seguro?" }
    ]
  }'
```

### Solo prefill (precalentar un prefijo)

```bash
curl -sS -X POST "http://127.0.0.1:18190/message?branch_id=50&decode=false&commit=true" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      { "role": "tool", "content": "<stdout del build>" }
    ]
  }'
```

### Con thinking habilitado

```bash
curl -sS -X POST "http://127.0.0.1:18190/message?commit=true&decode=true" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      { "role": "user", "content": "Explicame este algoritmo" }
    ],
    "enable_thinking": true
  }'
```

### Borrar una rama

```bash
curl -sS -X POST "http://127.0.0.1:18190/message/delete?branch_id=54"
```

### Reset completo del cache

```bash
curl -sS -X POST "http://127.0.0.1:18190/message/delete"
```

---

## 7. Referencia Rápida

### Endpoints

| Endpoint | Método | Descripción |
|---|---|---|
| `/message` | `POST` | Prefill + decode + commit |
| `/message/delete` | `POST` | Borrar rama o todo el cache |

### Query Parameters (`/message`)

| Param | Default | Significado |
|---|---|---|
| `branch_id` | ninguno | Rama a continuar. Omitido = raíz nueva |
| `decode` | `true` | Generar respuesta (`true`) o solo prefill (`false`) |
| `commit` | `false` | Hacer permanente la rama (`true`) o temporal (`false`) |

### Request Body (`/message`)

```json
{
  "messages": [
    { "role": "system|user|assistant|tool", "content": "..." }
  ],
  "max_tokens": 256,
  "temperature": 0.0,
  "enable_thinking": true
}
```

### Variables de Entorno

| Variable | Default | Descripción |
|---|---|---|
| `RADIX_HOST` | `127.0.0.1` | Host del servidor |
| `RADIX_PORT` | `18190` | Puerto del servidor |

### Roles de Mensaje

| Rol | Uso |
|---|---|
| `system` | Instrucciones del sistema / contexto |
| `user` | Pregunta o instrucción del usuario |
| `assistant` | Respuesta del modelo |
| `tool` | Output de herramientas / stdout |
