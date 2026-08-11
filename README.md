# ROCmFPX-Agent3 — Proof of Concept: Controllable Context Attention

> **Estado:** Proof of Concept (PoC) experimental
> **Hardware objetivo:** AMD Strix Halo — **128 GB memoria unificada** (gfx1151)
> **Backend:** llama.cpp + ROCm / HIP + Vulkan
> **Licencia:** MIT (basado en llama.cpp)
> **Nota:** La documentación y explicación del código fuente se encuentra en la rama **`agent`**.

> ⚠️ **IMPORTANTE:** La rama **`agent`** es la rama principal de este proyecto. Aquí es donde se encuentra todo el código funcional, la documentación y las explicaciones detalladas. La rama `main` puede contener código diferente o desactualizado. **Si buscas el código de ROCmFPX-Agent3, usa la rama `agent`.**

---

## ¿Qué es este proyecto?

**ROCmFPX-Agent3** es un *proof of concept* que explora un paradigma nuevo de inferencia: **Controllable Context Attention** (Atención de Contexto Controlable).

En lugar de modelar la inferencia como una secuencia lineal de chat (como hacen llama-server, vLLM, TGI), este proyecto implementa un **bosque radix** donde cada nodo es un checkpoint de inferencia independiente. El resultado es un sistema donde:

- **El contexto es controlable por API:** un harness externo decide exactamente desde qué rama continuar, qué ramas confirmar y cuáles descartar.
- **La memoria es eficiente:** las ramas no confirmadas se liberan automáticamente, ahorrando VRAM/Unified Memory.
- **El control es granular:** borrado en cascada de subárboles, checkpoints reanudables con estado recurrente, y gestión de memoria por fragments.

### Modelo base de esta prueba de concepto

El modelo utilizado como base para esta prueba de concepto es:

| Propiedad | Valor |
|---|---|
| **Modelo** | [chadrock-35b-ace-saber-rocmfp4-mtp](https://huggingface.co/jcbtc/chadrock-35b-ace-saber-rocmfp4-mtp) |
| **Autor** | jcbtc (Hugging Face) |
| **Tamaño** | ~35B parámetros |
| **Cuantización** | ROCmFP4 (MTP-ready) |
| **Framework** | ROCm / HIP + Vulkan |

Este modelo fue seleccionado por su compatibilidad con la cuantización ROCmFP4 y el decoding MTP (Multi-Token Prediction), habilitando el pipeline completo de inferencia optimizado para Strix Halo.

### Conceptos clave implementados

| Concepto | Descripción |
|----------|-------------|
| **Radix Attention** | El KV cache se organiza como un bosque radix (múltiples árboles). Cada nodo es un checkpoint con su propio KV. La atención se reconstruye por *gather* de fragments a lo largo de la cadena raíz→nodo. |
| **Page Attention** | La memoria KV se divide en *fragments* no contiguos (similar a PagedAttention de vLLM). Un pool global de fragments se asigna dinámicamente y se reutiliza al borrar ramas. |
| **State Store** | Para modelos híbridos (atención + capas recurrentes como Gated DeltaNet), el estado recurrente se snapshotea en un almacén separado de slots fijos, permitiendo reanudar decodes desde checkpoints exactos. |
| **Scheduler Cooperativo** | Un scheduler con prioridades (CANCEL > COMMIT > PREFILL > DECODE) que pausa decodes entre tokens para dar prioridad a prefills, optimizando throughput total del harness. |
| **Controllable Context** | El harness controla completamente el ciclo de vida del contexto: crear raíces, bifurcar, confirmar (commit), explorar temporalmente, y borrar en cascada. |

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

## Arquitectura del Sistema

```
┌─────────────────────────────────────────────────────┐
│              RadixKV Server                         │
│                                                     │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────┐  │
│  │  Scheduler  │  │ Radix Forest │  │ HTTP       │  │
│  │ (cooperativo│  │ + Fragment   │  │ (httplib)  │  │
│  │  priority)  │  │  Manager     │  │            │  │
│  └──────┬──────┘  └──────┬───────┘  └────────────┘  │
│         │                │                         │
│  ┌──────┴────────────────┴──────────────────────┐  │
│  │        llama_decode()                      │  │
│  │        (llama.cpp como librería)            │  │
│  └────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────┘
         │
    ┌────┴─────┐
    │ llama.cpp│  ← Motor de inferencia
    │  (lib)   │     • GGUF loading
    │          │     • Kernels ROCm/HIP + Vulkan
    │          │     • Cuantizaciones ROCmFPX
    └──────────┘
```

### Componentes principales

| Componente | Archivo | Responsabilidad |
|------------|---------|-----------------|
| **Radix Forest** | `radixkv/radix_forest.h/.cpp` | Estructura de datos del bosque: nodos, ramas, pool de fragments, `create_branch()`, `delete_branch()`, `fragment_chain()` |
| **Radix Cache** | `radixkv/radix_cache.h/.cpp` | Integra `llama_kv_cache` + `radix_forest` + `state_store`. Gestiona el ciclo de vida temporal/confirmado y el acceso fragmentado al KV. |
| **State Store** | `radixkv/state_store.h/.cpp` | Pool de slots de memoria para snapshotear el estado recurrente de modelos híbridos (Gated DeltaNet). `save()` / `load()` exactos. |
| **Scheduler** | `radixkv/radix_scheduler.h/.cpp` | Scheduler cooperativo con prioridades. Cola de tareas (CANCEL, COMMIT, PREFILL, DECODE). Loop determinístico vía `step()`. |
| **HTTP Server** | `radixkv/http/radix_http.h/.cpp` | Servidor HTTP mínimo sobre `httplib`. Dos endpoints: `POST /message` y `POST /message/delete`. |
| **Radix Server** | `radixkv/server/radix_server.cpp` | Punto de entrada CLI. Carga GGUF, wirea todos los componentes, levanta el servidor. |

---

## Optimización AMD ROCm — Strix Halo 128GB

Este PoC está específicamente optimizado para **AMD Strix Halo** (gfx1151) con **128 GB de memoria unificada**:

### Cuantización ROCmFPX

El proyecto incluye la familia de cuantizaciones **ROCmFPX**, diseñadas para AMD:

| Formato | GGUF Preset | Descripción |
|---------|-------------|-------------|
| ROCmFP3 | `Q3_0_ROCMFPX` | Formato experimental de menor tamaño |
| ROCmFP4 | `Q4_0_ROCMFP4`, `Q4_0_ROCMFP4_FAST` | Baseline 4-bit de la familia ROCm |
| ROCmFP6 | `Q6_0_ROCMFPX` | Calidad/tamaño intermedio |
| ROCmFP8 | `Q8_0_ROCMFPX` | Referencia de alta calidad |

Presets orientados a agentes con protección de tensores críticos (embeddings, atención Q/K/V/O, FFN):

| Preset | Descripción |
|--------|-------------|
| `Q3_0_ROCMFPX_AGENT` | Low-bit con tensores protegidos |
| `Q4_0_ROCMFP4_COHERENT` | ROCmFP4 coherente para agentes |
| `Q6_0_ROCMFPX_AGENT` | Medio con tensores protegidos |
| `Q8_0_ROCMFPX_AGENT` | Alta calidad con tensores protegidos |

### Kernels ROCm y Vulkan

- **HIP/ROCm kernels** para dequantización ROCmFPX, matmul, matvec, flash attention
- **Vulkan compute shaders** como fallback/alternativa para las mismas operaciones
- **TurboQuant** para cuantización del KV cache en runtime (`turbo3`, `turbo4`)
- **MTP (Multi-Token Prediction)** decoding con self-speculative verification

### Configuración de entorno

```bash
export HSA_OVERRIDE_GFX_VERSION=11.5.1
export GGML_HIP_ENABLE_UNIFIED_MEMORY=1
```

---

## Clonar y Compilar

### Requisitos

- AMD ROCm toolkit (compatible con Strix Halo / gfx1151)
- CMake 3.28+
- Python 3.12+

### Build para Strix Halo

```bash
git clone https://github.com/newint33h/llamacpp-controllable-context-attention.git
cd llamacpp-controllable-context-attention
git checkout agent

env JOBS=16 scripts/build-strix-rocmfp4-mtp.sh
```

Esto genera el directorio `build-strix-rocmfp4/` con todos los binarios.

### Binarios principales

```text
build-strix-rocmfp4/bin/llama-cli          # CLI de inferencia
build-strix-rocmfp4/bin/llama-server       # Servidor OpenAI-compatible
build-strix-rocmfp4/bin/radix-server       # Servidor RadixKV (Controllable Context)
build-strix-rocmfp4/bin/llama-quantize    # Cuantización ROCmFPX
build-strix-rocmfp4/bin/llama-bench       # Benchmarks
```

---

## RadixKV — Uso del Servidor

### Iniciar el servidor

```bash
# Usando el script de ejemplo:
MODEL=/path/to/model.gguf \
./scripts/run-radix-server-chadrock-35b.sh

# O directamente:
./build-strix-rocmfp4/bin/radix-server \
  -m /path/to/model.gguf \
  --host 127.0.0.1 \
  --port 18190 \
  -c 8192 \
  -np 4 \
  -ngl 999 \
  --kv-fragment-size 64 \
  --state-slots 16 \
  --max-nodes 4096
```

### Parámetros del servidor

| Parámetro | Default | Descripción |
|-----------|---------|-------------|
| `-m, --model` | *(requerido)* | Path al modelo GGUF |
| `--host` | `127.0.0.1` | Dirección de escucha |
| `--port` | `18190` | Puerto |
| `-c, --ctx-size` | `4096` | Tamaño de contexto por secuencia |
| `-np, --parallel` | `4` | Máximo de decodes concurrentes |
| `-ngl, --gpu-layers` | `auto` | Capas a offload a GPU |
| `--kv-fragment-size` | `64` | Tokens por fragment (SPEC §4.3) |
| `--kv-fragments` | derivado | Capacidad total del pool de fragments |
| `--state-slots` | `16` | Máximo de checkpoints reanudables |
| `--max-nodes` | `4096` | Máximo de nodos en el bosque |

---

## API HTTP — Dos Endpoints

### `POST /message` — Prefill + Decode + Commit

```
POST /message?branch_id=N&commit=true&decode=true
Content-Type: application/json

{
  "messages": [
    { "role": "system", "content": "Eres un asistente de código." },
    { "role": "user", "content": "¿Este código tiene bugs?" }
  ],
  "max_tokens": 256,
  "temperature": 0.0,
  "enable_thinking": true
}
```

**Query Parameters:**

| Parámetro | Default | Significado |
|---|---|---|
| `branch_id` | ninguno | Rama a continuar. Omitido = nueva raíz |
| `decode` | `true` | Generar respuesta (`true`) o solo prefill (`false`) |
| `commit` | `false` | Hacer permanente la rama (`true`) o temporal (`false`) |

**Ejemplos de combinaciones:**

```bash
# Nueva conversación, generar y guardar:
curl -sS -X POST "http://127.0.0.1:18190/message?commit=true&decode=true" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hola"}]}'

# Continuar desde rama 50, explorar (no guardar):
curl -sS -X POST "http://127.0.0.1:18190/message?branch_id=50&decode=true" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"¿Es seguro?"}]}'

# Solo prefill (precalentar un prefijo):
curl -sS -X POST "http://127.0.0.1:18190/message?branch_id=50&decode=false&commit=true" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"tool","content":"<stdout del build>"}]}'
```

### `POST /message/delete` — Borrado en Cascada

```bash
# Borrar una rama y su subárbol:
curl -sS -X POST "http://127.0.0.1:18190/message/delete?branch_id=54"

# Reset completo del cache:
curl -sS -X POST "http://127.0.0.1:18190/message/delete"
```

**Respuesta:**

```json
{
  "deleted_branches": [54, 55, 56],
  "freed_fragments": 12,
  "freed_vram_bytes": 4294967296
}
```

---

## Scripts de Ejemplo

### `radix-prompt.sh` — Enviar mensajes

```bash
# Nueva conversación (system prompt), guardarla y obtener branch_id:
BID=$(./scripts/radix-prompt.sh --commit --role system --quiet "Eres un asistente...")

# Continuar desde esa rama, pedir algo y guardar la respuesta:
./scripts/radix-prompt.sh --commit --branch-id "$BID" --decode "Buscame el código de..."

# Sin razonamiento (thinking desactivado):
./scripts/radix-prompt.sh --commit --branch-id "$BID" --decode --no-think "Respondeme directo."

# Exploración temporal (no guardar):
./scripts/radix-prompt.sh --branch-id "$BID" --decode "¿Tiene bugs?"
```

**Opciones:**

| Opción | Descripción |
|---|---|
| `--commit` | Confirma la rama (permanente, devuelve `branch_id`) |
| `--branch-id ID` | Continúa desde esta rama |
| `--decode` | Genera respuesta del modelo |
| `--no-decode` | Solo prefill, no genera |
| `--role ROLE` | `system` \| `user` \| `assistant` \| `tool` |
| `--max-tokens N` | Límite de tokens |
| `--temperature F` | Temperatura de sampling |
| `--think` / `--no-think` | Razonamiento en voz alta |
| `-q, --quiet` | Solo imprime el `branch_id` |

### `radix-delete.sh` — Borrar ramas

```bash
# Borrar una rama y su subárbol:
./scripts/radix-delete.sh --branch-id 54

# Borrar TODO el cache (irreversible):
./scripts/radix-delete.sh --all
./scripts/radix-delete.sh --all -y   # sin pedir confirmación
```

### `run-radix-server-chadrock-35b.sh` — Iniciar servidor

```bash
MODEL=/path/to/model.gguf \
HOST=0.0.0.0 \
PORT=18190 \
CTX_SIZE=8192 \
PARALLEL=4 \
NGL=999 \
./scripts/run-radix-server-chadrock-35b.sh
```

**Variables de entorno:**

| Variable | Default | Descripción |
|---|---|---|
| `MODEL` | path local | Modelo GGUF |
| `HOST` | `0.0.0.0` | Dirección de escucha |
| `PORT` | `18190` | Puerto |
| `CTX_SIZE` | `8192` | Tamaño de contexto |
| `PARALLEL` | `4` | Decodes concurrentes |
| `NGL` | `999` | Capas a GPU |
| `RADIX_HOST` | `127.0.0.1` | Host (usado por scripts CLI) |
| `RADIX_PORT` | `18190` | Puerto (usado por scripts CLI) |

---

## Flujo de Trabajo Típico de un Harness

```bash
# 1. System prompt + contexto. Guardar como checkpoint.
BID=$(./scripts/radix-prompt.sh --commit --role system --quiet "Eres un asistente...")
# → branch_id: 50

# 2. Exploración desechable (no guarda, KV se libera al terminar):
./scripts/radix-prompt.sh --branch-id "$BID" --decode "¿Es seguro?"
# → committed: false, KV liberado

# 3. Guardar una respuesta útil:
./scripts/radix-prompt.sh --commit --branch-id "$BID" --decode "¿Tiene bugs?"
# → branch_id: 54

# 4. Continuar desde la respuesta guardada:
./scripts/radix-prompt.sh --commit --branch-id 54 --decode "Corrige el bug"
# → branch_id: 56

# 5. Limpieza del subárbol:
./scripts/radix-delete.sh --branch-id 54

# 6. Reset completo entre sesiones:
./scripts/radix-delete.sh --all -y
```

---

## Conceptos Técnicos Detallados

### Radix Attention — Fragmentación del KV Cache

El KV cache se divide en **fragments** no contiguos, cada uno con `FRAGMENT_SIZE` tokens (default: 64). Un *bosque radix* organiza los checkpoints como nodos, donde cada nodo referencia una lista de fragments.

La atención se reconstruye mediante **gather por bloque**:

```
fragment_chain(53) →
    [f0..f7]     (Root — system prompt)
  + [f8..f10]    (node 50 — código Python)
  + [f20..f21]   (node 53 — prompt + respuesta parcial)
```

Cada fragment se lee como un bloque contiguo, saturando la transacción HBM de ROCm y alineándose al tile de flash-attention (`Bc = 64`).

### Page Attention — Pool de Fragments

Un **pool global** de fragments se asigna dinámicamente:

- **`alloc(n_tokens)`** toma fragments del pool libre conforme se necesitan
- **`delete_branch()`** devuelve todos los fragments de una rama (y sus descendientes) al pool
- **Sin compactación:** los fragments no se mueven tras confirmar, para no romper la reanudación desde ramas arbitrarias
- **Padding en cola:** el último fragment de cada nodo puede quedar parcialmente lleno; las posiciones de padding se enmascaran con `-inf` en la atención

### State Store — Estado Recurrente por Checkpoint

Para modelos híbridos (atención completa + capas recurrentes como Gated DeltaNet), el estado recurrente se gestiona en un **almacén separado**:

- Cada slot contiene el snapshot **exacto** del estado recurrente de un checkpoint
- `save(slot, ctx, seq_id)` — snapshotea el estado GDN+conv1d
- `load(slot, ctx, dest_seq_id)` — restaura el estado antes de decodificar
- Solo los checkpoints confirmados (`commit=true`) consumen un slot
- El número máximo se acota con `--state-slots`

### Scheduler Cooperativo

Prioridades de tareas (mayor = más prioridad):

| Prioridad | Tipo | Descripción |
|-----------|------|-------------|
| 1000 | CANCEL | Borrar ramas (alta prioridad) |
| 500 | COMMIT | Confirmar ramas temporales |
| 100 | PREFILL | Prefill de prompts nuevos (uno a la vez) |
| 10 | DECODE | Generar un token por decode activo |

El loop cooperativo (`step()`):

1. Procesa cancelaciones
2. Procesa confirmaciones
3. Ejecuta **exactamente un** prefill
4. Genera **un token** de cada decode activo
5. Cierra decodes completos (commit o descarte)

---

## Cuantización ROCmFPX

### Straight (general)

```bash
SRC=/path/to/model-BF16.gguf OUT=/path/to/model-Q8_0_ROCMFPX.gguf \
  FORMAT=rocmfp8 PROFILE=straight \
  scripts/quantize-rocmfpx-agent.sh
```

### Agent (tensores protegidos)

```bash
SRC=/path/to/model-BF16.gguf OUT=/path/to/model-Q8_0_ROCMFPX_AGENT.gguf \
  FORMAT=rocmfp8 PROFILE=agent \
  scripts/quantize-rocmfpx-agent.sh
```

### Preset directo con llama-quantize

```bash
build-strix-rocmfp4/bin/llama-quantize source.gguf out.gguf Q8_0_ROCMFPX_AGENT
```

### K/V Cache Quantization

```bash
# Asimétrica: K en q8_0, V en turbo4
./build-strix-rocmfp4/bin/llama-server \
  -m model.gguf \
  -ctk q8_0 \
  -ctv turbo4

# TurboQuant simétrico
./build-strix-rocmfp4/bin/llama-server \
  -m model.gguf \
  -ctk turbo4 \
  -ctv turbo4
```

---

## K/V Cache Rule

ROCmFPX model quants y K/V cache types son controles de runtime separados:

- `q3_0_rocmfpx` para K cache puede estar por debajo del piso de coherencia para tool calls; se promueve a `q6_0_rocmfpx`
- `q3_0_rocmfpx` aún puede usarse para V cache
- TurboQuant (`turbo3`, `turbo4`) es cuantización del KV cache, no de pesos; se usa con `-ctk` y `-ctv`

La política asimétrica recomendada:

```bash
# K en q8_0 (sensible a calidad), V en turbo4 (compresión más barata)
-ctk q8_0 -ctv turbo4
```

---

## Estructura del Proyecto

```
ROCmFPX-Agent3/
├── radivkv/                          # RadixKV — Controllable Context Attention
│   ├── radix_forest.h/.cpp           # Bosque radix: nodos, ramas, fragments
│   ├── radix_cache.h/.cpp            # Integración KV + forest + state_store
│   ├── radix_scheduler.h/.cpp        # Scheduler cooperativo con prioridades
│   ├── state_store.h/.cpp            # Pool de slots para estado recurrente
│   ├── http/
│   │   ├── radix_http.h/.cpp         # Servidor HTTP mínimo (2 endpoints)
│   └── server/
│       └── radix_server.cpp          # Punto de entrada CLI
├── ggml/                             # GGML — Kernels ROCm + Vulkan
│   ├── rocmfpx/                      # ROCmFP3/6/8 reference formats
│   ├── rocmfp4/                      # ROCmFP4 reference path
│   └── src/ggml-vulkan/              # Vulkan compute shaders
├── src/                              # llama.cpp — Motor de inferencia
│   ├── llama-kv-cache.h/.cpp         # KV cache con soporte fragmentado
│   └── models/                       # Soporte de modelos (RWKV, etc.)
├── scripts/
│   ├── build-strix-rocmfp4-mtp.sh    # Build para Strix Halo
│   ├── run-radix-server-chadrock-35b.sh  # Iniciar RadixKV
│   ├── radix-prompt.sh               # Enviar mensajes (POST /message)
│   ├── radix-delete.sh               # Borrar ramas (POST /message/delete)
│   ├── radix-cli-lib.sh              # Funciones compartidas CLI
│   └── quantize-rocmfpx-agent.sh     # Cuantización ROCmFPX
├── tests/
│   ├── test-radix-forest.cpp         # Tests del bosque radix
│   ├── test-radix-scheduler.cpp      # Tests del scheduler
│   ├── test-radix-http.cpp           # Tests del HTTP layer
│   └── test-radix-server-e2e.cpp     # Tests end-to-end
├── docs/
│   ├── radix-api.md                  # Documentación de la API RadixKV
│   └── ...
├── SPEC.md                           # Especificación completa del sistema
├── README.md                         # Este archivo
└── AGENTS.md                         # Políticas de contribución
```

---

## Licencia y Créditos

Este proyecto se basa en **llama.cpp** y mantiene la licencia MIT upstream. Ver `LICENSE` y `THIRD_PARTY_NOTICES.md`.

**ROCmFP4 y ROCmFPX:** trabajo experimental impulsado por `charlie12345` / `caf`, con asistencia de código y revisión de Codex, Grok, Gemini y Composer 2.5.

**Contribuidores adicionales ROCmFPX:**
- `ciru-ai`: ROCmFPX FP3 Vulkan matvec/dequant speed path
- `PlunderStruck` / Aydan S.: TurboQuant K/V-cache quantization

---

## Referencias

- **SPEC.md** — Especificación completa del sistema RadixKV (bosque radix, fragments, state_store, scheduler, API)
- **docs/radix-api.md** — Documentación de uso de la API RadixKV con ejemplos
- **AGENTS.md** — Políticas de contribución y uso de IA
