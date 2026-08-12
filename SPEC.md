# SPEC: RadixKV — Sistema de Cache Radix para Inferencia de Agentes

> **Estado:** Borrador
> **Modelo objetivo:** CHADROCK-35B (arch `qwen35moe`) — **híbrido Gated DeltaNet + atención completa**, MoE 256/8, MTP. Ver §4.4.
> **Backend:** llama.cpp (librería) + ROCm
> **Hardware objetivo:** equipo de **memoria unificada de 128 GB**
> **Filosofía:** Servidor orientado a throughput para harnesses de agentes, no a latencia por usuario

---

## 1. Visión General

### 1.1 Problema

Los servidores de inferencia actuales (llama.cpp, vLLM, TGI) modelan la inferencia como una secuencia lineal de chat. Cada conversación ocupa VRAM de forma permanente, incluso cuando las respuestas intermedias no son útiles. Para un **harness de agentes** que explora múltiples ramas de razonamiento, esto genera:

- **Desperdicio masivo de VRAM:** respuestas no confirmadas ocupan KV cache permanentemente.
- **Sin control granular:** no existe un mecanismo para descartar selectivamente ramas del árbol de razonamiento.
- **LCP innecesario:** el sistema actual usa Longest Common Prefix para encontrar prefijos compartidos; en un agente, el harness sabe exactamente desde qué nodo quiere continuar.

### 1.2 Solución: RadixKV

Un sistema de cache KV basado en un **bosque radix** (varios árboles) donde:

- Cada nodo representa un **checkpoint de inferencia** (KV cache + estado opcional del modelo hasta ese punto).
- El **harness** controla completamente desde qué rama continúa y qué respuestas confirma (`commit`); lo no confirmado se descarta automáticamente.
- La memoria KV se gestiona en **fragments no contiguos** (similar a PagedAttention), permitiendo que una secuencia lea KV distribuido en múltiples ramas del árbol.
- El servidor usa **un único `llama_context`** compartido, eliminando el modelo de slots.

### 1.3 Analogía Git

| Concepto Git       | Equivalente RadixKV (API)                    |
|--------------------|----------------------------------------------|
| `commit`           | `branch_id` confirmado (checkpoint estable)  |
| `working tree`     | Decode temporal (no confirmado)              |
| `git checkout`     | `POST /message?branch_id=N`                  |
| `git branch`       | `POST /message?branch_id=N&commit=true`      |
| `git checkout -b`  | `POST /message?commit=true` (raíz nueva)     |
| `git branch -D`    | `POST /message/delete?branch_id=N`           |
| `git reset --hard` | `POST /message/delete` (sin branch_id)       |
| múltiples repos    | múltiples raíces (system prompts distintos)  |

---

## 2. Arquitectura del Sistema

### 2.1 Capas

```
┌─────────────────────────────────────────────────────┐
│              Tu Servidor (RadixKV)                  │
│                                                     │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────┐  │
│  │  Scheduler  │  │ Radix Forest │  │ HTTP mínimo│  │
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
    │ llama.cpp│  ← Motor de inferencia (NO MODIFICAR salvo §9)
    │  (lib)   │     • GGUF loading
    │          │     • Graph builder
    │          │     • Kernels GGML/ROCm
    │          │     • llama_decode()
    └──────────┘
```

### 2.2 Separación de Responsabilidades

**Conservar de llama.cpp (como librería):**
- Carga de modelos GGUF
- Backend ROCm / HIP
- Graph builder (attention, MLP, MoE, RMSNorm)
- Quantización (IQ, Q4, Q5, FP4, MXFP4)
- Soporte multi-arquitectura (Qwen, Llama, Gemma, Mistral)
- `llama_decode()`
- **`httplib`** (ya vendorizado; base del servidor propio)
- Plantillas de chat / tokenizer (para formatear `messages`)

**Eliminar / no usar de llama.cpp:**
- `server.cpp` (el servidor HTTP con toda su lógica de chat y estado)
- `server_slot.cpp` (modelo de slots)
- `update_slots()` (scheduler actual)
- `cache_prompt()` (caching por LCP)
- `seq_cp()` (sequence copy)

> **Nota de diseño:** No "matamos el HTTP" por matarlo. Lo que sobra es la lógica de **slots + chat + LCP** que va incrustada en `server.cpp`. La capa de transporte (`httplib`) es útil y liviana, así que la reutilizamos en un binario propio de ~pocos handlers (§8.4). No se añade ninguna dependencia nueva (nada de Crow).

**Nuevo código (archivos separados):**
- `radix_scheduler.cpp/h` — Scheduler cooperativo con prioridades
- `radix_cache.cpp/h` — Fragment manager + integración con `llama_kv_cache`
- `radix_forest.cpp/h` — Estructura de datos del bosque (nodos/branches)
- `radix_http.cpp/h` — Servidor HTTP mínimo (`httplib`), 2 endpoints
- `radix_server.cpp/h` — Punto de entrada

---

## 3. Especificación del Bosque Radix

### 3.1 Estructura de Datos

```cpp
struct radix_node {
    // Identidad
    uint32_t node_id;             // == branch_id
    int32_t  parent_id;           // -1 si es raíz (system prompt distinto)

    // Rango de posiciones que aporta ESTE nodo (no acumulado)
    llama_pos pos_start;
    llama_pos pos_end;

    // Mapeo a fragments (bloques de N tokens de KV). Ver §4.
    std::vector<uint32_t> fragments;   // ids de fragment en orden de posición
    uint32_t n_tokens;                 // tokens reales en este nodo (≤ fragments.size()*FRAGMENT_SIZE)

    // Tokens asociados (para depuración / reconstrucción; NO para LCP)
    llama_tokens tokens;

    // Snapshot del estado recurrente al FINAL de este nodo (§4.4).
    // NO se guarda inline ni en fragments: vive en un almacén aparte (state_store).
    // Aquí solo va el índice del slot; -1 si el nodo no es un checkpoint reanudable.
    int32_t state_slot;                // índice en state_store, o -1

    // Hijos
    std::vector<uint32_t> children;    // node_ids hijos (orden de creación)
};
```

Notas del struct:

- **Sin `ref_count`.** No hay conteo de referencias; no hay aliasing de nodos entre requests.
- **Sin `is_committed`.** Lo temporal se rastrea fuera del nodo (§3.4).
- **`fragments`.** Un nodo referencia una lista de fragments; cada fragment agrupa hasta `FRAGMENT_SIZE` tokens (§4).
- **`state_slot`.** Índice al `state_store` (§4.4.1) con el estado recurrente al final de la rama, para reanudar el decode desde el checkpoint exacto. `-1` si el nodo no es reanudable.

### 3.2 Bosque (múltiples raíces)

No hay un único root. Cada **system prompt distinto** origina su propio árbol:

```
Root A (node_id=0, parent=-1)         Root B (node_id=1, parent=-1)
│  tokens: [system_prompt_A...]        │  tokens: [system_prompt_B...]
│  fragments: [f0..f7]                 │  fragments: [f40..f49]
│
├──► node 50  (parent=0)
│    tokens: [python_code...]
│    fragments: [f8..f10]
│    │
│    ├──► node 51 (parent=50)          ← confirmado (permanente)
│    │    tokens: [pregunta_1 + respuesta_1]
│    │    fragments: [f11..f12]
│    │
│    └──► node 53 (parent=50)          ← temporal (∈ temporary_)
│         tokens: [pregunta_3 + respuesta_3 parcial]
│         fragments: [f20..f21]
│         (se libera en cuanto termina su decode, si no hubo commit)
│
└──► node 60  (parent=0)
     tokens: [codigo_diferente...]
     fragments: [f13..f15]
```

### 3.3 Operaciones del Bosque

#### `create_branch(parent_id) → radix_branch`

Crea un nodo hijo **vacío** bajo `parent_id` (o una raíz nueva si `parent_id == -1`) y devuelve un *handle* mutable. **No** recibe tokens por adelantado: el prefill/decode va asignando fragments conforme escribe KV.

```cpp
class radix_branch {
public:
    uint32_t node_id() const;

    // Reserva espacio para escribir KV de `n` tokens nuevos.
    // Devuelve el destino de escritura (fragment + offset) para el batch actual.
    // Asigna fragments nuevos del pool solo cuando el último se llena. (§4.3)
    kv_write_slot alloc(uint32_t n_tokens);

    // Cadena ordenada de fragments raíz→este nodo, para leer KV en attention. (§4.2)
    std::vector<uint32_t> fragment_chain() const;

    // Snapshot/restaura el estado recurrente GDN del checkpoint en state_store. (§4.4.1)
    // save_state toma un slot; load_state lo restaura antes de decodificar.
    bool  save_state();     // false si state_store está lleno
    void  load_state() const;
};
```

Flujo típico:

```cpp
auto br = forest.create_branch(/*parent_id=*/50);   // nodo 53, vacío
// prefill del prompt del usuario:
auto slot = br.alloc(n_prompt_tokens);              // reserva fragments según haga falta
llama_decode(ctx, prefill_batch_writing_into(slot));
// decode token a token:
while (!done) {
    auto s = br.alloc(1);
    llama_decode(ctx, decode_batch_writing_into(s));
}
```

- **Sin `find_shared_prefix` / sin reutilización por hash.** El harness pasa el `branch_id` desde el que continúa; el servidor no busca prefijos comunes.
- La creación es O(1): un nodo vacío + enlace al padre.

#### `delete_branch(branch_id)` — Eliminación en cascada

Elimina `branch_id` y **todos sus descendientes**, devolviendo sus fragments al pool.

```cpp
std::vector<uint32_t> forest.delete_branch(uint32_t branch_id);
// → libera fragments de branch_id y de todo su subárbol; retorna los fragment ids liberados
```

Sin `ref_count`: como cada checkpoint es un nodo propio y no hay aliasing de nodos entre requests, borrar = quitar del bosque + devolver fragments al pool libre. Los descendientes se recorren en DFS.

#### `fragment_chain(branch_id) → std::vector<uint32_t>`

Lista **ordenada** de fragments que una secuencia necesita para generar el siguiente token: concatenación raíz→nodo de los `fragments` de cada nodo en la ruta.

```
fragment_chain(53) →
    [f0..f7]     (Root A — system prompt)
  + [f8..f10]    (node 50 — python code)
  + [f20..f21]   (node 53 — prompt + respuesta parcial)
```

### 3.4 Ciclo de vida: nodos temporales vs confirmados

El carácter temporal **no vive en el nodo** (no hay `is_committed`). El cache manager mantiene:

```cpp
std::unordered_set<uint32_t> temporary_;   // node_ids sin commit
```

- Toda branch creada por un `POST /message` entra a `temporary_`.
- Al **terminar su decode**:
  - Si el request traía `commit=true` → se quita de `temporary_` (pasa a permanente) y su `node_id` se devuelve al harness como punto de reanudación.
  - Si `commit=false` (o no hubo decode a confirmar) → se llama `delete_branch(node_id)` y sus fragments vuelven al pool inmediatamente. La respuesta de texto ya se devolvió al cliente; solo se descarta el KV.
- Los nodos **permanentes** solo se borran vía `POST /message/delete`.

> Esto sustituye el `is_committed` del struct por un control externo con la misma semántica pero sin ensuciar el nodo ni requerir refcount.

---

## 4. Gestión de Memoria KV — Fragments

### 4.1 Qué es un fragment

Un **fragment** es un bloque **contiguo** de KV que almacena hasta `FRAGMENT_SIZE` tokens (recomendado 64, §4.3). Es la unidad de asignación del KV cache (una sola cell = 1 token no lo es). Motivos:

- **Coalesced access en ROCm:** leer/escribir un bloque de `FRAGMENT_SIZE` tokens contiguos satura la transacción de memoria HBM (cálculo en §4.3) y lo alinea al tile de flash-attention.
- **Menos metadatos:** una secuencia de 4000 tokens son ~63 fragments (con `FRAGMENT_SIZE=64`) en vez de 4000 índices.

El pool global de KV se divide en `n_fragments = kv_size / FRAGMENT_SIZE` fragments. El manager mantiene una **free-list** de fragments; `delete_branch` los devuelve, `alloc` los toma.

### 4.2 Lectura fragmentada (attention) — gather por bloque

Los fragments de una secuencia están **dispersos** en el pool. Hacemos gather a **granularidad de fragment**, no de token:

```cpp
// K global por capa: [n_embd_k_gqa, kv_size]  (contiguo, kv_size = n_fragments * FRAGMENT_SIZE)
// 1. Reinterpretar como "una fila por fragment": cada fila = FRAGMENT_SIZE * n_embd_k_gqa contiguos.
auto* k_blocks = ggml_reshape_2d(
    ctx, k,
    /*ne0=*/ n_embd_k_gqa * FRAGMENT_SIZE,     // un fragment entero por fila
    /*ne1=*/ n_fragments);

// 2. Indices = fragment_chain(branch_id)  (lista de fragment ids)
auto* frag_idxs = build_index_tensor(ctx, chain);   // I32/I64, tamaño = n_frags_en_chain

// 3. Gather de bloques completos → coalesced
auto* k_gathered = ggml_get_rows(ctx, k_blocks, frag_idxs);
//    shape: [n_embd_k_gqa * FRAGMENT_SIZE, n_frags_en_chain]

// 4. Reshape a la vista que espera attention: [n_embd_k_gqa, n_frags*FRAGMENT_SIZE]
auto* k_view = ggml_reshape_2d(ctx, k_gathered, n_embd_k_gqa, n_frags * FRAGMENT_SIZE);
```

La clave: cada "fila" del `get_rows` mueve `FRAGMENT_SIZE` tokens contiguos ⇒ acceso coalesced y `FRAGMENT_SIZE`× menos índices. La misma reinterpretación de bloques aplica a V.

> Si el benchmark muestra que `ggml_get_rows` a nivel de fila-bloque no coalesa bien en ROCm, el fallback es un kernel `gather_fragments` propio (§9) que copia bloques de `FRAGMENT_SIZE * n_embd` con vectorización explícita, o el buffer temporal contiguo de §4.5.

### 4.3 Elección de `FRAGMENT_SIZE` (saturación de transacción HBM)

El último fragment de cada nodo puede quedar parcialmente lleno; **el desperdicio de padding NO es una preocupación** en este sistema (memoria unificada de 128 GB, §10.2). Las posiciones de padding se enmascaran en attention (`-inf`), así que son correctas. Por tanto `FRAGMENT_SIZE` se elige **solo** por eficiencia de acceso a memoria, no por ahorro.

**El bloque contiguo que mueve el gather** (por capa, para K; V es análogo) es:

```
frag_bytes(F) = F × n_embd_kv × bytes_por_elem
             donde n_embd_kv = head_count_kv × head_dim = 2 × 256 = 512   (CHADROCK-35B)
```

**Cuándo se satura una transacción HBM.** En ROCm/CDNA la unidad de acceso coalesced es un *wavefront* de 64 lanes leyendo un segmento contiguo y alineado. Con cargas vectorizadas de 128 bits (16 B/lane), un wavefront mueve `64 × 16 = 1024 B` por instrucción — esa es la transacción coalesced mínima. Para ocultar la latencia de HBM (~cientos de ciclos) conviene tener varias en vuelo; con un desenrollado de ~4:

```
bloque_saturante ≈ wavefront(64) × vec_bytes(16) × unroll(4) = 4096 B  (4 KB)
```

El `FRAGMENT_SIZE` mínimo que satura es entonces:

```
F_min = ceil( 4096 / (n_embd_kv × bytes_por_elem) )
```

Para `n_embd_kv = 512`:

| dtype del KV        | bytes/elem | frag_bytes por token | **F_min** |
|---------------------|-----------|----------------------|-----------|
| FP16                | 2         | 1024 B               | **4**     |
| FP8 / Q8            | 1         | 512 B                | **8**     |
| MXFP4 / 4-bit (ROCmFPX) | 0.5   | 256 B                | **16**    |

Es decir: para KV FP16 basta `F = 4` para coalesar; el ancho `n_embd_kv = 512` de este modelo hace que la saturación se logre con fragments pequeños. El límite inferior real sube a **16** solo si el KV se cuantiza a 4-bit.

**Cota superior — alineación al tile de flash-attention.** Los kernels FA de ROCm tilean la dimensión KV en bloques `Bc` (típicamente 64). Si `FRAGMENT_SIZE` = `Bc`, **cada fragment es exactamente un tile de KV**: no hay tiles ragged ni fragments que crucen fronteras de tile.

**Recomendación:** `FRAGMENT_SIZE = 64`.
- Satura la transacción HBM con margen para cualquier dtype de KV (incluido 4-bit, donde `F_min = 16`).
- Alinea cada fragment a un tile FA (`Bc = 64`).
- Minimiza la cuenta de índices del gather.
- El desperdicio de cola (hasta 63 tokens/nodo) es irrelevante dado el presupuesto de 128 GB.

Bajar a `32` solo si el kernel FA elegido usa `Bc = 32`. Exponer como argumento `--kv-fragment-size` (§10.5) para afinar por benchmark (§12).

### 4.4 Estado recurrente por checkpoint (`state_store`)

**CHADROCK-35B es un híbrido Gated DeltaNet + atención completa** (arch `qwen35moe`, verificado en el GGUF). Para reanudar el decode desde una rama hace falta **todo** el estado del modelo hasta ese punto, y ese estado tiene **dos naturalezas distintas**:

| Tipo de capa | # capas | Estado | Gestión |
|--------------|---------|--------|---------|
| **Atención completa** (idx `3,7,11,…,39`; `full_attention_interval=4`) | 10 / 41 | KV cache (crece con la posición) | **Fragments** del radix (§4.1–4.3). Se reconstruye por gather desde la cadena de ancestros. |
| **Atención lineal Gated DeltaNet** (las otras) | 31 / 41 | Matriz de estado recurrente + ventana conv1d. **Tamaño fijo**, no depende de la longitud. | Slot en **`state_store`** (§4.4.1). Snapshot explícito; **no** se puede gatherear ni recomputar barato. |

Consecuencias de diseño:

- **El árbol de fragments solo cubre las 10 capas de atención.** Las 31 capas GDN no tienen KV que fragmentar; su estado es un bloque fijo por checkpoint.
- **El snapshot NO puede vivir en los fragments.** Un fragment es un bloque del pool de KV (dimensionado para `[n_embd_kv, FRAGMENT_SIZE]`); el estado recurrente tiene otra forma y otro tamaño. Meterlo ahí desalinearía el layout del gather. Por eso se reserva **un espacio de memoria aparte: `state_store`** (§4.4.1).
- **El snapshot debe ser exacto.** El decode GDN es recurrente y dependiente del orden; restaurar un estado aproximado corrompe la generación. Sin cuantización con pérdida sobre el snapshot salvo que se valide.

#### 4.4.1 `state_store` — almacén de estados recurrentes

Un pool **separado y administrado** de slots de tamaño fijo, uno por checkpoint reanudable:

```cpp
class state_store {
public:
    // slot_bytes = suma sobre las 31 capas GDN de (estado recurrente + estado conv1d).
    // n_slots viene de un argumento de llama-server (§10.5), NO se calcula solo.
    state_store(size_t slot_bytes, uint32_t n_slots);

    int32_t acquire();                       // toma un slot libre; -1 si está lleno
    void    release(int32_t slot);           // devuelve el slot al pool
    void    save(int32_t slot, /*capa→estado*/ const llama_context* ctx);   // snapshot exacto
    void    load(int32_t slot, llama_context* ctx) const;                   // restaura

    uint32_t free_slots() const;
private:
    // Región contigua reservada al arranque: slot_bytes * n_slots.
    // Free-list de slots. Puede residir en memoria unificada o hacer offload a RAM
    // los slots de ramas frías si free_slots() escasea.
};
```

- Cada `radix_node.state_slot` indexa este almacén; `-1` = nodo sin snapshot (no reanudable directamente).
- **Cuándo se toma slot:** solo al **confirmar** un checkpoint reanudable (`commit=true`). Las ramas temporales que se descartan al terminar su decode **no** consumen `state_store`.
- **Cuándo se libera:** `delete_branch` hace `release()` del slot de cada nodo borrado.
- **Límite:** el número de checkpoints reanudables vivos está acotado por `n_slots` (argumento). Si el harness intenta confirmar y no hay slots, la respuesta lo indica (el harness borra ramas viejas). **No perseguimos GB: se define por argumentos** (§10.5).

Diseño de API en la branch: tras el prefill/decode de un `commit`, `save_state(...)` toma un slot y snapshotea el estado GDN+conv de las 31 capas; al reanudar desde el nodo, `load_state(...)` lo restaura en el `llama_context` **antes** de decodificar. Para las 10 capas de atención el estado va por fragments (KV), no por `state_store`.

> **MTP:** el modelo trae `nextn_predict_layers=1` (cabeza de predicción multi-token). Habilita self-speculative decoding en el decode; su verificación/aceptación de draft es ortogonal al `state_store` pero debe respetar el mismo checkpoint (el draft y la verificación parten del mismo estado restaurado).

### 4.5 Fallback: buffer temporal contiguo

```cpp
// Antes del decode: copiar la cadena de fragments a un buffer contiguo,
// decodificar sobre él, descartarlo. Evita depender de get_rows si su
// coalescing en ROCm resulta pobre. Costo: una copia por decode-step.
```

**Decisión:** por defecto **gather por bloque** (§4.2) — sin copia por token y con coalescing gracias al fragment. Este buffer temporal queda como fallback medible (§13).

---

## 5. Scheduler Cooperativo

### 5.1 Filosofía

El servidor optimiza **throughput total del harness**, no latencia individual. El scheduler es **cooperativo**: pausa decodes entre tokens (nunca durante un kernel en ejecución) para dar prioridad a prefills.

### 5.2 Modelo de Prioridades

| Prioridad | Tipo de Operación        |
|-----------|--------------------------|
| 1000      | Cancelar / borrar rama   |
| 500       | Confirmar (commit)       |
| 100       | Prefill                  |
| 10        | Decode                   |

### 5.3 Algoritmo

```cpp
void radix_scheduler::run() {
    while (running_) {
        // 1. Alta prioridad: cancelaciones / borrados
        for (auto& t : pop_tasks(PRIORITY_CANCEL))
            forest.delete_branch(t.branch_id);

        // 2. Confirmaciones: sacar de temporary_ y publicar branch_id
        for (auto& t : pop_tasks(PRIORITY_COMMIT))
            cache.commit(t.branch_id);

        // 3. Exactamente UN prefill si hay en cola (bloqueante)
        for (auto& t : pop_one(PRIORITY_PREFILL)) {
            auto chain = forest.fragment_chain(t.branch_id);
            llama_decode(ctx, prefill_batch(t, chain));
        }

        // 4. Un token de cada decode activo
        auto decodes = pop_tasks(PRIORITY_DECODE);
        for (auto& t : decodes) {
            auto chain = forest.fragment_chain(t.branch_id);
            llama_decode(ctx, decode_batch(t, chain));
        }

        // 5. Cerrar decodes completos: commit o descarte (§3.4)
        for (auto& t : decodes) {
            if (t.is_complete()) {
                if (t.commit) cache.commit(t.branch_id);   // toma slot en state_store (§4.4.1)
                else          forest.delete_branch(t.branch_id);
                respond(t);
            }
        }
    }
}
```

> **Sin compactación de KV.** No se re-empaqueta la cola de ramas confirmadas: el harness puede querer reanudar desde cualquier rama, y compactar movería sus fragments/estado y rompería la reanudación desde el punto deseado. Los fragments quedan tal cual hasta que `delete_branch` los libere. El padding de cola es aceptable (§4.3, §10.2).

**Regla de oro:** mientras haya un prefill en cola, se ejecuta **exactamente uno**; después, un token de todos los decodes activos. Progreso para todas las ramas sin starvation.

### 5.4 Ejemplo de Ejecución

```
T0:  Prefill A (4000 tok)                      → ~95% GPU
T1:  Decode A  Decode B  Decode C              → 3 decodes activos
T2:  Prefill B (3000 tok)                      → ~95% GPU
T3:  Decode A  Decode B  Decode C  Decode D    → 4 decodes activos
```

---

## 6. API HTTP

Solo **dos** endpoints. El formateo de `messages` usa la plantilla de chat del modelo (tokenizer de llama.cpp). Parámetros de control van en query string; el cuerpo lleva los `messages`.

> **CLI helpers** (ver `scripts/radix-cli-lib.sh`):
> - `radix_post <path-con-query> [body-json]` — Hace POST a `http://${RADIX_HOST}:${RADIX_PORT}${path}`. Si status 2xx imprime el body en stdout; si no, imprime error en stderr y retorna 1.
> - `radix_build_message_body <role> <content> [max_tokens] [temperature] [enable_thinking] [tools] [tool_choice] [parallel_tool_calls]` — Construye el JSON del body: `{"messages":[{"role":role,"content":content}], ...}`.

### 6.1 `POST /message` — prefill + decode + commit

```
POST /message?branch_id=N&commit=true&decode=true
Content-Type: application/json

{
  "messages": [
    { "role": "user", "content": "¿Este código tiene bugs?" }
  ],
  "max_tokens": 256,      // opcional (default: sin límite hasta EOS)
  "temperature": 0.0,     // opcional (default 0.0, ver §10.1)
  "enable_thinking": true,  // opcional (default: no incluido; ver §6.1.1)
  "tools": [               // opcional (ver §6.1.2)
    {
      "type": "function",
      "function": {
        "name": "get_time",
        "description": "Obtener la hora actual",
        "parameters": {
          "type": "object",
          "properties": { "tz": { "type": "string" } }
        }
      }
    }
  ],
  "tool_choice": "auto",   // opcional: auto|none|required (default: auto)
  "parallel_tool_calls": true  // opcional; default: capacidad del template
}
```

Semántica de los query params:

| Param        | Default | Significado |
|--------------|---------|-------------|
| `branch_id`  | (ninguno) | Branch desde donde continuar. Si se **omite**, se crea una **raíz nueva** (nuevo system prompt / conversación). |
| `decode`     | `true`  | Si `true`, tras el prefill genera la siguiente respuesta del LLM. Si `false` (`--no-decode`), solo hace prefill de los `messages` (útil para "precalentar" un prefijo). |
| `commit`     | `false` | Si `true` (`--commit`), la rama resultante se vuelve **permanente** y la respuesta incluye un `branch_id` nuevo para reanudar. Si `false`, la rama es **temporal** y su KV se libera al terminar (§3.4). |

#### 6.1.1 Razonamiento / Thinking

El campo `enable_thinking` en el body controla si el modelo produce razonamiento en voz alta (`<think>...<\/think>`). Se configura vía:

| CLI flag | Valor de `enable_thinking` |
|----------|--------------------------|
| `--think` | `true` |
| `--no-think` | `false` |
| (ninguno) | no incluido en el body (usa default del server) |

#### 6.1.2 Tools / Funciones

Los campos `tools`, `tool_choice` y `parallel_tool_calls` del body se pasan al chat template (Jinja) exactamente igual que en llama-server (`tools/server/server-common.cpp:918-921,1036-1041`), para que el prompt le diga al modelo qué funciones puede invocar:

- `tools` — array en formato OpenAI (`{"type":"function","function":{...}}`). Se parsea con `common_chat_tools_parse_oaicompat`; un `tool_calls` de un mensaje `assistant` previo ya lo entiende `common_chat_msgs_parse_oaicompat`.
- `tool_choice` — `auto` (default) | `none` | `required`.
- `parallel_tool_calls` — `bool`; si se omite, usa la capacidad real del template (`common_chat_templates_get_caps`), como llama-server.

> **Limitación (misma que con `enable_thinking`):** radix-server **no parsea el output** del modelo. Si el modelo decide llamar una herramienta, el `assistant` message que produce (con `tool_calls`) llega **verbatim** en `message.content`, igual que el `<think>...</think>`. El round-trip es responsabilidad del cliente: enviar el resultado de la herramienta como un mensaje `role:"tool"` (ver ejemplo de `--role tool` abajo) y pedir el turno siguiente.

```bash
# Definir herramientas y forzar su uso:
./scripts/radix-prompt.sh --commit --decode \
  --tools '[{"type":"function","function":{"name":"get_time","description":"Obtener la hora","parameters":{"type":"object","properties":{"tz":{"type":"string"}}}}}]' \
  --tool-choice required --parallel-tool-calls true \
  "¿Qué hora es en Buenos Aires?"

# Desde archivo (para schemas largos):
./scripts/radix-prompt.sh --decode --tools @/ruta/tools.json "consulta la libreria"

# Inyectar el resultado de una herramienta como role:tool y continuar:
./scripts/radix-prompt.sh --commit --branch-id "$BID" --role tool --no-decode "<stdout del tool>"
```

**Respuesta (con `decode=true`):**

```json
{
  "branch_id": 54,                 // presente solo si commit=true; punto de reanudación
  "committed": true,
  "message": { "role": "assistant", "content": "Sí: hay una inyección SQL en la línea 12..." },
  "tokens_generated": 47,
  "usage": { "prefill_tokens": 812, "fragments_allocated": 4 }
}
```

**Respuesta (con `decode=false`, `commit=true`):**

```json
{
  "branch_id": 70,
  "committed": true,
  "tokens_prefilled": 812
}
```

> Con `commit=false`, la respuesta **no** trae `branch_id` (o lo trae `null`): no hay nada que reanudar porque el KV se descarta. El texto generado sí se entrega.

**Ejemplos de combinaciones:**

```
# Nueva conversación, generar respuesta, guardarla:
POST /message?commit=true&decode=true          → branch_id: 50

# Continuar desde 50, generar, NO guardar (exploración desechable):
POST /message?branch_id=50&decode=true         → committed:false, sin branch_id

# Continuar desde 50, solo prefill de un prefijo largo y guardarlo caliente:
POST /message?branch_id=50&decode=false&commit=true  → branch_id: 71

# Inyectar tokens/tool-output sin generar, y guardarlo:
POST /message?branch_id=50&decode=false&commit=true
{ "messages": [ { "role": "tool", "content": "<stdout del build>" } ] }
```

**Ejemplos de uso desde CLI (`radix-prompt.sh`):**

```bash
# Nueva conversación (system prompt), guardarla y quedarme solo con el branch_id:
BID=$(./scripts/radix-prompt.sh --commit --role system --quiet "Eres un asistente que...")

# Continuar desde esa rama, pedir algo y guardar la respuesta:
./scripts/radix-prompt.sh --commit --branch-id "$BID" --decode "Buscame en la libreria el codigo de..."

# Sin razonamiento (equivalente a --reasoning off en llama-server):
./scripts/radix-prompt.sh --commit --branch-id "$BID" --decode --no-think "Respondeme directo, sin pensar en voz alta."
```

**Parámetros adicionales del request body:**

| Campo | Tipo | Default | Descripción |
|-------|------|---------|-------------|
| `messages` | array | (requerido) | Lista de `{role, content}`. Roles: `system`, `user`, `assistant`, `tool`. Los mensajes `assistant` pueden traer `tool_calls`. |
| `max_tokens` | int | sin límite | Límite de tokens a generar. |
| `temperature` | float | 0.0 | Temperatura de sampling. |
| `enable_thinking` | bool | no incluido | Habilita/desactiva el razonamiento/thinking del modelo. |
| `tools` | array | ausente | Herramientas disponibles (formato OpenAI, ver §6.1.2). |
| `tool_choice` | string | `auto` | `auto` \| `none` \| `required`. |
| `parallel_tool_calls` | bool | capacidad del template | Permite llamadas a herramientas en paralelo. |

### 6.2 `POST /message/delete` — borrado en cascada

```
POST /message/delete?branch_id=51
```

- Borra la rama `51` y **todos sus hijos** (§3.3), liberando sus fragments.
- **Sin `branch_id`** → borra **todo el cache** (todas las raíces y sus subárboles; reset del pool de fragments).

**Ejemplos de uso desde CLI (`radix-delete.sh`):**

```bash
# Borra la rama 54 y su subárbol:
./scripts/radix-delete.sh --branch-id 54

# Borra TODO el cache (irreversible, pide confirmación):
./scripts/radix-delete.sh --all

# Sin pedir confirmación:
./scripts/radix-delete.sh --all -y
```

**Respuesta:**

```json
{
  "deleted_branches": [51, 52],
  "freed_fragments": 6,
  "freed_vram_bytes": 2147483648
}
```

---

## 7. Flujo de Trabajo del Harness

### 7.1 Caso de uso típico

```bash
# 1. Nueva conversación: system prompt + código Python. Guardar.
BID=$(./scripts/radix-prompt.sh --commit --role system --quiet "Eres un asistente...")
# → HTTP: POST /message?commit=true&decode=false
# → body: { messages: [ {role:"system",...}, {role:"user", content:"<code>"} ] }
# → branch_id: 50   (checkpoint caliente, sin respuesta aún)

# 2. Preguntar "¿Es seguro?" SIN guardar (exploración):
./scripts/radix-prompt.sh --branch-id "$BID" --decode "¿Es seguro?"
# → HTTP: POST /message?branch_id=50&decode=true
# → committed:false, message:{...}      (KV liberado al terminar)

# 3. Preguntar "¿Tiene bugs?" y GUARDAR la respuesta útil:
./scripts/radix-prompt.sh --commit --branch-id "$BID" --decode "¿Tiene bugs?"
# → HTTP: POST /message?branch_id=50&decode=true&commit=true
# → branch_id: 54, message:{...}

# 4. Continuar desde la respuesta guardada:
./scripts/radix-prompt.sh --commit --branch-id 54 --decode "Corrige el bug"
# → HTTP: POST /message?branch_id=54&decode=true&commit=true
# → body: { messages:[ {role:"user", content:"Corrige el bug"} ] }
# → branch_id: 56
```

### 7.2 Descarte de memoria

```bash
# El harness decide que el subárbol 54 ya no sirve:
./scripts/radix-delete.sh --branch-id 54
→ libera fragments de 54 y descendientes

# Limpiar TODO entre sesiones:
./scripts/radix-delete.sh --all
→ reset completo del cache
```

O directamente vía HTTP:

```
POST /message/delete?branch_id=54
→ libera fragments de 54 y descendientes

POST /message/delete
→ reset completo del cache
```

---

## 8. Especificación Técnica por Componente

### 8.1 `radix_forest.h` / `radix_forest.cpp`

```cpp
#pragma once
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "llama.h"

struct radix_node {                 // ver §3.1
    uint32_t node_id;
    int32_t  parent_id;             // -1 = raíz
    llama_pos pos_start, pos_end;
    std::vector<uint32_t> fragments;
    uint32_t n_tokens;
    llama_tokens tokens;
    int32_t state_slot;             // índice en state_store, o -1 (§4.4.1)
    std::vector<uint32_t> children;
};

class radix_branch;                 // handle mutable, ver §3.3

class radix_forest {
public:
    radix_forest(uint32_t max_nodes, uint32_t n_fragments, uint32_t fragment_size);

    radix_branch create_branch(int32_t parent_id);        // parent_id=-1 → raíz nueva
    std::vector<uint32_t> delete_branch(uint32_t branch_id);
    std::vector<uint32_t> fragment_chain(uint32_t branch_id) const;

    const radix_node* get_node(uint32_t node_id) const;
    std::vector<uint32_t> roots() const;                  // bosque: varias raíces
    uint64_t total_vram_bytes() const;

private:
    std::unordered_map<uint32_t, radix_node> nodes_;
    std::vector<uint32_t> roots_;
    uint32_t next_node_id_;

    // Pool de fragments
    std::vector<uint32_t> free_fragments_;
    uint32_t fragment_size_;

    std::vector<uint32_t> collect_descendants(uint32_t node_id) const;   // DFS
};
```

Sin `hash_tokens`, sin `find_shared_prefix`, sin `ref_count`, sin `is_committed`.

### 8.2 `radix_cache.h` / `radix_cache.cpp`

```cpp
#pragma once
#include "radix_forest.h"
#include "llama-kv-cache.h"

class radix_cache {
public:
    radix_cache(llama_kv_cache& kv_cache, radix_forest& forest,
                state_store& states, uint32_t fragment_size);

    // Lectura fragmentada por bloque (§4.2)
    ggml_tensor* get_k_fragmented(ggml_context* ctx, int32_t il,
                                  const std::vector<uint32_t>& fragment_chain) const;
    ggml_tensor* get_v_fragmented(ggml_context* ctx, int32_t il,
                                  const std::vector<uint32_t>& fragment_chain) const;

    // Ciclo de vida (§3.4). commit() toma un slot en state_store (§4.4.1).
    // NO hay compact(): la reanudación desde cualquier rama lo prohíbe (§5.3).
    void commit(uint32_t branch_id);     // saca de temporary_, snapshotea estado GDN
    bool is_temporary(uint32_t branch_id) const;

private:
    llama_kv_cache& kv_cache_;
    radix_forest&   forest_;
    state_store&    states_;
    uint32_t        fragment_size_;
    std::unordered_set<uint32_t> temporary_;   // control fuera del nodo
};
```

### 8.3 `radix_scheduler.h` / `radix_scheduler.cpp`

```cpp
#pragma once
#include <queue>
#include "llama.h"

enum class task_priority : int32_t {
    CANCEL = 1000, COMMIT = 500, PREFILL = 100, DECODE = 10
};

enum class task_type : int32_t { PREFILL, DECODE, COMMIT, CANCEL };

struct radix_task {
    task_type     type;
    task_priority priority;
    uint32_t      branch_id;
    int32_t       parent_id;      // para create_branch
    llama_tokens  prompt;         // messages ya tokenizados
    int32_t       max_tokens;
    float         temperature;
    bool          decode;         // query: decode=?
    bool          commit;         // query: commit=?
};

class radix_scheduler {
public:
    radix_scheduler(llama_context* ctx, radix_cache& cache, radix_forest& forest);
    void submit_task(const radix_task& task);
    void run();
    void stop();
private:
    llama_context* ctx_;
    radix_cache&   cache_;
    radix_forest&  forest_;
    std::priority_queue<radix_task> task_queue_;
    std::atomic<bool> running_;
    void process_prefill(const radix_task&);
    void process_decode(const radix_task&);
};
```

### 8.4 `radix_http.h` / `radix_http.cpp`

Servidor propio mínimo sobre `httplib` (vendorizado en llama.cpp). Sin dependencias nuevas.

```cpp
#pragma once
#include "httplib.h"          // el que ya trae llama.cpp

class radix_http_server {
public:
    radix_http_server(radix_scheduler& scheduler, radix_forest& forest,
                      const llama_model* model, int port);
    void start();   // bloqueante
    void stop();
private:
    httplib::Server srv_;
    radix_scheduler& scheduler_;
    radix_forest&    forest_;
    const llama_model* model_;

    // 2 handlers (§6)
    void handle_message(const httplib::Request&, httplib::Response&);        // POST /message
    void handle_message_delete(const httplib::Request&, httplib::Response&); // POST /message/delete

    llama_tokens apply_chat_template(const nlohmann::json& messages) const;  // tokenizer llama.cpp
};
```

### 8.5 CLI Helpers (`scripts/radix-cli-lib.sh`)

Funciones bash compartidas por `radix-prompt.sh` y `radix-delete.sh`:

#### `radix_post <path-con-query> [body-json]`

Hace POST a `http://${RADIX_HOST}:${RADIX_PORT}${path}`.

- Si status HTTP es **2xx** → imprime el body de la respuesta en **stdout**.
- Si status es **4xx/5xx** → imprime `error: ${url} devolvió HTTP ${status}: ${content}` en **stderr** y retorna **1**.
- Mide y reporta el tiempo de curl en ms: `[radix-cli] curl POST ${path} completed in ${N}ms`.

Variables de entorno: `RADIX_HOST` (default `127.0.0.1`), `RADIX_PORT` (default `18190`).

#### `radix_build_message_body <role> <content> [max_tokens] [temperature] [enable_thinking] [tools] [tool_choice] [parallel_tool_calls]`

Construye el JSON del body para `POST /message`:

```json
{
  "messages": [{ "role": "<role>", "content": "<content>" }],
  "max_tokens": <N>,            // solo si se provee
  "temperature": <F>,           // solo si se provee
  "enable_thinking": <bool>,    // solo si se provee (true/false)
  "tools": <json>,              // solo si se provee (array OpenAI; se parsea con json.loads)
  "tool_choice": "<auto|none|required>",  // solo si se provee
  "parallel_tool_calls": <bool> // solo si se provee (true/false)
}
```

---

## 9. Modificaciones a llama.cpp

### 9.1 Archivos que NO se modifican

| Archivo | Razón |
|---------|-------|
| `ggml/src/ggml.c` | Kernels ROCm probados |
| `ggml/src/ggml-alloc.c` | Memory allocator |
| `src/llama.cpp` | Graph builder |
| `src/llama-kv-cache.cpp` | Solo se lee (salvo §9.2) |

### 9.2 Archivos que SÍ se modifican (mínimo)

| Archivo | Cambio | Complejidad |
|---------|--------|-------------|
| `src/llama-kv-cache.h` | Añadir `get_k_fragmented()` / `get_v_fragmented()` (gather por bloque, §4.2) | Media |
| `src/llama-kv-cache.cpp` | Implementar gather sobre fragments no contiguos | Media |
| `src/llama-memory.h` | Extender interface para fragments | Baja |
| (opcional) kernel ROCm | `gather_fragments` propio si `ggml_get_rows` no coalesa (§4.2) | Alta |

### 9.3 Firma en `llama-kv-cache.h`

```cpp
class llama_kv_cache {
public:
    // ... existentes ...

    // Acceso fragmentado por BLOQUE (fragment = FRAGMENT_SIZE tokens). §4.2
    ggml_tensor* get_k_fragmented(ggml_context* ctx, int32_t il,
                                  const std::vector<uint32_t>& fragment_ids) const;
    ggml_tensor* get_v_fragmented(ggml_context* ctx, int32_t il,
                                  const std::vector<uint32_t>& fragment_ids) const;
private:
    uint32_t fragment_size_;
    ggml_tensor* build_index_tensor(ggml_context* ctx,
                                    const std::vector<uint32_t>& ids) const;
};
```

### 9.4 Implementación de `get_k_fragmented`

```cpp
ggml_tensor* llama_kv_cache::get_k_fragmented(
    ggml_context* ctx, int32_t il, const std::vector<uint32_t>& fragment_ids) const {

    const int32_t ikv = map_layer_ids.at(il);
    auto* k = layers[ikv].k;                 // [n_embd_k_gqa, kv_size]

    // "Una fila por fragment": FRAGMENT_SIZE tokens contiguos por fila → coalesced
    auto* k_blocks = ggml_reshape_2d(ctx, k,
        k->ne[0] * fragment_size_,           // n_embd_k_gqa * FRAGMENT_SIZE
        (k->ne[0] * k->ne[1]) / (k->ne[0] * fragment_size_)); // n_fragments

    auto* idxs = build_index_tensor(ctx, fragment_ids);       // fragment ids
    auto* gathered = ggml_get_rows(ctx, k_blocks, idxs);      // [n_embd*FRAG, n_frags]

    // Vista para attention: [n_embd_k_gqa, n_frags * FRAGMENT_SIZE]
    return ggml_reshape_2d(ctx, gathered, k->ne[0], fragment_ids.size() * fragment_size_);
}
```

Las posiciones de padding de las colas parciales (§4.3) se enmascaran vía la máscara de attention existente.

---

## 10. Consideraciones de Implementación

### 10.1 Determinismo

- **Temperatura 0.0 por defecto** para reproducibilidad del harness.

### 10.2 Memoria

- **Hardware objetivo: memoria unificada de 128 GB.** El KV cache, el `state_store` y los pesos del modelo comparten ese espacio. No optimizamos por ahorro de bytes; **acotamos por argumentos** (§10.5).
- **Fragments** dimensionados para saturar la transacción HBM (§4.3).
- **Free-list de fragments** con reutilización inmediata al borrar/descartar (§3.4).
- **`state_store`** (§4.4.1): región contigua aparte de `slot_bytes × n_slots`, reservada al arranque. Los slots de ramas frías pueden hacer offload a RAM si escasean.
- **Sin compactación:** los fragments no se mueven tras confirmar (§5.3), para no romper la reanudación desde ramas arbitrarias.

### 10.3 Concurrencia

- **Un único `llama_context`** compartido.
- **Scheduler cooperativo:** pausas entre decodes son seguras (no se interrumpe un kernel en vuelo).
- **Thread safety:** `radix_forest` protege `create_branch`/`delete_branch` con lock; los pools de fragments y de `state_store` son las secciones críticas principales.

### 10.4 Límites

- **v1 orientada a CHADROCK-35B** (arch `qwen35moe`, híbrido GDN + atención). Requiere snapshotear el estado GDN de las 31 capas lineales en `state_store` **desde el inicio** (§4.4); no es opcional. Otras arquitecturas requieren adaptar el graph builder.
- **Un prefill a la vez.**
- **# de checkpoints reanudables** acotado por `--state-slots`; **tamaño del KV** acotado por `--kv-fragments` (§10.5).

### 10.5 Argumentos de `llama-server`

Los límites de memoria se fijan por argumentos, no por heurísticas internas:

| Argumento | Significado | Default sugerido |
|-----------|-------------|------------------|
| `--kv-fragments N` | Nº de fragments del pool de KV (capacidad total = `N × FRAGMENT_SIZE` tokens de atención, sobre las 10 capas). | dimensionar a ~ctx objetivo × ramas |
| `--kv-fragment-size F` | Tokens por fragment (§4.3). | `64` |
| `--state-slots N` | Nº de checkpoints reanudables simultáneos en `state_store`. Cada slot ≈ estado GDN de 1 checkpoint. | según VRAM libre / `slot_bytes` |
| `--state-offload` | Permite mover a RAM los slots de ramas frías cuando el store se llena. | off |
| `--max-nodes N` | Cota del nº total de nodos del bosque. | — |

> Al confirmar (`commit`) sin slots libres en `state_store`, o sin fragments libres, el servidor responde con error explícito para que el harness borre ramas y reintente. **No** se hace evicción automática (el harness es dueño del árbol).

---

## 11. Plan de Implementación

### Fase 1: Núcleo del Bosque (Semana 1-2)
- [ ] `radix_forest.h/cpp`: nodos, bosque multi-raíz, pool de fragments
- [ ] `create_branch` (+ handle `radix_branch`), `delete_branch`, `fragment_chain`
- [ ] Free-list de fragments y `alloc` bajo demanda
- [ ] Tests unitarios (creación, borrado en cascada, sin refcount)

### Fase 2: Integración KV / Fragments / state_store (Semana 3-4)
- [ ] `get_k/v_fragmented` (gather por bloque) en `llama-kv-cache`
- [ ] Máscara de padding para colas parciales
- [ ] `state_store`: reserva, free-list, save/load del estado GDN de las 31 capas
- [ ] `radix_cache`: `temporary_`, `commit` (toma slot de estado)
- [ ] Tests de acceso KV fragmentado + medición de coalescing

### Fase 3: Scheduler (Semana 5-6)
- [ ] `radix_scheduler` con prioridades (CANCEL/COMMIT/PREFILL/DECODE)
- [ ] Pausa/reanuda entre tokens; cierre de decode (commit vs descarte)
- [ ] Tests con múltiples decodes

### Fase 4: HTTP mínimo (Semana 7)
- [ ] `radix_http` sobre `httplib`: `POST /message`, `POST /message/delete`
- [ ] Aplicación de plantilla de chat / tokenización de `messages`

### Fase 5: Servidor Principal (Semana 8-9)
- [ ] `radix_server.cpp`, carga GGUF, wiring de componentes
- [ ] Tests end-to-end del flujo del harness (§7)

### Fase 6: Optimización y Hardening (Semana 10-12)
- [ ] Afinar `FRAGMENT_SIZE` por benchmark (§4.3; default 64)
- [ ] Kernel `gather_fragments` propio si hace falta (§4.2)
- [ ] `--state-offload` de slots fríos a RAM
- [ ] Benchmark de throughput vs llama.cpp original

---

## 12. Métricas de Éxito

Referencia de este equipo: **prefill típico ≈ 600 tok/s** (CHADROCK-35B, ROCm, memoria unificada). Las metas se anclan a ese número, no a cifras de otra máquina.

| Métrica | Objetivo |
|---------|----------|
| VRAM ahorrada (vs slots) | ≥ 60% en escenarios de agente con ramas no confirmadas |
| Throughput de prefill | ≈ 600 tok/s (baseline del equipo); RadixKV no debe degradarlo > 10% |
| Throughput de decode (1 secuencia) | no degradar vs llama.cpp base |
| Throughput de decode (N secuencias) | escalar con N hasta saturar cómputo/ancho de banda |
| Overhead de gather fragmentado | < 15% vs acceso contiguo |

---

## 13. Riesgos y Mitigaciones

| Riesgo | Impacto | Mitigación |
|--------|---------|------------|
| `ggml_get_rows` por bloque no coalesa bien en ROCm | Alto | Benchmark; kernel `gather_fragments` propio o buffer temporal contiguo (§4.2, §4.5) |
| `state_store` se llena con muchos checkpoints reanudables | Medio | Acotado por `--state-slots`; error explícito al confirmar sin slots; `--state-offload` a RAM (§10.5) |
| Snapshot GDN inexacto corrompe el decode | Alto | Guardar/restaurar bit-exacto; sin cuantización con pérdida sobre el estado sin validación (§4.4) |
| Incompatibilidad con otros modelos | Medio | Interface abstracta; adaptar graph builder por modelo |
| Starvation de decodes | Bajo | Regla del scheduler: 1 prefill → todos los decodes |
| Lock contention en el pool de fragments | Bajo | Free-list segmentada / lock por segmento |

---

## 14. Glosario

| Término | Definición |
|---------|------------|
| **branch_id** | ID único de un nodo en el bosque radix (checkpoint de inferencia) |
| **commit** | Acción del harness de hacer permanente una rama; devuelve un `branch_id` reanudable |
| **fragment** | Bloque contiguo de KV que agrupa hasta `FRAGMENT_SIZE` tokens (reemplaza "cell") |
| **FRAGMENT_SIZE** | Tokens por fragment; se elige para saturar la transacción HBM y alinear al tile FA (§4.3; default 64) |
| **nodo** | Checkpoint en el bosque, con sus tokens, fragments y (opcional) un slot en `state_store` |
| **state_store** | Almacén de memoria aparte que guarda el estado recurrente GDN de cada checkpoint reanudable (§4.4.1) |
| **bosque** | Conjunto de árboles radix; cada raíz es un system prompt distinto |
| **temporary_** | Conjunto (externo al nodo) de ramas sin commit; se liberan al terminar su decode |
| **prefill** | Inferencia de múltiples tokens en paralelo (alta velocidad) |
| **decode** | Generación de un token a la vez (baja velocidad) |
| **fragment chain** | Lista ordenada raíz→nodo de fragments que una secuencia necesita para attention |
| **harness** | Sistema externo que controla el agente y decide desde qué rama continuar y qué confirmar |
