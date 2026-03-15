# Porting NVIDIA RAG Blueprint to DGX Spark (ARM64)

This document describes every change made to the
[NVIDIA RAG Blueprint](https://github.com/NVIDIA/rag) repository so it can run
on a **DGX Spark** system — an ARM64 (Grace Hopper) workstation with a single
GPU and 128 GB of unified memory.

---

## Table of Contents

1. [Why a Separate Port?](#why-a-separate-port)
2. [High-Level Architecture Delta](#high-level-architecture-delta)
3. [Model Replacements](#model-replacements)
4. [Custom ARM64 Container Images](#custom-arm64-container-images)
5. [File-by-File Change Reference](#file-by-file-change-reference)
6. [New Files](#new-files)
7. [Pre-Cached Model Artifacts](#pre-cached-model-artifacts)
8. [Known Issues](#known-issues)
9. [Deployment Quick-Start](#deployment-quick-start)

---

## Why a Separate Port?

The upstream blueprint targets x86-64 servers with multiple discrete GPUs
(typically A100/H100). DGX Spark differs in three fundamental ways:

| Constraint | x86 Server | DGX Spark |
|---|---|---|
| Architecture | x86-64 | ARM64 (Grace Hopper) |
| GPU count | 2-8 discrete GPUs | 1 integrated GPU |
| GPU memory | 80 GB+ per GPU | Shared 128 GB unified memory |
| Container images | Official NGC x86 builds | Mix of multi-arch + custom ARM64 builds |

These constraints drove every category of change below: smaller models that fit
in a single GPU's KV-cache budget, ARM64 container images, gRPC-to-HTTP
protocol swaps (where the ARM64 Triton builds lack gRPC support), and reduced
batch sizes to stay within memory.

---

## High-Level Architecture Delta

The service topology is unchanged — the same Docker Compose files orchestrate
the same logical services. What changed is *which* container image each service
runs and how it is tuned.

```
┌─────────────────────────────────────────────────────────┐
│                     DGX Spark (ARM64)                   │
│                                                         │
│  ┌───────────┐  ┌──────────┐  ┌──────────┐             │
│  │ nim-llm   │  │ embed-ms │  │ rank-ms  │  GPU 0      │
│  │ nemotron- │  │ nemotron │  │ nemotron │  (shared)    │
│  │ 3-nano    │  │ embed-1b │  │ rerank   │             │
│  └───────────┘  └──────────┘  └──────────┘             │
│                                                         │
│  ┌────────────┐ ┌────────────┐ ┌────────────┐          │
│  │ page-elem  │ │ graphic-el │ │ table-str  │  GPU 0    │
│  │ (batch=1)  │ │ (batch=1)  │ │ (batch=1)  │          │
│  └────────────┘ └────────────┘ └────────────┘          │
│                                                         │
│  ┌──────────────┐  ┌──────────────┐                     │
│  │ OCR (arm64)  │  │ nv-ingest    │                     │
│  │ custom build │  │ (arm64)      │                     │
│  └──────────────┘  └──────────────┘                     │
│                                                         │
│  ┌──────────┐ ┌──────────┐ ┌────────┐ ┌──────────────┐ │
│  │ milvus   │ │ redis    │ │ minio  │ │ observability│ │
│  └──────────┘ └──────────┘ └────────┘ └──────────────┘ │
│                                                         │
│  ┌──────────────┐ ┌──────────────┐ ┌────────────────┐  │
│  │ ingestor-srv │ │ rag-server   │ │ rag-frontend   │  │
│  └──────────────┘ └──────────────┘ └────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

All NIM services share GPU 0. The LLM NIM is configured with
`NIM_KVCACHE_PERCENT=0.40` to leave room for the other models.

---

## Model Replacements

Every NIM model was swapped to a smaller or ARM64-compatible variant:

| Role | Original (x86) | DGX Spark (ARM64) |
|---|---|---|
| **LLM** | `llama-3.3-nemotron-super-49b-v1.5:1.14.0` | `nemotron-3-nano:1.7.0` |
| **Embedding** | `llama-3.2-nv-embedqa-1b-v2:1.10.1` | `llama-nemotron-embed-1b-v2:1.13.0` |
| **Reranker** | `llama-3.2-nv-rerankqa-1b-v2:1.8.0` | `llama-nemotron-rerank-1b-v2:latest` |
| **Page Elements** | `nemoretriever-page-elements-v3:1.7.0` | `nemotron-page-elements-v3:1.8.0` |
| **Graphic Elements** | `nemoretriever-graphic-elements-v1:1.6.0` | `nemotron-graphic-elements-v1:1.8.0` |
| **Table Structure** | `nemoretriever-table-structure-v1:1.6.0` | `nemotron-table-structure-v1:1.8.0` |
| **OCR** | `nemoretriever-ocr-v1:1.2.1` | `nemotron-ocr:arm64-spark` (custom) |

The `nemotron-3-nano` model name is also set for every LLM-consuming env var:
`APP_LLM_MODELNAME`, `APP_FILTEREXPRESSIONGENERATOR_MODELNAME`,
`SUMMARY_LLM`, `APP_QUERYREWRITER_MODELNAME`, and `REFLECTION_LLM`.

---

## Custom ARM64 Container Images

Two services required custom-built ARM64 images because no official multi-arch
images exist on NGC:

| Image Tag | Based On | Why Custom |
|---|---|---|
| `nv-ingest:arm64` | `nvcr.io/nvidia/nemo-microservices/nv-ingest:26.1.1` | Official image is x86-only |
| `nemotron-ocr:arm64-spark` | `nvcr.io/nim/nvidia/nemoretriever-ocr-v1:1.2.1` | Official image is x86-only |

These images must be built and loaded into the local Docker daemon before
deployment. They are referenced in:

- `deploy/compose/nims.yaml`
- `deploy/compose/docker-compose-ingestor-server.yaml`
- `deploy/workbench/compose.yaml`
- `deploy/helm/nvidia-blueprint-rag/values.yaml`

---

## File-by-File Change Reference

### 1. `deploy/compose/nims.yaml` — NIM Service Definitions

This is the core file; nearly every NIM container was updated.

**LLM (`nim-llm`)**

- Image: `nemotron-3-nano:1.7.0` (was `llama-3.3-nemotron-super-49b-v1.5:1.14.0`)
- Volume mount: `~/.cache/nim:/opt/nim/.cache` (was `${MODEL_DIRECTORY:-./}`)
- Added `NIM_KVCACHE_PERCENT: "0.40"` — caps KV-cache at 40% of GPU memory so
  other NIMs can coexist on the same GPU

**Embedding (`nemoretriever-embedding-ms`)**

- Image: `llama-nemotron-embed-1b-v2:1.13.0` (was `llama-3.2-nv-embedqa-1b-v2:1.10.1`)

**Reranker (`nemoretriever-ranking-ms`)**

- Image: `llama-nemotron-rerank-1b-v2:latest` (was `llama-3.2-nv-rerankqa-1b-v2:1.8.0`)

**OCR (`nemoretriever-ocr`)**

- Image: `nemotron-ocr:arm64-spark` (custom ARM64 build)
- Added `NVIDIA_DISABLE_REQUIRE=1` — bypasses the NVIDIA driver capability
  check that fails on DGX Spark's unified-memory architecture

**Page Elements, Graphic Elements, Table Structure**

All three YOLOX-based NIM services share the same pattern of changes:

- Images updated to `nemotron-*:1.8.0` variants (ARM64-compatible NGC builds)
- `user: root` removed (not needed; host UID mapping works)
- `CUDA_VISIBLE_DEVICES` removed (single GPU, no need to pin)
- `NIM_TRITON_RATE_LIMIT` removed from page-elements
- Batch sizes reduced: `NIM_TRITON_MAX_BATCH_SIZE=1`, `NIM_TRITON_DATA_MAX_BATCH_SIZE=1`
- CUDA memory pool reduced from 2048 MB to 1024 MB (graphic-elements, table-structure)
- CPU thread counts reduced to 1 (page-elements)
- `runtime: nvidia` added (required for GPU passthrough on ARM64 Docker)
- `expose` ports added alongside existing `ports`

### 2. `deploy/compose/.env` — Environment Variables

**User ID**

- `USERID` changed from `$(id -u)` to `1000` (static value; avoids subshell
  evaluation issues in some Docker Compose versions)

**Model Names**

- `APP_EMBEDDINGS_MODELNAME=nvidia/llama-nemotron-embed-1b-v2` (added)
- `APP_LLM_MODELNAME=nvidia/nemotron-3-nano` (added)
- `APP_FILTEREXPRESSIONGENERATOR_MODELNAME=nvidia/nemotron-3-nano` (added)
- `SUMMARY_LLM="nvidia/nemotron-3-nano"` (added)
- `APP_QUERYREWRITER_MODELNAME="nvidia/nemotron-3-nano"` (added)

**Inference Protocol: gRPC → HTTP**

Several NIM services on ARM64 only expose HTTP Triton endpoints. The inference
protocol was switched from `grpc` to `http` and corresponding HTTP endpoint
variables were added:

| Variable | Old Value | New Value |
|---|---|---|
| `OCR_INFER_PROTOCOL` | `grpc` | `http` |
| `OCR_HTTP_ENDPOINT` | `http://nemoretriever-ocr:8000/v1/infer` | `http://nemoretriever-ocr:8090/v1/infer` |
| `YOLOX_INFER_PROTOCOL` | `grpc` | `http` |
| `YOLOX_GRAPHIC_ELEMENTS_INFER_PROTOCOL` | `grpc` | `http` |
| `YOLOX_TABLE_STRUCTURE_INFER_PROTOCOL` | `grpc` | `http` |

New HTTP endpoint variables added:
- `YOLOX_HTTP_ENDPOINT=http://page-elements:8000/v1/infer`
- `YOLOX_GRAPHIC_ELEMENTS_HTTP_ENDPOINT=http://graphic-elements:8000/v1/infer`
- `YOLOX_TABLE_STRUCTURE_HTTP_ENDPOINT=http://table-structure:8000/v1/infer`

**GPU ID**

- `LLM_MS_GPU_ID` changed from `1` to `0` (single GPU system)

### 3. `deploy/compose/docker-compose-ingestor-server.yaml`

**Embedding model**

- Default `APP_EMBEDDINGS_MODELNAME` updated to `nvidia/llama-nemotron-embed-1b-v2`

**nv-ingest runtime**

- Image: `nv-ingest:arm64` (custom ARM64 build, was `nvcr.io/.../nv-ingest:26.1.1`)

**OpenTelemetry fix**

- `OTEL_EXPORTER_OTLP_ENDPOINT` changed from `otel-collector:4317` to
  `http://otel-collector:4317` (the ARM64 OTLP exporter requires the scheme prefix)
- Added `OTEL_EXPORTER_OTLP_INSECURE=true`
- Added `GRPC_DEFAULT_SSL_ROOTS_FILE_PATH=/dev/null` (suppresses missing
  CA-bundle errors on ARM64)

**Ready-check scope**

- `COMPONENTS_TO_READY_CHECK` changed from `ALL` to
  `YOLOX_GRAPHIC_ELEMENTS_HTTP_ENDPOINT,YOLOX_HTTP_ENDPOINT,YOLOX_TABLE_STRUCTURE_HTTP_ENDPOINT`
  — only checks the HTTP endpoints that are actually available, avoiding
  timeouts waiting for gRPC endpoints that don't exist on ARM64

### 4. `deploy/compose/docker-compose-rag-server.yaml`

- Default `APP_EMBEDDINGS_MODELNAME` updated to `nvidia/llama-nemotron-embed-1b-v2`

### 5. `deploy/compose/nvdev.env` — NVIDIA-Internal Environment

All LLM-role model names switched from `llama-3.3-nemotron-super-49b-v1.5` to
`nvidia/nemotron-3-nano`:

- `APP_LLM_MODELNAME`
- `APP_FILTEREXPRESSIONGENERATOR_MODELNAME`
- `REFLECTION_LLM`
- `APP_QUERYREWRITER_MODELNAME`

### 6. `deploy/helm/nvidia-blueprint-rag/values.yaml`

- OCR NIM image changed from `nemoretriever-ocr-v1:1.2.0` to
  `nemotron-ocr:arm64-spark`

### 7. `deploy/workbench/compose.yaml`

- **page-elements**: Added `NIM_MODEL_PROFILE=edc693c6fccd68d...` hash to force
  the correct ARM64 Triton model profile on startup
- **page-elements**: Added custom DNS servers (`192.168.40.1`, `8.8.8.8`) to
  work around local network resolution issues on DGX Spark
- **OCR**: Image changed to `nemotron-ocr:arm64-spark`
- **nv-ingest**: Image changed to `nv-ingest:arm64`

---

## New Files

### `deploy/compose/start-services.sh`

A phased startup orchestrator (357 lines) that brings up the full RAG stack
sequentially to avoid GPU memory contention during model loading:

| Phase | Services | Timeout |
|---|---|---|
| 1 — NIM Model Servers | `nims.yaml` | 600 s |
| 2 — Infrastructure | `vectordb.yaml`, `observability.yaml` | 300 s |
| 3 — Application Layer | `docker-compose-ingestor-server.yaml`, `docker-compose-rag-server.yaml`, `docker-compose-nemo-guardrails.yaml` | 300 s |

Each phase waits for all services to become healthy (via Docker healthchecks or
TCP port probes) before proceeding to the next. If a phase fails, subsequent
phases are skipped.

Usage:

```bash
./start-services.sh                    # full stack
./start-services.sh --skip-phase 3     # NIMs + infra only
./start-services.sh --dry-run          # preview what would start
```

### `deploy/compose/test-containers.sh`

A diagnostic tool (324 lines) that tests whether containers in one or more
Compose files start successfully and become healthy. Useful for validating
individual compose files during porting.

Usage:

```bash
./test-containers.sh nims.yaml                 # test NIM services
./test-containers.sh --all                     # test everything
./test-containers.sh --cleanup nims.yaml       # tear down after testing
```

### `deploy/compose/huggingface/` and `deploy/compose/ngc/`

Pre-downloaded model caches that allow NIM containers to start without
network access to NGC or Hugging Face. These are mounted into containers
via volume binds.

**Hugging Face cache** (`deploy/compose/huggingface/hub/`):

- `modules/transformers_modules/` — Custom DeciLM configuration modules
  (multiple `LLM-*` directories containing `block_config.py`,
  `configuration_decilm.py`, and patched Llama modeling utilities)

**NGC NIM cache** (`deploy/compose/ngc/hub/`):

| Model Directory | Purpose |
|---|---|
| `models--nim--nvidia--nemotron-3-nano` | LLM model weights (nvfp4, fp8, hf) |
| `models--nim--nvidia--llama-nemotron-embed-1b-v2` | Embedding model (fp16, ONNX) |
| `models--nim--nvidia--llama-nemotron-rerank-1b-v2` | Reranker model (fp16, ONNX) |
| `models--nim--nvidia--llama-3.2-nv-embedqa-1b-v2` | Legacy embedding (still cached) |
| `models--nim--nvidia--llama-3.2-nv-rerankqa-1b-v2` | Legacy reranker (still cached) |

---

## Known Issues

### NeMo Guardrails — No ARM64 Images

The three NeMo Guardrails services fail to start because their NGC images are
x86-only:

```
no matching manifest for linux/arm64/v8 in the manifest list entries
```

| Service | Image | Status |
|---|---|---|
| `content-safety` | `nvcr.io/nim/nvidia/llama-3.1-nemoguard-8b-content-safety:1.10.2` | x86-only |
| `topic-control` | `nvcr.io/nim/nvidia/llama-3.1-nemoguard-8b-topic-control:1.10` | x86-only |
| `nemo-guardrails-microservice` | `nvcr.io/nvidia/nemo-microservices/guardrails:25.12` | x86-only |

Additionally, the guardrails models (`nemoguard-8b`) are 8B-parameter models
that would require significant GPU memory alongside the other NIMs.

**Workarounds:**

1. **Skip guardrails** — Run `start-services.sh --skip-phase 3` and manually
   start only the ingestor and rag-server compose files, or remove
   `docker-compose-nemo-guardrails.yaml` from the Phase 3 file list in
   `start-services.sh`.

2. **Use cloud-hosted guardrails** — Point the guardrails microservice at
   NVIDIA-hosted API endpoints instead of local NIMs. This only requires an
   ARM64 build of the `guardrails:25.12` orchestrator container (which is a
   Python service and may be feasible to cross-build), with the content-safety
   and topic-control NIMs disabled.

3. **Await official ARM64 images** — Monitor NGC for multi-arch releases of
   the nemoguard NIMs and the guardrails microservice.

### OCR Port Mismatch

The ARM64 OCR NIM (`nemotron-ocr:arm64-spark`) serves HTTP on port 8090
internally instead of 8000. The `.env` file reflects this
(`OCR_HTTP_ENDPOINT=http://nemoretriever-ocr:8090/v1/infer`), but the
container's `ports` mapping in `nims.yaml` still maps host `8012 → 8000`.
Verify that inter-container traffic uses the correct port (8090 for HTTP,
8001 for gRPC).

---

## Deployment Quick-Start

### Prerequisites

- DGX Spark with NVIDIA drivers and Docker (with `nvidia-container-toolkit`)
- Custom ARM64 images loaded: `nv-ingest:arm64`, `nemotron-ocr:arm64-spark`
- NGC API key exported as `NGC_API_KEY`

### Steps

```bash
cd deploy/compose

# 1. Set your NGC API key
export NGC_API_KEY="your-key-here"

# 2. Source the environment file
source .env

# 3. Start all services in phased order
./start-services.sh

# Or skip guardrails (which lack ARM64 images):
./start-services.sh --skip-phase 3
# Then start only ingestor + rag-server:
docker compose -f docker-compose-ingestor-server.yaml up -d
docker compose -f docker-compose-rag-server.yaml up -d

# 4. Verify services
./test-containers.sh --all
```

### Observed Startup Times (DGX Spark)

From validated deployment runs:

| Service | Time to Healthy |
|---|---|
| `nim-llm` (Nemotron-3-Nano) | ~202 s |
| `nemoretriever-embedding-ms` | ~26 s |
| `nemoretriever-ranking-ms` | ~5 s |
| `nemoretriever-ocr` | immediate |
| `page-elements` | immediate |
| `graphic-elements` | immediate |
| `table-structure` | immediate |
| `etcd` | ~30 s |
| `milvus` | immediate |
| `nv-ingest-ms-runtime` | ~11 s |

Total time from cold start to all services ready (excluding guardrails): ~5 minutes.
