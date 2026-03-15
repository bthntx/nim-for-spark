# Porting nv-ingest to DGX Spark (GB10)

## Overview

NVIDIA DGX Spark is a compact desktop AI system built around the GB10 Superchip.
Its key hardware characteristics that affect nv-ingest deployment are:

| Property | Value |
|----------|-------|
| CPU | ARM64 Grace (aarch64) |
| GPU | Single NVIDIA Blackwell GPU |
| Memory | 128 GB unified (shared CPU/GPU) |

Because the upstream nv-ingest stack was developed and tested on x86-64 multi-GPU
systems (A100, H100, etc.), three categories of changes were required:

1. **Build-time** -- the container image must compile/install CUDA packages from
   the correct ARM64 repository.
2. **Runtime tuning** -- NIM services must have batch sizes, memory pools, and
   thread counts reduced to fit within a single GPU's compute and memory budget.
3. **Dependency pinning** -- the Python client lock file needed adjustments to
   resolve correctly on the ARM64 ecosystem.

---

## Changes Summary

| File | Category | Description |
|------|----------|-------------|
| `nemo_retriever/Dockerfile` | Build | Auto-detect ARM64 vs x86-64 when downloading the CUDA keyring package |
| `docker-compose.dgx-spark.yaml` | Runtime | New Compose overlay that tunes all NIM services for GB10 |
| `client/uv.lock` | Dependency | Pin `urllib3`, bump `requests` minimum for ARM64 compatibility |

---

## Detailed Changes

### 1. `nemo_retriever/Dockerfile` -- ARM64 CUDA Repository Support

The CUDA toolkit install step was hardcoded to pull from the `x86_64` repository
on NVIDIA's CDN. On an ARM64 host this fails because the package architecture
does not match. The fix detects the Debian architecture at build time using
`dpkg --print-architecture` and selects the correct repo path (`sbsa` for ARM64,
`x86_64` otherwise).

**Before:**

```dockerfile
&& wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb \
```

**After:**

```dockerfile
&& CUDA_REPO_ARCH=$([ "$(dpkg --print-architecture)" = "arm64" ] && echo "sbsa" || echo "x86_64") \
&& wget "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/${CUDA_REPO_ARCH}/cuda-keyring_1.1-1_all.deb" \
```

This is the only build-time change required; the rest of the Dockerfile is
architecture-agnostic.

---

### 2. `docker-compose.dgx-spark.yaml` -- Compose Override for GB10

A new Docker Compose override file tunes every NIM service for the constraints
of a single-GPU system with unified memory. It is applied on top of the base
`docker-compose.yaml` using the standard multi-file mechanism:

```bash
docker compose \
  -f docker-compose.yaml \
  -f docker-compose.dgx-spark.yaml \
  up
```

The table below summarises each service-level override and the rationale:

| Service | Override | Base Value | Spark Value | Rationale |
|---------|----------|------------|-------------|-----------|
| `page-elements` | `NIM_TRITON_MAX_BATCH_SIZE` | 32 | 1 | Limit GPU compute per request |
| `page-elements` | `NIM_TRITON_DATA_MAX_BATCH_SIZE` | — | 1 | Match max batch size |
| `page-elements` | `NIM_TRITON_CPU_THREADS_PRE_PROCESSOR` | 2 | 1 | Reduce CPU contention on Grace cores |
| `page-elements` | `NIM_TRITON_CPU_THREADS_POST_PROCESSOR` | 1 | 1 | Explicit pin (matches base) |
| `graphic-elements` | `NIM_TRITON_MAX_BATCH_SIZE` | 32 | 1 | Limit GPU compute per request |
| `graphic-elements` | `NIM_TRITON_DATA_MAX_BATCH_SIZE` | — | 1 | Match max batch size |
| `graphic-elements` | `NIM_TRITON_CUDA_MEMORY_POOL_MB` | 2048 | 1024 | Leave VRAM headroom for co-resident NIMs |
| `table-structure` | `NIM_TRITON_MAX_BATCH_SIZE` | 32 | 1 | Limit GPU compute per request |
| `table-structure` | `NIM_TRITON_DATA_MAX_BATCH_SIZE` | — | 1 | Match max batch size |
| `table-structure` | `NIM_TRITON_CUDA_MEMORY_POOL_MB` | 2048 | 1024 | Leave VRAM headroom for co-resident NIMs |
| `ocr` | `image` | `nvcr.io/nim/nvidia/nemotron-ocr-v1:1.3.0` | `nemotron-ocr:arm64-spark` | Custom ARM64 build (no official ARM image yet) |
| `ocr` | `NIM_TRITON_MAX_BATCH_SIZE` | 32 | 1 | Limit GPU compute per request |
| `ocr` | `OMP_NUM_THREADS` | 8 | 4 | Reduce OpenMP thread pressure |
| `embedding` | `NIM_TRITON_PERFORMANCE_MODE` | `throughput` | `latency` | Optimise for single-request latency on one GPU |
| `reranker` | `NIM_TRITON_MAX_BATCH_SIZE` | — | 1 | Limit GPU compute per request |
| `vlm` | `NIM_ENABLE_KV_CACHE_REUSE` | — | 0 | Disable KV cache reuse to reduce VRAM pressure |
| `nv-ingest-ms-runtime` | `shm_size` | 40 GB | 20 GB | Reduce shared-memory reservation; 128 GB total is shared with GPU |
| `milvus` | `image` | `milvusdb/milvus:v2.5.3-gpu` | `milvusdb/milvus:v2.5.3` | CPU-only Milvus; dedicate the single GPU to inference |

---

### 3. `client/uv.lock` -- Dependency Pinning

Two dependency changes were made in the client lock file to resolve installation
issues observed on ARM64:

| Change | Before | After |
|--------|--------|-------|
| `urllib3` | Transitive dependency only | Pinned as explicit dependency at `==2.6.3` |
| `requests` | `>=2.28.2` | `>=2.32.5` |

The `requests` bump pulls in a version that bundles a compatible `urllib3` range,
and the explicit `urllib3` pin ensures a known-good wheel is selected during
resolution on aarch64 platforms.

---

## Usage

### Prerequisites

- DGX Spark (GB10) running a supported Linux distribution (Ubuntu 22.04+).
- NVIDIA Container Toolkit installed and configured for Docker/Compose.
- A custom ARM64 OCR image tagged as `nemotron-ocr:arm64-spark` available in
  the local Docker image cache or a private registry.
- An `NGC_API_KEY` with access to the NIM container images on `nvcr.io`.

### Launching the Stack

```bash
export NGC_API_KEY=<your-key>

docker compose \
  -f docker-compose.yaml \
  -f docker-compose.dgx-spark.yaml \
  up
```

To include the optional retrieval services (Milvus, MinIO, etcd):

```bash
docker compose \
  -f docker-compose.yaml \
  -f docker-compose.dgx-spark.yaml \
  --profile retrieval \
  up
```

---

## Comparison with Other Hardware Overlays

The repository ships several Compose override files for different GPU SKUs. The
table below compares which knobs each overlay touches:

| Knob | Base | A10G | A100-40GB | DGX Spark |
|------|------|------|-----------|-----------|
| `page-elements` batch size | 32 | 1 | 1 | 1 |
| `page-elements` CPU threads | 2 / 1 | — | — | 1 / 1 |
| `graphic-elements` batch size | 32 | 1 | 1 | 1 |
| `graphic-elements` CUDA pool MB | 2048 | — | — | 1024 |
| `table-structure` batch size | 32 | 1 | 1 | 1 |
| `table-structure` CUDA pool MB | 2048 | — | — | 1024 |
| `ocr` batch size | 32 | 1 | 1 | 1 |
| `ocr` image override | — | — | — | `nemotron-ocr:arm64-spark` |
| `ocr` OMP threads | 8 | — | — | 4 |
| `embedding` perf mode | throughput | — | — | latency |
| `reranker` batch size | — | 1 | 1 | 1 |
| `vlm` KV cache reuse | — | — | — | disabled |
| `nv-ingest-ms-runtime` shm | 40 GB | — | — | 20 GB |
| `milvus` image | GPU | — | — | CPU-only |

Key takeaway: the DGX Spark overlay is the most comprehensive because it must
account for a single GPU, ARM64 architecture, and unified memory -- unlike the
A10G and A100-40GB overlays which only reduce batch sizes.

---

## Known Considerations and Caveats

1. **Custom OCR image required.** The official `nemotron-ocr-v1` NIM does not
   yet ship an ARM64 variant. The overlay references a locally built image
   (`nemotron-ocr:arm64-spark`) that must be available before `docker compose up`.

2. **Single-GPU contention.** All NIM inference services (page-elements,
   graphic-elements, table-structure, OCR, embedding, reranker, VLM) share one
   Blackwell GPU. Under heavy concurrent load, services will queue behind each
   other. Reducing batch sizes to 1 mitigates peak VRAM usage but does not
   eliminate contention.

3. **Milvus CPU-only.** Switching Milvus to the CPU-only image avoids GPU
   contention but means vector search performance will be lower than on a
   multi-GPU system with dedicated GPU resources for Milvus.

4. **Shared memory reduction.** `shm_size` for the ingest runtime is halved
   (40 GB to 20 GB). Ray (used internally) recommends shared memory be at least
   30% of assigned memory. With 128 GB total unified memory, 20 GB (~15%)
   is below that guideline; monitor for Ray object-store spill warnings under
   heavy workloads.

5. **Unified memory characteristics.** GB10's 128 GB is shared between CPU and
   GPU. Unlike discrete-GPU systems there is no separate VRAM pool; CUDA memory
   pool settings (`NIM_TRITON_CUDA_MEMORY_POOL_MB`) still control Triton's
   pre-allocated arena but the backing memory is physically shared.
