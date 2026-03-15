# NIM for Spark

Porting guides and patches for running NVIDIA NIM microservices on **DGX Spark** (Grace-Blackwell GB10, ARM64, single GPU, 128 GB unified memory).

## Contents

| Folder | Component | What's Inside |
|--------|-----------|---------------|
| `nemotron-ocr-v1/` | [Nemotron OCR](https://github.com/NVIDIA/nemotron-ocr) | Multi-stage ARM64 Docker build, Triton Python Backend, NIM-compatible REST gateway, CUDA SM 12.0 targeting, GCC 14 portability fixes |
| `nv-ingest/` | [nv-ingest](https://github.com/NVIDIA/nv-ingest) | ARM64 CUDA repo fix in Dockerfile, Docker Compose override for single-GPU tuning (batch sizes, memory pools, thread counts), client dependency pins |
| `rag/` | [RAG Blueprint](https://github.com/NVIDIA/rag) | Smaller model swaps (Nemotron-3-Nano LLM, 1B embed/rerank), custom ARM64 container images, gRPC-to-HTTP protocol changes, phased startup orchestrator, pre-cached model artifacts |

## Common Themes

- **ARM64 container images** — official NGC images are x86-only for OCR and nv-ingest; custom builds fill the gap.
- **Single-GPU resource tuning** — batch sizes reduced to 1, CUDA memory pools halved, KV-cache capped at 40%.
- **CUDA Forward Compatibility** — DGX Spark driver 580.x with CUDA 13.0 containers via `NVIDIA_DISABLE_REQUIRE=1`.
- **SM 12.0 / Blackwell targeting** — CUDA kernels compiled with `compute_120` / `sm_120` for the GB10 GPU.
