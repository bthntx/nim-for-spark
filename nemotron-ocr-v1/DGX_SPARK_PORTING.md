# Porting nemotron-ocr to DGX Spark (aarch64 / GB10)

## Executive Summary

The upstream [nemotron-ocr](https://github.com/NVIDIA/nemotron-ocr) repository ships an x86_64-only NIM container image (`nvcr.io/nim/nvidia/nemoretriever-ocr-v1:1.2.1`). That image bundles Triton Inference Server, `nimlib`, model weights, and a startup script — none of which are available for aarch64.

This work ports the repository to **NVIDIA DGX Spark** (Grace-Blackwell GB10, aarch64, SM 12.0/12.1, CUDA 13.x) by:

1. Fixing C++ and build-system incompatibilities with the aarch64 / GCC 14 / CUDA 13 toolchain.
2. Adding aarch64-aware CUDA architecture targeting (`compute_120` / `sm_120`).
3. Creating a **multi-stage Docker build** that compiles the CUDA C++ extensions in a PyTorch arm64 image and assembles a Triton Inference Server arm64 runtime image.
4. Implementing a **Triton Python Backend model** (`scene_text_ensemble`) whose I/O contract is wire-compatible with the official NIM, so [nv-ingest](https://github.com/NVIDIA/nv-ingest) can consume it without modification.
5. Adding a **NIM-compatible `/v1` REST API gateway** (FastAPI) for HTTP consumers.

The resulting container image (`nemotron-ocr:arm64-spark`) starts Triton Server on launch and serves OCR inference over gRPC, HTTP, and Prometheus metrics — drop-in compatible with the official x86 NIM.

---

## Architecture

```mermaid
flowchart TB
    subgraph externalClients [External Clients]
        nvIngest["nv-ingest\n(tritonclient.grpc)"]
        httpClient["HTTP clients\n(curl, Python requests)"]
    end

    subgraph container ["nemotron-ocr:arm64-spark"]
        subgraph startScript ["start_server.sh (PID 1)"]
            triton["tritonserver\n:8000 HTTP | :8001 gRPC | :8002 Metrics"]
            gateway["FastAPI gateway\n(uvicorn :8090)"]
        end

        subgraph modelRepo ["model_repository/scene_text_ensemble"]
            pythonBackend["TritonPythonModel\n(1/model.py)"]
        end

        subgraph ocrPipeline ["NemotronOCR.infer_raw()"]
            fots["FOTSDetector"]
            transformer["TransformerRecognizer"]
            grm["GlobalRelationalModel"]
            cudaExt["CUDA C++ extensions\n(SM 12.0 / GB10)"]
        end
    end

    nvIngest -->|"gRPC :8001"| triton
    httpClient -->|"POST /v1/infer :8090"| gateway
    gateway -->|"gRPC loopback :8001"| triton
    triton --> pythonBackend
    pythonBackend --> ocrPipeline
    ocrPipeline --> fots
    ocrPipeline --> transformer
    ocrPipeline --> grm
    fots --> cudaExt
```

**Startup flow:** `start_server.sh` launches the FastAPI gateway (`uvicorn`) in the background, then `exec`s `tritonserver` as PID 1. Triton loads the `scene_text_ensemble` Python Backend model, which initializes the `NemotronOCR` pipeline (loading weights, compiling kernels) on the first request.

---

## File-by-File Changelog

### Modified Files (6)

#### 1. `Dockerfile`

**Before:** Single-stage build on `nvcr.io/nvidia/pytorch:25.09-py3`. Compiled the CUDA C++ extensions and installed the `nemotron-ocr` package but had no server process — the container had no `CMD` and exited immediately.

**After:** Multi-stage build with two stages:

| Stage | Base Image | Purpose |
|-------|-----------|---------|
| `builder` | `nvcr.io/nvidia/pytorch:26.02-py3` | Full CUDA toolkit + PyTorch. Compiles `_nemotron_ocr_cpp.so` for aarch64 / SM 12.0. |
| `runtime` | `nvcr.io/nvidia/tritonserver:26.02-py3` | Triton Inference Server. Receives compiled dist-packages from builder. Adds serving layer, model repo, checkpoints, NIM env vars. |

Key details of the runtime stage:

- **System library gap:** The Triton base image lacks libraries that PyTorch and its dependencies link against on aarch64. These are installed explicitly: `python3-yaml`, `libyaml-0-2`, `libgomp1`, `libjpeg-turbo8`, `libpng16-16`.
- **dist-packages copy:** Because both stages use NGC 26.02 (CUDA 13.0, Python 3.12, Ubuntu 24.04), the entire `/usr/local/lib/python3.12/dist-packages` tree can be copied from builder to runtime and is binary-compatible.
- **NVPL shared objects:** PyTorch on aarch64 links against NVIDIA Performance Libraries (`libnvpl_lapack_*`, `libnvpl_blas_*`) that only exist in the PyTorch image. These are copied explicitly and `ldconfig` is run.
- **Model checkpoints:** The `regnet_y_8gf` backbone weight is baked into the image at the path torch expects (`/root/.cache/torch/hub/checkpoints/`), avoiding a runtime download.
- **NIM-compatible env vars:** `NIM_DIR_PATH`, `NIM_NAME`, `BACKEND_TYPE`, `HF_HUB_OFFLINE`, etc. are set for compatibility with nv-ingest's NIM detection logic.
- **Entrypoint:** `CMD ["/opt/nim/start_server.sh"]` starts the server automatically on container launch.

#### 2. `docker-compose.yaml`

**Before:** Single service `nemotron-ocr` that ran a one-shot `python example.py` command with host-mounted volumes.

**After:** Two services:

| Service | Dockerfile | Purpose |
|---------|-----------|---------|
| `nemoretriever-ocr` | `Dockerfile` (multi-stage) | Production serving. Triton gRPC/HTTP + NIM REST gateway. |
| `nemotron-ocr-dev` | `Dockerfile.dev` (single-stage) | Development / one-shot inference with host-mounted workspace. |

The `nemoretriever-ocr` service adds:
- **Port mappings:** `8012:8000` (Triton HTTP), `8013:8001` (Triton gRPC), `8014:8002` (Metrics), `8015:8090` (NIM v1 REST gateway).
- **`shm_size: 16gb`** for PyTorch's shared-memory IPC.
- **`NVIDIA_DISABLE_REQUIRE=1`** to bypass the hard driver version check (DGX Spark ships driver 580.x; NGC 26.02 declares CUDA 13.0 which officially requires 590+). CUDA Forward Compatibility mode bridges the gap.
- **`HF_HUB_OFFLINE=1`** to prevent runtime downloads when weights are baked in.
- **`CUDA_VISIBLE_DEVICES=0`** to pin to the single GB10 GPU.

#### 3. `nemotron-ocr/cpp/non_maximal_suppression/cuda_non_maximal_suppression.cu`

**Problem:** The CUDA kernel code used `ret._Elems[i]` to access `std::array` elements. `_Elems` is a non-standard internal member of `std::array` in older versions of libstdc++. GCC 14 / libstdc++ 14 (shipped with Ubuntu 24.04 in NGC 26.02 images) removed this member.

**Fix:** Replaced `ret._Elems[i]` and the corresponding `a._Elems[i]` / `b._Elems[i]` accesses with standard `ret[i]`, `a[i]`, `b[i]` using `operator[]`. This is correct C++17 and works on all compilers.

```diff
-        ret._Elems[i] = a._Elems[i] + b._Elems[i];
+        ret[i] = a[i] + b[i];
```

#### 4. `nemotron-ocr/scripts/build-extension.py`

**Problem:** The CUDA architecture fallback list only included x86-era architectures (`sm_75`, `sm_86`). The GB10 in DGX Spark is SM 12.1 (Blackwell architecture), which requires `compute_120` or higher. The build would fail at link time because no compatible SASS was generated.

**Fix:** Added `import platform` and an aarch64-specific branch to `_detect_arch_list()`:

```python
if platform.machine() == "aarch64":
    return ["-gencode=arch=compute_120,code=sm_120"]
```

SM 12.0 binary code (`sm_120`) is forward-compatible with SM 12.1 hardware, so this is sufficient. The x86_64 fallback list is unchanged.

#### 5. `nemotron-ocr/src/nemotron_ocr/inference/pipeline.py`

**Problem:** The `NemotronOCR` pipeline only returned results as a list of dictionaries with `left`/`upper`/`right`/`lower` bounding boxes. The Triton Python Backend model needs the raw quad-format bounding boxes (list of 4 `[x, y]` vertices, normalized to `[0, 1]`) plus separate text and confidence arrays — matching the nv-ingest I/O contract.

**Changes:**

1. Added a `raw_output` parameter to `_process_tensor()`. When `True`, it returns `(boxes, texts, confs)` tuples instead of prediction dictionaries.
2. Added a new public method `infer_raw(image, merge_level)` that calls `_load_image_to_tensor()` and `_process_tensor(..., raw_output=True)`, returning the `(boxes, texts, confs)` tuple directly. Returns `([], [], [])` if no text is detected.

This is the method the Triton Python Backend model calls.

#### 6. `pixi.toml`

Two changes:
- **`platforms`:** Added `"linux-aarch64"` alongside `"linux-64"` so the pixi environment resolves on DGX Spark.
- **`cuda-toolkit`:** Relaxed from `"12.8.*"` to `">=12.8"` to accommodate CUDA 13.x on the NGC 26.02 images.

---

### New Files (7)

#### 1. `serving/model_repository/scene_text_ensemble/config.pbtxt`

Triton model configuration for the Python Backend model. Defines:
- **Model name:** `scene_text_ensemble` (must match what nv-ingest requests).
- **Backend:** `python`.
- **Inputs:** `INPUT_IMAGE_URLS` (TYPE_STRING, `[-1, 1]`), `MERGE_LEVELS` (TYPE_STRING, `[-1, 1]`).
- **Output:** `OUTPUT` (TYPE_STRING, `[-1, 3]`).
- **`max_batch_size: 32`** with dynamic batching (`max_queue_delay_microseconds: 100000`).
- **Instance group:** 1 GPU instance on device 0.

#### 2. `serving/model_repository/scene_text_ensemble/1/model.py`

`TritonPythonModel` implementation:
- **`initialize()`:** Creates a `NemotronOCR` instance, loading weights from `$NEMOTRON_OCR_MODEL_DIR`.
- **`execute()`:** Iterates over the Triton request batch. For each item: decodes the base64 image string, calls `self.ocr.infer_raw()`, and JSON-encodes the resulting `(bboxes, texts, confs)` into a `(N, 3)` string tensor.
- Error handling wraps each request independently so a single failure doesn't abort the batch.

#### 3. `serving/api_gateway.py`

FastAPI application providing a NIM-compatible REST API:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/infer` | POST | Accepts NIM JSON (`input[]` with base64 data URLs, optional `merge_levels[]`). Translates to Triton gRPC, then reshapes the response into the NIM JSON format (nested `text_detections` with `text_prediction` and `bounding_box` objects). |
| `/v1/health/ready` | GET | Returns `{"ready": true}` when both Triton server and `scene_text_ensemble` model are ready. |
| `/v1/health/live` | GET | Returns `{"live": true}` when the Triton server process is alive. |

The gateway connects to Triton via gRPC loopback (`localhost:8001` by default, configurable via `$TRITON_GRPC_URL`).

Pydantic models mirror the official NIM OpenAPI spec: `InferRequest`, `InferResponse`, `ImageResult`, `TextDetection`, `TextPrediction`, `BoundingBox`, `BoundingBoxPoint`, `UsageInfo`, `HealthResponse`.

#### 4. `serving/start_server.sh`

Container entrypoint script:
1. Launches the FastAPI gateway via `uvicorn` in the background on port `$NIM_GATEWAY_PORT` (default 8090).
2. `exec`s `tritonserver` with configurable ports (`$NIM_HTTP_API_PORT`, `$NIM_GRPC_API_PORT`, `$NIM_METRICS_PORT`) and log verbosity (`$NIM_TRITON_LOG_VERBOSE`).
3. Optional explicit model control mode via `$NIM_TRITON_ENABLE_MODEL_CONTROL`.

#### 5. `Dockerfile.dev`

Preserves the original single-stage Dockerfile (updated to use `nvcr.io/nvidia/pytorch:26.02-py3` as the base). Used by the `nemotron-ocr-dev` compose service for development and one-shot inference with host-mounted volumes.

#### 6. `test_grpc.py`

gRPC test client that validates the nv-ingest Triton protocol end-to-end:
1. Base64-encodes an image file.
2. Connects to Triton gRPC, checks server/model readiness.
3. Sends an inference request with `INPUT_IMAGE_URLS` + `MERGE_LEVELS` tensors.
4. Receives the `OUTPUT` tensor, transposes `(N, 3)` -> `(3, N)`, JSON-decodes bboxes/texts/confs.
5. Prints detected text regions with confidence scores.

Usage: `python test_grpc.py [IMAGE_PATH] [ENDPOINT]`

#### 7. `test_http.py`

HTTP test client that validates the NIM `/v1/infer` JSON contract:
1. Checks `/v1/health/live` and `/v1/health/ready`.
2. Sends a `POST /v1/infer` request with a base64 data URL.
3. Validates the full response schema: `data[].index`, `data[].text_detections[].text_prediction`, `data[].text_detections[].bounding_box.points[]`, `usage.images_size_mb`.
4. Prints detected text regions with confidence scores.

Usage: `python test_http.py [IMAGE_PATH] [ENDPOINT]`

---

## Key Technical Decisions

### Why a multi-stage Docker build?

The CUDA C++ extensions (`_nemotron_ocr_cpp.so`) require the full CUDA toolkit (nvcc, cuDNN headers, PyTorch C++ API) to compile. The Triton Server base image does not include these. Conversely, the PyTorch base image does not include Triton Server. A multi-stage build uses each image for what it does best:

| Need | Image |
|------|-------|
| CUDA toolkit, nvcc, PyTorch C++ headers | `nvcr.io/nvidia/pytorch:26.02-py3` (builder) |
| `tritonserver` binary, Python Backend runtime | `nvcr.io/nvidia/tritonserver:26.02-py3` (runtime) |

### Binary compatibility between stages

Both images are from the same NGC 26.02 release cycle:
- CUDA 13.0
- Python 3.12
- Ubuntu 24.04 (Noble)
- glibc 2.39

This means compiled `.so` files and all Python dist-packages from the builder are binary-compatible with the runtime. The entire `/usr/local/lib/python3.12/dist-packages` directory is copied wholesale.

### NVPL (NVIDIA Performance Libraries) on aarch64

On aarch64, PyTorch links against NVPL instead of the usual Intel MKL/OpenBLAS:
- `libnvpl_lapack_lp64_gomp.so`
- `libnvpl_blas_lp64_gomp.so`

These shared objects exist only in the PyTorch NGC image. They must be explicitly copied to the runtime stage and registered with `ldconfig`.

### SM 12.0 architecture targeting

The NVIDIA GB10 GPU in DGX Spark is SM 12.1 (Blackwell). SM 12.0 SASS binary code is forward-compatible with SM 12.1 hardware, so compiling with `-gencode=arch=compute_120,code=sm_120` is sufficient and avoids needing to specify the exact SM 12.1 variant.

The upstream `build-extension.py` only fell back to `sm_75` and `sm_86` — architectures that cannot run on SM 12.x hardware. The fix detects `platform.machine() == "aarch64"` (since the only aarch64 NVIDIA GPU is GB10) and selects SM 12.0.

### The `std::array._Elems` portability fix

The upstream CUDA kernel used `ret._Elems[i]` to access `std::array` elements. `_Elems` is a non-standard internal implementation detail of libstdc++ that was exposed up through GCC 13 but removed in GCC 14 (the version shipped in Ubuntu 24.04). The fix replaces it with standard `operator[]` access, which is valid across all C++ standard library implementations.

### Why nimlib was omitted

The official x86 NIM image uses `nimlib==0.9.16` for:
- Model manifest resolution
- Dependency management
- Health endpoint orchestration
- NIM-specific lifecycle hooks

`nimlib` is an internal NVIDIA package with x86-only binary dependencies and is not available for aarch64. However, nv-ingest does not use any nimlib-specific APIs. It communicates exclusively through the standard Triton gRPC inference protocol (`tritonclient.grpc.InferenceServerClient`). Triton's built-in health endpoints (`/v2/health/ready`, gRPC `ServerReady`) provide all the health-checking nv-ingest needs.

### CUDA Forward Compatibility (`NVIDIA_DISABLE_REQUIRE=1`)

DGX Spark ships with NVIDIA driver 580.x. The NGC 26.02 container images declare a minimum driver requirement for CUDA 13.0, which officially needs driver 590+. Setting `NVIDIA_DISABLE_REQUIRE=1` in docker-compose bypasses the hard driver version check and allows CUDA Forward Compatibility mode to bridge the gap using the compatibility libraries bundled in the container. This works but upgrading to driver 590+ is the proper long-term fix.

---

## Triton Model I/O Contract

The `scene_text_ensemble` model uses tensor names and shapes that exactly match what nv-ingest sends via its `_grpc_infer()` helper. This contract was discovered by reading the [nv-ingest OCR extractor source](https://docs.nvidia.com/nemo/retriever/26.1.1/extraction/api-docs/_modules/nv_ingest_api/internal/extract/image/ocr_extractor.html).

### Tensor Definitions

| Direction | Name | Type | Shape | Content |
|-----------|------|------|-------|---------|
| Input | `INPUT_IMAGE_URLS` | TYPE_STRING (BYTES) | `(-1, 1)` | One base64-encoded image per row |
| Input | `MERGE_LEVELS` | TYPE_STRING (BYTES) | `(-1, 1)` | `"paragraph"`, `"sentence"`, or `"word"` per row |
| Output | `OUTPUT` | TYPE_STRING (BYTES) | `(-1, 3)` | `[json(bboxes), json(texts), json(confs)]` per row |

### Output Format

Each row of the `OUTPUT` tensor contains three JSON-encoded strings:

1. **`bboxes`** — List of quads, each quad is `[[x1,y1], [x2,y2], [x3,y3], [x4,y4]]` with coordinates normalized to `[0, 1]` relative to image dimensions.
2. **`texts`** — List of recognized text strings, one per bounding box.
3. **`confs`** — List of confidence scores (float), one per bounding box.

nv-ingest transposes the `(N, 3)` output to `(3, N)` before parsing. The Python Backend model returns data in `(N, 3)` format which Triton delivers as-is.

### nv-ingest Client Code (for reference)

```python
input_names  = ["INPUT_IMAGE_URLS", "MERGE_LEVELS"]
output_names = ["OUTPUT"]
dtypes       = ["BYTES", "BYTES"]
```

---

## Usage

### Build and run the serving image

```bash
docker compose build nemoretriever-ocr
docker compose up nemoretriever-ocr
```

The container will start Triton Server and the API gateway. Wait for the log line indicating all models are loaded before sending requests.

### Test with gRPC (nv-ingest protocol)

```bash
pip install tritonclient[grpc] numpy
python test_grpc.py ocr-example-input-1.png localhost:8013
```

### Test with HTTP (NIM v1 REST API)

```bash
pip install requests
python test_http.py ocr-example-input-1.png http://localhost:8015
```

### Configure nv-ingest

Point nv-ingest at this container using these environment variables:

```yaml
OCR_GRPC_ENDPOINT: nemoretriever-ocr:8001
OCR_HTTP_ENDPOINT: http://nemoretriever-ocr:8000/v1/infer
OCR_INFER_PROTOCOL: grpc
OCR_MODEL_NAME: scene_text_ensemble
```

### Development / one-shot inference

The original single-stage Dockerfile is preserved as `Dockerfile.dev` for interactive development:

```bash
docker compose run nemotron-ocr-dev
```

This mounts the host workspace into the container and runs the example inference script.

---

## Port Mapping Reference

| Host Port | Container Port | Protocol | Description |
|-----------|---------------|----------|-------------|
| 8012 | 8000 | HTTP | Triton HTTP (v2 / KServe) |
| 8013 | 8001 | gRPC | Triton gRPC (nv-ingest primary) |
| 8014 | 8002 | HTTP | Triton Prometheus metrics |
| 8015 | 8090 | HTTP | NIM v1 REST API gateway (`/v1/infer`) |

---

## Known Limitations and Future Work

### Driver version gap

DGX Spark currently ships driver 580.126.09. The NGC 26.02 images target CUDA 13.0 which officially requires driver 590+. The `NVIDIA_DISABLE_REQUIRE=1` workaround enables CUDA Forward Compatibility mode, which uses compatibility libraries from the container. Upgrading to driver 590+ will eliminate the need for this workaround.

### GPU metrics NVML warnings

Triton logs `Unable to get power limit` and `Unable to get memory usage` warnings on startup. These are cosmetic — the GB10's NVML interface does not expose all power/memory telemetry values that Triton queries. Inference is unaffected.

### Model weight download on first run

The `NemotronOCR` pipeline downloads weights from HuggingFace (`nvidia/nemotron-ocr-v1`) on first initialization if they are not found locally. The Dockerfile bakes in the `regnet_y_8gf` backbone weight, but the main OCR model weights must be pre-populated in `$NEMOTRON_OCR_MODEL_DIR` (mapped to `/opt/nim/checkpoints`). For air-gapped deployments, download the weights once and mount the directory, or set `HF_HUB_OFFLINE=1` after populating the cache.

### No nimlib integration

The serving layer intentionally skips `nimlib` (the internal NVIDIA NIM framework). If future versions of nv-ingest require nimlib-specific APIs beyond the Triton gRPC protocol, this gap would need to be addressed. As of nv-ingest 26.1.1, the Triton protocol is the only interface used.

---

## References

- Official NIM (x86 only): `nvcr.io/nim/nvidia/nemoretriever-ocr-v1:1.2.1`
- Builder base: `nvcr.io/nvidia/pytorch:26.02-py3` (arm64)
- Runtime base: `nvcr.io/nvidia/tritonserver:26.02-py3` (arm64)
- [nv-ingest OCR model interface source](https://docs.nvidia.com/nemo/retriever/26.1.1/extraction/api-docs/_modules/nv_ingest_api/internal/primitives/nim/model_interface/ocr.html)
- [nv-ingest OCR extractor source](https://docs.nvidia.com/nemo/retriever/26.1.1/extraction/api-docs/_modules/nv_ingest_api/internal/extract/image/ocr_extractor.html)
