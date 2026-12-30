# syntax=docker/dockerfile:1.7
#
# OctoLong ms-swift training image.
#
# Self-contained CUDA + ms-swift image for multi-node SFT with the
# iNeil77/ms-swift fork (branch v4.6.2-multiturn-sft) which adds the
# `octolong` template + agent_template that produce byte-equivalent output to
# Qwen3's HF chat_template.
#
# Pinned stack (every version below is a build ARG):
#   NGC CUDA 13.5.1 + cuDNN (devel, Ubuntu 24.04), Python 3.12 (venv at
#   /opt/venv), torch 2.16.0+cu135, torchvision 0.29.2, torchaudio 2.11.1,
#   transformers 5.26.0, datasets 4.8.4, accelerate 1.16.0, peft 0.22.0,
#   trl 0.29.1, deepspeed 0.20.4 (CPU ops prebuilt), flash-attn 2.8.3.post2,
#   liger-kernel 0.8.7, xformers 0.0.36, vllm 0.36.0, lmdeploy 0.18.0,
#   flash-linear-attention 0.6.2 + causal-conv1d 1.7.0 + mamba-ssm
#   2.3.2.post1 + tilelang for hybrid linear-attention models.
#
# Three places where "latest" needed a decision:
#   * transformers 5.26.0 is the newest release ms-swift 4.6.2 admits
#     (`transformers<5.27.0`).
#   * transformers>=5.25 requires huggingface-hub>=2.4, while every datasets
#     release ms-swift 4.6.2 admits (`datasets<4.8.5`) *and* that ships
#     `datasets.features.Json` (which swift imports) declares
#     huggingface-hub<2.0. Left alone, pip "resolves" this by downgrading
#     datasets to 4.1.1, which then breaks swift's tokenization map. Step 10
#     therefore force-installs datasets with --no-deps and asserts the import.
#   * vllm 0.36.0 officially pins torch==2.14.0. It is installed here against
#     torch 2.16.0 (import + chat generation smoke-tested). To get vLLM's
#     supported pairing instead:
#       --build-arg TORCH_VERSION=2.14.0 --build-arg TORCH_CUDA=cu132 \
#       --build-arg CUDA_IMAGE=nvcr.io/nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04
#
# Build (BuildKit-enabled, with apt + pip + ccache mounts that DON'T bloat
# the final image). The Dockerfile references no local files in the build
# context, so any non-empty directory works as the context.
#
#   cd /path/to/ms-swift
#   docker buildx build --progress=plain \
#       -t ineil77/ms-swift:v4.6.2-fixedstate \
#       --load \
#       -f docker/Dockerfile docker/
#
# Docker caches the clone in step 10 by its command text, not by what the
# branch points at. After new commits on SWIFT_REF, rebuild with
# --build-arg SWIFT_REVISION=$(git rev-parse HEAD) to pick them up; the build
# then also checks that the image holds exactly that commit.
#
# Smoke test:
#   docker run --gpus all --rm -it ineil77/ms-swift:v4.6.2-fixedstate \
#       python -c "import swift; from swift.template.register import TEMPLATE_MAPPING; \
#                  from swift.agent_template import agent_template_map; \
#                  print('octolong template registered:', 'octolong' in TEMPLATE_MAPPING); \
#                  print('octolong agent_template registered:', 'octolong' in agent_template_map)"
#
# Notes on size and rebuild speed:
#   * The cudnn-devel base image is required because Triton (used by
#     liger-kernel, flash-linear-attention, tilelang) JIT-compiles to PTX at
#     runtime and needs ptxas from the CUDA toolkit. A multi-stage
#     runtime-only final layer would break this.
#   * Keep the base image's CUDA release in step with TORCH_CUDA. The image
#     puts the toolkit's lib64 on LD_LIBRARY_PATH; a toolkit that differs from
#     the CUDA runtime bundled in the torch wheel can make cuDNN fail to load
#     its sub-libraries (seen as CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED in
#     scaled_dot_product_attention).
#   * Each compile-heavy step (deepspeed, flash-attn, causal-conv1d,
#     mamba-ssm) ends with an explicit cleanup that removes /tmp build
#     trees, ccache by-products, and any pip-cached wheels. ccache itself
#     uses a BuildKit cache mount so it persists across rebuilds without
#     bloating the published image.
#   * BuildKit cache mounts (--mount=type=cache) keep apt and pip download
#     caches between builds for the same daemon, but those caches do NOT
#     end up in any image layer.

ARG CUDA_IMAGE=nvcr.io/nvidia/cuda:13.5.1-cudnn-devel-ubuntu24.04
FROM ${CUDA_IMAGE}

# ---------------------------------------------------------------------------
# Global env. PIP_NO_CACHE_DIR=1 prevents pip from leaving a per-user wheel
# cache in /root/.cache/pip — that cache would otherwise be persisted in
# every layer that runs pip.
# ---------------------------------------------------------------------------
ARG DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

# ---------------------------------------------------------------------------
# Build-time CUDA + arch + ccache configuration. ccache is wired at the apt
# layer below; setting CC/CXX up front lets every subsequent compile pick it
# up automatically.
# ---------------------------------------------------------------------------
# MAX_JOBS is the number of parallel compile jobs of every source build below (deepspeed, flash-attn,
# causal-conv1d, mamba-ssm). Set it to the build machine's core count: --build-arg MAX_JOBS=$(nproc).
ARG MAX_JOBS=160
ENV CUDA_HOME=/usr/local/cuda \
    PATH=/usr/lib/ccache:/usr/local/cuda/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/extras/CUPTI/lib64:$LD_LIBRARY_PATH \
    TORCH_CUDA_ARCH_LIST="8.0 8.6 8.9 9.0 10.0 10.3+PTX" \
    MAX_JOBS=${MAX_JOBS} \
    NVCC_THREADS=8 \
    CCACHE_DIR=/root/.ccache \
    CCACHE_MAXSIZE=20G
# ccache is wired via the /usr/lib/ccache/{cc,c++,gcc,g++} shim symlinks (first
# entry on PATH). nvcc's -ccbin needs a single-binary path, so we deliberately
# leave CC/CXX unset; the shims are picked up automatically when torch's
# cpp_extension shells out to the host compiler.

# ---------------------------------------------------------------------------
# Stack versions. Override any of them with --build-arg.
# ---------------------------------------------------------------------------
ARG TORCH_VERSION=2.16.0
ARG TORCH_CUDA=cu135
ARG TORCHVISION_VERSION=0.29.2
ARG TORCHAUDIO_VERSION=2.11.1
ARG TRANSFORMERS_VERSION=5.26.0
ARG DATASETS_VERSION=4.8.4
ARG ACCELERATE_VERSION=1.16.0
ARG PEFT_VERSION=0.22.0
ARG TRL_VERSION=0.29.1
ARG DEEPSPEED_VERSION=0.20.4
ARG FLASH_ATTN_VERSION=2.8.3.post2
ARG XFORMERS_VERSION=0.0.36
ARG VLLM_VERSION=0.36.0
ARG LMDEPLOY_VERSION=0.18.0

# ---------------------------------------------------------------------------
# 1. System packages + Python 3.12. Ubuntu 24.04 ships Python 3.12, so no
# PPA is needed; its system interpreter is "externally managed" (PEP 668),
# so everything is installed into a venv at /opt/venv that leads PATH. Uses
# BuildKit apt cache mounts so apt-get's archive doesn't end up in the final
# layer.
# ---------------------------------------------------------------------------
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates curl wget git git-lfs gnupg \
        build-essential ninja-build cmake pkg-config ccache \
        libssl-dev zlib1g-dev libbz2-dev libreadline-dev libsqlite3-dev \
        libffi-dev liblzma-dev libxml2-dev libxslt1-dev \
        libsndfile1 libsox-dev ffmpeg \
        libopenmpi-dev openmpi-bin \
        libaio-dev libzstd-dev zstd \
        iproute2 iputils-ping net-tools rsync openssh-client \
        vim less htop tini \
        python3.12 python3.12-dev python3.12-venv && \
    python3.12 -m venv /opt/venv && \
    git lfs install && \
    rm -rf /var/log/* /usr/share/doc /usr/share/man /var/tmp/*

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

# ---------------------------------------------------------------------------
# 2. PyTorch + audio/vision.
# torch comes from the PyTorch index for TORCH_CUDA; torchvision / torchaudio
# are published as CUDA-agnostic wheels on PyPI for these releases.
#
# The constraints file keeps every later `pip install` (including the
# --no-deps escapes below) from silently swapping the core stack.
# Uses a BuildKit pip cache mount so subsequent builds reuse the wheel
# downloads. The cache lives outside the image.
# ---------------------------------------------------------------------------
RUN mkdir -p /etc/pip && \
    printf '%s\n' \
        "torch==${TORCH_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}" \
        "torchaudio==${TORCHAUDIO_VERSION}" \
        "transformers==${TRANSFORMERS_VERSION}" \
        "accelerate==${ACCELERATE_VERSION}" \
        "peft==${PEFT_VERSION}" \
        "trl==${TRL_VERSION}" \
        > /etc/pip/constraints.txt
ENV PIP_CONSTRAINT=/etc/pip/constraints.txt

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade pip wheel packaging "setuptools>=78.1.1,<81" && \
    python -m pip install \
        --extra-index-url https://download.pytorch.org/whl/${TORCH_CUDA} \
        "torch==${TORCH_VERSION}+${TORCH_CUDA}" \
        "torchvision==${TORCHVISION_VERSION}" "torchaudio==${TORCHAUDIO_VERSION}"

# ---------------------------------------------------------------------------
# 3. Core ML dependency stack (versions aligned with ms-swift 4.6.x).
# datasets is deliberately left to the resolver here and pinned in step 10;
# see the header for why.
# ---------------------------------------------------------------------------
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install \
        "transformers==${TRANSFORMERS_VERSION}" \
        "accelerate==${ACCELERATE_VERSION}" \
        "peft==${PEFT_VERSION}" \
        "trl==${TRL_VERSION}" \
        "datasets>=4.0,<4.8.5" \
        "safetensors>=0.8" \
        "modelscope>=1.34" "modelscope-hub>=0.7.3" \
        awscli pynvml py-cpuinfo deepspeed-kernels \
        tiktoken sentencepiece einops rouge nltk tqdm matplotlib \
        "PyYAML>=5.4" json_repair addict attrdict binpacking dacite \
        charset_normalizer cpm_kernels importlib_metadata simplejson sortedcontainers \
        transformers_stream_generator zstandard \
        fastapi "gradio<6.0" "uvicorn[standard]" openai oss2 \
        tensorboard wandb swanlab \
        scipy scikit-learn pandas pillow soundfile librosa \
        qwen_vl_utils qwen_omni_utils \
        icecream py-spy nvitop pre-commit \
        math_verify \
        liger-kernel \
        "ray[default]>=2.10"

# ---------------------------------------------------------------------------
# 4. DeepSpeed with CPU ops prebuilt (CCL/sparse/stochastic disabled).
# Source build inside /tmp; cleanup at end strips ~250 MB of intermediate
# objects.
# ---------------------------------------------------------------------------
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,target=/root/.ccache \
    DS_BUILD_OPS=1 \
    DS_BUILD_CCL_COMM=0 \
    DS_BUILD_SPARSE_ATTN=0 \
    DS_BUILD_STOCHASTIC_TRANSFORMER=0 \
    DS_BUILD_EVOFORMER_ATTN=0 \
    pip install --no-build-isolation \
        "deepspeed==${DEEPSPEED_VERSION}" \
        --config-settings "--global-option=build_ext" \
        --config-settings "--global-option=-j${MAX_JOBS}" && \
    rm -rf /tmp/* /var/tmp/* /root/.cache/torch_extensions

# ---------------------------------------------------------------------------
# 5. xformers (pure-Python wheel since 0.0.35; no-deps keeps pip from
# touching torch).
# ---------------------------------------------------------------------------
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --no-deps "xformers==${XFORMERS_VERSION}"

# ---------------------------------------------------------------------------
# 6. flash-attn (sdist-only on PyPI; compiles ~10 min, with ccache hit on
# rebuild).
#
# The 2.8.3.post2 sdist still compiles with -std=c++17, but torch>=2.16
# headers need C++20 (std::strong_ordering in c10/util/intrusive_ptr.h), so a
# plain `pip install flash-attn` fails. flash-attention's main branch already
# builds with -std=c++20; apply the same flag to the released sdist. The flag
# is harmless for older torch. FLASH_ATTENTION_FORCE_BUILD skips the lookup
# for a prebuilt wheel, which does not exist for this torch/CUDA pair.
# ---------------------------------------------------------------------------
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,target=/root/.ccache \
    mkdir -p /tmp/flash-attn && cd /tmp/flash-attn && \
    python -m pip download --no-deps --no-build-isolation --no-binary flash-attn \
        "flash-attn==${FLASH_ATTN_VERSION}" && \
    tar -xzf flash_attn-*.tar.gz --strip-components=1 && \
    sed -i 's/-std=c++17/-std=c++20/g' setup.py && \
    FLASH_ATTENTION_FORCE_BUILD=TRUE python -m pip install --no-build-isolation --no-deps . && \
    cd / && rm -rf /tmp/* /var/tmp/*

# ---------------------------------------------------------------------------
# 7. Hybrid linear-attention kernels.
#
# Required by:
#   * Qwen3.5 / Qwen3.5-MoE  -- ms-swift's swift/model/models/qwen.py needs
#                              fla.ops.gated_delta_rule.chunk_gated_delta_rule
#                              and fla's causal_conv1d for packing and for
#                              --sequence_parallel_size > 1; the torch
#                              fallback ignores packed-sequence boundaries.
#                              fla>=0.6 moved causal_conv1d to
#                              fla.modules.causal_conv1d; the fork carries
#                              upstream's import fix (#10728) for that.
#   * Mamba family            -- swift/model/models/mamba.py error string
#                              "Remember installing causal-conv1d>=1.2.0
#                               and mamba-ssm".
#
# tilelang accelerates a subset of fla's ops on Hopper/Blackwell when
# present; fla detects it at runtime. Its version is settled in step 8,
# where vllm pins it.
#
# mamba-ssm pins tilelang==0.1.8 and apache-tvm-ffi<=0.1.9, which clash with
# the versions vllm pins, so it is installed with --no-deps; everything it
# imports (torch, triton, transformers, causal-conv1d, quack-kernels) is
# provided by the surrounding steps.
#
# mamba-ssm's sdist also hard-codes -std=c++17, which torch>=2.16 rejects
# ("C++20 or later compatible compiler is required to use ATen"), so it gets
# the same one-flag patch as flash-attn in step 6.
#
# Install order:
#   1. causal-conv1d FIRST (downstream packages need it during build).
#   2. flash-linear-attention (pulls fla-core) and mamba-ssm.
# ---------------------------------------------------------------------------
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,target=/root/.ccache \
    python -m pip install --no-build-isolation \
        "causal-conv1d>=1.7.0" && \
    python -m pip install \
        "flash-linear-attention[conv1d]>=0.6.2" && \
    mkdir -p /tmp/mamba-ssm && cd /tmp/mamba-ssm && \
    python -m pip download --no-deps --no-build-isolation --no-binary mamba-ssm mamba-ssm && \
    tar -xzf mamba_ssm-*.tar.gz --strip-components=1 && \
    sed -i 's/-std=c++17/-std=c++20/g' setup.py && \
    python -m pip install --no-build-isolation --no-deps . && \
    cd / && rm -rf /tmp/* /var/tmp/* /root/.cache/torch_extensions

# ---------------------------------------------------------------------------
# 8. vllm + lmdeploy.
#
# vllm pins exact torch / torchvision / torchaudio versions (and, through
# them, CUDA wheels) that differ from this image's. Instead of maintaining a
# hand-copied list of its other runtime dependencies, read them from the
# wheel's own metadata, drop the torch family, install the rest under the
# constraints file, and then install vllm itself with --no-deps. This keeps
# the list correct for whatever VLLM_VERSION is selected.
#
# lmdeploy still caps torch<=2.12.1 and peft<=0.14.0, so it is installed with
# --no-deps as well, followed by the few runtime deps not already present.
# lmdeploy probes those capped packages lazily, so the LLM inference paths
# used here are unaffected.
# ---------------------------------------------------------------------------
COPY <<'PY' /usr/local/share/vllm_runtime_requirements.py
"""Write the runtime requirements of a downloaded vllm wheel, minus the torch family."""
import glob
import re
import sys
import zipfile

from packaging.requirements import Requirement

wheel_dir, out_path = sys.argv[1:3]
wheel = glob.glob(f'{wheel_dir}/vllm-*.whl')[0]
with zipfile.ZipFile(wheel) as zf:
    metadata = next(n for n in zf.namelist() if n.endswith('.dist-info/METADATA'))
    lines = zf.read(metadata).decode().splitlines()

skip = {'torch', 'torchvision', 'torchaudio'}
requirements = []
for line in lines:
    if not line.startswith('Requires-Dist:'):
        continue
    req = Requirement(line.split(':', 1)[1].strip())
    if req.marker is not None and not req.marker.evaluate({'extra': ''}):
        continue
    if re.sub(r'[-_.]+', '-', req.name).lower() in skip:
        continue
    extras = '[' + ','.join(sorted(req.extras)) + ']' if req.extras else ''
    requirements.append(f'{req.name}{extras}{req.specifier}')

with open(out_path, 'w') as f:
    f.write('\n'.join(requirements) + '\n')
print(f'vllm runtime requirements ({len(requirements)}):', *requirements, sep='\n  ')
PY

RUN --mount=type=cache,target=/root/.cache/pip \
    mkdir -p /tmp/vllm && \
    python -m pip download --no-deps -d /tmp/vllm "vllm==${VLLM_VERSION}" && \
    python /usr/local/share/vllm_runtime_requirements.py /tmp/vllm /tmp/vllm/requirements.txt && \
    python -m pip install -r /tmp/vllm/requirements.txt && \
    python -m pip install --no-deps /tmp/vllm/vllm-*.whl && \
    python -m pip install --no-deps "lmdeploy==${LMDEPLOY_VERSION}" && \
    python -m pip install fire mmengine-lite shortuuid && \
    rm -rf /tmp/* /var/tmp/*

# ---------------------------------------------------------------------------
# 9. Multimodal preprocessor + media-codec stack.
#
# Required by ms-swift template paths in swift/template/templates/*.py
# and swift/template/vision_utils.py. None compile CUDA; all PyPI-only:
#
#   * qwen-vl-utils, qwen-omni-utils  -- already installed in step 3.
#   * keye-vl-utils                    -- Kuai Keye-VL preprocessing.
#   * minicpmo                         -- MiniCPM-O multimodal helper.
#   * openai-whisper                   -- Llama3.1-Omni audio frontend
#                                          (import name: 'whisper').
#   * qwen-asr                         -- Qwen3-ASR audio frontend.
#   * decord, av (PyAV)                -- video readers used by
#                                          template/vision_utils.py.
#   * moviepy                          -- legacy video reader fallback.
#   * audioread                        -- librosa fallback decoder.
#
# NOT installed (vendor-only on GitHub or in checkpoint dirs; PyPI names
# squatted): llava, mplug-owl2, valley-eagle, deepseek-vl/vl2, janus,
# emu3, omni-speech. Layer those in a per-model derived Dockerfile.
# ---------------------------------------------------------------------------
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install \
        keye-vl-utils \
        minicpmo \
        openai-whisper \
        decord \
        av \
        moviepy \
        audioread \
        nagisa soynlp sox flask pytz && \
    # qwen-asr pins transformers==4.57.6 and accelerate==1.12.0, which would
    # fight the constraints file. Install with --no-deps; its other runtime
    # deps (nagisa, soynlp, sox, flask, pytz) are pulled above without the
    # strict pins, and gradio/librosa/soundfile/qwen-omni-utils are already
    # present from earlier steps.
    python -m pip install --no-deps qwen-asr

# ---------------------------------------------------------------------------
# 9b. Test tooling and the keys_values reference.
#
# The branch's tests (tests/kv_evict) run inside this image: `python -m pytest
# tests/kv_evict`. Its test tooling is requirements/tests.txt.
#
# The fixed-state code (swift/kv_evict) ports the eviction policies of
# awslabs/keys_values, and part of its tests compare against files written by
# keys_values itself. keys_values needs LitGPT and its own torch pin, so it
# gets a separate venv, /opt/kv-venv, next to a checkout at the commit the
# port was made from. Nothing in ms-swift imports it. To produce the reference
# files and run the comparison:
#   env LD_LIBRARY_PATH= CUDA_VISIBLE_DEVICES= /opt/kv-venv/bin/python \
#       tests/kv_evict/golden/make_keys_values_golden.py /tmp/golden
#   KV_EVICT_GOLDEN_DIR=/tmp/golden python -m pytest tests/kv_evict
# (LD_LIBRARY_PATH is cleared because the image's CUDA toolkit libraries do
# not match the CUDA runtime bundled with that torch. The image-wide
# PIP_CONSTRAINT pins the main stack and is unset for this venv.)
# Build with --build-arg KEYS_VALUES_REF= to leave the reference out (~7 GB).
# ---------------------------------------------------------------------------
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install pytest expecttest flake8 "isort>=4.3.21" "yapf==0.30.0"

ARG KEYS_VALUES_REPO=https://github.com/awslabs/keys_values.git
ARG KEYS_VALUES_REF=51bb41b16d09b8d5800d907094b9b2aa0793f27d
RUN --mount=type=cache,target=/root/.cache/pip \
    if [ -n "${KEYS_VALUES_REF}" ]; then \
        unset PIP_CONSTRAINT && \
        python -m venv /opt/kv-venv && \
        /opt/kv-venv/bin/python -m pip install --upgrade pip && \
        /opt/kv-venv/bin/python -m pip install torch==2.10.0 torchmetrics==1.8.2 torchvision==0.25.0 && \
        echo "torch==2.10.0" > /tmp/kv-constraints.txt && \
        /opt/kv-venv/bin/python -m pip install -c /tmp/kv-constraints.txt "litgpt[all,test,extra]" pytest && \
        git init /opt/keys_values && cd /opt/keys_values && \
        git remote add origin ${KEYS_VALUES_REPO} && \
        git fetch --depth 1 origin ${KEYS_VALUES_REF} && git checkout FETCH_HEAD && \
        /opt/kv-venv/bin/python -m pip install -c /tmp/kv-constraints.txt -e . && \
        env LD_LIBRARY_PATH= /opt/kv-venv/bin/python -c "import torch, litgpt, keys_values; print('keys_values reference ready, torch', torch.__version__)" && \
        rm -f /tmp/kv-constraints.txt; \
    else \
        echo "keys_values reference not installed (KEYS_VALUES_REF is empty)"; \
    fi

# ---------------------------------------------------------------------------
# 10. ms-swift fork at the multiturn-sft branch.
# Installed in editable mode so users can patch swift/template/* at runtime
# (e.g. by mounting a different branch of the fork over /opt/ms-swift).
#
# swift is installed with --no-deps (its dependencies are already present)
# so pip does not re-resolve datasets, and datasets is then forced to
# DATASETS_VERSION with --no-deps. See the header: the resolver otherwise
# settles on datasets 4.1.1, which lacks datasets.features.Json.
# ---------------------------------------------------------------------------
ARG SWIFT_REPO=https://github.com/iNeil77/ms-swift.git
# SWIFT_REF accepts a branch name, tag, or full commit SHA. The clone uses a
# detect-and-fetch pattern: try a shallow branch/tag clone first, fall back to
# fetching a specific revision (works for arbitrary commit SHAs).
ARG SWIFT_REF=v4.6.2-fixedstate
# SWIFT_ORIGIN (optional) is the remote URL recorded in the image's checkout
# when the build clones from somewhere else, e.g. a mirror or a local
# `git daemon` serving a branch that is not pushed yet:
#   git daemon --listen=127.0.0.1 --base-path=$(dirname $PWD) --export-all $PWD &
#   docker buildx build --network=host \
#       --build-arg SWIFT_REPO=git://127.0.0.1:9418/ms-swift \
#       --build-arg SWIFT_ORIGIN=https://github.com/iNeil77/ms-swift.git ...
# --network=host is part of the cache key of every RUN step, so adding it to a build rebuilds all layers.
# To reuse the layers of an earlier build without it, serve the checkout on the Docker bridge instead:
#   git daemon --listen=172.17.0.1 --base-path=$(dirname $PWD) --export-all $PWD &
#   docker buildx build --build-arg SWIFT_REPO=git://172.17.0.1:9418/ms-swift ...
ARG SWIFT_ORIGIN=
# Docker caches this step by its text and build args, not by what SWIFT_REF points at. After new
# commits on the branch, pass --build-arg SWIFT_REVISION=$(git rev-parse HEAD): the changed value
# reruns the step, and the build fails unless the checkout is exactly that commit.
ARG SWIFT_REVISION=
RUN --mount=type=cache,target=/root/.cache/pip \
    echo "ms-swift revision requested: ${SWIFT_REVISION:-<whatever ${SWIFT_REF} points at>}" && \
    if git clone --depth 1 --branch ${SWIFT_REF} ${SWIFT_REPO} /opt/ms-swift 2>/dev/null; then \
        echo "Cloned ${SWIFT_REF} as branch/tag"; \
    else \
        echo "Falling back to fetch-by-revision for ${SWIFT_REF}"; \
        rm -rf /opt/ms-swift && \
        git init /opt/ms-swift && \
        cd /opt/ms-swift && \
        git remote add origin ${SWIFT_REPO} && \
        git fetch --depth 1 origin ${SWIFT_REF} && \
        git checkout FETCH_HEAD; \
    fi && \
    cd /opt/ms-swift && \
    if [ -n "${SWIFT_REVISION}" ] && [ "$(git rev-parse HEAD)" != "${SWIFT_REVISION}" ]; then \
        echo "Expected ms-swift at ${SWIFT_REVISION}, got $(git rev-parse HEAD)" >&2; exit 1; \
    fi && \
    if [ -n "${SWIFT_ORIGIN}" ]; then git remote set-url origin "${SWIFT_ORIGIN}"; fi && \
    python -m pip install --no-deps -e . && \
    python -m pip install --no-deps "datasets==${DATASETS_VERSION}" && \
    python -c "from datasets.features import Json, List; \
               from swift.template.register import TEMPLATE_MAPPING; \
               from swift.agent_template import agent_template_map; \
               from swift.model.register import MODEL_MAPPING; \
               assert 'octolong' in TEMPLATE_MAPPING, 'octolong template not registered'; \
               assert 'octolong' in agent_template_map, 'octolong agent_template not registered'; \
               assert 'qwen3_5_text' in MODEL_MAPPING, 'qwen3_5_text model_type not registered'; \
               print('octolong template + agent_template + qwen3_5_text registered OK')" && \
    python -c "import importlib.util as u; \
               print('swift.kv_evict (fixed-state training):', 'present' if u.find_spec('swift.kv_evict') else 'not in this checkout')"

# ---------------------------------------------------------------------------
# 11. Final cleanup pass.
# Strip *.pyc bytecode-cache files (they're rebuilt on first run anyway),
# discard pip's per-user wheel cache (PIP_NO_CACHE_DIR should already
# prevent it but belt-and-suspenders), wipe /tmp and /var/tmp, and remove
# any stray torch JIT extension caches that source builds may have left.
# ---------------------------------------------------------------------------
RUN find /opt/venv/lib/python3.12 -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true ; \
    find /opt/venv/lib/python3.12 -name "*.pyc" -delete 2>/dev/null || true ; \
    rm -rf \
        /root/.cache/pip \
        /root/.cache/torch_extensions \
        /tmp/* /var/tmp/* \
        /usr/share/doc /usr/share/man /usr/share/locale \
        /var/log/*

# ---------------------------------------------------------------------------
# 12. Sensible runtime defaults.
# ---------------------------------------------------------------------------
ENV TOKENIZERS_PARALLELISM=false \
    NCCL_NVLS_ENABLE=0 \
    NCCL_P2P_LEVEL=NVL \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HOME=/root/.cache/huggingface \
    HUGGINGFACE_HUB_CACHE=/root/.cache/huggingface/hub \
    TRANSFORMERS_CACHE=/root/.cache/huggingface/hub \
    PYTHONPATH=/opt/ms-swift

WORKDIR /opt/ms-swift

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/bin/bash"]
