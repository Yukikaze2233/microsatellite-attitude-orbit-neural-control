# =============================================================================
# microsat_ipac 容器镜像定义（双目标构建）
#   - dev（默认轻量仿真/控制/评测目标）：基于官方 MCR Python 3.12 DevContainer 镜像
#     （国内直连稳定、免 Docker Hub 限流），内置科学计算、OSQP 求解器、Gymnasium、
#     Matplotlib 中文字体与 pytest/ruff/mypy，不含重型 PyTorch
#   - gpu（按需可选训练目标）：基于 PyTorch CUDA 运行时镜像，用于本地/服务器 GPU 训练
# =============================================================================

ARG BASE_IMAGE=mcr.microsoft.com/devcontainers/python:3.12-bookworm
ARG GPU_BASE_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

# -----------------------------------------------------------------------------
# Stage 1: dev —— 轻量日常开发、动力学仿真、经典基线、评测与中文出图镜像
# -----------------------------------------------------------------------------
FROM ${BASE_IMAGE} AS dev

ARG UID=1000
ARG GID=1000
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG APT_MIRROR=mirrors.tuna.tsinghua.edu.cn

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    VENV_PATH=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/workspace/src"

# 配置 Debian 国内镜像并安装中文字体（保证 Linux 容器内 Matplotlib 中文论文图零乱码）
RUN set -eux; \
    if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i "s|deb.debian.org|${APT_MIRROR}|g; s|security.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
    elif [ -f /etc/apt/sources.list ]; then \
        sed -i "s|deb.debian.org|${APT_MIRROR}|g; s|security.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list; \
    fi; \
    apt-get update && apt-get install -y --no-install-recommends \
        fontconfig \
        fonts-noto-cjk \
    && fc-cache -fv \
    && rm -rf /var/lib/apt/lists/*

# 创建独立虚拟环境 /opt/venv，避免污染系统 Python 且不受运行时 /workspace 挂载覆盖
RUN python3 -m venv "${VENV_PATH}" \
    && "${VENV_PATH}/bin/pip" install --no-cache-dir --upgrade pip setuptools wheel -i "${PIP_INDEX_URL}"

WORKDIR /workspace

# 先仅复制构建元数据以充分利用 Docker 层缓存
COPY pyproject.toml README.md /workspace/
COPY src/microsat_ipac/__init__.py /workspace/src/microsat_ipac/__init__.py

# 安装核心依赖与 dev 工具组，并写入指向 /workspace/src 的 editable .pth
RUN "${VENV_PATH}/bin/pip" install --no-cache-dir -i "${PIP_INDEX_URL}" \
        "numpy>=2.0" \
        "scipy>=1.14" \
        "pyyaml>=6.0" \
        "matplotlib>=3.9" \
        "osqp>=0.6" \
        "gymnasium>=1.0" \
        "pytest>=8.3" \
        "ruff>=0.8" \
        "mypy>=1.13" \
        "types-PyYAML>=6.0" \
    && "${VENV_PATH}/bin/pip" install --no-cache-dir --no-build-isolation --no-deps -e .

# 对齐宿主机 WSL UID/GID，避免容器写入 /workspace 的文件变成 root 属主
RUN set -eux; \
    existing_group="$(getent group "${GID}" | cut -d: -f1 || true)"; \
    if [ -z "${existing_group}" ]; then \
        groupadd --gid "${GID}" dev; \
    fi; \
    existing_user="$(getent passwd "${UID}" | cut -d: -f1 || true)"; \
    if [ -z "${existing_user}" ]; then \
        useradd --uid "${UID}" --gid "${GID}" --create-home --shell /bin/bash dev; \
        user_home="/home/dev"; \
    else \
        user_home="$(getent passwd "${UID}" | cut -d: -f6)"; \
    fi; \
    mkdir -p /workspace "${user_home}/.config/matplotlib"; \
    chown -R "${UID}:${GID}" /workspace "${VENV_PATH}" "${user_home}/.config"

USER ${UID}:${GID}

CMD ["/bin/bash"]

# -----------------------------------------------------------------------------
# Stage 2: gpu —— 可选 PyTorch CUDA 训练目标（仅在显式 --target gpu 时构建）
# -----------------------------------------------------------------------------
FROM ${GPU_BASE_IMAGE} AS gpu

ARG UID=1000
ARG GID=1000
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    PYTHONPATH="/workspace/src"

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        ca-certificates \
        fontconfig \
        fonts-noto-cjk \
    && fc-cache -fv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY pyproject.toml README.md /workspace/
COPY src/microsat_ipac/__init__.py /workspace/src/microsat_ipac/__init__.py

# 注意：不重装 torch，保留基础镜像原生 CUDA 版 PyTorch
RUN pip install --no-cache-dir -i "${PIP_INDEX_URL}" \
        "numpy>=2.0" \
        "scipy>=1.14" \
        "pyyaml>=6.0" \
        "matplotlib>=3.9" \
        "osqp>=0.6" \
        "gymnasium>=1.0" \
        "pytest>=8.3" \
        "ruff>=0.8" \
        "mypy>=1.13" \
        "types-PyYAML>=6.0" \
    && pip install --no-cache-dir --no-build-isolation --no-deps -e .

RUN set -eux; \
    if ! getent group "${GID}" >/dev/null; then groupadd --gid "${GID}" dev; fi; \
    if ! getent passwd "${UID}" >/dev/null; then useradd --uid "${UID}" --gid "${GID}" --create-home --shell /bin/bash dev; fi; \
    chown -R "${UID}:${GID}" /workspace

USER ${UID}:${GID}

CMD ["/bin/bash"]
