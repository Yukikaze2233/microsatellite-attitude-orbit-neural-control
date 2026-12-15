# 开发环境与容器使用指南（WSL2 Docker + 云端 GPU）

## 1. 本地推荐环境：WSL2 `Ubuntu-24.04` + Docker 容器

本仓库采用轻量双目标容器化设计（默认 `dev` 目标不含重型 2.5 GB CUDA PyTorch，保证日常仿真、经典基线、测试与中文论文出图秒启）：

- **基础镜像**：`mcr.microsoft.com/devcontainers/python:3.12-bookworm`（自动匹配宿主机 `UID/GID=1000`）
- **内置工具链**：`Python 3.12`、`numpy`、`scipy`、`pyyaml`、`matplotlib`（含 `Noto Sans CJK SC` 中文字体）、`osqp`、`gymnasium`、`pytest`、`ruff`、`mypy`
- **仓库存放位置**：强烈建议放在 WSL2 原生盘（如 `~/projects/microsatellite-attitude-orbit-neural-control`），切勿在 `/mnt/d/` 跨盘目录内高频运行测试或挂载卷。

### 常用命令

```bash
# 构建轻量仿真开发镜像
docker compose build dev

# 后台常驻启动开发容器
docker compose up -d dev

# 进入容器交互终端
docker compose exec dev bash

# 运行全套测试、代码规范与严格类型门禁
docker compose exec -T dev pytest -q
docker compose exec -T dev ruff check microsat_ipac tests
docker compose exec -T dev mypy --strict microsat_ipac
```

## 2. VS Code Dev Container 实时开发与监督

1. 通过 Remote-WSL 在 VS Code 中打开 `~/projects/microsatellite-attitude-orbit-neural-control`；
2. 点击右下角弹窗 **Reopen in Container**（或 `Ctrl+Shift+P` → `Dev Containers: Reopen in Container`）；
3. 容器就绪后默认工作区为 `/workspace`，Python 解释器自动指向 `/opt/venv/bin/python`。

## 3. 云端 Linux GPU 租卡训练（AutoDL / 恒源云等）

`pyproject.toml` 刻意不声明裸 `torch` 依赖，避免覆盖云端已配好的 CUDA 版 PyTorch。租卡时选择 **Python 3.12 + PyTorch CUDA** 官方容器镜像，执行两行命令即可开训：

```bash
git clone https://github.com/Yukikaze2233/microsatellite-attitude-orbit-neural-control.git
cd microsatellite-attitude-orbit-neural-control
pip install --no-deps -e . && pip install numpy scipy pyyaml matplotlib osqp gymnasium
```

如需在自建 Linux GPU 服务器使用容器训练，可启用 `compose.yaml` 中预留的 `gpu` profile：

```bash
docker compose --profile gpu build gpu
docker compose --profile gpu run --rm gpu bash
```
