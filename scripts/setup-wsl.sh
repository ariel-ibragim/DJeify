#!/usr/bin/env bash
# One-time system setup for DJeify development on WSL2 Ubuntu (needs sudo).
# Python itself is managed by uv (no sudo) - see research/pyproject.toml.
set -euo pipefail

echo "==> Removing apt pip/venv (unused: uv manages Python environments now)"
sudo apt-get remove -y python3-pip python3-pip-whl python3-venv python3.14-venv || true

echo "==> Build tools + audio CLI tools"
sudo apt-get update
sudo apt-get install -y build-essential pkg-config rubberband-cli curl ca-certificates

echo "==> Docker Engine"
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
fi
sudo usermod -aG docker "$USER"

echo "==> NVIDIA Container Toolkit (GPU inside containers)"
if ! command -v nvidia-ctk >/dev/null; then
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  sudo apt-get update
  sudo apt-get install -y nvidia-container-toolkit
fi
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

echo
echo "Done. Close and reopen your terminal (docker group), then test with:"
echo "  docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi"
