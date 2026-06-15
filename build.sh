#!/bin/bash
#
# Build molcraft Docker Image
#
# Usage:
#   bash build.sh                    # Build without proxy
#   HTTP_PROXY=... bash build.sh     # Build with proxy from environment
#

# Check if proxy is set
if [ -n "$http_proxy" ] || [ -n "$HTTP_PROXY" ]; then
    PROXY_ARG="--build-arg http_proxy=${http_proxy:-$HTTP_PROXY} --build-arg https_proxy=${https_proxy:-$HTTPS_PROXY}"
    echo "Building with proxy: ${http_proxy:-$HTTP_PROXY}"
else
    PROXY_ARG=""
    echo "Building without proxy"
fi

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_CONTEXT="${SCRIPT_DIR}/.."   # airdd/model/molcraft/ — matches model.py docker_dir/../..
DOCKER_DIR="${SCRIPT_DIR}/docker"

USERNAME=$(id -un)
UID_VAL=$(id -u)
GID_VAL=$(id -g)
HOME_DIR="/home/${USERNAME}/home"
TORCH_HOME="${TORCH_HOME:-${HOME_DIR}/share/torch_home}"
PUBLIC_IMAGE="bfn/bfn4sbdd"
IMAGE_NAME="exp/${USERNAME}_bfn4sbdd"

# Skip if image already exists
if docker images -q "${IMAGE_NAME}" | grep -q .; then
    echo "Docker image ${IMAGE_NAME} already exists, skipping build"
    exit 0
fi

# Ensure SSH key and gitconfig assets exist (required by Dockerfile COPY)
SSH_DIR="${DOCKER_DIR}/asset/ssh"
mkdir -p "${SSH_DIR}"
if [ ! -f "${SSH_DIR}/id_rsa" ] || [ ! -f "${SSH_DIR}/id_rsa.pub" ]; then
    ssh-keygen -t rsa -f "${SSH_DIR}/id_rsa" -q -N "" 2>/dev/null || true
    [ -f "${SSH_DIR}/id_rsa" ] || { touch "${SSH_DIR}/id_rsa" "${SSH_DIR}/id_rsa.pub"; }
    chmod 600 "${SSH_DIR}/id_rsa"
fi
GITCONFIG="${DOCKER_DIR}/asset/gitconfig"
[ -f "${GITCONFIG}" ] || printf '[user]\n\tname = airdd\n\temail = airdd@localhost\n' > "${GITCONFIG}"

# Build
if docker images -q "${PUBLIC_IMAGE}" | grep -q .; then
    echo "Public image ${PUBLIC_IMAGE} found, building private image only..."
    DOCKER_BUILDKIT=1 docker build --target private \
        --build-arg "PUBLIC_IMAGE=${PUBLIC_IMAGE}" \
        --build-arg "TORCH_HOME=${TORCH_HOME}" \
        --build-arg "_USER=${USERNAME}" \
        --build-arg "_HOME=${HOME_DIR}" \
        --build-arg "_UID=${UID_VAL}" \
        --build-arg "_GID=${GID_VAL}" \
        --build-arg "PW=rootpass" \
        ${PROXY_ARG} \
        -f "${DOCKER_DIR}/Dockerfile" \
        -t "${IMAGE_NAME}" \
        "${BUILD_CONTEXT}"
else
    echo "Public image not found, building via make build_private..."
    make -C "${DOCKER_DIR}" build_private
fi

if [ $? -eq 0 ]; then
    echo "✓ Docker image '${IMAGE_NAME}' built successfully"
else
    echo "✗ Failed to build Docker image"
    exit 1
fi