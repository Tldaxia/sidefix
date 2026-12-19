#!/usr/bin/env bash
set -euo pipefail

benchmark_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=$(dirname -- "$benchmark_dir")
container_dir=/workspace/sidefix/benchmarks
runtime_dir="$container_dir/.runtime"
venv="$runtime_dir/isaac"
image=sidefix-isaac:sim5.0-lab2.2

if (($# == 0)); then
    echo 'Usage: isaac.sh setup | isaac.sh COMMAND [ARG ...]' >&2
    exit 2
fi

mkdir -p "$benchmark_dir/.runtime/home"
run=(docker run --rm --init --user "$(id -u):$(id -g)"
    --mount "type=bind,source=$workspace,target=/workspace/sidefix"
    --env "HOME=$runtime_dir/home")

if [[ -n ${SIDEFIX_BATCH_DIR:-} ]]; then
    batch=$SIDEFIX_BATCH_DIR
    omni=$venv/lib/python3.11/site-packages/omni
    run+=(--log-driver=none --ulimit core=0 --read-only
        --mount "type=bind,source=$batch/results,target=/results"
        --mount "type=bind,source=$batch/runtime/home,target=$runtime_dir/home"
        --mount "type=bind,source=$batch/runtime/xdg,target=$runtime_dir/xdg"
        --mount "type=bind,source=$batch/runtime/tmp,target=/tmp")
    for sub in cache data logs; do
        run+=(--mount "type=bind,source=$batch/runtime/$sub,target=$omni/$sub")
    done
fi

if [[ ${SIDEFIX_LOCAL_POLICY:-0} == 1 ]]; then
    run+=(--network host)
fi

if [[ -n ${SIDEFIX_RPENT_ROOT:-} ]]; then
    run+=(--network host
        --tmpfs /tmp/ray:rw,size=2g,mode=1777
        --mount "type=bind,source=$workspace,target=$workspace"
        --mount "type=bind,source=$SIDEFIX_RPENT_ROOT,target=$SIDEFIX_RPENT_ROOT,readonly"
        --mount "type=bind,source=$benchmark_dir/rpent/ish_n11_task.py,target=$container_dir/RoboLab/robolab/tasks/benchmark/ish_n11_rpent_task.py,readonly")
fi

if [[ $1 == setup ]]; then
    docker build --tag "$image" --build-arg "SIDEFIX_UID=$(id -u)" \
        --build-arg "SIDEFIX_GID=$(id -g)" "$benchmark_dir"
    exec "${run[@]}" --workdir "$container_dir/RoboLab" \
        --env "UV_PROJECT_ENVIRONMENT=$venv" --env "UV_CACHE_DIR=$runtime_dir/uv-cache" \
        --env UV_HTTP_TIMEOUT=120 --env UV_HTTP_RETRIES=4 "$image" \
        bash -ec 'uv sync --locked --managed-python --python 3.11.17 --extra isaac50 --extra test
                  uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --no-deps -e ../SafeStage'
fi

gpu=${SIDEFIX_GPU:-0}
if [[ $(docker info --format '{{range $name, $runtime := .Runtimes}}{{if eq $name "nvidia"}}yes{{end}}{{end}}') == yes ]]; then
    run+=(--gpus "device=$gpu" --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display)
else
    # Use the selected GPU and the host driver libraries on this shared machine.
    pci_address=$(nvidia-smi -i "$gpu" --query-gpu=pci.bus_id --format=csv,noheader)
    pci_address=${pci_address,,}
    pci_address=${pci_address: -12}
    minor=$(awk '/^Device Minor:/ {print $NF}' "/proc/driver/nvidia/gpus/$pci_address/information")
    if [[ ! $minor =~ ^[0-9]+$ ]]; then
        echo "Cannot identify the NVIDIA device for GPU $gpu ($pci_address)" >&2
        exit 1
    fi
    run+=(--device /dev/nvidiactl --device /dev/nvidia-uvm --device "/dev/nvidia$minor")
    for node in /dev/nvidia-modeset /dev/nvidia-uvm-tools; do
        if [[ -c $node ]]; then
            run+=(--device "$node")
        fi
    done
    for node in "/dev/dri/by-path/pci-$pci_address-card" "/dev/dri/by-path/pci-$pci_address-render"; do
        if [[ -c $node ]]; then
            device=$(readlink -f -- "$node")
            run+=(--device "$device" --group-add "$(stat -c %g "$device")")
        fi
    done
    for library in /usr/lib/x86_64-linux-gnu/lib{cuda,nvidia-ml}.so \
        /usr/lib/x86_64-linux-gnu/lib{cuda,GLX_nvidia,EGL_nvidia,nvidia-*,nvcuvid,nvoptix}.so.*; do
        if [[ -f $library ]]; then
            run+=(--mount "type=bind,source=$(readlink -f -- "$library"),target=/usr/local/nvidia/lib64/${library##*/},readonly")
        fi
    done
    for config in /usr/share/vulkan/icd.d/nvidia_icd.json /usr/share/glvnd/egl_vendor.d/10_nvidia.json; do
        run+=(--mount "type=bind,source=$config,target=$config,readonly")
    done
    run+=(--mount "type=bind,source=$(command -v nvidia-smi),target=/usr/bin/nvidia-smi,readonly" \
        --env LD_LIBRARY_PATH=/usr/local/nvidia/lib64 \
        --env VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json)
fi

terminal=(-i)
if [[ -t 0 && -t 1 ]]; then
    terminal+=(-t)
fi
install -d -m 700 "$benchmark_dir/.runtime/xdg"
exec "${run[@]}" "${terminal[@]}" --shm-size=1g --workdir /workspace/sidefix \
    --env "XDG_RUNTIME_DIR=$runtime_dir/xdg" --env OMNI_KIT_ACCEPT_EULA=Y \
    --env "PATH=$venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    "$image" "$@"
