FROM ghcr.io/astral-sh/uv:0.12.22@sha256:f513a91fc62fe7c17567eee97230dd198e43edb8a9fbecca843714a4358fe1bc AS uv
FROM ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb

COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates ffmpeg libatomic1 libegl1 libgl1 libglib2.0-0 libglu1-mesa \
        libgomp1 libsm6 libvulkan1 libx11-xcb1 libxcursor1 libxi6 libxinerama1 \
        libxkbcommon0 libxrandr2 libxt6 libxtst6 \
    && rm -rf /var/lib/apt/lists/*

ARG SIDEFIX_UID=1000
ARG SIDEFIX_GID=1000
RUN if [ "$SIDEFIX_UID" != 0 ]; then \
        getent group "$SIDEFIX_GID" >/dev/null || groupadd --gid "$SIDEFIX_GID" sidefix; \
        useradd --uid "$SIDEFIX_UID" --gid "$SIDEFIX_GID" --no-create-home \
            --home-dir /workspace/sidefix/benchmarks/.runtime/home --shell /bin/bash sidefix; \
    fi
