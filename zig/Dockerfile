ARG ROCM_BUILDER_IMAGE=ghcr.io/blivioniag/hix2-ci:rocm10.2.0-zig0.17.1
ARG ZIG_VERSION=0.17.1
ARG ROCM_PATH=/opt/rocm
ARG GPU_ARCH=both

# -----------------------------------------------------------------------------
# Stage 1: Full offline HIP->HSACO + eBPF + static musl Zig compiler stage
# ROCm toolchain exists ONLY in this builder stage and never ships at runtime.
# -----------------------------------------------------------------------------
FROM ${ROCM_BUILDER_IMAGE} AS builder

ARG ZIG_VERSION
ARG ROCM_PATH
ARG GPU_ARCH

RUN if ! command -v zig >/dev/null 2>&1 || ! command -v /usr/bin/clang >/dev/null 2>&1; then \
      apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        clang \
        curl \
        libbpf-dev \
        linux-libc-dev \
        python3 \
        xz-utils \
      && rm -rf /var/lib/apt/lists/* \
      && curl -fsSL "https://ziglang.org/download/${ZIG_VERSION}/zig-x86_64-linux-${ZIG_VERSION}.tar.xz" \
         | tar -xJ -C /usr/local \
      && ln -sf "/usr/local/zig-x86_64-linux-${ZIG_VERSION}/zig" /usr/local/bin/zig; \
    fi

WORKDIR /src
COPY . .

RUN zig build test --summary all \
 && zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-musl -Dcpu=x86_64_v3 \
      -Dgpu-arch="${GPU_ARCH}" \
      -Drocm-path="${ROCM_PATH}" \
      -Dllvm-bin="${ROCM_PATH}/llvm/bin" \
      -Dbpf-clang=/usr/bin/clang \
 && mkdir -p /opt/hix2/bin /opt/hix2/hsaco /opt/hix2/ebpf \
 && cp zig-out/bin/hix2 /opt/hix2/bin/hix2 \
 && cp -r zig-out/hsaco/. /opt/hix2/hsaco/ \
 && cp zig-out/ebpf/kfd_watch.bpf.o /opt/hix2/ebpf/kfd_watch.bpf.o \
 && chmod 0755 /opt/hix2 /opt/hix2/bin /opt/hix2/hsaco /opt/hix2/ebpf /opt/hix2/bin/hix2 \
 && find /opt/hix2/hsaco -type d -exec chmod 0755 {} + \
 && find /opt/hix2/hsaco -type f -name '*.hsaco' -exec chmod 0644 {} + \
 && chmod 0644 /opt/hix2/ebpf/kfd_watch.bpf.o

# -----------------------------------------------------------------------------
# Fast local distroless packaging target (docker build --target prebuilt ...)
# Packages pre-built zig-out/bin/hix2 + HSACOs + eBPF into distroless/static.
# -----------------------------------------------------------------------------
FROM gcr.io/distroless/static-debian13:nonroot AS prebuilt

WORKDIR /opt/hix2
COPY --chmod=0755 zig-out/bin/hix2 /opt/hix2/bin/hix2
COPY --chmod=0755 zig-out/hsaco/ /opt/hix2/hsaco/
COPY --chmod=0755 zig-out/ebpf/ /opt/hix2/ebpf/

LABEL org.opencontainers.image.title="hix2" \
      org.opencontainers.image.description="Zero-ROCm bare-metal KFD/AQL RDNA2/RDNA3 (gfx1030/gfx1100) LLM inference engine" \
      org.opencontainers.image.source="https://github.com/BlivionIaG/hix2"

ENV HF_HOME=/cache/huggingface

EXPOSE 8000
ENTRYPOINT ["/opt/hix2/bin/hix2"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]

# -----------------------------------------------------------------------------
# Default Stage: Distroless static runtime (ZERO ROCm userspace libs inside)
# -----------------------------------------------------------------------------
FROM gcr.io/distroless/static-debian13:nonroot AS runtime

WORKDIR /opt/hix2
COPY --from=builder /opt/hix2/ /opt/hix2/

LABEL org.opencontainers.image.title="hix2" \
      org.opencontainers.image.description="Zero-ROCm bare-metal KFD/AQL RDNA2/RDNA3 (gfx1030/gfx1100) LLM inference engine" \
      org.opencontainers.image.source="https://github.com/BlivionIaG/hix2"

ENV HF_HOME=/cache/huggingface

EXPOSE 8000
ENTRYPOINT ["/opt/hix2/bin/hix2"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
