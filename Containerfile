# =============================================================================
#  AF2chi / localColabFold - OCI image, built from scratch
#
#  Build:   podman build -f Containerfile.inline -t af2chi:1.0 .
#  Weights: mounted at /cache by default (see CONTAINER.md), or baked in with
#           podman build --build-arg BAKE_PARAMS=true -t af2chi:1.0-full .
#
#  Stage 1 builds the conda environment and patches it with the AF2chi code.
#  Stage 2 copies only the finished environment, so no package caches, no
#  package manager and no build tools end up in the shipped image.
#  Both stages use the same base, so the glibc the environment was built
#  against is the glibc it runs against.
# =============================================================================

ARG CUDA_BASE=docker.io/nvidia/cuda:12.2.2-base-ubuntu22.04
ARG MICROMAMBA_VERSION=2.0.5
ARG AF2CHI_HOME=/opt/af2chi
# keep in step with install_colabbatch_linux.sh
ARG COLABFOLD_COMMIT=1b5ff19cd16515b6e7d888d0ebeb3f4872ea66d9
ARG CUDA_VERSION=12.8

# -----------------------------------------------------------------------------
# Stage 1: build the environment
# -----------------------------------------------------------------------------
FROM ${CUDA_BASE} AS builder

ARG MICROMAMBA_VERSION
ARG AF2CHI_HOME
ARG COLABFOLD_COMMIT
ARG CUDA_VERSION
ARG BAKE_PARAMS=false

ENV DEBIAN_FRONTEND=noninteractive
ENV ENVDIR=${AF2CHI_HOME}/colabfold-conda
ENV DATADIR=${AF2CHI_HOME}/colabfold

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl bzip2 && \
    rm -rf /var/lib/apt/lists/*

# micromamba is only a build-time tool: a single static binary, no base env
RUN curl -Ls "https://micro.mamba.pm/api/micromamba/linux-64/${MICROMAMBA_VERSION}" \
      | tar -xj -C /usr/local bin/micromamba && \
    micromamba --version

# --- conda-level dependencies -------------------------------------------------
# Same pins as install_colabbatch_linux.sh. git is needed for the pip git+ URL.
# The CUDA compiler that builds the native relax goes in a separate prefix, left behind in this stage.
RUN micromamba create -y -p "${ENVDIR}" \
      -c conda-forge -c bioconda \
      git \
      python=3.12 \
      kalign2=2.04 \
      hhsuite=3.3.0 \
      mmseqs2=15.6f452 && \
    micromamba create -y -p /opt/buildtools -c conda-forge \
      "cuda-version=${CUDA_VERSION}" cuda-nvcc cuda-cudart-dev "gxx_linux-64>=11,<14" && \
    micromamba clean --all --yes

ENV PATH=${ENVDIR}/bin:${PATH}

# --- python-level dependencies ------------------------------------------------
# Same as the install script: ColabFold at the commit AF2chi is patched against, jax and OpenMM for CUDA 12.
RUN pip install --no-cache-dir \
      "colabfold[alphafold,openmm] @ git+https://github.com/sokrypton/ColabFold@${COLABFOLD_COMMIT}" \
      "jax[cuda12]>=0.6.2,<0.12" \
      "openmm[cuda12]>=8.5,<9"

# --- AF2chi patch -------------------------------------------------------------
# patcher_colabfold_linux.sh expects <dir>/colabfold-conda/lib/python*/site-packages
# and copies src/af2chi-params into <dir>/colabfold, which must already exist.
# It also builds the native GPU relax. No GPU is visible here, so build.sh compiles
# for compute capability 7.5 to 9.0 (T4 to H100) plus PTX for newer cards.
RUN mkdir -p "${DATADIR}"
COPY . /src
WORKDIR /src
RUN chmod +x patcher_colabfold_linux.sh && \
    NVCC=/opt/buildtools/bin/nvcc CCBIN=/opt/buildtools/bin/x86_64-conda-linux-gnu-g++ \
    ./patcher_colabfold_linux.sh "${AF2CHI_HOME}" && \
    test -f "$(echo ${ENVDIR}/lib/python3.*/site-packages/colabfold)/libaf2chi_relax.so"

# --- environment fixups -------------------------------------------------------
# Applied after patching, because the patcher replaces some of these files.
# Each sed is a no-op once its pattern is gone, so this stays idempotent.
RUN cd "${ENVDIR}"/lib/python3.*/site-packages/colabfold && \
    sed -i -e "s#appdirs.user_cache_dir(__package__ or \"colabfold\")#\"${DATADIR}\"#g" download.py && \
    grep -q "${DATADIR}" download.py

# --- AlphaFold2 weights -------------------------------------------------------
# Default: leave them out, point the params directory at a /cache mount.
# BAKE_PARAMS=true: download ~4 GB into the image for a self-contained .sif.
RUN if [ "${BAKE_PARAMS}" = "true" ]; then \
        python3 -m colabfold.download ; \
    else \
        ln -s /cache/colabfold/params "${DATADIR}/params" ; \
    fi

# --- slim down ----------------------------------------------------------------
RUN find "${ENVDIR}" -follow -type f -name '*.a' -delete && \
    find "${ENVDIR}" -follow -type f -name '*.pyc' -delete && \
    find "${ENVDIR}" -follow -type d -name '__pycache__' -prune -exec rm -rf {} + && \
    rm -rf /src

# -----------------------------------------------------------------------------
# Stage 2: runtime
# -----------------------------------------------------------------------------
FROM ${CUDA_BASE}

ARG AF2CHI_HOME

LABEL org.opencontainers.image.title="AF2chi (localColabFold)" \
      org.opencontainers.image.description="Side-chain rotamer distributions and structural ensembles from AlphaFold2" \
      org.opencontainers.image.source="https://github.com/matteo-cagiada/AF2chi_localcolabfold" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.version="1.0"

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder ${AF2CHI_HOME} ${AF2CHI_HOME}

# LD_LIBRARY_PATH covers the GCC/libstdc++ errors described in the README:
# openmm and hhsuite link against the libraries shipped inside the env.
ENV PATH=${AF2CHI_HOME}/colabfold-conda/bin:${PATH} \
    LD_LIBRARY_PATH=${AF2CHI_HOME}/colabfold-conda/lib \
    MPLBACKEND=agg \
    PYTHONUNBUFFERED=TRUE

# Build-time smoke test: the CLI imports, the AF2chi flags are present, and the
# native relax library loads (it reports no GPU here, which is expected).
RUN colabfold_batch --help > /tmp/help.txt && \
    grep -q -- "--af2chi-backbone" /tmp/help.txt && \
    grep -q -- "--af2chi-ensemble" /tmp/help.txt && \
    grep -q -- "--relax-backend" /tmp/help.txt && \
    rm /tmp/help.txt && \
    python3 -c "import ctypes, colabfold.relax_native as r; ctypes.CDLL(r.library_path()); print(r.available())"

# Entrypoint: prepares the weights directory so ColabFold's own first-run
# download works against whatever is mounted at /cache.
COPY af2chi-entrypoint.sh /usr/local/bin/af2chi-entrypoint.sh
RUN chmod +x /usr/local/bin/af2chi-entrypoint.sh
ENTRYPOINT ["/usr/local/bin/af2chi-entrypoint.sh", "colabfold_batch"]
WORKDIR /work
CMD ["--help"]
