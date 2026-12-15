#!/bin/bash -e

type wget 2>/dev/null || { echo "wget is not installed. Please install it using apt or yum." ; exit 1 ; }

CURRENTPATH=`pwd`
COLABFOLDDIR="${CURRENTPATH}/localcolabfold"

# The ColabFold AF2chi is built on: main after the 1.6.3 release, with the colabfold-kernels (faster AF2 kernels) and
# alphafold-colabfold 2.3.23. AF2chi's patches (patcher_colabfold_linux.sh) are made against these exact files.
COLABFOLD_COMMIT=1b5ff19cd16515b6e7d888d0ebeb3f4872ea66d9
# CUDA 12 for jax and OpenMM. cuda-nvcc builds AF2chi's native GPU relax (12.8 knows every GPU up to Blackwell).
CUDA_VERSION=12.8

mkdir -p "${COLABFOLDDIR}"
cd "${COLABFOLDDIR}"
wget -q -P . https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash ./Miniforge3-Linux-x86_64.sh -b -p "${COLABFOLDDIR}/conda"
rm Miniforge3-Linux-x86_64.sh

source "${COLABFOLDDIR}/conda/etc/profile.d/conda.sh"
export PATH="${COLABFOLDDIR}/conda/condabin:${PATH}"
conda update -n base conda -y
conda create -p "$COLABFOLDDIR/colabfold-conda" -c conda-forge -c bioconda \
    git python=3.12 \
    kalign2=2.04 hhsuite=3.3.0 mmseqs2=15.6f452 \
    "cuda-version=${CUDA_VERSION}" cuda-nvcc cuda-cudart-dev "gxx_linux-64>=11,<14" -y
conda activate "$COLABFOLDDIR/colabfold-conda"

# install ColabFold, jax and OpenMM (CUDA 12 builds), as ColabFold's own README does
"$COLABFOLDDIR/colabfold-conda/bin/pip" install \
    "colabfold[alphafold,openmm] @ git+https://github.com/sokrypton/ColabFold@${COLABFOLD_COMMIT}" \
    "jax[cuda12]>=0.6.2,<0.12" \
    "openmm[cuda12]>=8.5,<9"

pushd "${COLABFOLDDIR}/colabfold-conda/lib/python3.12/site-packages/colabfold"
# modify the default params directory
sed -i -e "s#appdirs.user_cache_dir(__package__ or \"colabfold\")#\"${COLABFOLDDIR}/colabfold\"#g" download.py
# remove cache directory
rm -rf __pycache__
popd

# Download weights
"$COLABFOLDDIR/colabfold-conda/bin/python3" -m colabfold.download
echo "Download of alphafold2 weights finished."
echo "-----------------------------------------"
echo "Installation of ColabFold finished."
echo "Add ${COLABFOLDDIR}/colabfold-conda/bin to your PATH environment variable to run 'colabfold_batch'."
echo -e "i.e. for Bash:\n\texport PATH=\"${COLABFOLDDIR}/colabfold-conda/bin:\$PATH\""
echo "For more details, please run 'colabfold_batch --help'."
echo "Next: run patcher_colabfold_linux.sh to add AF2chi (it also builds the native GPU relax)."
