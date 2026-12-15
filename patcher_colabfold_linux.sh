#!/bin/bash

set -e  # Exit immediately if a command exits with a non-zero status

# ==========================================
#  ColabFold Environment Sync Script
#  Author: Your Name
#  Date: $(date +%Y-%m-%d)
#  Description: 
#  This script copies files from a source 
#  directory to an existing destination in 
#  the colab-fold environment.
# ==========================================

echo -e "\e[36m==========================================\e[0m"
echo -e "\e[36m AF2\u03C7 code patcher for localColabFold \e[0m"
echo -e "\e[36m Author: Matteo Cagiada - email matteo.cagiada@bio.ku.dk  \e[0m"
echo -e "\e[36m Date: $(date +%Y-%m-%d) \e[0m"
echo -e "\e[36m Code for ColabFold 1.6.3 (main @1b5ff19, alphafold-colabfold 2.3.23) \e[0m"
echo -e "\e[36m==========================================\e[0m"


CURRENT_DIR=$(pwd)
DEFAULT_DESTINATION="$CURRENT_DIR/localcolabfold"

destination_folder="${1:-$DEFAULT_DESTINATION}"

# Function to display usage help
usage() {
    echo -e "\e[31m[ERROR]\e[0m Usage: $0 [destination_path]"
    echo "If no destination path is provided, the default is $DEFAULT_DESTINATION"
    exit 1
}

echo -e "\e[34m[INFO]\e[0m Current directory: ${CURRENT_DIR}"

# Convert to realpath and check if it was successful
destination_folder=$(realpath "$destination_folder" 2>/dev/null) || {
    echo -e "\e[31m[ERROR]\e[0m Failed to resolve realpath for destination: $destination_folder"
    exit 1
}
source_folder="$CURRENT_DIR/src"

echo -e "\e[34m[INFO]\e[0m Source folder: ${source_folder}"
echo -e "\e[34m[INFO]\e[0m Destination path: ${destination_folder}"


# Check if source folder exists
if [ ! -d "$source_folder" ]; then
    echo -e "\e[31m[ERROR]\e[0m Source folder does not exist: $source_folder"
    echo "Ensure the script is run from its own directory."
    exit 1
fi

# Check if destination path exists
if [ ! -d "$destination_folder" ]; then
    echo -e "\e[31m[ERROR]\e[0m Destination path does not exist: $destination_folder"
    usage
fi

echo -e "\e[34m[INFO]\e[0m Destination path: ${destination_folder}"
# Navigate to the destination directory
cd "$destination_folder" || { echo -e "\e[31m[ERROR]\e[0m Failed to enter destination directory"; exit 1; }

# Find the correct Python version directory dynamically
python_folder=$(find "$destination_folder/colabfold-conda/lib" -maxdepth 1 -type d -name "python*" | sort -rV | head -n 1)

# Check if a Python directory was found
if [ -z "$python_folder" ]; then
    echo -e "\e[31m[ERROR]\e[0m No Python installation found in $destination_folder/lib"
    exit 1
fi
# Define the site-packages path
site_packages_folder="$python_folder/site-packages"

echo -e "\e[34m[INFO]\e[0m Site-packages folder: ${site_packages_folder}"

# Check if site-packages directory exists
if [ ! -d "$site_packages_folder" ]; then
    echo -e "\e[31m[ERROR]\e[0m Site-packages folder not found in $python_folder"
    exit 1
fi

echo -e "\e[34m[INFO]\e[0m Using site-packages folder: $site_packages_folder"

# ================================================
# Handle colabfold-conda installation: patch existing subdirectories
# ================================================
# Check if the colabfold-conda directory exists

colabfold_conda_folder="$source_folder/colabfold-conda-files"
if [ -d "$colabfold_conda_folder" ]; then
    echo -e "\e[34m[INFO]\e[0m Processing colab-conda folder: $colabfold_conda_folder"
    for subdir in "$colabfold_conda_folder"/*/; do
        subdir_name=$(basename "$subdir")
        dest_subdir="$site_packages_folder/$subdir_name"

        echo -e "\e[34m[INFO]\e[0m [CF-CONDA] Checking: ${subdir_name}"

        if [ -d "$dest_subdir" ]; then
            echo -e "\e[32m[SUCCESS]\e[0m [CF-CONDA] Patching directory: $subdir_name"
            cp -r "${subdir}"* "${dest_subdir}/"
            echo -e "\e[32m[SUCCESS]\e[0m [CF-CONDA] Copied contents to $dest_subdir"
        else
            echo -e "\e[33m[WARNING]\e[0m [CF-CONDA] Skipping $subdir_name: Not found in destination"
        fi
    done
else
    echo -e "\e[33m[WARNING]\e[0m colabfold-conda folder not found: $colabfold_conda_folder"
fi

# ================================================
# Handle params: copy full directory into localcolabfold/colabfold
# ================================================

af2chi_params_folder="$source_folder/af2chi-params"
if [ -d "$af2chi_params_folder" ]; then
    echo -e "\e[34m[INFO]\e[0m Processing params folder: $af2chi_params_folder"
    
    dest_param_folder="$destination_folder/colabfold"

    cp -r "$af2chi_params_folder" "$dest_param_folder"
    echo -e "\e[32m[SUCCESS]\e[0m [PARAMS] Copied $af2chi_params_folder to $dest_param_folder"
else
    echo -e "\e[33m[WARNING]\e[0m folder not found: $af2chi_params_folder"
fi

echo -e "\e[32m[SUCCESS]\e[0m All files copied successfully."

# ================================================
# Native GPU relax (src/af2chi-relax): build libaf2chi_relax.so next to colabfold/relax_native.py
# Needs nvcc (CUDA 12.x): $NVCC, else the one in colabfold-conda, else nvcc on the PATH.
# Host compiler: $CCBIN, else colabfold-conda's g++ (install_colabbatch_linux.sh installs it), else nvcc's default.
# Without it AF2chi still runs, relaxing with OpenMM (--relax-backend auto falls back).
# AF2CHI_SKIP_NATIVE_RELAX=1 skips this step.
# ================================================

relax_src="$source_folder/af2chi-relax"
relax_lib="$site_packages_folder/colabfold/libaf2chi_relax.so"
if [ "${AF2CHI_SKIP_NATIVE_RELAX:-0}" = "1" ]; then
    echo -e "\e[33m[WARNING]\e[0m [RELAX] AF2CHI_SKIP_NATIVE_RELAX=1: native relax not built (AF2chi will relax with OpenMM)"
elif [ -d "$relax_src" ]; then
    nvcc_bin="${NVCC:-}"
    if [ -z "$nvcc_bin" ] && [ -x "$destination_folder/colabfold-conda/bin/nvcc" ]; then nvcc_bin="$destination_folder/colabfold-conda/bin/nvcc"; fi
    if [ -z "$nvcc_bin" ] && command -v nvcc >/dev/null 2>&1; then nvcc_bin=$(command -v nvcc); fi
    ccbin="${CCBIN:-}"
    if [ -z "$ccbin" ] && [ -x "$destination_folder/colabfold-conda/bin/x86_64-conda-linux-gnu-g++" ]; then
        ccbin="$destination_folder/colabfold-conda/bin/x86_64-conda-linux-gnu-g++"
    fi
    if [ -z "$nvcc_bin" ]; then
        echo -e "\e[33m[WARNING]\e[0m [RELAX] nvcc not found: native relax not built (AF2chi will relax with OpenMM)."
        echo -e "\e[33m[WARNING]\e[0m [RELAX] To build it later: NVCC=/path/to/nvcc bash $relax_src/build.sh $relax_lib"
    elif NVCC="$nvcc_bin" CCBIN="$ccbin" bash "$relax_src/build.sh" "$relax_lib"; then
        echo -e "\e[32m[SUCCESS]\e[0m [RELAX] Built $relax_lib"
    else
        echo -e "\e[33m[WARNING]\e[0m [RELAX] native relax build failed (see above): AF2chi will relax with OpenMM"
    fi
else
    echo -e "\e[33m[WARNING]\e[0m folder not found: $relax_src"
fi


