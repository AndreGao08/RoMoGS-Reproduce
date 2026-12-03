#!/usr/bin/env bash
# Build dependencies into a private directory. Existing shared checkouts are never adopted.
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd -P)
mode=${1:-all}
case "$mode" in
    all|--sources-only|--native-only) [[ $# -le 1 ]] || exit 2 ;;
    --help|-h)
        echo "Usage: $0 [--sources-only|--native-only]"
        echo "Set ROMO_BUILD_VENDOR_DIR for the private build and ROMO_PYTHON for a CUDA Python environment."
        exit
        ;;
    *) echo "Unknown option: $mode (see --help)" >&2; exit 2 ;;
esac
jobs=${ROMO_BUILD_JOBS:-2}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || { echo 'ROMO_BUILD_JOBS must be a positive integer' >&2; exit 2; }
requested=${ROMO_BUILD_VENDOR_DIR:-"$repo/third_party"}
vendor=$(realpath -m -- "$requested")
marker="$vendor/.romo-private-dependency-build"
if [[ ! -d $vendor ]]; then
    mkdir -p -- "$vendor"
fi
if [[ ! -f $marker ]]; then
    if [[ -n $(find "$vendor" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
        echo "Refusing to modify nonempty dependency directory: $vendor" >&2
        exit 1
    fi
    printf '%s\n' "$repo" > "$marker"
fi
if [[ $(cat "$marker") != "$repo" ]]; then
    echo "Dependency directory belongs to another checkout: $vendor" >&2
    exit 1
fi
exec 9>"$vendor/.build.lock"
flock 9

checkout() {
    local url=$1 path=$2 revision=$3
    if [[ -L $path ]]; then
        echo "Refusing linked dependency checkout: $path" >&2
        exit 1
    fi
    if [[ ! -d $path ]]; then
        git init -q "$path"
        git -C "$path" remote add origin "$url"
    fi
    if [[ ! -d $path/.git || $(git -C "$path" remote get-url origin) != "$url" ]]; then
        echo "Unexpected repository at $path" >&2
        exit 1
    fi
    local head
    head=$(git -C "$path" rev-parse -q --verify HEAD || true)
    if [[ -z $head ]]; then
        git -C "$path" -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=60 fetch --depth 1 origin "$revision"
        git -C "$path" checkout --detach "$revision"
    elif [[ $head != "$revision" ]]; then
        echo "Unexpected revision at $path: $head (expected $revision)" >&2
        exit 1
    fi
}

apply_patch() {
    local path=$1 patch=$2
    if git -C "$path" apply --check "$patch" 2>/dev/null; then
        git -C "$path" apply "$patch"
    else
        git -C "$path" apply --reverse --check "$patch"
    fi
}

pangolin="$vendor/Pangolin"
orb="$vendor/ORB_SLAM3"
modp="$vendor/MODP"
fused="$vendor/fused-ssim"
lie="$vendor/lietorch"
checkout https://github.com/stevenlovegrove/Pangolin.git "$pangolin" dd801d244db3a8e27b7fe8020cd751404aa818fd
checkout https://github.com/UZ-SLAMLab/ORB_SLAM3.git "$orb" 4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4

apply_patch "$orb" "$repo/scripts/orb/homography-reconstruction.patch"
apply_patch "$orb" "$repo/scripts/orb/calibrated-bootstrap.patch"
generation="$repo/scripts/orb/map-generation.patch"
# The generation patch extends the header added by the snapshot patch.
if ! git -C "$orb" apply --reverse --check "$generation" 2>/dev/null; then
    apply_patch "$orb" "$repo/scripts/orb/landmark-snapshot.patch"
    git -C "$orb" apply "$generation"
fi
if [[ $mode != --native-only ]]; then
    checkout https://github.com/facebookresearch/Online-3DGS-Monocular.git "$modp" 54395996de215928f6c2d2a907f30988ff14c934
    checkout https://github.com/rahul-goel/fused-ssim.git "$fused" 1272e21a282342e89537159e4bad508b19b34157
    checkout https://github.com/princeton-vl/lietorch.git "$lie" e7df86554156b36846008d8ddbcc4d8521a16554

    apply_patch "$modp" "$repo/scripts/modp/romo-hooks.patch"

    if [[ -L $modp/DepthCov-Modified ]]; then
        echo 'Refusing linked DepthCov submodule' >&2
        exit 1
    fi
    git -C "$modp" submodule update --init --depth 1 DepthCov-Modified
    depth="$modp/DepthCov-Modified"
    [[ $(git -C "$depth" rev-parse HEAD) == 712a45fa205343272c9782e18a6eca9a68ee12dc ]]
    [[ $(sha256sum "$depth/models/scannet.ckpt" | cut -d' ' -f1) == e307b8c2ef581716b7a964775a4f93fa953f4ef64cc093b1f173017dc2ce0f8f ]]
    git -C "$lie" submodule update --init --recursive --depth 1
fi
if [[ $mode == --sources-only ]]; then
    printf 'Pinned sources and patches ready in %s\n' "$vendor"
    exit
fi

if [[ $mode == all ]]; then
    python_bin=$(command -v "${ROMO_PYTHON:-python}")
    export PATH="$(dirname "$python_bin"):$PATH"
    "$python_bin" - <<'PY'
import os
from pathlib import Path
import subprocess
import sys
import torch
import torchvision
from torch.utils.cpp_extension import CUDA_HOME

if not (sys.prefix != sys.base_prefix or (sys.prefix == os.environ.get("CONDA_PREFIX") and
                                         os.environ.get("CONDA_DEFAULT_ENV") not in (None, "base"))):
    raise SystemExit("Select a dedicated virtual or Conda environment with ROMO_PYTHON.")
if (sys.version_info[:2] != (3, 10) or torch.__version__.split("+")[0] != "2.2.1"
        or torchvision.__version__.split("+")[0] != "0.17.1" or torch.version.cuda != "12.1"):
    raise SystemExit("Use Python 3.10, torch 2.2.1 cu121 and torchvision 0.17.1 cu121.")
if CUDA_HOME is None or not (Path(CUDA_HOME) / "bin/nvcc").is_file():
    raise SystemExit("Set CUDA_HOME to an installed CUDA 12.1 toolkit with nvcc.")
nvcc = subprocess.check_output([str(Path(CUDA_HOME) / "bin/nvcc"), "--version"], text=True)
if "release 12.1," not in nvcc:
    raise SystemExit("CUDA_HOME must point to the matching CUDA 12.1 toolkit.")
PY
fi

# Keep system Ceres and its glog/gflags ABI in the same prefix even when
# Python is supplied by an active Conda environment.
native_prefix=(-DCMAKE_PREFIX_PATH="${ROMO_CMAKE_PREFIX_PATH:-/usr}")
cmake -S "$pangolin" -B "$pangolin/build" -DCMAKE_BUILD_TYPE=Release "${native_prefix[@]}" \
    -DBUILD_EXAMPLES=OFF -DBUILD_TOOLS=OFF -DBUILD_PANGOLIN_PYTHON=OFF
cmake --build "$pangolin/build" --parallel "$jobs"
[[ -f "$orb/Vocabulary/ORBvoc.txt" ]] || tar -xzf "$orb/Vocabulary/ORBvoc.txt.tar.gz" -C "$orb/Vocabulary"
cmake -S "$orb/Thirdparty/DBoW2" -B "$orb/Thirdparty/DBoW2/build" -DCMAKE_BUILD_TYPE=Release "${native_prefix[@]}"
cmake --build "$orb/Thirdparty/DBoW2/build" --parallel "$jobs"
pangolin_config="$pangolin/build/src"
cmake -S "$orb" -B "$orb/build" -DCMAKE_BUILD_TYPE=Release "${native_prefix[@]}" -DPangolin_DIR="$pangolin_config"
cmake --build "$orb/build" --target g2o --parallel "$jobs"
cmake --build "$orb/build" --target ORB_SLAM3 --parallel "$jobs"
cmake -S "$repo/scripts/orb" -B "$vendor/orb-bridge" -DCMAKE_BUILD_TYPE=Release "${native_prefix[@]}" \
    -U Ceres_DIR -U glog_DIR -U gflags_DIR \
    -DORB_SLAM3="$orb" -DPangolin_DIR="$pangolin_config"
cmake --build "$vendor/orb-bridge" --parallel "$jobs"
if [[ $mode == --native-only ]]; then
    printf 'Native dependencies ready in %s\n' "$vendor"
    exit
fi

# These CUDA files do not define a pybind11 module. The narrower header
# avoids pybind11 parsing failures with the pinned CUDA/PyTorch toolchain.
"$python_bin" - "$depth" "$fused" "$lie" <<'PY'
from pathlib import Path
import sys

depth, fused, lie = map(Path, sys.argv[1:])
cuda_only_sources = (depth / "depth_cov/backend/src/cov_gpu.cu", fused / "ssim.cu",
                     lie / "lietorch/include/dispatch.h", lie / "lietorch/include/lietorch_gpu.h")
for path in cuda_only_sources:
    source = path.read_text()
    old, new = "#include <torch/extension.h>", "#include <torch/types.h>"
    if source.count(old) == 1 and new not in source:
        path.write_text(source.replace(old, new))
    elif source.count(new) != 1 or old in source:
        raise SystemExit(f"Unexpected CUDA include in {path}")
setup = depth / "setup.py"
source = setup.read_text()
old = "            '-gencode=arch=compute_86,code=sm_86',\n"
if source.count(old) == 1:
    setup.write_text(source.replace(old, ""))
elif "-gencode" in source:
    raise SystemExit(f"Unexpected CUDA architecture flags in {setup}")
# MODP imports only lietorch_backends via lietorch.SE3. The optional
# dense correspondence and solver kernels use a different nvcc binding path.
setup = lie / "setup.py"
source = setup.read_text()
extras = '        CUDAExtension("lietorch_extras",'
if source.count(extras) == 1:
    start = source.index(extras)
    end = source.index("    ],", source.index("            }),", start))
    setup.write_text(source[:start] + source[end:])
elif "lietorch_extras" in source:
    raise SystemExit(f"Unexpected optional extension declaration in {setup}")
PY
export MAX_JOBS="$jobs"
"$python_bin" -m pip install -r "$repo/requirements.txt"
"$python_bin" -m pip install --no-build-isolation --no-deps "$lie" "$fused"
(cd "$depth" && "$python_bin" setup.py build_ext --inplace)
PYTHONPATH="$modp:$depth${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" - <<'PY'
import torch
from utils_new import scene_mapper
from depth_cov.depth_cov_estimator import DepthCovEstimator
PY
printf 'Dependencies ready. Use ROMO_VENDOR_DIR=%q with the same Python environment.\n' "$vendor"
