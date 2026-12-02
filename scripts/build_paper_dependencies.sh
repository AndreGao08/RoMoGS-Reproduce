#!/usr/bin/env bash
# Build the public ORB-SLAM3 and MODP DepthCov dependencies in a private directory.
set -euo pipefail
cd "$(dirname "$0")/.."
apply_orb_patch() {
    local checkout="$1" patch="$2"
    if git -C "$checkout" apply --check "$patch" 2>/dev/null; then
        git -C "$checkout" apply "$patch"
    else
        git -C "$checkout" apply --reverse --check "$patch"
    fi
}

apply_orb_patches() {
    local checkout="$1" patch_dir="$PWD/scripts/orb"
    local sparse="$patch_dir/sparse-capture.patch"
    if [[ "${ROMO_ORB_SPARSE_CAPTURE:-}" == 1 ]]; then
        apply_orb_patch "$checkout" "$sparse"
    elif [[ "${ROMO_ORB_SPARSE_CAPTURE:-}" == 0 ]] && git -C "$checkout" apply --reverse --check "$sparse"; then
        git -C "$checkout" apply --reverse "$sparse"
    fi
    apply_orb_patch "$checkout" "$patch_dir/homography-reconstruction.patch"
    apply_orb_patch "$checkout" "$patch_dir/calibrated-bootstrap.patch"
    local subpixel="$patch_dir/monocular-subpixel.patch"
    if [[ "${ROMO_ORB_BUILD_MONO_SUBPIXEL:-}" == 1 ]]; then
        apply_orb_patch "$checkout" "$subpixel"
    elif [[ "${ROMO_ORB_BUILD_MONO_SUBPIXEL:-}" == 0 ]] && \
            git -C "$checkout" apply --reverse --check "$subpixel" 2>/dev/null; then
        git -C "$checkout" apply --reverse "$subpixel"
    fi
    local generation="$patch_dir/map-generation.patch"
    # The generation extension edits the header introduced by the snapshot
    # patch, so reversing the older header creation in isolation cannot work.
    if ! git -C "$checkout" apply --reverse --check "$generation" 2>/dev/null; then
        apply_orb_patch "$checkout" "$patch_dir/landmark-snapshot.patch"
        git -C "$checkout" apply "$generation"
    fi
}

if [[ "${1:-}" == "--orb-patches-only" ]]; then
    if [[ $# != 2 ]]; then
        echo "Usage: $0 --orb-patches-only <ORB_SLAM3 checkout>" >&2
        exit 2
    fi
    apply_orb_patches "$2"
    exit
fi

python_bin="${ROMO_PYTHON:-python}"
vendor="${ROMO_VENDOR_DIR:-$PWD/third_party}"
jobs="${ROMO_BUILD_JOBS:-4}"
mkdir -p "$vendor"
vendor="$(realpath "$vendor")"
export PATH="$(dirname "$(command -v "$python_bin")"):$PATH"
export MAX_JOBS="$jobs"

checkout() {
    local repo="$1" dst="$2" rev="$3"
    if [[ ! -d "$dst/.git" ]]; then
        git clone --filter=blob:none --no-checkout "$repo" "$dst"
        git -C "$dst" checkout --detach "$rev"
    fi
    [[ "$(git -C "$dst" rev-parse HEAD)" == "$rev" ]]
}

pangolin="$vendor/Pangolin"
orb="$vendor/ORB_SLAM3"
modp="$vendor/MODP"
checkout https://github.com/stevenlovegrove/Pangolin.git "$pangolin" dd801d244db3a8e27b7fe8020cd751404aa818fd
checkout https://github.com/UZ-SLAMLab/ORB_SLAM3.git "$orb" 4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4
checkout https://github.com/facebookresearch/Online-3DGS-Monocular.git "$modp" 54395996de215928f6c2d2a907f30988ff14c934
for modp_patch in "$PWD/scripts/modp/romo-hooks.patch" "$PWD/scripts/modp/romo-dense-pose.patch"; do
    if git -C "$modp" apply --check "$modp_patch"; then
        git -C "$modp" apply "$modp_patch"
    else
        git -C "$modp" apply --reverse --check "$modp_patch"
    fi
done

cmake -S "$pangolin" -B "$pangolin/build" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_EXAMPLES=OFF -DBUILD_TOOLS=OFF -DBUILD_PANGOLIN_PYTHON=OFF
cmake --build "$pangolin/build" -j "$jobs"
[[ -f "$orb/Vocabulary/ORBvoc.txt" ]] || tar -xzf "$orb/Vocabulary/ORBvoc.txt.tar.gz" -C "$orb/Vocabulary"
cmake -S "$orb/Thirdparty/DBoW2" -B "$orb/Thirdparty/DBoW2/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$orb/Thirdparty/DBoW2/build" -j "$jobs"
cmake -S "$orb" -B "$orb/build" -DCMAKE_BUILD_TYPE=Release -DPangolin_DIR="$pangolin/build"
# Build g2o with the same C++ standard and Eigen alignment as the tracker.
cmake --build "$orb/build" --target g2o -j "$jobs"
apply_orb_patches "$orb"
cmake --build "$orb/build" --target ORB_SLAM3 -j "$jobs"
cmake -S scripts/orb -B "$vendor/orb-bridge" -DORB_SLAM3="$orb" \
    -DPangolin_DIR="$pangolin/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$vendor/orb-bridge" -j "$jobs"

git -C "$modp" submodule update --init --depth 1 DepthCov-Modified
depth="$modp/DepthCov-Modified"
# nvcc does not need pybind11 in this translation unit with PyTorch 2.2.
sed -i 's|#include <torch/extension.h>|#include <torch/types.h>|' "$depth/depth_cov/backend/src/cov_gpu.cu"
(cd "$depth" && "$python_bin" setup.py build_ext --inplace)
