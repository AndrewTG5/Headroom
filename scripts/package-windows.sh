#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE_DIR="${ROOT_DIR}/.cache/win64-deps"
DIST_DIR="${ROOT_DIR}/dist/headroom-win64"

FFMPEG_URL="https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-win64-lgpl-shared-8.1.zip"
FFMPEG_ARCHIVE="${CACHE_DIR}/ffmpeg-win64-lgpl-shared.zip"
FFMPEG_EXTRACT="${CACHE_DIR}/ffmpeg"

NVENC_VERSION="9.43"
NVENC_URL="https://github.com/rigaya/NVEnc/releases/download/${NVENC_VERSION}/NVEncC_${NVENC_VERSION}_x64.7z"
NVENC_ARCHIVE="${CACHE_DIR}/NVEncC_${NVENC_VERSION}_x64.7z"
NVENC_EXTRACT="${CACHE_DIR}/nvencc"

mkdir -p "${CACHE_DIR}"

if [[ ! -d "${FFMPEG_EXTRACT}/include" ]]; then
    echo "==> Downloading Windows x64 MinGW FFmpeg 8.1 shared dev libraries..."
    curl -fL --retry 3 -o "${FFMPEG_ARCHIVE}" "${FFMPEG_URL}"
    rm -rf "${FFMPEG_EXTRACT}" "${CACHE_DIR}/ffmpeg-tmp"
    mkdir -p "${CACHE_DIR}/ffmpeg-tmp"
    unzip -q "${FFMPEG_ARCHIVE}" -d "${CACHE_DIR}/ffmpeg-tmp"
    mv "${CACHE_DIR}/ffmpeg-tmp"/* "${FFMPEG_EXTRACT}"
    rmdir "${CACHE_DIR}/ffmpeg-tmp"
    # Rewrite prefix in .pc files so pkg-config resolves against local cache path
    if [[ -d "${FFMPEG_EXTRACT}/lib/pkgconfig" ]]; then
        sed -i "s|^prefix=.*|prefix=${FFMPEG_EXTRACT}|g" "${FFMPEG_EXTRACT}/lib/pkgconfig"/*.pc
    fi
fi

if [[ ! -f "${NVENC_EXTRACT}/NVEncC64.exe" ]]; then
    echo "==> Downloading rigaya NVEncC ${NVENC_VERSION} x64..."
    curl -fL --retry 3 -o "${NVENC_ARCHIVE}" "${NVENC_URL}"
    rm -rf "${NVENC_EXTRACT}"
    mkdir -p "${NVENC_EXTRACT}"
    7z x -y "${NVENC_ARCHIVE}" -o"${NVENC_EXTRACT}" >/dev/null
fi

echo "==> Cross-compiling Headroom for Windows x64 (target-cpu=znver5)..."
export PKG_CONFIG_ALLOW_CROSS=1
export PKG_CONFIG_LIBDIR="${FFMPEG_EXTRACT}/lib/pkgconfig"
export PKG_CONFIG_PATH="${FFMPEG_EXTRACT}/lib/pkgconfig"
export FFMPEG_DIR="${FFMPEG_EXTRACT}"
AMX_GUARDS="-D__AMXINTRIN_H -D__AMX_AVX512INTRIN_H -D__AMX_COMPLEXINTRIN_H -D__AMX_FP16INTRIN_H -D__AMXFP8INTRIN_H -D__AMXMOVRSINTRIN_H"
export BINDGEN_EXTRA_CLANG_ARGS="--target=x86_64-w64-mingw32 -I${FFMPEG_EXTRACT}/include ${AMX_GUARDS}"
export BINDGEN_EXTRA_CLANG_ARGS_x86_64_pc_windows_gnu="${BINDGEN_EXTRA_CLANG_ARGS}"

cd "${ROOT_DIR}"
cargo build --release --target x86_64-pc-windows-gnu -p headroom-app

echo "==> Assembling portable Windows bundle at ${DIST_DIR}..."
rm -rf "${DIST_DIR}"
mkdir -p "${DIST_DIR}"

cp "${ROOT_DIR}/target/x86_64-pc-windows-gnu/release/headroom.exe" "${DIST_DIR}/"
# Copy exact FFmpeg DLLs imported by headroom.exe
for dll in avcodec-62.dll avformat-62.dll avutil-60.dll swresample-6.dll swscale-9.dll; do
    cp "${FFMPEG_EXTRACT}/bin/${dll}" "${DIST_DIR}/"
done
# Copy NVEncC64.exe and its FFmpeg / CUDA / MSVC runtime DLLs (skipping unused 143MB HWEncVppPreview & AI VFX weights)
cp "${NVENC_EXTRACT}/NVEncC64.exe" "${DIST_DIR}/"
for pattern in "av*.dll" "sw*.dll" "cudart*.dll" "nvrtc*.dll" "msvcp*.dll" "vcruntime*.dll" "libplacebo*.dll"; do
    for f in "${NVENC_EXTRACT}"/${pattern}; do
        [[ -f "${f}" ]] && cp "${f}" "${DIST_DIR}/"
    done
done

# Copy MinGW runtime DLLs if dynamically linked by libstdc++/libgcc/winpthread
for dll in libwinpthread-1.dll libgcc_s_seh-1.dll libstdc++-6.dll; do
    dll_path="$(x86_64-w64-mingw32-gcc -print-file-name="${dll}")"
    if [[ -f "${dll_path}" ]]; then
        cp "${dll_path}" "${DIST_DIR}/"
    fi
done

echo "==> Creating portable archive ${ROOT_DIR}/dist/headroom-win64.zip..."
(
    cd "${ROOT_DIR}/dist"
    rm -f headroom-win64.zip
    bsdtar -a -cf headroom-win64.zip headroom-win64
)

echo "==> Done! Bundle ready at ${ROOT_DIR}/dist/headroom-win64.zip"
