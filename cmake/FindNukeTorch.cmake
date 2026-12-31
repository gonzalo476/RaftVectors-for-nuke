# FindNukeTorch.cmake
# ───────────────────────────────────────────────────────────────────────────────
# Nuke ships the *runtime* of LibTorch + CUDA (torch_cpu.dll, torch_cuda.dll,
# c10.dll, c10_cuda.dll, cudart64_*.dll ...) but not its headers nor its import
# libraries (.lib). E.g. Nuke 17.1 = LibTorch 2.7.1 + CUDA 12.8, Nuke 14.0 =
# LibTorch 1.12.1 + CUDA 11.1 (nuke_versions.json lists them all).
#
# We compile against the headers/import libs of the matching PyTorch wheel
# and, at runtime, the plugin binds to the DLLs already loaded by Nuke.
# Versions MUST match or symbols will not resolve (tools/check_nuke_abi.py).
#
# Inputs
#   NUKE_TORCH_ROOT        Path to the wheel's `torch` package directory
#                          (default: the one in NUKE_TORCH_VENV)
#   NUKE_TORCH_VENV        Python venv with the wheel (default: tools/.venv)
#   NUKE_CUDA_INCLUDE_DIR  Directory containing cuda_runtime_api.h
#                          (default: nvidia-cuda-runtime-cu1x wheel)
#   NUKE_CUDA_CRT_INCLUDE_DIR  Directory containing crt/host_defines.h
#                          (default: nvidia-cuda-nvcc-cu1x wheel, headers only)
#
# Output
#   Imported target  NukeTorch::Torch
#   NUKE_TORCH_VERSION     e.g. 2.7.1, read from the headers
# ───────────────────────────────────────────────────────────────────────────────

if(NOT NUKE_TORCH_VENV)
    set(NUKE_TORCH_VENV "${CMAKE_SOURCE_DIR}/tools/.venv")
endif()
set(_default_site_packages "${NUKE_TORCH_VENV}/Lib/site-packages")

set(NUKE_TORCH_ROOT "${_default_site_packages}/torch"
    CACHE PATH "PyTorch package dir (headers + import libs) matching the target Nuke")
set(NUKE_CUDA_INCLUDE_DIR "${_default_site_packages}/nvidia/cuda_runtime/include"
    CACHE PATH "Directory containing cuda_runtime_api.h")
set(NUKE_CUDA_CRT_INCLUDE_DIR "${_default_site_packages}/nvidia/cuda_nvcc/include"
    CACHE PATH "Directory containing crt/host_defines.h")

set(_torch_include "${NUKE_TORCH_ROOT}/include")
set(_torch_libdir  "${NUKE_TORCH_ROOT}/lib")

foreach(_required
        "${_torch_include}/torch/script.h"
        "${NUKE_CUDA_INCLUDE_DIR}/cuda_runtime_api.h"
        "${NUKE_CUDA_CRT_INCLUDE_DIR}/crt/host_defines.h")
    if(NOT EXISTS "${_required}")
        message(FATAL_ERROR
            "NukeTorch: missing ${_required}\n"
            "Run tools/setup_env.ps1 -Nuke <version> (creates the venv for that Nuke's LibTorch).")
    endif()
endforeach()

file(READ "${_torch_include}/torch/csrc/api/include/torch/version.h" _torch_version_h)
set(NUKE_TORCH_VERSION "")
foreach(_part MAJOR MINOR PATCH)
    string(REGEX MATCH "TORCH_VERSION_${_part} ([0-9]+)" _ "${_torch_version_h}")
    list(APPEND NUKE_TORCH_VERSION "${CMAKE_MATCH_1}")
endforeach()
list(JOIN NUKE_TORCH_VERSION "." NUKE_TORCH_VERSION)

# Libraries the plugin imports symbols from. torch_cuda / c10_cuda are needed
# so the CUDA kernels and the CUDA caching allocator are available.
set(_torch_lib_names c10 c10_cuda torch_cpu torch_cuda)

set(_torch_libs)
foreach(_name ${_torch_lib_names})
    find_library(_lib_${_name} NAMES ${_name} PATHS "${_torch_libdir}" NO_DEFAULT_PATH)
    if(NOT _lib_${_name})
        message(FATAL_ERROR "NukeTorch: ${_name} import library not found in ${_torch_libdir}")
    endif()
    list(APPEND _torch_libs "${_lib_${_name}}")
endforeach()

add_library(NukeTorch::Torch INTERFACE IMPORTED)
target_include_directories(NukeTorch::Torch SYSTEM INTERFACE
    "${_torch_include}"
    "${_torch_include}/torch/csrc/api/include"
    "${NUKE_CUDA_INCLUDE_DIR}"
    "${NUKE_CUDA_CRT_INCLUDE_DIR}")
target_link_libraries(NukeTorch::Torch INTERFACE ${_torch_libs})

if(MSVC)
    # Flags required by LibTorch headers on MSVC.
    target_compile_options(NukeTorch::Torch INTERFACE /permissive- /Zc:__cplusplus /utf-8 /wd4624 /wd4067 /wd4251 /wd4275 /wd4244 /wd4267 /wd4819)
endif()

message(STATUS "NukeTorch headers : ${_torch_include}")
message(STATUS "NukeTorch libs    : ${_torch_libs}")
