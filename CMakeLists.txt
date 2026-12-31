# RaftVectors — GPU optical-flow (RAFT) node for Nuke 14.0+
# Normally configured by tools/build.ps1 -Nuke <version>, which reads nuke_versions.json.
cmake_minimum_required(VERSION 3.20 FATAL_ERROR)
project(RaftVectors LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ── Target Nuke version (one build per Nuke minor version) ───────────────────
# Only the Nuke version is needed (RAFT_NUKE_VERSION, or PLUGIN_NUKE_VERSION from an external
# build tool); the rest comes from nuke_versions.json.
if(NOT DEFINED PLUGIN_NUKE_VERSION)
    set(PLUGIN_NUKE_VERSION "17.1")
endif()
set(RAFT_NUKE_VERSION "${PLUGIN_NUKE_VERSION}" CACHE STRING "Nuke minor version this build is for (key in nuke_versions.json)")
file(READ "${CMAKE_SOURCE_DIR}/nuke_versions.json" _nuke_versions)
foreach(_key torch cudartDll minDriverCuda venv)
    string(JSON _nuke_${_key} ERROR_VARIABLE _json_error GET "${_nuke_versions}" versions "${RAFT_NUKE_VERSION}" ${_key})
    if(_json_error)
        message(FATAL_ERROR "Nuke ${RAFT_NUKE_VERSION} is not in nuke_versions.json (${_json_error})")
    endif()
endforeach()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS nuke_versions.json plugin.json src/core/Version.h)

# plugin.json gives external build tools the plugin's name and version.
file(READ "${CMAKE_SOURCE_DIR}/plugin.json" _plugin_json)
string(JSON _plugin_version GET "${_plugin_json}" version)
file(STRINGS "${CMAKE_SOURCE_DIR}/src/core/Version.h" _version_line REGEX "kVersion *=")
if(NOT _version_line MATCHES "\"${_plugin_version}\"")
    message(FATAL_ERROR "plugin.json says ${_plugin_version} but src/core/Version.h says: ${_version_line}")
endif()

set(RAFT_TORCH_VERSION "${_nuke_torch}" CACHE STRING "LibTorch version bundled with that Nuke")
set(RAFT_CUDART_DLL "${_nuke_cudartDll}" CACHE STRING "CUDA runtime DLL bundled with that Nuke")
set(RAFT_MIN_DRIVER_CUDA "${_nuke_minDriverCuda}" CACHE STRING "Minimum CUDA version the NVIDIA driver must support (e.g. 12000 = 12.0)")
set(RAFT_MODELS_DIR "${CMAKE_SOURCE_DIR}/models/torch-${RAFT_TORCH_VERSION}" CACHE PATH "TorchScript models exported with that LibTorch")
file(GLOB _models "${RAFT_MODELS_DIR}/*.pt")
if(NOT _models)
    message(FATAL_ERROR "No models in ${RAFT_MODELS_DIR} (tools/download_checkpoints.ps1 -Nuke ${RAFT_NUKE_VERSION})")
endif()

# ── Dependencies ─────────────────────────────────────────────────────────────
set(Nuke_ROOT "C:/Program Files/Nuke17.1v2" CACHE PATH "Nuke installation or NDK SDK folder")
find_package(Nuke REQUIRED)
set(NUKE_TORCH_VENV "${CMAKE_SOURCE_DIR}/${_nuke_venv}")
find_package(NukeTorch REQUIRED)
if(NOT NUKE_TORCH_VERSION STREQUAL RAFT_TORCH_VERSION)
    message(FATAL_ERROR "Nuke ${RAFT_NUKE_VERSION} uses LibTorch ${RAFT_TORCH_VERSION}, but ${NUKE_TORCH_ROOT} is ${NUKE_TORCH_VERSION}")
endif()

if(NOT "${NUKE_VERSION_MAJOR}.${NUKE_VERSION_MINOR}" STREQUAL RAFT_NUKE_VERSION)
    message(FATAL_ERROR "Nuke_ROOT is Nuke ${NUKE_VERSION_MAJOR}.${NUKE_VERSION_MINOR} but RAFT_NUKE_VERSION is ${RAFT_NUKE_VERSION}")
endif()
message(STATUS "RaftVectors for Nuke ${RAFT_NUKE_VERSION}: LibTorch ${RAFT_TORCH_VERSION}, ${RAFT_CUDART_DLL}")

# ── Plugin ───────────────────────────────────────────────────────────────────
add_library(RaftVectors MODULE
    src/RaftVectors.cpp
    src/core/FlowCache.cpp
    src/core/PluginPaths.cpp
    src/gpu/CudaDevice.cpp
    src/inference/FlowEstimator.cpp
    src/inference/HoleFill.cpp
    src/inference/MemoryBudget.cpp
    src/inference/RaftModel.cpp
    src/inference/TileGrid.cpp
    src/nuke/ImageTensor.cpp
)

target_include_directories(RaftVectors PRIVATE "${CMAKE_SOURCE_DIR}/src" ${NUKE_INCLUDE_DIRS})
target_link_libraries(RaftVectors PRIVATE ${NUKE_DDIMAGE_LIBRARY} NukeTorch::Torch)
target_compile_definitions(RaftVectors PRIVATE FN_PLUGIN NOMINMAX _USE_MATH_DEFINES WIN32_LEAN_AND_MEAN
    RAFT_NUKE_VERSION="${RAFT_NUKE_VERSION}"
    RAFT_CUDART_DLL="${RAFT_CUDART_DLL}"
    RAFT_MIN_DRIVER_CUDA=${RAFT_MIN_DRIVER_CUDA})

# Console messages are for development only; production builds stay silent.
option(RAFT_VERBOSE_LOG "Print [RaftVectors] diagnostics to the console (dev builds only)" OFF)
if(RAFT_VERBOSE_LOG)
    target_compile_definitions(RaftVectors PRIVATE RAFT_VERBOSE_LOG)
    message(STATUS "RaftVectors: verbose console log ENABLED (not for production)")
endif()

set_target_properties(RaftVectors PROPERTIES PREFIX "")
if(MSVC)
    target_compile_options(RaftVectors PRIVATE /W3 /EHsc /wd4996)
    # Nuke is built with the release CRT; never mix with the debug one.
    set_property(TARGET RaftVectors PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
endif()

# ── Install: plugin + models into a NUKE_PATH-ready folder ───────────────────
set(RAFT_INSTALL_DIR "${CMAKE_BINARY_DIR}/RaftVectors" CACHE PATH "Install folder (add to NUKE_PATH)")
install(TARGETS RaftVectors LIBRARY DESTINATION "${RAFT_INSTALL_DIR}")
install(DIRECTORY "${RAFT_MODELS_DIR}/" DESTINATION "${RAFT_INSTALL_DIR}/models" FILES_MATCHING PATTERN "*.pt")
install(FILES "${CMAKE_SOURCE_DIR}/nuke/menu.py" "${CMAKE_SOURCE_DIR}/packaging/LICENSE_RAFT.txt" DESTINATION "${RAFT_INSTALL_DIR}")
