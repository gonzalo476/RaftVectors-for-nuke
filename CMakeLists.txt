# RaftVectors — GPU optical-flow (RAFT) node for Nuke 17.1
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

# ── Dependencies ─────────────────────────────────────────────────────────────
set(Nuke_ROOT "C:/Program Files/Nuke17.1v2" CACHE PATH "Nuke installation")
find_package(Nuke REQUIRED)
find_package(NukeTorch REQUIRED)

if(NOT NUKE_VERSION_MAJOR VERSION_EQUAL 17)
    message(WARNING "Built for Nuke 17.x (LibTorch 2.7.1). Found Nuke ${NUKE_VERSION_MAJOR}.${NUKE_VERSION_MINOR}.")
endif()

# ── Plugin ───────────────────────────────────────────────────────────────────
add_library(RaftVectors MODULE
    src/RaftVectors.cpp
    src/core/FlowCache.cpp
    src/core/PluginPaths.cpp
    src/gpu/CudaDevice.cpp
    src/inference/FlowEstimator.cpp
    src/inference/MemoryBudget.cpp
    src/inference/RaftModel.cpp
    src/inference/TileGrid.cpp
    src/nuke/ImageTensor.cpp
)

target_include_directories(RaftVectors PRIVATE "${CMAKE_SOURCE_DIR}/src" ${NUKE_INCLUDE_DIRS})
target_link_libraries(RaftVectors PRIVATE ${NUKE_DDIMAGE_LIBRARY} NukeTorch::Torch)
target_compile_definitions(RaftVectors PRIVATE FN_PLUGIN NOMINMAX _USE_MATH_DEFINES WIN32_LEAN_AND_MEAN)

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
set(RAFT_INSTALL_DIR "$ENV{USERPROFILE}/.nuke/RaftVectors" CACHE PATH "Install folder (add to NUKE_PATH)")
install(TARGETS RaftVectors LIBRARY DESTINATION "${RAFT_INSTALL_DIR}")
install(DIRECTORY "${CMAKE_SOURCE_DIR}/models/" DESTINATION "${RAFT_INSTALL_DIR}/models" FILES_MATCHING PATTERN "*.pt")
install(FILES "${CMAKE_SOURCE_DIR}/nuke/menu.py" DESTINATION "${RAFT_INSTALL_DIR}")
