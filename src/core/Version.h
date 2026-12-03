#pragma once
// Plugin version, shown in the node panel and help. Bump it for every release
// (tools/make_release.ps1 reads it to name the release files).
//
// The Nuke version comes from the build (tools/build.ps1 -Nuke <version>): each
// Nuke minor version gets its own DLL, linked against that Nuke's LibTorch.

#ifndef RAFT_NUKE_VERSION
#define RAFT_NUKE_VERSION "17.1"
#endif

namespace raft
{
    constexpr const char *kVersion = "1.0.0";
    constexpr const char *kBuiltForNuke = RAFT_NUKE_VERSION;
} // namespace raft
