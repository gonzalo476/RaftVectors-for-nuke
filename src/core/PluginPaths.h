#pragma once
// Locates files that ship next to the plugin binary.
//
//   <plugin dir>/RaftVectors.dll
//   <plugin dir>/models/RAFT_things.pt
//   <plugin dir>/models/RAFT_sintel.pt ...
//
// Paths are std::filesystem::path (UTF-16 on Windows) so the plugin works
// from any folder name, e.g. C:\Users\José\.nuke or non-Latin user names.

#include <filesystem>
#include <string>

namespace raft::paths
{
    /// Directory that contains RaftVectors.dll / .so.
    std::filesystem::path pluginDirectory();

    /// Absolute path of a model file inside <plugin dir>/models.
    std::filesystem::path modelPath(const std::string &fileName);

    /// UTF-8 text of a path, for messages shown to the user.
    std::string toDisplayString(const std::filesystem::path &path);
} // namespace raft::paths
