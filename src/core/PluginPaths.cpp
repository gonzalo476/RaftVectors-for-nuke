#include "core/PluginPaths.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace fs = std::filesystem;

namespace raft::paths
{
    fs::path pluginDirectory()
    {
#ifdef _WIN32
        HMODULE module = nullptr;
        const auto flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                           GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
        if (GetModuleHandleExW(flags, reinterpret_cast<LPCWSTR>(&pluginDirectory), &module))
        {
            wchar_t path[32768]; // long-path safe
            const DWORD length = GetModuleFileNameW(module, path, DWORD(std::size(path)));
            if (length > 0 && length < std::size(path))
                return fs::path(path).parent_path();
        }
#else
        Dl_info info;
        if (dladdr(reinterpret_cast<void *>(&pluginDirectory), &info) && info.dli_fname)
            return fs::path(info.dli_fname).parent_path();
#endif
        return fs::current_path();
    }

    fs::path modelPath(const std::string &fileName)
    {
        return pluginDirectory() / "models" / fileName;
    }

    std::string toDisplayString(const fs::path &path)
    {
        const auto utf8 = path.u8string();
        return std::string(utf8.begin(), utf8.end());
    }
} // namespace raft::paths
