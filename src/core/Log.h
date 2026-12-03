#pragma once
// Console logger for development only.
//
// Production builds print NOTHING: unless the plugin is compiled with
// RAFT_VERBOSE_LOG (cmake -DRAFT_VERBOSE_LOG=ON), every log::info() call is
// compiled out. Errors the artist must see are reported through Op::error()
// in the node, never through the console.

#include <iostream>
#include <sstream>
#include <string>

namespace raft::log
{
#ifdef RAFT_VERBOSE_LOG
    constexpr bool kEnabled = true;
#else
    constexpr bool kEnabled = false;
#endif

    template <typename... Args>
    void info([[maybe_unused]] Args &&...args)
    {
        if constexpr (kEnabled)
        {
            std::ostringstream ss;
            ss << "[RaftVectors] ";
            (ss << ... << args);
            std::cout << ss.str() << std::endl;
        }
    }
} // namespace raft::log
