#include "core/FlowCache.h"

namespace raft
{
    FlowCache &FlowCache::instance()
    {
        static FlowCache cache;
        return cache;
    }

    std::optional<VectorFrame> FlowCache::find(std::uint64_t key)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto it = entries_.begin(); it != entries_.end(); ++it)
        {
            if (it->first == key)
            {
                entries_.splice(entries_.begin(), entries_, it); // mark as recent
                return entries_.front().second;
            }
        }
        return std::nullopt;
    }

    void FlowCache::insert(std::uint64_t key, VectorFrame frame)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        entries_.remove_if([key](const auto &e) { return e.first == key; });
        entries_.emplace_front(key, std::move(frame));
        while (entries_.size() > kCapacity)
            entries_.pop_back();
    }

    void FlowCache::clear()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        entries_.clear();
    }
} // namespace raft
