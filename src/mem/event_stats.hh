#ifndef __MEM_EVENT_STATS_HH__
#define __MEM_EVENT_STATS_HH__
#include <string>
#include <unordered_map>
#include "base/statistics.hh"
#include "mem/packet.hh"
#include "sim/system.hh"

namespace gem5 {
// Request counts and cumulative response times are recorded independently
// at each level; accumulated time intervals may overlap.
struct RequestEventStats : statistics::Group {
    statistics::Vector counts, waitTicks, completed, cancelled, readCounts, writeCounts, sources;
    statistics::Scalar readWaitTicks, writeWaitTicks, faultCount;
    statistics::Scalar inflightAtReset, inflight, duplicateBegins;
    struct Pending { Tick begin; unsigned outcome; bool write; };
    Tick resetTick = curTick();
    std::unordered_map<RequestPtr, Pending> pending;
    RequestEventStats(statistics::Group *parent, const char *name = "events")
      : statistics::Group(parent, name),
        ADD_STAT(counts, statistics::units::Count::get(), "Mutually exclusive request outcomes"),
        ADD_STAT(waitTicks, statistics::units::Tick::get(), "Cumulative request latency by outcome; not CPU stall time"),
        ADD_STAT(completed, statistics::units::Count::get(), "Completed requests contributing latency by outcome"),
        ADD_STAT(cancelled, statistics::units::Count::get(), "Cancelled requests without a response; excluded from completed latency"),
        ADD_STAT(readCounts, statistics::units::Count::get(), "Read outcomes"),
        ADD_STAT(writeCounts, statistics::units::Count::get(), "Write outcomes"),
        ADD_STAT(sources, statistics::units::Count::get(), "Instruction/data/PTE/prefetch/writeback requests at this level"),
        ADD_STAT(readWaitTicks, statistics::units::Tick::get(), "Cumulative read latency"),
        ADD_STAT(writeWaitTicks, statistics::units::Tick::get(), "Cumulative write latency"),
        ADD_STAT(faultCount, statistics::units::Count::get(), "Requests completing with faults"),
        ADD_STAT(inflightAtReset, statistics::units::Count::get(), "Requests carried across the last statistics reset"),
        ADD_STAT(inflight, statistics::units::Count::get(), "Tracked requests awaiting completion or cancellation at dump"),
        ADD_STAT(duplicateBegins, statistics::units::Count::get(), "Duplicate registrations of an already tracked request; should be zero") {
        counts.init(5); waitTicks.init(5); sources.init(5); completed.init(5); cancelled.init(5); readCounts.init(5); writeCounts.init(5);
        const char *names[] = {"hit", "pending_fill", "miss", "queued_recheck", "bypass"};
        for (unsigned i = 0; i < 5; ++i) { counts.subname(i, names[i]); waitTicks.subname(i, names[i]); completed.subname(i, names[i]); cancelled.subname(i, names[i]); readCounts.subname(i, names[i]); writeCounts.subname(i, names[i]); }
        const char *src[] = {"instruction", "data", "page_table", "prefetch", "writeback"};
        for (unsigned i = 0; i < 5; ++i) sources.subname(i, src[i]);
    }
    static unsigned packetSource(PacketPtr pkt) {
        if (pkt->isWriteback()) return 4;
        // Lower-level caches change prefetch Packets to ordinary reads, but
        // the original Request retains its software-prefetch flag or hardware
        // prefetch taskId. The current command alone cannot identify the source.
        if (pkt->cmd.isHWPrefetch() || pkt->cmd.isSWPrefetch() ||
            pkt->req->isPrefetch() ||
            pkt->req->taskId() == context_switch_task_id::Prefetcher) return 3;
        return pkt->req->isInstFetch() ? 0 : 1;
    }
    static unsigned source(PacketPtr pkt, System *system) {
        const unsigned src = packetSource(pkt);
        if (src != 1) return src;
        const auto &name = system->getRequestorName(pkt->req->requestorId());
        if (name.find("walker") != std::string::npos || name.find("ptw") != std::string::npos) return 2;
        return src;
    }
    void record(unsigned outcome, unsigned src, bool write, Tick latency) {
        ++counts[outcome]; ++completed[outcome]; ++(write ? writeCounts : readCounts)[outcome]; ++sources[src]; waitTicks[outcome] += latency;
        (write ? writeWaitTicks : readWaitTicks) += latency;
    }
    void begin(PacketPtr pkt, System *system, unsigned outcome) {
        if (!pkt->isRead() && !pkt->isWrite()) return;
        if (!pkt->needsResponse()) { record(outcome, source(pkt, system), pkt->isWrite(), 0); return; }
        const auto [it, inserted] = pending.emplace(
            pkt->req, Pending{curTick(), outcome, pkt->isWrite()});
        // Do not double-count or overwrite the initial arrival time;
        // expose duplicate registration to regression checks.
        if (!inserted) { ++duplicateBegins; return; }
        ++counts[outcome]; ++(pkt->isWrite() ? writeCounts : readCounts)[outcome]; ++sources[source(pkt, system)];
    }
    void complete(const RequestPtr &req, Tick end) {
        auto it = pending.find(req);
        if (it == pending.end()) return;
        const auto &p = it->second;
        const auto duration = end > p.begin ? end - p.begin : 0;
        ++completed[p.outcome];
        waitTicks[p.outcome] += duration;
        (p.write ? writeWaitTicks : readWaitTicks) += duration;
        pending.erase(it);
    }
    void cancel(const RequestPtr &req) {
        auto it = pending.find(req);
        if (it == pending.end()) return;
        // Cancelled requests receive no response; do not invent a completion
        // or fill latency.
        ++cancelled[it->second.outcome];
        pending.erase(it);
    }
    void preDumpStats() override {
        statistics::Group::preDumpStats();
        inflight = pending.size();
    }
    void resetStats() override {
        statistics::Group::resetStats();
        resetTick = curTick();
        // Retain in-flight requests, but count only waits after the ROI reset.
        for (auto &[req, p] : pending) p.begin = curTick();
        inflightAtReset = pending.size();
    }
};
} // namespace gem5
#endif
