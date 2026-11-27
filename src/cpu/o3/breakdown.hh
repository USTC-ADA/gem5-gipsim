#ifndef __CPU_O3_BREAKDOWN_HH__
#define __CPU_O3_BREAKDOWN_HH__

#include <array>
#include <map>
#include <memory>
#include "base/statistics.hh"
#include "sim/core.hh"
#include "sim/system.hh"

namespace gem5::o3 {
// Observe each cycle at commit; count I/O only when it blocks commit.
// An outstanding request alone does not imply a stall.
enum class CycleReason : unsigned { Commit, Execution, Memory, Fetch, Branch, Io, Sleep, Other, Count };
inline bool externalStall(CycleReason reason) { return reason == CycleReason::Io || reason == CycleReason::Sleep; }
// Keep I/O and sleep distinct internally to intersect all-core stalls;
// both map to other in the primary classification.
inline unsigned cycleCategory(CycleReason reason) {
    switch (reason) {
      case CycleReason::Commit: return 0;
      case CycleReason::Fetch:
      case CycleReason::Branch: return 1;
      case CycleReason::Execution:
      case CycleReason::Memory: return 2;
      case CycleReason::Io:
      case CycleReason::Sleep:
      case CycleReason::Other: return 3;
      case CycleReason::Count: return 4;
    }
    return 4;
}

class CoreBreakdownStats;
class SystemBreakdownStats : public statistics::Group {
  public:
    struct State { CoreBreakdownStats *stats; CycleReason reason; bool enabled;
        Tick changeAt = MaxTick; CycleReason next = CycleReason::Other;
    };
    std::map<int, State> cores;
    Tick last = curTick();
    statistics::Scalar elapsedTicks, allCoreStallTicks;
    explicit SystemBreakdownStats(System *system)
      : statistics::Group(system, "cycle_breakdown"),
        ADD_STAT(elapsedTicks, statistics::units::Tick::get(), "ROI elapsed ticks (breakdown definition v3; commit/empty/head_stall/other; stall included in other)"),
        ADD_STAT(allCoreStallTicks, statistics::units::Tick::get(), "All active O3 cores simultaneously stalled on IO or sleep") {}
    void account();
    void integrate(Tick duration);
    void resetStats() override {
        account(); statistics::Group::resetStats(); last = curTick();
    }
    void preDumpStats() override { account(); statistics::Group::preDumpStats(); }
    static SystemBreakdownStats & get(System *system) {
        static std::map<System *, std::unique_ptr<SystemBreakdownStats>> groups;
        auto & entry = groups[system];
        if (!entry) entry = std::make_unique<SystemBreakdownStats>(system);
        return *entry;
    }
};

// Global integration needs only each core's current state to account for
// simultaneous stalls, without writing a per-cycle log.
class CoreBreakdownStats : public statistics::Group {
  public:
    SystemBreakdownStats & global;
    int id;
    statistics::Vector stateTicks;
    statistics::Scalar stallTicks, nonFullStallTicks, allCoreStallOverlapTicks;
    CoreBreakdownStats(statistics::Group *parent, System *system, int core, bool enabled)
      : statistics::Group(parent, "breakdown"), global(SystemBreakdownStats::get(system)), id(core),
        ADD_STAT(stateTicks, statistics::units::Tick::get(), "Exclusive commit-side state durations"),
        ADD_STAT(stallTicks, statistics::units::Tick::get(), "This core stalled on IO or sleep"),
        ADD_STAT(nonFullStallTicks, statistics::units::Tick::get(), "This core stalled while at least one other core was not stalled"),
        ADD_STAT(allCoreStallOverlapTicks, statistics::units::Tick::get(), "This core's overlap with independently confirmed all-core stalls") {
        stateTicks.init(cycleCategory(CycleReason::Count));
        const char *names[] = {"commit", "empty", "head_stall", "other"};
        for (unsigned i = 0; i < cycleCategory(CycleReason::Count); ++i) stateTicks.subname(i, names[i]);
        global.account();
        global.cores[id] = {this, CycleReason::Other, enabled};
    }
    void state(CycleReason reason) {
        auto &s = global.cores.at(id);
        if (s.reason == reason && s.changeAt == MaxTick) return;
        global.account(); s.reason = reason; s.changeAt = MaxTick;
    }
    // Preserve the current commit cycle when the core stops after retiring an
    // instruction; account for stalls from the next cycle without new events.
    void defer(CycleReason reason, Tick when) {
        auto &s = global.cores.at(id); s.next = reason; s.changeAt = when;
    }
    CycleReason state() const { return global.cores.at(id).reason; }
    void enable(bool value) {
        global.account(); auto &s = global.cores.at(id); s.enabled = value; s.changeAt = MaxTick;
    }
    void resetStats() override { global.account(); statistics::Group::resetStats(); }
};

inline void SystemBreakdownStats::integrate(Tick duration) {
    if (!duration) return;
    bool any = false, all = true;
    for (const auto &[id, core] : cores) if (core.enabled) {
        any = true;
        all &= externalStall(core.reason);
    }
    if (any) elapsedTicks += duration;
    if (any && all) allCoreStallTicks += duration;
    for (const auto &[id, core] : cores) if (core.enabled) {
        core.stats->stateTicks[cycleCategory(core.reason)] += duration;
        if (externalStall(core.reason)) {
            core.stats->stallTicks += duration;
            if (all) core.stats->allCoreStallOverlapTicks += duration;
            else core.stats->nonFullStallTicks += duration;
        }
    }
}
inline void SystemBreakdownStats::account() {
    const Tick now = curTick();
    if (now == last) return;
    for (;;) {
        Tick boundary = now;
        for (const auto &[id, core] : cores) if (core.enabled) boundary = std::min(boundary, core.changeAt);
        integrate(boundary - last); last = boundary;
        for (auto &[id, core] : cores) if (core.changeAt <= boundary) {
            core.reason = core.next; core.changeAt = MaxTick;
        }
        if (boundary == now) break;
    }
}
} // namespace gem5::o3
#endif
