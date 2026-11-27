/*
 * GipsimTracer public interface and runtime state.
 *
 * Responsibilities are split across three translation units:
 *   - gipsim_tracer.cc: ROI lifecycle and retirement/fault/fetch entry points;
 *   - gipsim_tracer_isa.cc: ISA recognition, macro-op aggregation, and micro-op
 *     path normalization;
 *   - gipsim_tracer_output.cc: record commitment, checkpoint construction, and
 *     file serialization.
 */

#ifndef __CPU_GIPSIM_TRACER_HH__
#define __CPU_GIPSIM_TRACER_HH__

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "enums/OpClass.hh"
#include "params/GipsimTracer.hh"
#include "sim/insttracer.hh"

namespace gem5::trace
{

class GipsimTracer;

/**
 * Dynamic record for one execution of a gem5 StaticInst.
 *
 * BaseSimpleCPU::preExecute() creates this record for the current StaticInst
 * after decoding and before execution. For a non-macro-op, staticInst is the
 * architectural instruction. For a macro-op, each dynamic micro-op has its own
 * record, with macroStaticInst referring to the same architectural instruction.
 *
 * AtomicSimpleCPU then fills the base InstRecord with instruction bytes and
 * the physical address of the first byte from the real fetch transaction.
 * setFetchedInstruction() immediately calls onFetchedInstruction(), allowing
 * the previous retired branch to receive the real fetch result before the next
 * fetched instruction executes. During execution, SimpleExecContext supplies
 * the execution and memory-access predicates. AtomicSimpleCPU's data-access
 * paths supply a single physical address and read/write values after the whole
 * logical memory access completes. Internal CPU transactions, such as
 * cache-line packets, are not exposed in this record.
 *
 * postExecute() calls dump(): normally completed records go to retire() for
 * aggregation, while real faults go to discardFaulting() to clear the same
 * context's incomplete macro-op. The CPU then destroys this object. ROI
 * activation is frozen at construction to avoid collecting executions that
 * cross ROI boundaries incorrectly.
 */
class GipsimTracerRecord : public InstRecord
{
  public:
    /** Create a dynamic execution record and freeze its initial ROI state. */
    GipsimTracerRecord(GipsimTracer &tracer, Tick when, ThreadContext *tc,
                       const StaticInstPtr static_inst,
                       const PCStateBase &pc,
                       const StaticInstPtr macro_static_inst,
                       bool roi_active)
        : InstRecord(when, tc, static_inst, pc, macro_static_inst),
          tracer(tracer), roiActiveAtCreation(roi_active)
    {}

    /** Submit this successful retirement or fault record to its tracer. */
    void dump() override;

    /** Request fault callbacks to discard incomplete macro-op aggregation. */
    bool needsFaultNotification() const override { return true; }

    /** Return the ROI state at record creation, rather than at dump time. */
    bool wasROIActive() const { return roiActiveAtCreation; }

  private:
    /** Fill the previous retired branch's br_paddr when its context fetches. */
    void onFetchedInstruction() override;

    GipsimTracer &tracer;
    const bool roiActiveAtCreation;
};

/**
 * InstTracer converting gem5's retired instructions to gipsim-microop-trace.
 *
 * Trace generation proceeds as follows:
 *
 * 1. A simulation event handler calls startROI(). The first call creates each
 *    core's checkpoint zero; later calls are idempotent. If a just-retired
 *    workbegin triggered the handler, that instruction becomes the first ROI
 *    record. workend also retires and is recorded before the handler ends ROI.
 * 2. The CPU creates a GipsimTracerRecord for each dynamic StaticInst and fills
 *    it with the real fetch physical address, instruction bytes, predicates,
 *    and completed logical memory accesses during execution.
 * 3. dump() sends successful retirement records to retire(). gem5 micro-ops of
 *    the same architectural instruction are aggregated by context; faults
 *    discard incomplete aggregation through discardFaulting().
 * 4. The ISA layer selects audited dynamic paths from the actual retirement
 *    sequence. Each completed REP iteration immediately produces one trace
 *    instruction; an ordinary macro-op does so after its last micro-op retires.
 * 5. emitInstruction() checks the one-to-one mapping between memory micro-ops
 *    and logical accesses, applies any required ISA operand ordering, and
 *    builds branch/memory streams and cross-core dependency checkpoints.
 *    internUops() compares only the final uop contents, not the ISA, PC, or
 *    instruction encoding. Even different encodings reuse a global uops entry
 *    across instructions and cores when type, exec_type, srcs, dsts, and
 *    successors are identical.
 * 6. For workend or the tracer's global max_instructions limit, an external
 *    event handler calls endROI(). finalize() cleans up checkpoints, then
 *    writeTrace() writes the results to trace_dir in one pass.
 *
 * The tracer records only normal retirement paths. Incomplete macro-ops at ROI
 * boundaries and faulting attempts are excluded from the output.
 */
class GipsimTracer : public InstTracer
{
  public:
    /** Read output directory, ISA, core count, and global limit parameters. */
    explicit GipsimTracer(const GipsimTracerParams &params);

    /** Finalize output on destruction if normal events have not ended ROI. */
    ~GipsimTracer() override;

    /** Create a record with Gipsim semantics for one dynamic StaticInst. */
    InstRecord *getInstRecord(
        Tick when, ThreadContext *tc, const StaticInstPtr static_inst,
        const PCStateBase &pc,
        const StaticInstPtr macro_static_inst = nullptr) override;

    /**
     * Start the single ROI. Only the first call takes effect. Repeated calls
     * during or after ROI are idempotent and do not reset collected state.
     */
    void startROI() override;

    /**
     * Called by the user handler after simulate() returns: stop accepting
     * retirement records, discard incomplete instructions, and generate the
     * final trace. If committed branches still lack their next real fetches,
     * resume simulation until those fetches arrive, without adding intervening
     * instructions to ROI. Do not call this interface recursively from an
     * event currently being processed by the CPU.
     */
    void endROI(const std::string &reason) override;

    /** Whether new retirement records are currently accepted. */
    bool roiActive() const { return active; }

    /** Accept one successfully retired StaticInst record. */
    void retire(const GipsimTracerRecord &record);

    /** Accept a fault and discard the same context's incomplete macro-op. */
    void discardFaulting(const GipsimTracerRecord &record);

    /** Fill br_paddr from the next real fetch, including fault/interrupt paths. */
    void observeFetch(const GipsimTracerRecord &record);

    /**
     * Intermediate trace representation of a gem5 micro-op.
     *
     * This type is public so the separate ISA normalization translation unit
     * can construct candidate paths. It is not a SimObject configuration API.
     */
    struct NormalizedMicroOp
    {
        /** Create an intermediate micro-op with memory and control classes. */
        NormalizedMicroOp(std::string memory, std::string control)
            : memory(std::move(memory)), control(std::move(control))
        {}

        /** "none", "load", "store", or "atomic". */
        std::string memory;
        /** "none", "internal", "conditional", or "unconditional". */
        std::string control;
        /** Execution class mapped to the target ISA's exec_type ABI. */
        uint32_t execType = 0;
        /** Input and output dependencies using gipsim architectural IDs. */
        std::vector<uint32_t> srcs;
        std::vector<uint32_t> dsts;
        /** Relative successor edges derived from gem5 internal temporaries. */
        std::vector<uint32_t> successors;
        /** Whether this micro-op is an AArch64 predicated memory candidate. */
        bool predicatedMemory = false;
        /** Whether the predicate disabled this access in this execution. */
        bool inactiveMemory = false;
        /**
         * gem5 internal registers without architectural trace IDs. After
         * selecting the final path, use them to compute successors, then
         * discard them without writing them to the output files.
         */
        std::vector<uint64_t> internalSrcs;
        std::vector<uint64_t> internalDsts;
    };

  private:
    /** Indices into three parallel output streams at one logical position. */
    struct IndexTriple
    {
        size_t instr = 0;
        size_t memPaddr = 0;
        size_t brPaddr = 0;
    };

    /** One committed architectural instruction in the instr stream. */
    struct InstrRecord
    {
        Addr ppc;
        uint32_t size;
        int32_t uopsIdx;
    };

    /** Local stream position and an optional cross-core release source. */
    struct DependencyCheckpoint
    {
        IndexTriple idx;
        std::optional<std::pair<uint32_t, size_t>> from;
    };

    /**
     * An architectural instruction aggregated by context but not yet fully
     * committed. Each memory entry comes from a dynamic micro-op that completed
     * an active memory access. One architectural instruction can contain
     * several such micro-ops, so memory remains a vector.
     */
    struct PendingInstruction
    {
        ThreadContext *thread = nullptr;
        Addr pc = 0;
        Addr ppc = 0;
        std::vector<uint8_t> encoding;
        std::vector<InstRecord::MemoryAccess> memory;
        std::vector<NormalizedMicroOp> microops;
        unsigned repeatMemoryOperations = 0;
        unsigned currentRepeatMemoryOperations = 0;
        uint64_t repeatIterationsEmitted = 0;
        uint8_t bitScanKind = 0;
        uint8_t x86DynamicKind = 0;
        bool iret = false;
        bool branch = false;
        bool unconditionalBranch = false;
        bool conditionalMemory = false;
        bool acquire = false;
        bool release = false;
        bool valid = false;
    };

    /** A core's committed output streams and temporary dependency state. */
    struct CoreOutput
    {
        std::vector<InstrRecord> instr;
        std::vector<Addr> memPaddr;
        std::vector<Addr> brPaddr;
        std::vector<IndexTriple> periodCheckpoints;
        std::vector<DependencyCheckpoint> dependencyCheckpoints;
        uint64_t instructionsSincePeriod = 0;
        bool completedReleaseBarrier = false;
        bool previousLoadValid = false;
        InstRecord::MemoryAccess previousLoad;
    };

    /** A retired cross-core release available for matching later acquires. */
    struct ReleaseRecord
    {
        Addr pa;
        std::vector<uint8_t> value;
        /** Empty means all bytes are valid; inactive lanes never match. */
        std::vector<bool> byteEnable;
        unsigned core;
        size_t checkpoint;
        /** Whether at least one acquire checkpoint references this release. */
        bool referencedByAcquire = false;
    };

    /** Address slot for a retired branch awaiting its context's next fetch. */
    struct PendingBranch
    {
        unsigned core;
        size_t index;
    };

    /** Directory containing all trace files. */
    const std::string traceDirectory;
    /** ISA name used by the trace ABI. */
    const std::string isa;
    /** Number of CPU cores sharing this tracer. */
    const unsigned numCores;
    /** Maximum trace instruction count across all cores; zero is unlimited. */
    const uint64_t maxInstructions;

    std::vector<CoreOutput> outputs;
    std::vector<std::vector<NormalizedMicroOp>> globalUops;
    std::unordered_map<std::string, int32_t> globalUopsIndexes;
    std::vector<ReleaseRecord> releases;
    bool active = false;
    bool started = false;
    bool finalized = false;
    uint64_t sequence = 0;
    std::map<int, PendingInstruction> pending;
    /** Retain the retired workbegin until ROI starts, but no other boot code. */
    PendingInstruction beginMarker;
    /**
     * Each context has at most one branch awaiting address completion. The
     * fetch callback consumes this slot before the next instruction executes,
     * so it is empty before another branch retires. Index by context rather
     * than the computed target PC.
     */
    std::map<int, PendingBranch> pendingBranches;
    bool instructionLimitPending = false;
    /** endROI() called from a stopped simulation's handler is
     * draining fetch. */
    bool roiEndPending = false;

    /** Initialize a pending architectural instruction from its first uop. */
    void beginPending(PendingInstruction &, const GipsimTracerRecord &,
                      const StaticInstPtr &architectural_inst);

    /**
     * Append a retired micro-op. Nonterminal REP iterations commit immediately
     * here; return whether that commit reaches the global instruction limit.
     */
    bool appendRecord(PendingInstruction &, const GipsimTracerRecord &);

    /** Complete an ordinary macro-op or the terminal segment of REP. */
    void finishPending(PendingInstruction &);

    /**
     * Commit a complete dynamic path to the output state and check the
     * instruction limit exactly once. The intermediate REP commit path or
     * ordinary/REP terminal path handles the result without double-counting.
     */
    bool emitInstruction(PendingInstruction &,
                         const std::vector<InstRecord::MemoryAccess> &,
                         Addr next_pc, int selector);

    /** Select and populate the final micro-op path using a dynamic selector. */
    std::vector<NormalizedMicroOp> selectedMicroops(
        const PendingInstruction &, int selector) const;

    /** Convert gem5 OpClass to the current ISA's exec_type ABI. */
    uint32_t mapExecType(enums::OpClass op_class) const;

    /** Identify workbegin for the external handler; the marker also retires. */
    bool isWorkBegin(const std::vector<uint8_t> &encoding) const;

    /** Whether a classified x86 dynamic instruction family is a far JMP. */
    static bool isX86FarJump(uint8_t kind);

    /** Select an audited IRET dynamic path from the actual retired shape. */
    int selectX86IretPath(const PendingInstruction &entry) const;

    /** Select other audited x86 dynamic paths from the actual retired shape. */
    int selectX86DynamicPath(const PendingInstruction &entry) const;

    /** Intern a micro-op array and return its global uops index. */
    int32_t internUops(std::vector<NormalizedMicroOp>);

    /** Return the current positions in the specified core's output streams. */
    IndexTriple currentCheckpoint(unsigned core) const;

    /** Use the original fetch for REP backedges; await real fetches otherwise. */
    void appendBranchAddress(PendingInstruction &, Addr target);

    /** Whether any branches still await their next real instruction fetch. */
    bool unresolvedBranches() const;

    /**
     * Called after emitInstruction() fully commits a logical instruction,
     * appends its memory/branch streams, and brings the global sequence to
     * maxInstructions. Immediately stop accepting retirement records and
     * discard incomplete macro-ops in every context. If committed branches
     * still await their next real fetches, retain fetch callbacks until every
     * address is filled, then raise the standard MAX_INSTS event. The external
     * handler subsequently calls endROI() to finish serialization.
     */
    void reachInstructionLimit();

    /** Compact dependency checkpoints and write the final results once. */
    void finalize();

    /** Serialize an address as a fixed-width hexadecimal string. */
    static std::string hexAddress(Addr);

    /** Write manifest, uops, and per-core stream files to traceDirectory. */
    void writeTrace() const;
};

} // namespace gem5::trace

#endif // __CPU_GIPSIM_TRACER_HH__
