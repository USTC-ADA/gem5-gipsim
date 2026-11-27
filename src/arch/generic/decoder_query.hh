/*
 * DecoderQuery is a decode-only batch query tool. It passes externally supplied
 * instruction encodings to gem5's compiled ISA decoder and returns
 * StaticInst/micro-op metadata. It does not execute instructions, collect
 * retirement traces, or form part of the simulated hardware configuration.
 */

#ifndef __ARCH_GENERIC_DECODER_QUERY_HH__
#define __ARCH_GENERIC_DECODER_QUERY_HH__

#include <string>

#include "params/DecoderQuery.hh"
#include "sim/sim_object.hh"

namespace gem5
{

class InstDecoder;

/**
 * Decode-only batch query object for gipsim's ISA description generator.
 *
 * startup() reads encoding IDs and instruction bytes line by line, invokes
 * gem5's own decoder, expands ordinary macro-ops and reachable x86 microcode
 * ROM blocks, and writes the query results as JSONL. It does not execute
 * instructions or form part of the simulated hardware configuration.
 */
class DecoderQuery : public SimObject
{
  public:
    PARAMS(DecoderQuery);

    /** Save the decoder and batch I/O parameters; startup() runs the queries. */
    explicit DecoderQuery(const Params &params);

    /** Run all queries, write the results, and end the decode-only simulation. */
    void startup() override;

  private:
    /** The gem5 ISA decoder receiving the batch queries. */
    InstDecoder *decoder;
    /** x86_64, aarch64, or rv64gc. */
    const std::string isaName;
    /** Input containing tab-separated encoding IDs and hexadecimal bytes. */
    const std::string inputFile;
    /** JSONL output containing the query results. */
    const std::string outputFile;
};

} // namespace gem5

#endif // __ARCH_GENERIC_DECODER_QUERY_HH__
