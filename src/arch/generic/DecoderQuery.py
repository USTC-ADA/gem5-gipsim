"""Declare a SimObject for batch queries against gem5's compiled ISA decoders.

This object passes externally supplied instruction encodings to the decoder
and writes StaticInst/micro-op metadata as JSONL. It does not execute
instructions, collect retirement traces, or form part of the simulated hardware.
"""

from m5.objects.InstDecoder import InstDecoder
from m5.params import Param
from m5.SimObject import SimObject


class DecoderQuery(SimObject):
    type = "DecoderQuery"
    cxx_class = "gem5::DecoderQuery"
    cxx_header = "arch/generic/decoder_query.hh"

    decoder = Param.InstDecoder("gem5 ISA decoder used by the query")
    isa_name = Param.String("x86_64, aarch64, or rv64gc")
    input_file = Param.String("tab-separated encoding id and bytes")
    output_file = Param.String("JSON-lines decoder metadata output")
