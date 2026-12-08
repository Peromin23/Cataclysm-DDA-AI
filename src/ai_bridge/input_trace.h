#pragma once
#include <string_view>

namespace cdda_ai
{
// Main-thread diagnostic only. Opt in with CDDA_AI_TRACE_INPUT=1.
// Text stages/semantic actions, no pixels, no external input or tokens.
void trace_input( std::string_view stage, std::string_view detail = {} ) noexcept;
}
