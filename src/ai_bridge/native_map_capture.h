#pragma once

#include <filesystem>
#include "../coords_fwd.h"
namespace catacurses { class window; }

class game;
class map;

namespace cdda_ai
{
// Operator-only diagnostic. Empty path disables it. The diagnostic is never
// published as an RL observation; it covers the native local map and message log, not all UI.
void configure_native_map_dump( std::filesystem::path path );
catacurses::window build_native_local_map( game &session, const map &here,
        const tripoint_bub_ms &center, int cols, int rows );
void maybe_dump_native_map( game &session, const map &here );
} // namespace cdda_ai
