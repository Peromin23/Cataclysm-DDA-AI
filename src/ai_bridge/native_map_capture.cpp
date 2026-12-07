#include "native_map_capture.h"
#include "ascii_scene.h"
#include "capture_profile.h"
#include "frame_capture.h"
#include "native_ascii_cells.h"

#include "../avatar.h"
#include "../creature.h"
#include "../cursesdef.h"
#include "../debug.h"
#include "../game.h"
#include "../map.h"
#include "../messages.h"
#include "../output.h"
#include "../path_info.h"
#include "../rng.h"

#include <exception>
#include <filesystem>
#include <ostream>
#include <utility>

namespace cdda_ai
{
namespace
{
thread_local std::filesystem::path dump_path;

// The native ASCII path has a few cosmetic RNG calls; stable_symbols
// prevents its explicit random glyphs. Preserve the engine as an additional
// safeguard for incidental calls in native symbol/visibility helpers.
class preserve_rng
{
    public:
        preserve_rng() : saved_( rng_get_engine() ) {}
        ~preserve_rng() { rng_get_engine() = saved_; }
        preserve_rng( const preserve_rng & ) = delete;
        preserve_rng &operator=( const preserve_rng & ) = delete;
    private:
        cata_default_random_engine saved_;
};
}

void configure_native_map_dump( std::filesystem::path path )
{
    dump_path = std::move( path );
}

catacurses::window build_native_local_map( game &session, const map &here,
        const tripoint_bub_ms &center, int cols, int rows )
{
    preserve_rng rng_guard;
    // Explicit sizes, origin zero: this private curses cell window is
    // never registered with ui_manager or refreshed into the human renderer.
    const auto cells = catacurses::newwin( rows, cols, point::zero );
    werase( cells );
    avatar &player = get_avatar();
    here.draw_ascii_observation( cells, center );
    for( const Creature &critter : session.all_creatures() ) {
        const tripoint_bub_ms pos = critter.pos_bub( here );
        if( pos.z() != center.z() ) {
            continue;
        }
        const point at( cols / 2 + pos.x() - center.x(), map_rows / 2 + pos.y() - center.y() );
        if( at.x < 0 || at.x >= cols || at.y < 0 || at.y >= map_rows ) {
            continue;
        }
        // No debug visibility, no hidden creature position. The regular
        // ASCII renderer also allows the player's own symbol.
        if( &critter != &player && !player.sees( here, critter ) ) {
            continue;
        }
        if( critter.is_symbol_highlighted() ) {
            mvwputch_hi( cells, at, critter.basic_symbol_color(), critter.symbol() );
        } else {
            mvwputch( cells, at, critter.symbol_color(), critter.symbol() );
        }
    }
    return cells;
}

void maybe_dump_native_map( game &session, const map &here )
{
    if( dump_path.empty() ) {
        return;
    }
    try {
        preserve_rng rng_guard;
        constexpr int cols = capture_profile::width / capture_profile::cell_width;
        constexpr int rows = capture_profile::height / capture_profile::cell_height;
        constexpr int log_rows = 6;
        constexpr int map_rows = rows - log_rows;
        const auto cells = build_native_local_map( session, here,
                           get_avatar().pos_bub( here ), cols, map_rows );
        ascii_scene scene;
        place_native_ascii_window( scene, cells, 0, 0 );
        const auto log = catacurses::newwin( log_rows, cols, point::zero );
        werase( log );
        Messages::draw_ascii_observation( log );
        place_native_ascii_window( scene, log, 0, map_rows );
        frame_capture backend;
        const auto result = backend.capture( [&]( SDL_Renderer &r ) {
            render_native_ascii_scene( r, scene, PATH_INFO::fontdir() + "unifont.ttf" );
            return true;
        }, "diagnostic-native-map-log-v0" );
        // Diagnostic only. Do not call bridge.begin_episode/finish with
        // these pixels: menus, status panels, overmap and special vision are absent.
        frame_capture::save_bmp( result, dump_path );
    } catch( const std::exception &err ) {
        DebugLog( D_ERROR, D_MAIN ) << "AI native map diagnostic disabled: " << err.what();
        dump_path.clear();
    }
}
} // namespace cdda_ai
