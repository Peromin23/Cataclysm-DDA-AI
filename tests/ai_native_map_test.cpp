#if defined(TILES) && defined(CDDA_AI_BRIDGE)
#include <string>
#include <vector>

#include "ai_bridge/ascii_scene.h"
#include "ai_bridge/native_ascii_cells.h"
#include "avatar.h"
#include "cata_catch.h"
#include "coordinates.h"
#include "cursesdef.h"
#include "cursesport.h"
#include "enums.h"
#include "game.h"
#include "level_cache.h"
#include "lightmap.h"
#include "map.h"
#include "map_helpers.h"
#include "map_memory.h"
#include "messages.h"
#include "rng.h"

TEST_CASE( "ai_native_ascii_map_does_not_memorize_or_consume_rng",
           "[tiles][ai][frame_capture]" )
{
    clear_map();
    avatar &player = get_avatar();
    map &here = get_map();
    const tripoint_bub_ms center( 60, 60, 0 );
    player.setpos( here, center );
    player.clear_map_memory();
    player.prepare_map_memory_region( here.get_abs( center - tripoint_rel_ms( 40, 20, 0 ) ),
                                      here.get_abs( center + tripoint_rel_ms( 40, 20, 0 ) ) );
    here.build_map_cache( center.z() );
    here.update_visibility_cache( center.z() );
    // This test checks the draw stage, not the visibility algorithm. Give the
    // center and its neighbor explicit visible/hidden cache entries.
    auto &light = here.access_cache( center.z() ).visibility_cache;
    const auto hidden = center + tripoint::east;
    light[center.x()][center.y()] = lit_level::LIT;
    light[hidden.x()][hidden.y()] = lit_level::BLANK;
    REQUIRE( here.get_visibility( light[center.x()][center.y()],
                                 here.get_visibility_variables_cache() ) == visibility_type::CLEAR );
    const auto hidden_visibility = here.get_visibility( light[hidden.x()][hidden.y()],
                                   here.get_visibility_variables_cache() );
    REQUIRE( ( hidden_visibility == visibility_type::HIDDEN ||
               hidden_visibility == visibility_type::DARK ) );

    player.memorize_symbol( here.get_abs( center ), 'Q' );
    player.memorize_symbol( here.get_abs( hidden ), 'M' );
    const memorized_tile before = player.get_memorized_tile( here.get_abs( center ) );
    const memorized_tile hidden_before = player.get_memorized_tile( here.get_abs( hidden ) );
    here.memory_cache_ter_set_dirty( center, true );

    const auto rng_before = rng_get_engine();
    constexpr int cols = cdda_ai::ascii_scene::cols;
    constexpr int rows = cdda_ai::ascii_scene::rows;
    const auto first = catacurses::newwin( rows, cols, point::zero );
    const auto second = catacurses::newwin( rows, cols, point::zero );
    here.draw_ascii_observation( first, center );
    here.draw_ascii_observation( second, center );
    CHECK( rng_get_engine() == rng_before );
    CHECK( player.get_memorized_tile( here.get_abs( center ) ) == before );
    CHECK( player.get_memorized_tile( here.get_abs( hidden ) ) == hidden_before );
    CHECK( here.memory_cache_ter_is_dirty( center ) );

    cdda_ai::ascii_scene a;
    cdda_ai::ascii_scene b;
    cdda_ai::place_native_ascii_window( a, first, 0, 0 );
    cdda_ai::place_native_ascii_window( b, second, 0, 0 );
    for( int y = 0; y < rows; ++y ) {
        for( int x = 0; x < cols; ++x ) {
            REQUIRE( a.at( x, y ) == b.at( x, y ) );
        }
    }
    // Hidden square may show saved memory, never the current map terrain.
    if( hidden_before.symbol == 'M' ) {
        CHECK( a.at( cols / 2 + 1, rows / 2 ).text == "M" );
    } else {
        CHECK( a.at( cols / 2 + 1, rows / 2 ).text == " " );
    }
    player.clear_map_memory();
}
TEST_CASE( "ai_native_ascii_log_does_not_consume_messages",
           "[tiles][ai][frame_capture]" )
{
    const auto window = catacurses::newwin( 6, 80, point::zero );
    Messages::clear_messages();
    Messages::add_msg( "AI capture log test" );
    const auto before = Messages::recent_messages( 1 );
    const bool unread = Messages::has_undisplayed_messages();
    const auto rng_before = rng_get_engine();
    Messages::draw_ascii_observation( window );
    CHECK( Messages::recent_messages( 1 ) == before );
    CHECK( Messages::has_undisplayed_messages() == unread );
    CHECK( rng_get_engine() == rng_before );
    Messages::clear_messages();
}
#endif
