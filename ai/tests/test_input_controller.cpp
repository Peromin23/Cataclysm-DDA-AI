#include "../../src/ai_bridge/input_controller.h"
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>

using namespace cdda_ai;

void check( bool ok, const char *why ) {
    if( !ok ) {
        throw std::runtime_error( why );
    }
}
auto pixels( std::uint8_t value ) {
    return std::make_shared<const std::vector<std::uint8_t>>( frame_bytes, value );
}
int main() {
    frame_wait_watchdog watchdog;
    using namespace std::chrono;
    const auto t = frame_wait_watchdog::clock::time_point{};
    check( !watchdog.expired( false, t ), "idle has no watchdog" );
    check( !watchdog.expired( true, t ), "first missing frame" );
    check( !watchdog.expired( true, t + seconds( 14 ) ), "retry allowed" );
    check( watchdog.expired( true, t + seconds( 15 ) ), "frame retry bounded" );
    check( !watchdog.expired( false, t + seconds( 16 ) ), "clear after frame or manual" );
    check( !watchdog.expired( true, t + seconds( 100 ) ), "new boundary new timeout" );
    check( action_keys.size() == 136, "manifest size" );
    check( action_manifest_version == 1, "manifest version" );
    check( action_at( 0 )->name == "SPACE", "first action" );
    check( !action_at( 136 ) && !action_at( std::numeric_limits<std::uint32_t>::max() ),
           "out-of-range actions" );
    std::set<std::string_view> names;
    for( unsigned i = 0; i < action_keys.size(); ++i ) {
        const auto *key = action_at( i );
        check( names.insert( key->name ).second, "unique name" );
        if( i < 95 ) {
            check( key->keychar == static_cast<int>( 32 + i ) && key->text.size() == 1,
                   "printable ASCII identity" );
        }
    }
    const auto *upper = action_at( 'A' - 32 );
    const auto *lower = action_at( 'a' - 32 );
    check( upper->keycode == 'a' && upper->shift && !lower->shift, "case handling" );
    check( action_at( '?' - 32 )->keycode == '/' && action_at( '?' - 32 )->shift,
           "shifted punctuation" );
    check( action_at( '!' - 32 )->keycode == '1', "shifted digit" );
    check( action_at( 120 )->name == "KP_0" && action_at( 120 )->keycode == 0x40000062,
           "keypad is independent" );
    check( action_at( 135 )->name == "KP_ENTER" && action_at( 135 )->keychar == 0x157,
           "keypad enter" );
    check( administrative_action( "save" ) && administrative_action( "debug_scent" ) &&
           administrative_action( "HELP_KEYBINDINGS" ) && administrative_action( "open_options" ),
           "admin actions" );
    check( !administrative_action( "QUIT" ) && !administrative_action( "pause" ) &&
           !administrative_action( "craft" ) && !administrative_action( "inventory" ),
           "ordinary game actions" );

    bridge b;
    input_session session;
    b.connect();
    session.begin_world( b );
    session.boundary( b, pixels( 0 ), 10, "test" );
    check( !session.owns_input( b ) && !b.get_status().ready, "view only" );
    session.end_world( b );
    session.configure( true );
    session.begin_world( b );
    check( session.owns_input( b ) && !b.get_status().ready, "waiting for initial frame" );
    session.boundary( b, nullptr, 10, "test" );
    check( !b.get_status().ready, "no synthetic frame" );
    session.boundary( b, pixels( 1 ), 10, "test" );
    auto s = b.get_status();
    check( s.ready && s.action_count == 136, "ready after first frame" );
    const auto episode = s.episode;
    const command a{ episode, 1, 42 }, twice{ episode, 2, 42 };
    check( b.submit( a ).code == outcome::accepted, "first key" );
    check( session.take( b, 10 )->same( a ), "one key issued" );
    check( !session.take( b, 10 ), "cannot issue active key twice" );
    session.boundary( b, pixels( 2 ), 13, "test" );
    const auto result = b.observe();
    check( result->data.elapsed_seconds == 3 && result->data.reward == 0 &&
           result->data.rgb[0] == 2, "step result with neutral reward" );
    check( b.submit( a ).code == outcome::completed, "network duplicate" );
    check( !session.take( b, 13 ), "duplicate not issued" );
    check( b.submit( twice ).code == outcome::accepted, "intentional repeat" );
    session.toggle_pause( b );
    check( session.paused( b ) && !session.take( b, 13 ), "pause prevents key" );
    session.toggle_pause( b );
    check( session.take( b, 13 )->same( twice ), "repeat emitted after resume" );
    session.toggle_manual( b );
    check( b.manual_pending(), "active manual handoff requested" );
    session.boundary( b, pixels( 3 ), 15, "test" );
    check( !b.manual_pending(), "manual handoff finalized" );
    check( b.observe()->data.truncated && !session.owns_input( b ), "manual truncation" );
    session.toggle_manual( b );
    session.boundary( b, pixels( 4 ), 20, "test" );
    s = b.get_status();
    check( s.episode != episode && s.next_step == 1 && s.ready, "new segment" );
    check( b.submit( twice ).code == outcome::wrong_episode, "old episode rejected" );
    const command dead{ s.episode, 1, 42 };
    check( b.submit( dead ).code == outcome::accepted && session.take( b, 20 ), "terminal key" );
    session.terminal( b, pixels( 5 ), 21, "test", true );
    check( b.observe()->data.terminated && !b.observe()->data.truncated &&
           b.observe()->data.rgb[0] == 5 && !b.get_status().world_loaded &&
           !session.owns_input( b ), "terminal frame retained" );

    bridge disconnected;
    input_session other;
    other.configure( true );
    disconnected.connect();
    other.begin_world( disconnected );
    other.boundary( disconnected, pixels( 6 ), 1, "test" );
    auto ds = disconnected.get_status();
    const command pending{ ds.episode, 1, 0 };
    check( disconnected.submit( pending ).code == outcome::accepted, "pending" );
    disconnected.disconnect();
    check( other.paused( disconnected ) && !other.take( disconnected, 1 ), "disconnect" );
    other.toggle_manual( disconnected );
    check( !other.owns_input( disconnected ) && !other.paused( disconnected ),
           "physical override without client" );
    disconnected.connect();
    other.toggle_manual( disconnected );
    other.boundary( disconnected, pixels( 7 ), 2, "test" );
    check( disconnected.get_status().episode != ds.episode &&
           !other.take( disconnected, 2 ), "old pending key cancelled" );

    std::cout << "Input controller tests passed\n";
}
