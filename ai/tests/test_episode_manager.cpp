#include "../../src/ai_bridge/input_controller.h"
#include <iostream>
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
    bridge b;
    input_session session;
    session.configure( true );
    b.connect();
    check( b.request_reset( "x", 0 ).status == "not_available", "unmanaged world protected" );
    b.configure_episodes( true, true );
    check( b.auto_restart() && b.request_reset( "initial", 0 ).status == "busy",
           "initial generation not duplicated" );
    b.set_episode_seed( 0 );
    b.publish_frame( *pixels( 99 ) );
    session.begin_world( b );
    check( !b.latest_frame(), "old live image cleared" );
    session.boundary( b, pixels( 1 ), 10, "test" );
    const auto first = b.get_status().episode;
    check( b.observe()->request.step == 0 && b.observe()->data.seed == 0, "initial seed zero" );

    command death{ first, 1, 42 };
    check( b.submit( death ).code == outcome::accepted && session.take( b, 10 ), "death action" );
    session.terminal( b, pixels( 2 ), 20, "test", true );
    check( b.observe()->data.terminated && !b.get_status().ready, "terminal before ACK" );
    check( b.submit( death ).code == outcome::completed, "terminal retry before reset" );
    check( b.request_reset( "a", first ).status == "accepted", "terminal acknowledged" );
    check( b.request_reset( "a", first ).status == "in_progress", "duplicate reset" );
    check( b.request_reset( "a", first + 1 ).status == "conflicting_reset", "ID conflict" );
    check( b.request_reset( "b", first ).status == "busy", "concurrent reset blocked" );
    check( b.take_reset() && !b.take_reset(), "reset taken once" );
    check( b.observe()->data.terminated, "terminal retained while generating" );
    b.set_episode_seed( 12345 );
    session.begin_world( b );
    session.boundary( b, pixels( 3 ), 5, "test" );
    const auto second = b.get_status().episode;
    const auto response = b.request_reset( "a", first );
    check( second == first + 1 && response.status == "completed" &&
           response.value->request.episode == second && response.value->data.rgb[0] == 3 &&
           response.value->data.seed == 12345, "reset cached new initial observation" );
    check( b.submit( death ).code == outcome::completed, "terminal retry after new initial" );
    check( b.request_reset( "stale", first ).status == "wrong_episode", "stale reset" );

    command live{ second, 1, 42 };
    check( b.submit( live ).code == outcome::accepted && session.take( b, 5 ), "live action" );
    check( b.request_reset( "b", second ).status == "accepted", "live reset" );
    session.terminal( b, pixels( 4 ), 9, "test", false );
    check( b.observe()->data.truncated && !b.observe()->data.terminated &&
           b.observe()->data.reason == "reset", "reset truncates active action" );
    check( b.take_reset(), "live reset taken" );
    b.generation_failed( "no start location" );
    check( b.request_reset( "b", second ).error == "no start location", "failure cached" );
    check( b.request_reset( "c", second ).status == "accepted" && b.take_reset(), "retry explicit" );
    session.begin_world( b );
    session.boundary( b, pixels( 5 ), 3, "test" );
    const auto third = b.get_status().episode;
    check( b.request_reset( "c", second ).status == "completed", "retry initial" );
    check( b.submit( { third, 1, 42 } ).code == outcome::accepted, "pending action" );
    check( b.request_reset( "d", third ).status == "accepted" && !session.take( b, 3 ),
           "reset cancels unissued action" );
    session.terminal( b, pixels( 6 ), 3, "test", false );
    check( b.observe()->request.step == 0 && b.observe()->data.truncated &&
           b.observe()->data.reason == "reset", "actionless reset notification" );
    check( session.world_steps() == 0, "no invented action" );
    check( b.take_reset(), "final reset taken" );
    b.generation_failed( "storage unsafe", true );
    check( b.request_reset( "e", third ).error == "storage unsafe", "fatal refusal" );
    std::cout << "episode mailbox tests passed\n";
}
