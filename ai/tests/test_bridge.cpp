#include "../../src/ai_bridge/bridge.h"
#include <iostream>
#include <stdexcept>
#include <thread>
#include <atomic>

using namespace cdda_ai;

void check( bool condition, const char *description ) {
    if( !condition ) {
        throw std::runtime_error( description );
    }
}
observation frame( std::uint8_t pixel = 0 ) {
    observation o;
    o.rgb.assign( frame_bytes, pixel );
    return o;
}

int main() {
    bridge b;
    b.connect();
    check( b.submit( { 1, 1, 0 } ).code == outcome::not_ready, "providers required" );
    check( !b.latest_frame(), "no fabricated initial image" );
    b.publish_frame( frame( 17 ).rgb );
    const auto first_live = b.latest_frame();
    check( first_live && first_live->at( 0 ) == 17, "live frame before episode" );
    check( !b.get_status().ready && !b.observe(), "live image does not enable actions" );
    b.publish_frame( frame( 42 ).rgb );
    check( first_live->at( 0 ) == 17 && b.latest_frame()->at( 0 ) == 42,
           "immutable live frame and replacement" );
    bool bad_size = false;
    try {
        b.publish_frame( { 1, 2, 3 } );
    } catch( const std::invalid_argument & ) {
        bad_size = true;
    }
    check( bad_size && b.latest_frame()->at( 0 ) == 42, "wrong size rejected" );
    auto episode = b.begin_episode( 5, frame() );
    const command first{ episode, 1, 2 }, second{ episode, 2, 2 };
    check( b.submit( first ).code == outcome::accepted, "first accepted" );
    check( b.submit( first ).code == outcome::in_progress, "pending retry" );
    check( b.submit( { episode, 1, 3 } ).code == outcome::conflicting_step, "conflict" );
    check( b.take()->same( first ), "first emitted" );
    check( !b.take(), "no second emission" );
    check( b.submit( first ).code == outcome::in_progress, "active retry" );
    check( b.submit( second ).code == outcome::wrong_step, "future key rejected" );
    b.finish( first, frame( 1 ) );
    auto duplicate = b.submit( first );
    check( duplicate.code == outcome::completed && duplicate.value->data.rgb[0] == 1, "cached reply" );
    check( !b.take(), "retry cannot emit" );
    check( b.submit( second ).code == outcome::accepted, "same key NEW step" );
    check( b.take()->same( second ), "second identical key emitted" );
    b.finish( second, frame( 2 ) );
    check( b.submit( first ).code == outcome::wrong_step, "old step" );
    check( b.submit( { episode, 3, 5 } ).code == outcome::invalid_action, "invalid action" );
    const command third{ episode, 3, 2 };
    check( b.submit( third ).code == outcome::accepted, "third" );
    b.disconnect();
    check( b.should_pause() && !b.take(), "disconnect prevents input" );
    b.connect();
    check( !b.take(), "explicit resume required" );
    check( b.resume() && b.take()->same( third ), "resume once" );
    b.manual();
    auto f = frame( 3 );
    b.finish( third, std::move( f ) );
    check( b.observe()->data.truncated && b.get_status().control == mode::manual, "manual boundary" );
    auto next = b.begin_episode( 5, frame() );
    check( next != episode && b.submit( third ).code == outcome::wrong_episode, "old episode rejected" );
    check( b.submit( { next, 1, 1 } ).code == outcome::accepted, "new episode" );
    auto cmd = b.take();
    auto dead = frame();
    dead.terminated = true;
    dead.reward = -100;
    dead.breakdown["event"] = -100;
    b.finish( *cmd, std::move( dead ) );
    b.world_loaded( false );
    check( b.observe()->data.terminated, "terminal survives cleanup" );
    check( b.get_status().stage == phase::terminated, "terminated" );
    bridge separate;
    check( !separate.observe(), "instance independent" );
    b.stop();
    check( b.submit( { next, 2, 1 } ).code == outcome::stopped, "stopped" );
    // Exercise the real decision wait on the game thread, and submit on a
    // worker. The event pump must run even before a command becomes available.
    bridge waiting;
    waiting.connect();
    auto wait_episode = waiting.begin_episode( 5, frame() );
    std::atomic<bool> pumped{ false };
    std::thread sender( [&] {
        while( !pumped.load() ) {
            std::this_thread::yield();
        }
        check( waiting.submit( { wait_episode, 1, 4 } ).code == outcome::accepted, "threaded submit" );
    } );
    auto waited = waiting.wait_for_action( [&] {
        pumped = true;
        return true;
    } );
    sender.join();
    check( waited && waited->action == 4, "blocking decision wait" );
    waiting.pause();
    std::atomic<bool> pause_pumped{ false };
    std::thread resumer( [&] {
        while( !pause_pumped.load() ) {
            std::this_thread::yield();
        }
        check( waiting.resume(), "threaded resume" );
    } );
    check( waiting.wait_while_paused( [&] {
        pause_pumped = true;
        return true;
    } ), "pause boundary" );
    resumer.join();
    waiting.finish( *waited, frame() );
    check( !waiting.wait_for_action( [] { return false; } ), "operator abort" );
    std::cout << "bridge tests passed\n";
}
