// Standalone synthetic transport fixture. Never linked into the game.
#include "../../src/ai_bridge/bridge.h"
#include "../../src/ai_bridge/action_catalog.h"
#include "../../src/ai_bridge/transport.h"
#include <cstdlib>
#include <iostream>
#include <thread>

int main( int argc, char **argv ) {
    if( argc != 2 || !std::getenv( "CDDA_AI_TOKEN" ) ) {
        std::cerr << "usage: bridge_harness PORT (CDDA_AI_TOKEN required)\n";
        return 2;
    }
    const int port = std::stoi( argv[1] );
    if( port < 1 || port > 65535 ) {
        return 2;
    }
    cdda_ai::bridge b;
    cdda_ai::transport t( b, static_cast<std::uint16_t>( port ), std::getenv( "CDDA_AI_TOKEN" ) );
    cdda_ai::observation initial;
    initial.rgb.resize( cdda_ai::frame_bytes );
    b.publish_frame( std::vector<std::uint8_t>( cdda_ai::frame_bytes, 77 ) );
    b.begin_episode( static_cast<std::uint32_t>( cdda_ai::action_keys.size() ), std::move( initial ) );
    std::cout << "Synthetic fixture ready; Ctrl+C to stop.\n";
    for( ;; ) {
        if( auto cmd = b.take() ) {
            cdda_ai::observation result;
            result.rgb.assign( cdda_ai::frame_bytes, static_cast<std::uint8_t>( cmd->step % 256 ) );
            if( b.highlights_enabled() ) {
                auto highlight = std::make_shared<cdda_ai::highlight_frame>();
                highlight->human = true;
                highlight->width = 1280;
                highlight->height = 720;
                highlight->rgb.assign( 1280 * 720 * 3, 73 );
                result.highlight = std::move( highlight );
            }
            result.reward = 0.1;
            result.breakdown["state"] = 0.1;
            b.finish( *cmd, std::move( result ) );
        }
        std::this_thread::sleep_for( std::chrono::milliseconds( 2 ) );
    }
}
