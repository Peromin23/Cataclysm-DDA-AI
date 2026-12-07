#pragma once

#include "bridge.h"
#include "frame_capture.h"

#include <stdexcept>
#include <utility>

namespace cdda_ai
{
static_assert( frame_width == capture_profile::width &&
               frame_height == capture_profile::height &&
               frame_bytes == capture_profile::bytes, "bridge/capture format mismatch" );

// Game-thread adapter for the future native ASCII UI context. Installation
// requires real scene rendering; test fixtures cannot register a fake provider
// in the production game. No call is made from the network worker.
class capture_provider
{
    public:
        explicit capture_provider( frame_capture::draw_scene native_scene ) :
            native_scene_( std::move( native_scene ) ) {
            if( !native_scene_ ) {
                throw std::invalid_argument( "native ASCII scene required" );
            }
        }

        captured_frame capture() {
            return backend_.capture( native_scene_, std::string( capture_profile::id ) );
        }

        // Initial, normal and terminal decision boundaries use the same path.
        // Leave reward and terminal metadata intact; no partial publication.
        observation attach( observation metadata ) {
            if( !metadata.rgb.empty() ) {
                throw std::invalid_argument( "observation already contains pixels" );
            }
            auto frame = capture();
            metadata.rgb = std::move( frame.rgb );
            metadata.capture_profile_id = std::move( frame.profile_id );
            return metadata;
        }

    private:
        frame_capture::draw_scene native_scene_;
        frame_capture backend_;
};
} // namespace cdda_ai
