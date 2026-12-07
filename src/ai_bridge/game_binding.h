#pragma once
#include "bridge.h"

namespace cdda_ai
{
// Access from the game thread only. No global access from the transport thread.
// Later input/render/reward adapters can use current_game_bridge() without
// moving ownership out of main(). With AI disabled it always returns nullptr.
inline thread_local bridge *bound_game_bridge = nullptr;

class game_binding
{
    public:
        explicit game_binding( bridge *value ) : previous_( bound_game_bridge ) {
            bound_game_bridge = value;
        }
        ~game_binding() {
            bound_game_bridge = previous_;
        }
        game_binding( const game_binding & ) = delete;
        game_binding &operator=( const game_binding & ) = delete;
    private:
        bridge *previous_;
};

inline bridge *current_game_bridge() {
    return bound_game_bridge;
}
} // namespace cdda_ai
