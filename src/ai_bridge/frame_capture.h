#pragma once

#include "capture_profile.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

struct SDL_Renderer;

namespace cdda_ai
{
struct captured_frame {
    std::vector<std::uint8_t> rgb;
    // Identifies the scene as well as the fixed transport format.
    // Test/diagnostic scenes must use a separate ID.
    std::string profile_id;
    int width = capture_profile::width;
    int height = capture_profile::height;
};

// Low-level offscreen backend. Owns an SDL surface and a separate software
// renderer; never uses the window, human renderer, global tilecontext or
// screen dimensions. Create, draw and destroy on the game thread.
// The callback must render the complete independent scene, including UI;
// a false result means incomplete/not ready, not a black observation.
class frame_capture
{
    public:
        using draw_scene = std::function<bool( SDL_Renderer & )>;

        frame_capture();
        ~frame_capture();
        frame_capture( const frame_capture & ) = delete;
        frame_capture &operator=( const frame_capture & ) = delete;

        captured_frame capture( const draw_scene &draw, std::string profile_id );

        // Operator-only diagnostic export. Does not read the desktop or
        // change the capture frame. Never expose the path to the agent API.
        // Read a bound game render target and scale to the same RGB24 contract.
        static captured_frame read_game_target( SDL_Renderer &renderer, int width, int height,
                                                highlight_frame *highlight = nullptr, bool agent = true );

        static void save_bmp( const captured_frame &frame, const std::filesystem::path &path );

    private:
        struct impl;
        std::unique_ptr<impl> impl_;
        std::thread::id owner_;
        bool capturing_ = false;
};
} // namespace cdda_ai
