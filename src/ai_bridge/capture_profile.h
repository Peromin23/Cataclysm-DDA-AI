#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace cdda_ai
{
// Versioned observation contract, not the human window configuration.
// Change the profile ID whenever the visual encoding changes incompatibly.
struct capture_profile {
    static constexpr int width = 640;
    static constexpr int height = 480;
    static constexpr int channels = 3;
    static constexpr int cell_width = 8;   // proposed independent layout
    static constexpr int cell_height = 12;
    static constexpr std::size_t row_bytes = width * channels;
    static constexpr std::size_t bytes = row_bytes * height;
    static constexpr std::string_view tileset_id = "ASCIITiles";
    static constexpr std::string_view format = "RGB24";
    // Reserved for the complete native ASCII scene, not synthetic tests.
    static constexpr std::string_view id = "cdda-ascii-rgb640x480-v1";
};
} // namespace cdda_ai
