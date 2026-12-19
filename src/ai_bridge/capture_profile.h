#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <vector>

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
// Observation size is immutable for the lifetime of a game process. ASCII
// capture and its optional highlights always retain the legacy dimensions.
inline int observation_height() noexcept
{
    static const int height = [] {
        const char *value = std::getenv( "CDDA_AI_OBSERVATION_HEIGHT" );
        const std::string_view mode = value ? value : "";
        return mode == "1080" ? 1080 : mode == "720" ? 720 : 480;
    }();
    return height;
}
inline int observation_width() noexcept
{
    return observation_height() == 480 ? 640 : observation_height() * 16 / 9;
}
// Keep the full 45-row interface at both widescreen resolutions.
// The 480p profile has a separate fixed 80x40 source grid.
inline constexpr int wide_cell_width( int height ) noexcept
{
    return height == 720 ? 10 : 16;
}
inline constexpr int wide_cell_height( int height ) noexcept
{
    return height == 720 ? 16 : 24;
}
inline std::size_t observation_bytes() noexcept
{
    return static_cast<std::size_t>( observation_width() ) * observation_height() * 3;
}
inline bool high_resolution_observation() noexcept
{
    return observation_height() != 480;
}
inline std::string_view human_observation_profile() noexcept
{
    return observation_height() == 1080 ? "human-ultimate-rgb1920x1080-v1" :
           observation_height() == 720 ? "human-ultimate-rgb1280x720-v1" :
           "human-rgb640x480-v1";
}
// Only managed manual sessions set this environment variable. Keep the
// default training/highlight cost unchanged and bound all optional captures.
inline int operator_capture_height() noexcept
{
    const char *value = std::getenv( "CDDA_AI_MANUAL_PREVIEW_HEIGHT" );
    const std::string_view mode = value ? value : "";
    return mode == "1440" ? 1440 : mode == "1080" ? 1080 : 720;
}
// Separate optional operator capture. An empty ASCII payload reuses obs.rgb.
struct highlight_frame {
    static constexpr int max_width = 2560;
    static constexpr int max_height = 1440;
    int width = 640;
    int height = 480;
    bool human = false;
    std::vector<std::uint8_t> rgb;
};
} // namespace cdda_ai
