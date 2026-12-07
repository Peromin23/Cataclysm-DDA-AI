#pragma once
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <stdexcept>

namespace cdda_ai
{
class bridge;
struct character_profile {
    std::string scenario = "evacuee";
    std::string profession = "unemployed";
    std::string name = "Survivor";
    int str = 8, dex = 8, intelligence = 8, per = 8;
    int age = 25, height = 175;
    bool male = true;
};

struct episode_options {
    std::filesystem::path profile;
    std::optional<std::uint32_t> seed;
    bool auto_restart = true;
    bool keep_worlds = false;
};

// Only the game thread owns these functions and world objects.
bool run_managed_episodes( bridge &b, const episode_options &options );
// Only true on the game thread while setting up a managed world.
bool managed_generation_active() noexcept;
struct managed_generation_failure : std::runtime_error {
    using std::runtime_error::runtime_error;
};
void fail_managed_generation( const std::string &message );
bool managed_world_active() noexcept;
bool managed_keep_worlds() noexcept;
struct reset_world_signal {};
void check_managed_reset();
void pump_episode_wait();
} // namespace cdda_ai
