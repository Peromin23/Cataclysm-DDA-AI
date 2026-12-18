#pragma once
#include "reward_system.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <filesystem>

namespace cdda_ai
{
inline reward_config read_reward_config( const std::filesystem::path &path ) {
    reward_config c;
    if( !path.empty() ) {
        std::ifstream in( path );
        if( !in ) {
            throw std::runtime_error( "cannot open rewards.json" );
        }
        const auto j = nlohmann::json::parse( in );
        c.version = j.at( "version" ).get<decltype( c.version )>();
        c.weights = j.at( "weights" ).get<decltype( c.weights )>();
        c.negative = j.at( "negative" ).get<decltype( c.negative )>();
        c.change = j.at( "change" ).get<decltype( c.change )>();
        c.hydration = j.at( "hydration" ).get<decltype( c.hydration )>();
        c.nutrition = j.at( "nutrition" ).get<decltype( c.nutrition )>();
        c.alertness = j.at( "alertness" ).get<decltype( c.alertness )>();
        c.state_hour = j.at( "state_hour" ).get<decltype( c.state_hour )>();
        c.survival_hour = j.at( "survival_hour" ).get<decltype( c.survival_hour )>();
        c.day_bonus = j.at( "day_bonus" ).get<decltype( c.day_bonus )>();
        c.damage = j.at( "damage" ).get<decltype( c.damage )>();
        c.healing = j.at( "healing" ).get<decltype( c.healing )>();
        c.death = j.at( "death" ).get<decltype( c.death )>();
        c.practical = j.at( "practical" ).get<decltype( c.practical )>();
        c.theoretical = j.at( "theoretical" ).get<decltype( c.theoretical )>();
        c.blocked = j.at( "blocked" ).get<decltype( c.blocked )>();
        if( j.contains( "idle_grace_steps" ) ) {
            const auto &v = j.at( "idle_grace_steps" );
            if( !v.is_number_unsigned() && ( !v.is_number_integer() || v.get<std::int64_t>() < 0 ) ) {
                throw std::invalid_argument( "invalid idle_grace_steps" );
            }
            c.idle_grace_steps = v.get<std::uint64_t>();
        }
        c.idle_penalty = j.value( "idle_penalty", c.idle_penalty );
        c.idle_limit = j.value( "idle_limit", 0.0 );
        c.useful_bonus = j.value( "useful_bonus", 0.0 );
        c.kill_hostile = j.value( "kill_hostile", c.kill_hostile );
        c.kill_neutral = j.value( "kill_neutral", c.kill_neutral );
        c.kill_friendly = j.value( "kill_friendly", c.kill_friendly );
        c.pulp_corpse = j.value( "pulp_corpse", c.pulp_corpse );
        c.visit_new_tile = j.value( "visit_new_tile", c.visit_new_tile );
        c.discover_new_tile = j.value( "discover_new_tile", c.discover_new_tile );
        c.discover_overmap_tile = j.value( "discover_overmap_tile", c.discover_overmap_tile );
        c.discover_location = j.value( "discover_location", c.discover_location );
        c.craft_new_recipe = j.value( "craft_new_recipe", c.craft_new_recipe );
        c.acquire_useful_item = j.value( "acquire_useful_item", c.acquire_useful_item );
        c.complete_mission = j.value( "complete_mission", c.complete_mission );
    }
    c.validate();
    return c;
}
} // namespace cdda_ai
