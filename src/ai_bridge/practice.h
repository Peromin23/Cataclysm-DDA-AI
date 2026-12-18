#pragma once

// Called only for a newly generated, managed AI world, before reward sampling.
#include "../avatar.h"
#include "../bodypart.h"
#include "../calendar.h"
#include "../item.h"
#include "../item_location.h"
#include "../map.h"
#include "../type_id.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cdda_ai
{
inline void prepare_practice( const std::filesystem::path &directory, std::uint64_t number )
{
    const char *enabled = std::getenv( "CDDA_AI_PRACTICE" );
    if( !enabled || std::string( enabled ) != "1" ) {
        return;
    }
    const auto path = directory / "practice.json";
    if( std::filesystem::file_size( path ) > 1024 ) {
        throw std::invalid_argument( "invalid practice request" );
    }
    std::ifstream input( path );
    const auto request = nlohmann::json::parse( input );
    const std::string skill = request.at( "skill" ).get<std::string>();
    const int level = request.at( "level" ).get<int>();
    if( level < 0 || level > 3 ) {
        throw std::invalid_argument( "invalid practice level" );
    }
    avatar &u = get_avatar();
    std::string supply;
    if( skill == "drink" ) {
        u.stomach.empty();
        u.set_thirst( 280 );
        supply = "water_clean";
    } else if( skill == "medicine" ) {
        const bodypart_id arm( "arm_l" );
        u.set_part_hp_cur( arm, std::max( 1, u.get_part_hp_max( arm ) / 2 ) );
        supply = "bandages";
    } else if( skill == "eat" ) {
        u.stomach.empty();
        u.set_stored_kcal( u.get_healthy_kcal() * 85 / 100 );
        u.set_hunger( 100 );
        supply = "chocolate";
    } else if( skill == "sleep" ) {
        u.set_sleepiness( 550 - 50 * level );
    } else {
        throw std::invalid_argument( "unknown practice skill" );
    }

    int placed = level;
    if( !supply.empty() ) {
        const itype_id id( supply );
        if( !id.is_valid() ) {
            throw std::invalid_argument( "missing practice item: " + supply );
        }
        item kit( id, calendar::turn );
        if( skill == "drink" ) {
            kit = kit.in_its_container();
        }
        if( level != 0 || !u.i_add( kit, true, nullptr, nullptr, false ) ) {
            map &here = get_map();
            const auto origin = u.pos_bub();
            auto where = origin;
            placed = 1;
            if( level >= 2 ) {
                const int radius = level == 2 ? 4 : 12;
                std::vector<tripoint_bub_ms> options;
                for( const auto &p : here.reachable_flood_steps( origin, radius ) ) {
                    const int distance = std::max( std::abs( p.x() - origin.x() ),
                                                   std::abs( p.y() - origin.y() ) );
                    if( distance >= radius / 2 && here.passable( p ) && here.can_put_items( p ) ) {
                        options.push_back( p );
                    }
                }
                if( !options.empty() ) {
                    where = options[number % options.size()];
                    placed = level;
                }
            }
            if( here.add_item_or_charges( where, kit ).is_null() ) {
                throw std::runtime_error( "practice item placement failed" );
            }
        }
    }
    std::ofstream ack( directory / "practice-ready.json" );
    ack << nlohmann::json{ { "skill", skill }, { "level", level }, { "placed", placed } } << std::endl;
    if( !ack ) {
        throw std::runtime_error( "cannot acknowledge practice" );
    }
}
} // namespace cdda_ai
