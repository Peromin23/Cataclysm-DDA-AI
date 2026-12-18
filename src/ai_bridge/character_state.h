#pragma once
#include "reward_system.h"
#include "../avatar.h"
#include "../bodypart.h"
#include "../skill.h"
#include "../calendar.h"
#include "../game.h"

namespace cdda_ai
{
inline reward_snapshot read_character_state() {
    const auto &u = get_avatar();
    reward_snapshot s;
    s.asleep = u.in_sleep_state();
    double hp = 0, maximum = 0, vital = 1;
    bool has_vital = false;
    for( const bodypart_id &bp : u.get_all_body_parts( get_body_part_flags::only_main ) ) {
        const double max_hp = u.get_part_hp_max( bp );
        if( max_hp <= 0 ) {
            continue;
        }
        const double cur = std::clamp( static_cast<double>( u.get_part_hp_cur( bp ) ), 0.0, max_hp );
        hp += cur;
        maximum += max_hp;
        if( bp->is_vital ) {
            has_vital = true;
            vital = std::min( vital, cur / max_hp );
        }
    }
    const double overall = maximum > 0 ? hp / maximum : 0;
    const auto &c = game_rewards.config();
    if( c.visit_new_tile != 0 ) {
        const auto p = u.pos_abs();
        s.position = reward_tile{ p.x(), p.y(), p.z() };
    }
    s.needs = { 50 * ( overall + ( has_vital ? vital : overall ) ),
                curve_value( c.hydration, u.get_thirst() ),
                curve_value( c.nutrition, 100.0 * u.get_kcal_percent() ),
                curve_value( c.alertness, u.get_sleepiness() ) };
    for( const Skill &skill : Skill::skills ) {
        const auto &id = skill.ident();
        s.skills[id.str()] = { static_cast<int>( u.get_skill_level( id ) ), u.get_knowledge_level( id ) };
    }
    return s;
}
inline void sample_game_reward() {
    if( game_rewards.active() ) {
        game_rewards.sample( to_turn<double>( calendar::turn ), read_character_state() );
    }
}
} // namespace cdda_ai
