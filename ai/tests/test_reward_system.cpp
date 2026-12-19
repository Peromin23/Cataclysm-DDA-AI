// Standalone: g++ -std=c++17 -Wall -Wextra -pedantic ai/tests/test_reward_system.cpp -o reward_test
#include "../../src/ai_bridge/reward_system.h"
#include <cassert>
#include <cmath>
#include <iostream>

using namespace cdda_ai;
static void eq( double a, double b ) {
    assert( std::abs( a - b ) < 1e-8 );
}

int main() {
    reward_system r;
    r.configure( reward_config{} );
    reward_snapshot s;
    // At 100% in every need, +1 per hour; one zero always outweighs peers.
    double ideal = 0;
    for( std::size_t i = 0; i < 4; ++i ) {
        ideal += r.state_rate( i, 100 );
        eq( r.state_rate( i, 50 ), 0 );
    }
    eq( ideal, 1 );
    assert( r.config().version == "reward-v2" );
    eq( r.config().day_bonus, 5 );
    eq( r.config().practical, 2 );
    eq( r.config().theoretical, 1 );
    const need_values expected_hour = { -.60, -.90, -.70, -.75 };
    const need_values expected_day = { -9.4, -16.6, -11.8, -13.0 };
    for( std::size_t i = 0; i < 4; ++i ) {
        const double hour = ideal - r.state_rate( i, 100 ) + r.state_rate( i, 0 ) + r.config().survival_hour;
        eq( hour, expected_hour[i] );
        eq( 24 * hour + r.config().day_bonus, expected_day[i] );
    }
    eq( 24 * ( ideal + r.config().survival_hour ) + r.config().day_bonus, 41 );
    for( std::size_t i = 0; i < 4; ++i ) {
        assert( ideal - r.state_rate( i, 100 ) + r.state_rate( i, 0 ) < 0 );
    }
    eq( curve_value( r.config().hydration, -100 ), 100 );
    eq( curve_value( r.config().hydration, 160 ), 62.5 );
    eq( curve_value( r.config().nutrition, 200 ), 100 );
    eq( curve_value( r.config().alertness, 383 ), 50 );
    // No real game time -> zero state/survival.
    r.begin( 100, s );
    r.start( 100, s );
    auto a = r.finish( 100, s, false );
    eq( a.total, 0 );
    r.start( 100, s );
    a = r.finish( 3700, s, false );
    eq( a.breakdown.at( "state" ), 1 );
    eq( a.breakdown.at( "survival" ), .5 );
    // Intermediate damage and healing are both counted. Blocked once.
    r.start( 3700, s );
    r.hp( 100, 80, 3700 );
    r.hp( 80, 85, 3700 );
    r.blocked();
    r.blocked();
    a = r.finish( 3700, s, false );
    eq( a.total, -9.6 );
    assert( a.events.size() == 3 );
    // Need changes telescope without discounting.
    s.needs[1] = 30;
    r.start( 3700, s );
    s.needs[1] = 70;
    a = r.finish( 3700, s, false );
    eq( a.total, .8 );
    r.start( 3700, s );
    s.needs[1] = 30;
    a = r.finish( 3700, s, false );
    eq( a.total, -.8 );
    // Starting skills not rewarded, new high levels only.
    s.skills["survival"] = { 2, 3 };
    r.begin( 0, s );
    r.start( 0, s );
    r.skill( "survival", 3, 5, 0 );
    r.skill( "survival", 1, 1, 0 );
    r.skill( "survival", 3, 5, 0 );
    a = r.finish( 0, s, false );
    eq( a.total, 4 );
    // Count complete days since episode start, across steps.
    s.needs = { 100, 100, 100, 100 };
    r.new_world();
    r.begin( 90000, s );
    r.start( 90000, s );
    a = r.finish( 90000 + 86399, s, false );
    eq( a.breakdown.at( "survival" ), .5 * 86399 / 3600 );
    r.start( 90000 + 86399, s );
    a = r.finish( 90000 + 86400, s, false );
    eq( a.breakdown.at( "survival" ), 5 + .5 / 3600 );
    r.start( 90000 + 86400, s );
    a = r.finish( 90000 + 3 * 86400, s, true );
    eq( a.breakdown.at( "survival" ), 34 );
    eq( a.breakdown.at( "event" ), -100 );
    eq( a.total, 48 + 34 - 100 );
    eq( r.finish( 90000 + 3 * 86400, s, true ).total, 0 );
    eq( r.totals().at( "survival" ), 51 );
    // Truncation does not invent death. Bounded detail log preserves sums.
    r.new_world();
    r.begin( 0, s );
    r.start( 0, s );
    for( int i = 0; i < 300; ++i ) {
        r.hp( 100, 99, 0 );
    }
    a = r.finish( 0, s, false );
    eq( a.total, -150 );
    assert( a.events.size() == 256 && a.omitted_events == 44 );
    eq( r.detail_totals().at( "event.damage" ), -150 );
    // Idle penalty starts on action 101; real game time resets the streak.
    r.new_world();
    r.begin( 0, s );
    for( int i = 1; i <= 102; ++i ) {
        r.start( 0, s );
        a = r.finish( 0, s, false );
        eq( a.total, i > 100 ? -.001 : 0 );
        if( i > 100 ) {
            eq( a.details.at( "event.idle" ), -.001 );
        }
    }
    r.start( 0, s );
    r.sample( 1, s );
    a = r.finish( 1, s, false );
    eq( a.breakdown.at( "event" ), 0 );
    r.start( 1, s );
    eq( r.finish( 1, s, false ).total, 0 );
    r.begin( 1, s );
    r.start( 1, s );
    eq( r.finish( 1, s, false ).total, 0 );
    // Novelty rewards are off by default; active profile deduplicates events.
    reward_system dynamic;
    reward_config activity;
    activity.state_hour = activity.survival_hour = 0;
    activity.visit_new_tile = .005;
    activity.discover_new_tile = .001;
    activity.discover_overmap_tile = .1;
    activity.discover_location = .5;
    activity.kill_hostile = 2;
    activity.kill_neutral = .1;
    activity.kill_friendly = -10;
    activity.craft_new_recipe = .3;
    activity.acquire_useful_item = .05;
    activity.complete_mission = 5;
    dynamic.configure( activity );
    reward_snapshot pos;
    pos.position = reward_tile{ 1, 2, 0 };
    dynamic.discover( { 1, 2, 0 }, 0 ); // initial memory, no reward
    dynamic.begin( 0, pos );
    dynamic.start( 0, pos );
    dynamic.discover( { 1, 2, 0 }, 0 );
    dynamic.discover( { 2, 2, 0 }, 0 );
    dynamic.discover( { 2, 2, 0 }, 0 );
    dynamic.discover_overmap( { 2, 2, 0 }, 0 );
    dynamic.location( "shelter", 0 );
    dynamic.location( "shelter", 0 );
    dynamic.craft( "recipe", 0 );
    dynamic.craft( "recipe", 0 );
    dynamic.acquire( "tool", 0 );
    dynamic.acquire( "tool", 0 );
    dynamic.mission( 42, 0 );
    dynamic.mission( 42, 0 );
    dynamic.kill( 0, 0 );
    dynamic.kill( 1, 0 );
    dynamic.kill( 2, 0 );
    pos.position = reward_tile{ 1, 2, 1 };
    a = dynamic.finish( 1, pos, false );
    eq( a.total, .001 + .1 + .5 + .3 + .05 + 5 + 2 + .1 - 10 + .005 );
    dynamic.start( 1, pos );
    pos.position = reward_tile{ 1, 2, 0 };
    eq( dynamic.finish( 2, pos, false ).total, 0 );
    dynamic.new_world();
    dynamic.begin( 0, pos );
    dynamic.start( 0, pos );
    for( int i = 0; i < 200; ++i ) { dynamic.discover( { i, 0, 0 }, 0 ); }
    eq( dynamic.finish( 0, pos, false ).total, .128 );
    dynamic.start( 0, pos );
    dynamic.discover( { 199, 0, 0 }, 0 );
    eq( dynamic.finish( 0, pos, false ).total, 0 );
    // Only completed pulping of a previously revivable corpse counts.
    reward_system pulp;
    reward_config pulp_config;
    pulp_config.pulp_corpse = .5;
    pulp.configure( pulp_config );
    pulp.begin( 0, pos );
    pulp.pulp( true, false, 0 ); // outside an agent action
    pulp.start( 0, pos );
    pulp.pulp( true, true, 0 ); // incomplete
    pulp.pulp( false, false, 0 ); // already inert
    pulp.pulp( true, false, 0 ); // completed
    a = pulp.finish( 0, pos, false );
    eq( a.total, .5 );
    eq( a.details.at( "activity.pulp_corpse" ), .5 );
    assert( a.events.size() == 1 );
    pulp.configure( reward_config{} );
    pulp.start( 0, pos );
    pulp.pulp( true, false, 0 );
    eq( pulp.finish( 0, pos, false ).total, 0 );
    reward_system death_diagnostic;
    death_diagnostic.begin( 0, pos );
    death_diagnostic.note_death( "dehydration" );
    death_diagnostic.note_death( "fatal_damage", "torso" );
    assert( death_diagnostic.death_cause() == "dehydration" );
    death_diagnostic.clear_death_cause();
    death_diagnostic.note_death( "fatal_attack", "head: zombie" );
    assert( death_diagnostic.death_detail() == "head: zombie" );
    death_diagnostic.new_world();
    assert( death_diagnostic.death_cause().empty() );
    reward_config invalid;
    invalid.healing = 1;
    bool rejected = false;
    try {
        r.configure( invalid );
    } catch( const std::invalid_argument & ) {
        rejected = true;
    }
    assert( rejected );
    // Studio's optional menu profile. The time-advancing action resets the streak.
    reward_config menu;
    menu.idle_grace_steps = 1;
    menu.idle_penalty = -0.03;
    menu.idle_limit = -0.05;
    reward_system navigation;
    navigation.configure( menu );
    double idle_total = 0;
    for( int i = 1; i <= 300; ++i ) {
        navigation.start( 0, pos );
        idle_total += navigation.finish( 0, pos, false ).total;
        if( i == 49 ) {
            eq( idle_total, -1.44 );
        }
    }
    eq( idle_total, -11.55 );
    navigation.start( 0, pos );
    assert( navigation.finish( 1, pos, false ).details.count( "event.idle" ) == 0 );
    navigation.start( 1, pos );
    eq( navigation.finish( 1, pos, false ).total, 0 );
    navigation.start( 1, pos );
    eq( navigation.finish( 1, pos, false ).total, -0.03 );

    reward_config staged;
    staged.idle_grace_steps = 30;
    staged.idle_penalty = -0.01;
    staged.idle_limit = -0.05;
    staged.useful_bonus = 3;
    reward_system practice;
    practice.configure( staged );
    for( int i = 1; i <= 500; ++i ) {
        practice.start( 0, pos );
        eq( practice.finish( 0, pos, false ).total,
            i <= 30 ? 0 : i <= 100 ? -0.01 : i <= 300 ? -0.03 : -0.05 );
    }
    practice.start( 0, pos );
    practice.useful( "drink", .5, 0 );
    practice.useful( "drink", 1, 0 );
    practice.useful( "medicine", 1, 0 );
    const auto successful = practice.finish( 1, pos, false );
    eq( successful.details.at( "gameplay.useful_drink" ), 1.5 );
    eq( successful.details.at( "gameplay.useful_medicine" ), 3 );
    assert( successful.details.count( "event.idle" ) == 0 );
    practice.start( 1, pos );
    eq( practice.finish( 1, pos, false ).total, 0 );
    practice.begin( 1, pos );
    practice.start( 1, pos );
    practice.useful( "drink", 2, 1 );
    eq( practice.finish( 1, pos, false ).total, 3 );
    reward_snapshot sleeper;
    sleeper.needs[3] = 40;
    practice.start( 1, sleeper );
    sleeper.asleep = true;
    practice.sample( 100, sleeper );
    sleeper.asleep = false;
    sleeper.needs[3] = 60;
    const auto rest = practice.finish( 3601, sleeper, false );
    eq( rest.details.at( "gameplay.useful_sleep" ), 3 );
    std::cout << "reward core tests passed\n";
}
