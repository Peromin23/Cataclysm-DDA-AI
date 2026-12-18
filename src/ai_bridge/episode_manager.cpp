#include "episode_manager.h"
#include "episode_storage.h"
#include "input_controller.h"
#include "input_trace.h"
#include "practice.h"
#include <cstdlib>
#include <set>

#include "../avatar.h"
#include "../calendar.h"
#include "../cata_path.h"
#include "../memory_fast.h"
#include "../event.h"
#include "../event_bus.h"
#include "../game.h"
#include "../get_version.h"
#include "../mapbuffer.h"
#include "../overmapbuffer.h"
#include "../path_info.h"
#include "../rng.h"
#include "../type_id.h"
#include "../ui_manager.h"
#include "../worldfactory.h"

#include <nlohmann/json.hpp>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>
#include <chrono>
#include <thread>
#include <iostream>

namespace cdda_ai
{
void trace_input( std::string_view stage, std::string_view detail ) noexcept
{
    static const bool enabled = [] {
        const char *v = std::getenv( "CDDA_AI_TRACE_INPUT" );
        return v && std::string_view( v ) == "1";
    }();
    if( !enabled || !game_input_session.world() ) {
        return;
    }
    try {
        static thread_local std::ofstream out( fs::u8path( PATH_INFO::user_dir() ) / "ai-input.log",
                                               std::ios::app );
        static thread_local std::uint64_t last_step = 0;
        static thread_local std::set<std::string> seen;
        const auto step = game_input_session.world_steps();
        if( step != last_step ) {
            seen.clear();
            last_step = step;
        }
        // Avoid unbounded output from nonblocking polls and idle redraw loops.
        std::string line = std::string( stage ) + " " + std::string( detail );
        if( seen.size() < 96 && seen.insert( line ).second ) {
            out << step << " " << line << std::endl;
        }
    } catch( ... ) {
        // Diagnostics must not change game input behavior.
    }
}

// Only the managed episode adapter may invoke the private game start path.
class managed_game_start
{
    public:
        static bool start( game &session ) {
            return session.start_game();
        }
};

namespace
{
using json = nlohmann::json;
thread_local bool active_world = false;
thread_local bool retain_world = false;
thread_local bool reset_unwinding = false;
thread_local bool generating_world = false;

// Separate, explicitly flushed text trace survives a blocked UI or forced stop.
void trace_stage( const std::string &message ) {
    std::ofstream out( fs::u8path( PATH_INFO::user_dir() ) / "ai-startup.log",
                       std::ios::app );
    out << message << std::endl;
}
void generation_stage( const char *stage ) {
    if( auto *b = current_game_bridge() ) {
        b->set_generation_stage( stage );
    }
    trace_stage( stage );
}

character_profile load_profile( const fs::path &path )
{
    character_profile p;
    if( !path.empty() ) {
        std::ifstream in( path );
        if( !in ) {
            throw std::runtime_error( "cannot open character profile" );
        }
        const json j = json::parse( in );
        p.scenario = j.value( "scenario", p.scenario );
        p.profession = j.value( "profession", p.profession );
        p.name = j.value( "name", p.name );
        p.str = j.value( "str", p.str );
        p.dex = j.value( "dex", p.dex );
        p.intelligence = j.value( "int", p.intelligence );
        p.per = j.value( "per", p.per );
        p.age = j.value( "age", p.age );
        p.height = j.value( "height", p.height );
        p.male = j.value( "male", p.male );
    }
    const auto stat = []( int value ) { return value >= 4 && value <= 20; };
    if( p.scenario.empty() || p.profession.empty() || p.name.empty() || p.name.size() > 64 ||
        p.name.find_first_of( "/\\\\:\n\r" ) != std::string::npos ||
        !stat( p.str ) || !stat( p.dex ) || !stat( p.intelligence ) || !stat( p.per ) ||
        p.age < 18 || p.age > 100 || p.height < 130 || p.height > 220 ) {
        throw std::runtime_error( "invalid character profile" );
    }
    return p;
}

std::string session_nonce( std::random_device &random )
{
    std::array<std::uint32_t, 4> words{};
    for( auto &word : words ) {
        word = static_cast<std::uint32_t>( random() );
    }
    return format_session_nonce( words );
}

void append_record( const fs::path &log, const json &record )
{
    std::ofstream out( log, std::ios::app );
    out << record.dump() << '\n';
    if( !out ) {
        throw std::runtime_error( "cannot append episode journal" );
    }
}

// Character's constructor queries profession::has_initialized(), which
// deliberately skips data-driven profession options while new_game is true.
// Managed startup bypasses the normal menu's initialization sequence.
void reset_avatar_for_new_world()
{
    g->new_game = true;
    get_avatar() = avatar();
}

void detach_world()
{
    // Do not retain references to an old WORLD while deleting its directory.
    // game::setup will also clear simulation objects and reload core data.
    reset_avatar_for_new_world();
    MAPBUFFER.clear();
    overmap_buffer.clear();
    world_generator->set_active_world( nullptr );
}

void discard( const episode_storage &storage, std::uint64_t number )
{
    if( !storage.may_delete( number ) ) {
        throw std::runtime_error( "refusing to delete unowned or linked episode directory" );
    }
    const auto name = storage.name( number );
    const auto p = storage.root() / name;
    if( world_generator->has_world( name ) ) {
        const auto actual = world_generator->get_world( name )->folder_path().get_unrelative_path();
        if( fs::canonical( actual ) != p ) {
            throw std::runtime_error( "worldfactory path differs from owned directory" );
        }
        world_generator->delete_world( name, true );
    } else {
        // Creation may have failed before worldfactory registered it.
        fs::remove_all( p );
    }
    if( fs::exists( p ) ) {
        throw std::runtime_error( "owned episode directory still exists after deletion" );
    }
}

void await_reset( bridge &b )
{
    while( !b.take_reset() ) {
        pump_episode_wait();
    }
}

bool create_world( const episode_storage &storage, std::uint64_t number,
                   std::uint32_t seed, const character_profile &p )
{
    // The usual CLI seed helper ignores zero; managed worlds support it.
    generation_stage( "reserve_world" );
    rng_get_engine().seed( seed );
    storage.reserve( number );
    const std::string name = storage.name( number );
    if( world_generator->has_world( name ) ) {
        throw std::runtime_error( "generated world name collision" );
    }
    generation_stage( "make_world" );
    WORLD *world = world_generator->make_new_world( name, std::vector<mod_id>{ mod_id( "dda" ) } );
    if( !world ) {
        return false;
    }
    generation_stage( "save_world_options" );
    world->WORLD_OPTIONS["WORLD_END"].setValue( "keep" );
    if( !world->save() ) {
        return false;
    }
    generation_stage( "activate_world" );
    world_generator->set_active_world( world );
    generation_stage( "reset_avatar" );
    reset_avatar_for_new_world();
    generation_stage( "load_world_data" );
    g->setup();
    generation_stage( "create_character" );
    if( !get_avatar().create_ai_character( p.scenario, p.profession, p.name,
                                          p.str, p.dex, p.intelligence, p.per,
                                          p.age, p.height, p.male ) ) {
        throw std::invalid_argument( "invalid or unavailable scenario/profession/character profile" );
    }
    generation_stage( "start_game" );
    const bool started = managed_game_start::start( *g );
    if( started ) {
        prepare_practice( fs::u8path( PATH_INFO::user_dir() ), number );
        generation_stage( "world_started" );
    }
    return started;
}
} // namespace

bool managed_generation_active() noexcept
{
    return generating_world;
}

void fail_managed_generation( const std::string &message )
{
    const auto *b = current_game_bridge();
    const std::string detail = "Managed world startup [" +
                               ( b ? b->generation_stage() : std::string{} ) + "]: " + message;
    trace_stage( detail );
    throw managed_generation_failure( detail );
}

bool managed_world_active() noexcept
{
    return active_world;
}

bool managed_keep_worlds() noexcept
{
    return active_world && retain_world;
}

void check_managed_reset()
{
    const auto *b = current_game_bridge();
    if( active_world && !reset_unwinding && game_input_session.world() && b && b->reset_requested() ) {
        reset_unwinding = true;
        // Unwind nested decision UIs without executing a fake cancel/save key.
        // The only handler is the outer managed-world game loop.
        throw reset_world_signal{};
    }
}

bool run_managed_episodes( bridge &b, const episode_options &options )
{
    b.configure_episodes( true, options.auto_restart );
    generating_world = true;
    try {
        generation_stage( "load_character_profile" );
        const character_profile profile = load_profile( options.profile );
        std::random_device random;
        generation_stage( "create_session_storage" );
        const episode_storage storage( fs::u8path( PATH_INFO::savedir() ), session_nonce( random ) );
        const fs::path journal = fs::u8path( PATH_INFO::user_dir() ) / "episodes.jsonl";
        // Isolate this process from all existing user saves, even when the
        // operator selects a userdir that already contains ordinary worlds.
        PATH_INFO::set_savedir( storage.root().generic_u8string() + "/" );
        world_generator->set_active_world( nullptr );
        generation_stage( "initialize_world_factory" );
        world_generator->init();
        retain_world = options.keep_worlds;
        std::uint64_t number = 0;
        for( ;; ) {
            bool generated = false;
            std::uint32_t seed = 0;
            std::string failure;
            const int attempts = options.seed ? 1 : 3;
            for( int attempt = 0; attempt < attempts; ++attempt ) {
                ++number;
                seed = options.seed ? *options.seed : static_cast<std::uint32_t>( random() );
                active_world = true;
                generating_world = true;
                try {
                    generated = create_world( storage, number, seed, profile );
                    if( !generated ) {
                        failure = "world generation or starting location failed";
                    }
                } catch( const managed_generation_failure & ) {
                    throw;
                } catch( const std::invalid_argument &e ) {
                    failure = e.what();
                    // A broken profile is not cured by a different seed.
                    attempt = attempts;
                } catch( const std::exception &e ) {
                    failure = e.what();
                }
                if( generated ) {
                    break;
                }
                active_world = false;
                detach_world();
                if( fs::exists( storage.root() / storage.name( number ) ) ) {
                    discard( storage, number );
                }
                append_record( journal, { { "session", storage.root().filename().u8string() },
                    { "event", "generation_error" }, { "world", number }, { "seed", seed }, { "reason", "generation_error" },
                    { "error", failure } } );
            }
            if( !generated ) {
                generating_world = false;
                b.generation_failed( failure );
                await_reset( b );
                continue;
            }

            generation_stage( "prepare_game_ui" );
            b.set_episode_seed( seed );
            append_record( journal, { { "session", storage.root().filename().u8string() },
                { "event", "start" }, { "world", number }, { "seed", seed },
                { "scenario", profile.scenario }, { "profession", profile.profession },
                { "version", getVersionString() } } );
            const double start_time = to_turn<double>( calendar::turn );
            std::string reason = "world_exit";
            {
                auto ui = g->create_or_get_main_ui_adaptor();
                get_event_bus().send<event_type::game_begin>( getVersionString() );
                reset_unwinding = false;
                game_input_session.begin_world( b );
                generation_stage( "await_first_frame" );
                generating_world = false;
                try {
                    while( !g->do_turn() ) {}
                    const auto end = b.observe();
                    if( ( end && end->data.terminated ) || get_avatar().is_dead_state() ) {
                        reason = "death";
                    }
                } catch( const reset_world_signal & ) {
                    // All nested input/UI scopes have unwound. Finalize before
                    // clearing the map. No death reward for a requested reset.
                    reason = "reset";
                    const bool died = get_avatar().is_dead_state();
                    finish_game_input( died );
                    if( died ) {
                        reason = "death";
                    }
                    if( options.keep_worlds && !get_avatar().is_dead_state() ) {
                        if( !g->save() ) {
                            // Fail safe: do not discard the requested retained world.
                            reason = "reset_save_failed";
                        }
                    }
                    g->uquit = died ? QUIT_DIED : QUIT_SAVED;
                    turn_handler::cleanup_at_end();
                }
            }
            const auto stats = b.get_status();
            const auto steps = game_input_session.world_steps();
            game_input_session.end_world( b );
            const auto &reward_totals = game_rewards.totals();
            double total_reward = 0;
            for( const auto &v : reward_totals ) {
                total_reward += v.second;
            }
            append_record( journal, { { "session", storage.root().filename().u8string() },
                { "event", "end" }, { "world", number }, { "episode_id", stats.episode }, { "seed", seed },
                { "scenario", profile.scenario }, { "profession", profile.profession },
                { "version", getVersionString() }, { "steps", steps },
                { "game_elapsed_seconds", std::max( 0.0, to_turn<double>( calendar::turn ) - start_time ) },
                { "reason", reason }, { "reward", total_reward },
                { "death_cause", reason == "death" ? ( game_rewards.death_cause().empty() ? "unknown" : game_rewards.death_cause() ) : "" },
                { "death_detail", reason == "death" ? game_rewards.death_detail() : "" },
                { "reward_version", game_rewards.config().version }, { "reward_breakdown", reward_totals },
                { "reward_details", game_rewards.detail_totals() } } );
            active_world = false;
            detach_world();
            // The terminal image remains available in Bridge while this
            // world is retained on disk. A reset is the trainer's ACK.
            await_reset( b );
            if( !options.keep_worlds ) {
                discard( storage, number );
            }
        }
    } catch( const std::exception &e ) {
        active_world = false;
        generating_world = false;
        game_input_session.end_world( b );
        trace_stage( std::string( "fatal: " ) + e.what() );
        b.generation_failed( e.what(), true );
        // The network thread can deliver the actual failure without UI pumping.
        // Leave worlds intact. Do not stay in a fatal wait forever.
        std::this_thread::sleep_for( std::chrono::seconds( 5 ) );
        return false;
    }
}
} // namespace cdda_ai
