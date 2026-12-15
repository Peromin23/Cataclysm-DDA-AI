#pragma once
#include "action_catalog.h"
#include "game_binding.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iterator>
#include <optional>
#include <string_view>

namespace cdda_ai
{
// Times only a missing fresh frame, never normal idle/paused waits.
class frame_wait_watchdog
{
    public:
        using clock = std::chrono::steady_clock;
        bool expired( bool waiting, clock::time_point now = clock::now() ) {
            if( !waiting ) {
                since_.reset();
                return false;
            }
            if( !since_ ) {
                since_ = now;
            }
            return now - *since_ >= std::chrono::seconds( 15 );
        }
    private:
        std::optional<clock::time_point> since_;
};

// Explicit opt-in; regular bridge frame inspection remains manual.
class input_session
{
    public:
        void configure( bool enabled ) {
            enabled_ = enabled;
            const char *timing = std::getenv( "CDDA_AI_TIMING" );
            timing_ = enabled && timing && std::string_view( timing ) == "1";
        }
        bool measure() const { return timing_ && active_.has_value(); }
        void add_capture_ms( double ms ) {
            if( measure() ) {
                capture_ms_ += ms;
            }
        }
        void add_ui_ms( double ms ) {
            if( measure() ) {
                ui_ms_ += ms;
            }
        }
        bool enabled() const { return enabled_; }
        bool world() const { return world_; }
        std::uint64_t world_steps() const { return world_steps_; }
        void begin_world( bridge &b ) {
            game_rewards.new_world();
            world_ = true;
            world_steps_ = 0;
            start_requested_ = enabled_;
            active_.reset();
            b.world_loaded( true );
        }
        void end_world( bridge &b ) {
            game_rewards.cancel();
            world_ = false;
            start_requested_ = false;
            active_.reset();
            b.world_loaded( false );
        }
        bool owns_input( const bridge &b ) const {
            if( !enabled_ || !world_ ) {
                return false;
            }
            const auto s = b.get_status();
            return start_requested_ ||
                   ( ( s.ready || s.in_flight ) && s.control != mode::manual );
        }
        bool paused( const bridge &b ) const {
            return enabled_ && world_ && !start_requested_ && b.should_pause();
        }
        void toggle_manual( bridge &b ) {
            if( !enabled_ || !world_ ) {
                return;
            }
            if( owns_input( b ) ) {
                start_requested_ = false;
                b.manual();
            } else {
                if( b.get_status().control == mode::paused ) {
                    ( void )b.resume();
                }
                start_requested_ = true;
            }
        }
        void toggle_pause( bridge &b ) {
            if( !enabled_ || !world_ || start_requested_ ) {
                return;
            }
            if( b.should_pause() ) {
                ( void )b.resume();
            } else {
                b.pause();
            }
        }
        bool needs_boundary( const bridge &b ) const {
            return owns_input( b ) || active_.has_value();
        }
        // Only a new, real frame captured at this boundary may complete a
        // normal transition. The caller pumps the window while retrying.
        void boundary( bridge &b, const std::shared_ptr<const std::vector<std::uint8_t>> &pixels,
                       double now, std::string_view profile, const reward_snapshot *state = nullptr ) {
            if( !enabled_ || !world_ || !pixels ) {
                return;
            }
            observation obs;
            obs.rgb = *pixels;
            obs.highlight = b.latest_highlight();
            obs.capture_profile_id = std::string( profile );
            if( active_ ) {
                obs.elapsed_seconds = std::max( 0.0, now - started_ );
                if( state ) {
                    assign_reward( obs, game_rewards.finish( now, *state, false ) );
                }
                assign_timing( obs );
                b.finish( *active_, std::move( obs ) );
                active_.reset();
            } else if( start_requested_ ) {
                if( state ) {
                    game_rewards.begin( now, *state );
                    assign_initial( obs, *state );
                }
                b.begin_episode( static_cast<std::uint32_t>( action_keys.size() ), std::move( obs ) );
                start_requested_ = false;
            }
        }
        std::optional<command> take( bridge &b, double now, const reward_snapshot *state = nullptr ) {
            if( !owns_input( b ) || start_requested_ || active_ ) {
                return std::nullopt;
            }
            auto cmd = b.take();
            if( cmd ) {
                active_ = cmd;
                ++world_steps_;
                started_ = now;
                if( timing_ ) {
                    wall_started_ = std::chrono::steady_clock::now();
                    capture_ms_ = ui_ms_ = 0;
                }
                if( state ) {
                    game_rewards.start( now, *state );
                }
            }
            return cmd;
        }
        void terminal( bridge &b, const std::shared_ptr<const std::vector<std::uint8_t>> &pixels,
                       double now, std::string_view profile, bool died, const reward_snapshot *state = nullptr ) {
            if( active_ && pixels ) {
                observation obs;
                obs.rgb = *pixels;
            obs.highlight = b.latest_highlight();
                obs.capture_profile_id = std::string( profile );
                obs.elapsed_seconds = std::max( 0.0, now - started_ );
                obs.terminated = died;
                obs.truncated = !died;
                obs.reason = died ? "death" : "world_exit";
                if( died ) { assign_death( obs ); }
                if( state ) {
                    assign_reward( obs, game_rewards.finish( now, *state, died ) );
                }
                assign_timing( obs );
                b.finish( *active_, std::move( obs ) );
            } else if( pixels && b.managed_episodes() ) {
                observation obs;
                obs.rgb = *pixels;
            obs.highlight = b.latest_highlight();
                obs.capture_profile_id = std::string( profile );
                obs.terminated = died;
                obs.truncated = !died;
                obs.reason = died ? "death" : b.reset_requested() ? "reset" : "world_exit";
                if( died ) { assign_death( obs ); }
                if( state ) {
                    assign_initial( obs, *state );
                }
                b.terminal_without_action( std::move( obs ) );
            }
            end_world( b );
        }
    private:
        static void assign_death( observation &obs ) {
            obs.death_cause = game_rewards.death_cause().empty() ? "unknown" : game_rewards.death_cause();
            obs.death_detail = game_rewards.death_detail();
        }
        void assign_timing( observation &obs ) const {
            if( timing_ ) {
                obs.timing["engine_ms"] = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - wall_started_ ).count();
                obs.timing["capture_ms"] = capture_ms_;
                obs.timing["ui_ms"] = ui_ms_;
            }
        }
        static void assign_initial( observation &obs, const reward_snapshot &s ) {
            obs.reward_version = game_rewards.config().version;
            for( std::size_t i = 0; i < need_names.size(); ++i ) {
                obs.needs[need_names[i]] = s.needs[i];
            }
        }
        static void assign_reward( observation &obs, reward_result result ) {
            obs.reward = result.total;
            obs.breakdown = std::move( result.breakdown );
            obs.reward_details = std::move( result.details );
            obs.reward_events = std::move( result.events );
            obs.omitted_reward_events = result.omitted_events;
            reward_snapshot s;
            s.needs = result.needs;
            assign_initial( obs, s );
        }
        bool timing_ = false;
        std::chrono::steady_clock::time_point wall_started_;
        double capture_ms_ = 0, ui_ms_ = 0;
        bool enabled_ = false;
        bool world_ = false;
        bool start_requested_ = false;
        std::optional<command> active_;
        double started_ = 0;
        std::uint64_t world_steps_ = 0;
};

inline thread_local input_session game_input_session;

// Counts only outermost UI redraw (nested calls otherwise overlap).
// Timings are inclusive wall time, not an additive engine decomposition.
class scoped_step_timing
{
    public:
        enum class kind { ui, capture };
        explicit scoped_step_timing( kind k ) : kind_( k ) {
            auto &depth = kind_ == kind::ui ? ui_depth_ : capture_depth_;
            measured_ = depth++ == 0 && game_input_session.measure();
            if( measured_ ) {
                start_ = std::chrono::steady_clock::now();
            }
        }
        ~scoped_step_timing() {
            auto &depth = kind_ == kind::ui ? ui_depth_ : capture_depth_;
            --depth;
            if( measured_ ) {
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start_ ).count();
                if( kind_ == kind::ui ) {
                    game_input_session.add_ui_ms( ms );
                } else {
                    game_input_session.add_capture_ms( ms );
                }
            }
        }
        scoped_step_timing( const scoped_step_timing & ) = delete;
        scoped_step_timing &operator=( const scoped_step_timing & ) = delete;
    private:
        kind kind_;
        bool measured_ = false;
        std::chrono::steady_clock::time_point start_;
        inline static thread_local unsigned ui_depth_ = 0, capture_depth_ = 0;
};

// SDL adapter: capture/finalize before world cleanup, and pump pause at
// simulation boundaries. Only called on the game thread.
void finish_game_input( bool died );
void pump_game_input_boundary();

inline bool agent_controls_game() {
    const auto *b = current_game_bridge();
    return b && game_input_session.owns_input( *b );
}
inline bool experimental_input_enabled() {
    return current_game_bridge() && game_input_session.enabled() && game_input_session.world();
}

// Enforce semantic blocks at input-context and final gameplay dispatch.
// Ordinary local QUIT (Escape/cancel) is intentionally not blocked.
inline bool administrative_action( std::string_view action ) {
    constexpr std::string_view blocked[] = {
        "save", "quicksave", "quickload", "SUICIDE", "HELP_KEYBINDINGS",
        "toggle_language_to_en", "help", "DISPLAY_HELP", "open_options",
        "open_autopickup", "open_autonotes", "open_safemode", "open_color",
        "open_world_mods", "open_distraction_manager", "debug", "debug_mode",
        "toggle_fullscreen", "toggle_pixel_minimap", "toggle_panel_adm",
        "panel_mgmt", "reload_tileset", "toggle_prevent_occlusion",
        "diary", "debug_hour_timer"
    };
    return action.substr( 0, 6 ) == "debug_" ||
           std::find( std::begin( blocked ), std::end( blocked ), action ) != std::end( blocked );
}
} // namespace cdda_ai
