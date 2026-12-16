#pragma once
#include "capture_profile.h"
#include "reward_system.h"
#include "window_control.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cdda_ai
{
constexpr int frame_width = capture_profile::width;
constexpr int frame_height = capture_profile::height;
constexpr std::size_t frame_bytes = capture_profile::bytes;

enum class phase { wait_client, wait_action, executing, finalizing, terminated, stopping };
enum class mode { ai, manual, paused };
enum class outcome { accepted, in_progress, completed, not_ready, not_connected,
                     wrong_episode, wrong_step, conflicting_step, invalid_action,
                     paused, manual, busy, stopped };

struct command {
    std::uint64_t episode = 0;
    std::uint64_t step = 0;
    std::uint32_t action = 0;
    bool same( const command &other ) const {
        return episode == other.episode && step == other.step && action == other.action;
    }
};

struct observation {
    std::vector<std::uint8_t> rgb;
    double reward = 0;
    std::map<std::string, double> breakdown;
    std::map<std::string, double> reward_details, needs, timing;
    std::vector<reward_event> reward_events;
    std::string reward_version;
    std::uint64_t omitted_reward_events = 0;
    double elapsed_seconds = 0;
    bool terminated = false;
    bool truncated = false;
    std::string reason;
    std::string death_cause, death_detail;
    std::string capture_profile_id;
    std::optional<std::uint32_t> seed;
    std::shared_ptr<const highlight_frame> highlight;
};

struct result {
    command request;
    observation data;
};

struct reply {
    outcome code;
    std::shared_ptr<const result> value = nullptr;
};

struct reset_reply {
    std::string status;
    std::shared_ptr<const result> value;
    std::string error;
};

struct status {
    phase stage;
    mode control;
    bool connected;
    bool world_loaded;
    bool ready;
    std::uint64_t episode;
    std::uint64_t next_step;
    std::uint32_t action_count;
    bool in_flight;
};

// Shared mailbox. Only the game thread may call begin_episode, take, finish,
// or world_loaded. The network thread may submit/status/observe/control.
// No game object, renderer, or OS keyboard is reachable from this class.
class bridge
{
    public:
        window_control window;
        void set_episode_seed( std::uint32_t seed ) {
            std::lock_guard<std::mutex> lock( mutex_ );
            world_seed_ = seed;
        }
        void configure_episodes( bool enabled, bool automatic ) {
            std::lock_guard<std::mutex> lock( mutex_ );
            managed_ = enabled;
            automatic_ = enabled && automatic;
            reset_generating_ = enabled;
        }
        bool auto_restart() const {
            std::lock_guard<std::mutex> lock( mutex_ );
            return automatic_;
        }
        bool managed_episodes() const {
            std::lock_guard<std::mutex> lock( mutex_ );
            return managed_;
        }
        reset_reply request_reset( std::string id, std::uint64_t episode ) {
            std::lock_guard<std::mutex> lock( mutex_ );
            if( !managed_ || stage_ == phase::stopping ) {
                return { "not_available", nullptr, {} };
            }
            if( fatal_generation_ ) {
                return { "error", nullptr, reset_error_ };
            }
            if( id.empty() || id.size() > 64 ) {
                return { "invalid_request", nullptr, {} };
            }
            if( id == reset_id_ ) {
                if( episode != reset_episode_ ) {
                    return { "conflicting_reset", nullptr, {} };
                }
                if( reset_result_ ) {
                    return { "completed", reset_result_, {} };
                }
                if( !reset_error_.empty() ) {
                    return { "error", nullptr, reset_error_ };
                }
                return { "in_progress", nullptr, {} };
            }
            if( reset_pending_ || reset_generating_ ) {
                return { "busy", nullptr, {} };
            }
            if( episode != episode_ ) {
                return { "wrong_episode", nullptr, {} };
            }
            reset_id_ = std::move( id );
            reset_episode_ = episode;
            reset_result_.reset();
            reset_error_.clear();
            reset_pending_ = true;
            pending_.reset();
            ready_ = false;
            changed_.notify_all();
            return { "accepted", nullptr, {} };
        }
        bool reset_requested() const {
            std::lock_guard<std::mutex> lock( mutex_ );
            return reset_pending_;
        }
        bool take_reset() {
            std::lock_guard<std::mutex> lock( mutex_ );
            if( !reset_pending_ ) {
                return false;
            }
            reset_pending_ = false;
            reset_generating_ = true;
            // Keep the terminal result until the new initial observation.
            return true;
        }
        void generation_failed( std::string message, bool fatal = false ) {
            std::lock_guard<std::mutex> lock( mutex_ );
            reset_generating_ = false;
            reset_error_ = std::move( message );
            fatal_generation_ = fatal;
            reset_pending_ = false;
            ready_ = world_ = false;
            pending_.reset();
            active_.reset();
            changed_.notify_all();
        }
        void set_generation_stage( std::string value ) {
            std::lock_guard<std::mutex> lock( mutex_ );
            generation_stage_ = std::move( value );
        }
        std::string generation_stage() const {
            std::lock_guard<std::mutex> lock( mutex_ );
            return generation_stage_;
        }
        std::string generation_error() const {
            std::lock_guard<std::mutex> lock( mutex_ );
            return reset_error_;
        }

        void world_loaded( bool loaded ) {
            std::lock_guard<std::mutex> lock( mutex_ );
            world_ = loaded;
            if( loaded && managed_ ) {
                live_frame_.reset();
                live_highlight_.reset();
            }
            if( !loaded ) {
                ready_ = false;
                pending_.reset();
                active_.reset();
                manual_requested_ = false;
                // Keep the last valid terminal observation available until reset.
                if( stage_ != phase::terminated && stage_ != phase::stopping ) {
                    stage_ = phase::wait_client;
                }
            }
        }

        // Called only when all actual game providers are installed.
        // Never call with a placeholder image in the production game.
        std::uint64_t begin_episode( std::uint32_t actions, observation initial ) {
            if( actions == 0 || initial.terminated || initial.truncated ) {
                throw std::invalid_argument( "invalid initial observation or manifest" );
            }
            validate( initial );
            std::lock_guard<std::mutex> lock( mutex_ );
            if( stage_ == phase::stopping || active_ || pending_ ||
                episode_ == std::numeric_limits<std::uint64_t>::max() ) {
                throw std::logic_error( "episode cannot be reset now" );
            }
            initial.seed = world_seed_;
            const auto next_episode = episode_ + 1;
            auto next = std::make_shared<const result>( result{
                { next_episode, 0, 0 }, std::move( initial )
            } );
            previous_terminal_.reset();
            if( reset_generating_ && latest_ && ( latest_->data.terminated || latest_->data.truncated ) ) {
                previous_terminal_ = latest_;
            }
            terminal_notice_.reset();
            episode_ = next_episode;
            next_step_ = 1;
            actions_ = actions;
            latest_ = std::move( next );
            if( reset_generating_ ) {
                if( !reset_id_.empty() ) {
                    reset_result_ = latest_;
                }
                reset_generating_ = false;
            }
            reset_error_.clear();
            generation_stage_ = "ready";
            ready_ = world_ = true;
            manual_requested_ = false;
            control_ = mode::ai;
            stage_ = connected_ ? phase::wait_action : phase::wait_client;
            changed_.notify_all();
            return episode_;
        }

        void connect() {
            std::lock_guard<std::mutex> lock( mutex_ );
            if( stage_ == phase::stopping ) {
                return;
            }
            connected_ = true;
            if( ready_ && stage_ == phase::wait_client ) {
                stage_ = phase::wait_action;
            }
            changed_.notify_all();
        }

        void disconnect() {
            std::lock_guard<std::mutex> lock( mutex_ );
            enable_highlights( false );
            live_highlight_.reset();
            if( !connected_ ) {
                return;
            }
            connected_ = false;
            // Keep a pending/active command, but never start another key until
            // an explicit resume. Human control is independent of the client.
            if( control_ == mode::ai ) {
                previous_ = mode::ai;
                control_ = mode::paused;
            }
            if( stage_ == phase::wait_action ) {
                stage_ = phase::wait_client;
            }
            changed_.notify_all();
        }

        reply submit( command cmd ) {
            std::lock_guard<std::mutex> lock( mutex_ );
            if( stage_ == phase::stopping ) {
                return { outcome::stopped };
            }
            if( !connected_ ) {
                return { outcome::not_connected };
            }
            if( episode_ == 0 ) {
                return { outcome::not_ready };
            }
            if( cmd.episode != episode_ ) {
                if( previous_terminal_ && cmd.same( previous_terminal_->request ) && cmd.step != 0 ) {
                    return { outcome::completed, previous_terminal_ };
                }
                return { outcome::wrong_episode };
            }
            // Only a retry of the SAME numbered request is deduplicated.
            // Two consecutive identical action IDs are separate game inputs.
            if( latest_ && latest_->request.step != 0 && cmd.step == latest_->request.step ) {
                return cmd.same( latest_->request ) ?
                       reply{ outcome::completed, latest_ } : reply{ outcome::conflicting_step };
            }
            if( active_ || pending_ ) {
                const command &current = active_ ? *active_ : *pending_;
                if( cmd.step == current.step ) {
                    return { cmd.same( current ) ? outcome::in_progress : outcome::conflicting_step };
                }
                return { outcome::wrong_step };
            }
            if( !ready_ || reset_pending_ || reset_generating_ ) {
                return { outcome::not_ready };
            }
            if( control_ == mode::paused ) {
                return { outcome::paused };
            }
            if( control_ == mode::manual || manual_requested_ ) {
                return { outcome::manual };
            }
            if( cmd.step != next_step_ || cmd.step == std::numeric_limits<std::uint64_t>::max() ) {
                return { outcome::wrong_step };
            }
            if( cmd.action >= actions_ ) {
                return { outcome::invalid_action };
            }
            pending_ = cmd;
            changed_.notify_all();
            return { outcome::accepted };
        }

        // Bounded wait for a previously accepted command. Never enqueue or
        // advance an action here, and release the mutex while the game runs.
        std::shared_ptr<const result> wait_completed( const command &cmd,
                std::chrono::milliseconds timeout ) {
            std::unique_lock<std::mutex> lock( mutex_ );
            changed_.wait_for( lock, timeout, [&]() {
                return ( latest_ && cmd.same( latest_->request ) ) ||
                       stage_ == phase::stopping ||
                       ( !active_ && !pending_ );
            } );
            if( latest_ && cmd.same( latest_->request ) ) {
                return latest_;
            }
            return nullptr;
        }

        // Nonblocking. Call ONLY at a genuine decision boundary, never from
        // periodic UI/activity polls. The returned command is consumed once.
        std::optional<command> take() {
            std::lock_guard<std::mutex> lock( mutex_ );
            if( stage_ != phase::wait_action || !ready_ || !connected_ ||
                control_ != mode::ai || manual_requested_ || reset_pending_ || !pending_ || active_ ) {
                return std::nullopt;
            }
            active_ = pending_;
            pending_.reset();
            stage_ = phase::executing;
            return active_;
        }

        // Blocking decision boundary for the future SDL adapter. Pump is a
        // main-thread callback (events/operator controls only); false means
        // the caller wants to leave the wait. No game state is advanced here.
        // Never call from service_poll or while a previous command is active.
        template<typename Pump>
        std::optional<command> wait_for_action( Pump pump ) {
            for( ;; ) {
                if( !pump() ) {
                    return std::nullopt;
                }
                std::unique_lock<std::mutex> lock( mutex_ );
                if( !ready_ || stage_ == phase::stopping || control_ == mode::manual ||
                    manual_requested_ || reset_pending_ ) {
                    return std::nullopt;
                }
                if( active_ ) {
                    throw std::logic_error( "finish active step before waiting for a new one" );
                }
                if( stage_ == phase::wait_action && connected_ &&
                    control_ == mode::ai && pending_ ) {
                    active_ = pending_;
                    pending_.reset();
                    stage_ = phase::executing;
                    return active_;
                }
                // Wake immediately on a submitted command; otherwise allow
                // the game thread to pump its window even without a client.
                changed_.wait_for( lock, std::chrono::milliseconds( 16 ) );
            }
        }

        // Safe simulation boundary during a long-running action. The caller
        // retains the unfinished command and decides how to handle shutdown.
        template<typename Pump>
        bool wait_while_paused( Pump pump ) {
            for( ;; ) {
                if( !pump() ) {
                    return false;
                }
                std::unique_lock<std::mutex> lock( mutex_ );
                if( stage_ == phase::stopping ) {
                    return false;
                }
                if( control_ != mode::paused ) {
                    return true;
                }
                changed_.wait_for( lock, std::chrono::milliseconds( 16 ) );
            }
        }

        // True means the game adapter should stop advancing at the next safe
        // simulation boundary. The adapter owns SDL pumping and actual pause.
        bool should_pause() const {
            std::lock_guard<std::mutex> lock( mutex_ );
            return control_ == mode::paused || stage_ == phase::stopping;
        }

        // Called once after action processing, at next decision or terminal
        // boundary, before any world cleanup. Validation failures retain active
        // command so the adapter can report/recover instead of double executing.
        void finish( command cmd, observation obs ) {
            validate( obs );
            std::lock_guard<std::mutex> lock( mutex_ );
            if( !active_ || !cmd.same( *active_ ) || stage_ == phase::stopping ) {
                throw std::logic_error( "no matching active step" );
            }
            if( reset_pending_ && !obs.terminated ) {
                obs.truncated = true;
                obs.reason = "reset";
            } else if( manual_requested_ && !obs.terminated ) {
                obs.truncated = true;
                obs.reason = "manual_override";
            }
            obs.seed = world_seed_;
            auto completed = std::make_shared<const result>( result{ cmd, std::move( obs ) } );
            stage_ = phase::finalizing;
            latest_ = std::move( completed );
            active_.reset();
            ++next_step_;
            if( latest_->data.terminated || latest_->data.truncated ) {
                ready_ = false;
                stage_ = phase::terminated;
            } else {
                stage_ = connected_ ? phase::wait_action : phase::wait_client;
            }
            if( manual_requested_ ) {
                control_ = mode::manual;
                manual_requested_ = false;
            }
            changed_.notify_all();
        }

        // Pending but not yet consumed commands can be cancelled safely.
        // An executing command must finish first; no artificial rollback.
        void manual() {
            std::lock_guard<std::mutex> lock( mutex_ );
            if( stage_ == phase::stopping ) {
                return;
            }
            pending_.reset();
            if( active_ ) {
                manual_requested_ = true;
                control_ = mode::ai; // allow the already-issued step to finish
                changed_.notify_all();
                return;
            }
            control_ = mode::manual;
            ready_ = false;
            stage_ = phase::terminated;
            changed_.notify_all();
        }

        bool manual_pending() const {
            std::lock_guard<std::mutex> lock( mutex_ );
            return manual_requested_;
        }

        void pause() {
            std::lock_guard<std::mutex> lock( mutex_ );
            if( stage_ != phase::stopping && control_ != mode::paused ) {
                previous_ = control_;
                control_ = mode::paused;
                changed_.notify_all();
            }
        }

        bool resume() {
            std::lock_guard<std::mutex> lock( mutex_ );
            if( stage_ == phase::stopping || control_ != mode::paused ||
                ( previous_ == mode::ai && !connected_ ) ) {
                return false;
            }
            control_ = previous_;
            changed_.notify_all();
            return true;
        }

        status get_status() const {
            std::lock_guard<std::mutex> lock( mutex_ );
            return { stage_, control_, connected_, world_, ready_, episode_, next_step_,
                     actions_, active_.has_value() || pending_.has_value() };
        }

        // Death during manual control, or reset between steps, has no
        // new agent action. Keep the last actual step cache unchanged.
        void terminal_without_action( observation obs ) {
            validate( obs );
            std::lock_guard<std::mutex> lock( mutex_ );
            if( active_ || stage_ == phase::stopping ) {
                throw std::logic_error( "cannot publish actionless terminal" );
            }
            obs.seed = world_seed_;
            terminal_notice_ = std::make_shared<const result>( result{
                { episode_, 0, 0 }, std::move( obs )
            } );
            pending_.reset();
            ready_ = false;
            stage_ = phase::terminated;
        }

        std::shared_ptr<const result> observe() const {
            std::lock_guard<std::mutex> lock( mutex_ );
            return terminal_notice_ ? terminal_notice_ : latest_;
        }

        // Latest actual rendered image, independent of the RL step cache.
        // Frame inspection works before input/reward providers are connected.
        void publish_frame( std::vector<std::uint8_t> rgb ) {
            if( rgb.size() != observation_bytes() ) {
                throw std::invalid_argument( "invalid RGB frame size" );
            }
            auto pixels = std::make_shared<const std::vector<std::uint8_t>>( std::move( rgb ) );
            std::lock_guard<std::mutex> lock( mutex_ );
            if( stage_ != phase::stopping ) {
                live_frame_ = std::move( pixels );
            }
        }

        std::shared_ptr<const std::vector<std::uint8_t>> latest_frame() const {
            std::lock_guard<std::mutex> lock( mutex_ );
            return live_frame_;
        }

        void enable_highlights( bool enabled ) noexcept {
            highlights_enabled_.store( enabled, std::memory_order_relaxed );
        }
        bool highlights_enabled() const noexcept {
            return highlights_enabled_.load( std::memory_order_relaxed );
        }
        void publish_highlight( std::shared_ptr<const highlight_frame> frame ) {
            std::lock_guard<std::mutex> lock( mutex_ );
            live_highlight_ = std::move( frame );
        }
        std::shared_ptr<const highlight_frame> latest_highlight() const {
            std::lock_guard<std::mutex> lock( mutex_ );
            return highlights_enabled() ? live_highlight_ : nullptr;
        }

        void stop() {
            std::lock_guard<std::mutex> lock( mutex_ );
            stage_ = phase::stopping;
            ready_ = false;
            pending_.reset();
            changed_.notify_all();
        }

    private:
        static void validate( const observation &obs ) {
            if( obs.rgb.size() != observation_bytes() || !std::isfinite( obs.reward ) ||
                !std::isfinite( obs.elapsed_seconds ) || obs.elapsed_seconds < 0 ||
                ( obs.terminated && obs.truncated ) ) {
                throw std::invalid_argument( "invalid observation" );
            }
            for( const auto &entry : obs.breakdown ) {
                if( !std::isfinite( entry.second ) ) {
                    throw std::invalid_argument( "invalid reward breakdown" );
                }
            }
        }

        mutable std::mutex mutex_;
        std::condition_variable changed_;
        phase stage_ = phase::wait_client;
        mode control_ = mode::ai;
        mode previous_ = mode::ai;
        bool connected_ = false;
        bool world_ = false;
        bool ready_ = false;
        bool manual_requested_ = false;
        std::optional<std::uint32_t> world_seed_;
        bool managed_ = false;
        bool automatic_ = false;
        bool fatal_generation_ = false;
        bool reset_pending_ = false;
        bool reset_generating_ = false;
        std::string reset_id_;
        std::uint64_t reset_episode_ = 0;
        std::string reset_error_;
        std::string generation_stage_;
        std::shared_ptr<const result> reset_result_;
        std::shared_ptr<const result> previous_terminal_;
        std::shared_ptr<const result> terminal_notice_;
        std::uint64_t episode_ = 0;
        std::uint64_t next_step_ = 1;
        std::uint32_t actions_ = 0;
        std::optional<command> pending_;
        std::optional<command> active_;
        std::shared_ptr<const result> latest_;
        std::shared_ptr<const std::vector<std::uint8_t>> live_frame_;
    std::atomic<bool> highlights_enabled_{ false };
    std::shared_ptr<const highlight_frame> live_highlight_;
};
} // namespace cdda_ai
