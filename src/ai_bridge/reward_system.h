#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cdda_ai
{
using need_values = std::array<double, 4>;
using reward_curve = std::vector<std::pair<double, double>>;
inline constexpr std::array<const char *, 4> need_names = {
    "health", "hydration", "nutrition", "alertness"
};
struct reward_config {
    std::string version = "reward-v2";
    need_values weights = { .35, .30, .20, .15 };
    need_values negative = { 5, 7, 10, 14 };
    need_values change = { 0, .02, .02, .01 };
    reward_curve hydration = { { 0, 100 }, { 80, 75 }, { 240, 50 }, { 600, 20 }, { 1200, 0 } };
    reward_curve nutrition = { { 0, 0 }, { 25, 20 }, { 50, 50 }, { 80, 75 }, { 100, 100 } };
    reward_curve alertness = { { 0, 100 }, { 191, 75 }, { 383, 50 }, { 575, 20 }, { 1000, 0 } };
    double state_hour = 1, survival_hour = .5, day_bonus = 5;
    double damage = -.5, healing = .1, death = -100, practical = 2, theoretical = 1, blocked = -.1;
    std::uint64_t idle_grace_steps = 100;
    double idle_penalty = -.001;
    // Zero retains the original flat penalty beyond the grace period.
    double idle_limit = 0, useful_bonus = 0;
    double idle_cost( std::uint64_t steps ) const {
        if( steps <= idle_grace_steps ) {
            return 0;
        }
        if( idle_limit == 0 || idle_penalty == 0 ) {
            return idle_penalty;
        }
        const auto excess = steps - idle_grace_steps;
        return excess <= 70 ? idle_penalty :
               excess <= 270 ? ( idle_penalty + idle_limit ) / 2 : idle_limit;
    }
    double kill_hostile = 0, kill_neutral = 0, kill_friendly = 0, pulp_corpse = 0;
    double visit_new_tile = 0, discover_new_tile = 0, discover_overmap_tile = 0;
    double discover_location = 0, craft_new_recipe = 0, acquire_useful_item = 0, complete_mission = 0;
    bool kill_enabled() const { return kill_hostile != 0 || kill_neutral != 0 || kill_friendly != 0; }
    void validate() const {
        double sum = 0;
        for( std::size_t i = 0; i < 4; ++i ) {
            if( !std::isfinite( weights[i] ) || weights[i] < 0 ||
                !std::isfinite( negative[i] ) || negative[i] < 0 ||
                !std::isfinite( change[i] ) || change[i] < 0 ) {
                throw std::invalid_argument( "invalid reward weights" );
            }
            sum += weights[i];
        }
        if( std::abs( sum - 1 ) > 1e-6 || version.empty() ) {
            throw std::invalid_argument( "reward weights must sum to one; version required" );
        }
        for( const auto *curve : { &hydration, &nutrition, &alertness } ) {
            if( curve->size() < 2 ) {
                throw std::invalid_argument( "reward curve needs two points" );
            }
            for( std::size_t i = 0; i < curve->size(); ++i ) {
                const auto p = ( *curve )[i];
                if( !std::isfinite( p.first ) || !std::isfinite( p.second ) ||
                    p.second < 0 || p.second > 100 || ( i && p.first <= ( *curve )[i-1].first ) ) {
                    throw std::invalid_argument( "invalid reward curve" );
                }
            }
        }
        for( double x : { kill_hostile, kill_neutral, kill_friendly, pulp_corpse, visit_new_tile,
                         discover_new_tile, discover_overmap_tile, discover_location,
                         craft_new_recipe, acquire_useful_item, complete_mission } ) {
            if( !std::isfinite( x ) || std::abs( x ) > 10000 ) {
                throw std::invalid_argument( "invalid activity reward coefficient" );
            }
        }
        if( !std::isfinite( idle_limit ) || ( idle_limit != 0 && idle_limit > idle_penalty ) ||
            !std::isfinite( useful_bonus ) || useful_bonus < 0 || useful_bonus > 10 ) {
            throw std::invalid_argument( "invalid practice rewards" );
        }
        if( healing > -damage ) {
            throw std::invalid_argument( "healing reward exceeds damage cost" );
        }
        for( double x : { state_hour, survival_hour, day_bonus, healing, practical, theoretical,
                         -damage, -death, -blocked, -idle_penalty } ) {
            if( !std::isfinite( x ) || x < 0 ) {
                throw std::invalid_argument( "invalid reward coefficient" );
            }
        }
    }
};
inline double curve_value( const reward_curve &curve, double x ) {
    if( !std::isfinite( x ) ) {
        throw std::invalid_argument( "non-finite need" );
    }
    if( x <= curve.front().first ) {
        return curve.front().second;
    }
    for( std::size_t i = 1; i < curve.size(); ++i ) {
        if( x <= curve[i].first ) {
            const auto a = curve[i-1], b = curve[i];
            return a.second + ( b.second - a.second ) * ( x - a.first ) / ( b.first - a.first );
        }
    }
    return curve.back().second;
}
struct reward_event {
    std::string type;
    double amount = 0, game_seconds = 0, reward = 0;
};
struct reward_result {
    std::map<std::string, double> breakdown, details;
    std::vector<reward_event> events;
    need_values needs = {};
    double total = 0;
    std::uint64_t omitted_events = 0;
};
using reward_tile = std::array<int, 3>;
struct reward_snapshot {
    need_values needs = { 100, 100, 100, 100 };
    std::map<std::string, std::pair<int, int>> skills;
    std::optional<reward_tile> position;
    bool asleep = false;
};
class reward_system
{
    public:
        void configure( reward_config c ) {
            c.validate();
            config_ = std::move( c );
        }
        const reward_config &config() const { return config_; }
        bool active() const { return active_; }
        const std::string &death_cause() const { return death_cause_; }
        const std::string &death_detail() const { return death_detail_; }
        void clear_death_cause() { death_cause_.clear(); death_detail_.clear(); }
        void note_death( const char *cause, std::string detail = {} ) {
            if( initialized_ && death_cause_.empty() ) {
                death_cause_ = cause;
                death_detail_ = std::move( detail );
            }
        }
        void new_world() {
            active_ = initialized_ = dead_ = false;
            clear_death_cause();
            age_ = 0;
            idle_steps_ = 0;
            totals_.clear();
            detail_totals_.clear();
            peaks_.clear();
            visited_.clear();
            discovered_.clear();
            overmap_.clear();
            locations_.clear();
            recipes_.clear();
            items_.clear();
            missions_.clear();
        }
        void begin( double now, const reward_snapshot &s ) {
            active_ = false;
            initialized_ = true;
            dead_ = false;
            clear_death_cause();
            last_ = now;
            age_ = 0;
            idle_steps_ = 0;
            next_bonus_.clear();
            previous_ = s.needs;
            peaks_ = s.skills;
            if( s.position ) {
                remember( visited_, *s.position );
            }
        }
        void start( double now, const reward_snapshot &s ) {
            if( !initialized_ ) {
                begin( now, s );
            }
            step_ = reward_result{};
            blocked_step_ = false;
            step_advanced_ = false;
            slept_ = s.asleep;
            initial_alertness_ = s.needs[3];
            local_discoveries_ = overmap_discoveries_ = location_discoveries_ = 0;
            if( now > last_ ) {
                idle_steps_ = 0;
            }
            for( const char *key : { "state", "change", "event", "survival" } ) {
                step_.breakdown[key] = 0;
            }
            last_ = now;
            previous_ = s.needs;
            if( s.position ) {
                remember( visited_, *s.position );
            }
            // Do not reward changes made outside an AI action.
            for( const auto &p : s.skills ) {
                auto &peak = peaks_[p.first];
                peak.first = std::max( peak.first, p.second.first );
                peak.second = std::max( peak.second, p.second.second );
            }
            active_ = true;
        }
        double state_rate( std::size_t i, double p ) const {
            const double n = ( std::clamp( p, 0.0, 100.0 ) - 50 ) / 50;
            return config_.state_hour * config_.weights[i] * n * ( n < 0 ? config_.negative[i] : 1 );
        }
        void sample( double now, const reward_snapshot &s ) {
            if( !active_ || !std::isfinite( now ) || now < last_ ) {
                return;
            }
            slept_ = slept_ || s.asleep;
            const double dt = now - last_;
            step_advanced_ = step_advanced_ || dt > 0;
            if( config_.visit_new_tile != 0 && s.position && remember( visited_, *s.position ) ) {
                event( "event", "activity.visit_new_tile", 1, config_.visit_new_tile, now );
            }
            const double old_age = age_;
            age_ += dt;
            for( std::size_t i = 0; i < 4; ++i ) {
                const double state = ( state_rate( i, previous_[i] ) + state_rate( i, s.needs[i] ) ) *
                                     .5 * dt / 3600;
                add( "state", std::string( "state." ) + need_names[i], state );
                add( "change", std::string( "change." ) + need_names[i],
                     config_.change[i] * ( s.needs[i] - previous_[i] ) );
            }
            add( "survival", "survival.time", config_.survival_hour * dt / 3600 );
            const double days = std::floor( age_ / 86400 ) - std::floor( old_age / 86400 );
            if( days > 0 ) {
                event( "survival", "survival.days", days, config_.day_bonus, now );
            }
            last_ = now;
            previous_ = s.needs;
            for( const auto &p : s.skills ) {
                skill( p.first, p.second.first, p.second.second, now );
            }
        }
        void skill( const std::string &id, int practical, int theory, double now ) {
            if( !active_ ) {
                return;
            }
            auto &peak = peaks_[id];
            if( practical > peak.first ) {
                event( "event", "event.practical." + id, practical - peak.first, config_.practical, now );
                peak.first = practical;
            }
            if( theory > peak.second ) {
                event( "event", "event.theoretical." + id, theory - peak.second, config_.theoretical, now );
                peak.second = theory;
            }
        }
        void hp( int before, int after, double now ) {
            if( !active_ ) {
                return;
            }
            if( after < before ) {
                event( "event", "event.damage", before - after, config_.damage, now );
            } else if( after > before ) {
                event( "event", "event.healing", after - before, config_.healing, now );
            }
        }
        // Each call is from a real game event, never an inferred image label.
        void kill( int attitude, double now ) {
            if( !active_ ) { return; }
            if( attitude == 0 ) {
                event( "event", "activity.kill_hostile", 1, config_.kill_hostile, now );
            } else if( attitude == 1 ) {
                event( "event", "activity.kill_neutral", 1, config_.kill_neutral, now );
            } else if( attitude == 2 ) {
                event( "event", "activity.kill_friendly", 1, config_.kill_friendly, now );
            }
        }
        // Reward only a transition from revivable to permanently pulped.
        void pulp( bool was_revivable, bool is_revivable, double now ) {
            if( active_ && was_revivable && !is_revivable ) {
                event( "event", "activity.pulp_corpse", 1, config_.pulp_corpse, now );
            }
        }
        void discover( const reward_tile &tile, double now ) {
            if( remember( discovered_, tile ) && active_ && local_discoveries_ < 128 ) {
                ++local_discoveries_;
                event( "event", "activity.discover_new_tile", 1, config_.discover_new_tile, now );
            }
        }
        void discover_overmap( const reward_tile &tile, double now ) {
            if( remember( overmap_, tile ) && active_ && overmap_discoveries_ < 32 ) {
                ++overmap_discoveries_;
                event( "event", "activity.discover_overmap_tile", 1, config_.discover_overmap_tile, now );
            }
        }
        void location( const std::string &id, double now ) {
            if( remember( locations_, id ) && active_ && location_discoveries_ < 4 ) {
                ++location_discoveries_;
                event( "event", "activity.discover_location", 1, config_.discover_location, now );
            }
        }
        void craft( const std::string &id, double now ) {
            unique_activity( recipes_, id, "activity.craft_new_recipe", config_.craft_new_recipe, now );
        }
        void acquire( const std::string &id, double now ) {
            unique_activity( items_, id, "activity.acquire_useful_item", config_.acquire_useful_item, now );
        }
        void mission( int id, double now ) {
            if( active_ && remember( missions_, id ) ) {
                event( "event", "activity.complete_mission", 1, config_.complete_mission, now );
            }
        }
        // A confirmed useful action is visible to the trainer even with the bonus disabled.
        void useful( const std::string &skill, double fraction, double now ) {
            if( !active_ || !( fraction > 0 ) || !std::isfinite( fraction ) ) {
                return;
            }
            const double amount = std::min( fraction, 1.0 );
            const bool pay = next_bonus_.count( skill ) == 0 || now >= next_bonus_.at( skill );
            event( "event", "gameplay.useful_" + skill, amount, pay ? config_.useful_bonus : 0, now );
            if( pay ) {
                next_bonus_[skill] = now + 3600;
            }
        }
        void gameplay( const std::string &id, double now ) {
            if( active_ ) {
                event( "event", "gameplay." + id, 1, 0, now );
            }
        }
        void achievement( const std::string &id ) {
            if( active_ ) {
                event( "event", "achievement." + id, 1, 0, last_ );
            }
        }
        void blocked() {
            if( active_ && !blocked_step_ ) {
                blocked_step_ = true;
                event( "event", "event.blocked", 1, config_.blocked, last_ );
            }
        }
        void cancel() { active_ = false; }
        reward_result finish( double now, const reward_snapshot &s, bool died ) {
            if( !active_ ) {
                return {};
            }
            sample( now, s );
            if( !died && step_advanced_ && slept_ && s.needs[3] - initial_alertness_ >= 5 ) {
                useful( "sleep", ( s.needs[3] - initial_alertness_ ) / 20.0, now );
            }
            if( step_advanced_ ) {
                idle_steps_ = 0;
            } else if( !died && std::isfinite( now ) && now >= last_ ) {
                if( idle_steps_ != std::numeric_limits<std::uint64_t>::max() ) {
                    ++idle_steps_;
                }
                if( idle_steps_ > config_.idle_grace_steps && config_.idle_penalty != 0 ) {
                    event( "event", "event.idle", 1, config_.idle_cost( idle_steps_ ), now );
                }
            }
            if( died && !dead_ ) {
                event( "event", "event.death", 1, config_.death, now );
                dead_ = true;
            }
            active_ = false;
            step_.needs = s.needs;
            for( const auto &v : step_.details ) {
                detail_totals_[v.first] += v.second;
            }
            for( const auto &v : step_.breakdown ) {
                step_.total += v.second;
                totals_[v.first] += v.second;
            }
            return step_;
        }
        const std::map<std::string, double> &totals() const { return totals_; }
        const std::map<std::string, double> &detail_totals() const { return detail_totals_; }
    private:
        // Stop granting novelty once a bounded set is full; never evict and re-reward.
        template<class T>
        static bool remember( std::set<T> &seen, const T &id ) {
            return seen.size() < 262144 && seen.insert( id ).second;
        }
        void unique_activity( std::set<std::string> &seen, const std::string &id,
                              const char *key, double coefficient, double now ) {
            if( active_ && remember( seen, id ) ) {
                event( "event", key, 1, coefficient, now );
            }
        }
        void add( const std::string &category, const std::string &key, double value ) {
            step_.breakdown[category] += value;
            step_.details[key] += value;
        }
        void event( const std::string &category, const std::string &key, double amount,
                    double coefficient, double now ) {
            const double value = amount * coefficient;
            if( coefficient != 0 ) {
                add( category, key, value );
            }
            if( step_.events.size() < 256 ) {
                step_.events.push_back( { key, amount, now, value } );
            } else {
                ++step_.omitted_events;
            }
        }
        std::set<reward_tile> visited_, discovered_, overmap_;
        std::set<std::string> locations_, recipes_, items_;
        std::set<int> missions_;
        unsigned local_discoveries_ = 0, overmap_discoveries_ = 0, location_discoveries_ = 0;
        std::string death_cause_, death_detail_;
        reward_config config_;
        reward_result step_;
        std::map<std::string, double> next_bonus_;
        std::map<std::string, double> totals_, detail_totals_;
        std::map<std::string, std::pair<int, int>> peaks_;
        need_values previous_ = {};
        bool active_ = false, initialized_ = false, dead_ = false, blocked_step_ = false;
        bool step_advanced_ = false, slept_ = false;
        double initial_alertness_ = 0;
        std::uint64_t idle_steps_ = 0;
        double last_ = 0, age_ = 0;
};
inline thread_local reward_system game_rewards;
} // namespace cdda_ai
