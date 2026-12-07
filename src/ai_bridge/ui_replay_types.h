#pragma once

#include "ascii_scene.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cdda_ai
{
struct ui_rect {
    float x = 0, y = 0, w = 0, h = 0;
};

struct ui_layer {
    ui_rect bounds; // logical source pixels
    int cols = 0, rows = 0;
    std::vector<ascii_cell> cells;
    bool supported = true;
    std::string reason;
};

// Projection of native UI geometry, NOT a resize of rendered pixels.
// This prototype intentionally shares the current logical layout; its
// profile must not be used as the final independent-layout PPO profile.
class ui_projection
{
    public:
        ui_projection( float source_w, float source_h ) : w_( source_w ), h_( source_h ) {
            if( !std::isfinite( w_ ) || !std::isfinite( h_ ) || w_ <= 0 || h_ <= 0 ) {
                throw std::invalid_argument( "invalid UI projection dimensions" );
            }
        }
        ui_rect project( ui_rect r ) const {
            return { r.x * capture_profile::width / w_, r.y * capture_profile::height / h_,
                     r.w * capture_profile::width / w_, r.h * capture_profile::height / h_ };
        }
    private:
        float w_, h_;
};

// Keep layers of non-invalidated active UIs, remove closed/disabled ones,
// and replace a redrawn owner's content. No references to game objects.
class ui_layer_cache
{
    public:
        using owner = std::uintptr_t;
        void begin( std::vector<owner> order ) {
            order_ = std::move( order );
            for( auto it = layers_.begin(); it != layers_.end(); ) {
                if( std::find( order_.begin(), order_.end(), it->first ) == order_.end() ) {
                    it = layers_.erase( it );
                } else {
                    ++it;
                }
            }
            direct_.clear();
            current_ = 0;
        }
        void redraw( owner id ) {
            if( id == 0 || std::find( order_.begin(), order_.end(), id ) == order_.end() ) {
                throw std::logic_error( "unknown UI owner" );
            }
            current_ = id;
            layers_[id].clear();
        }
        void end_redraw() { current_ = 0; }
        void remove( owner id ) {
            layers_.erase( id );
            order_.erase( std::remove( order_.begin(), order_.end(), id ), order_.end() );
            if( current_ == id ) {
                current_ = 0;
            }
        }
        void add( ui_layer layer ) {
            if( current_ ) {
                layers_[current_].push_back( std::move( layer ) );
            } else {
                // Direct refreshes outside UI callbacks are valid too.
                // Replace a previous exact-rectangle direct refresh rather
                // than growing the list on every input poll.
                const ui_rect r = layer.bounds;
                direct_.erase( std::remove_if( direct_.begin(), direct_.end(),
                [&]( const ui_layer &old ) {
                    const ui_rect b = old.bounds;
                    return b.x == r.x && b.y == r.y && b.w == r.w && b.h == r.h;
                } ), direct_.end() );
                direct_.push_back( std::move( layer ) );
            }
        }
        std::vector<const ui_layer *> ordered() const {
            std::vector<const ui_layer *> result;
            for( owner id : order_ ) {
                const auto it = layers_.find( id );
                if( it != layers_.end() ) {
                    for( const auto &layer : it->second ) {
                        result.push_back( &layer );
                    }
                }
            }
            for( const auto &layer : direct_ ) {
                result.push_back( &layer );
            }
            return result;
        }
        void clear() {
            order_.clear();
            layers_.clear();
            direct_.clear();
            current_ = 0;
        }
    private:
        std::vector<owner> order_;
        std::map<owner, std::vector<ui_layer>> layers_;
        std::vector<ui_layer> direct_;
        owner current_ = 0;
};
} // namespace cdda_ai
