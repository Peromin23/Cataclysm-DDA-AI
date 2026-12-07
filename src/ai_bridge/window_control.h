#pragma once
#include <mutex>
#include <optional>
#include <string>
#include <utility>

namespace cdda_ai
{
struct window_status {
    bool supported = false;
    bool visible = true;
    bool pending = false;
    std::string error;
};

// Single pending request. All SDL operations are performed by the game thread.
class window_control
{
    public:
        void configure( bool supported, bool visible ) {
            std::lock_guard<std::mutex> lock( mutex_ );
            status_ = { supported, visible, false, {} };
            request_.reset();
        }
        window_status status() const {
            std::lock_guard<std::mutex> lock( mutex_ );
            return status_;
        }
        bool request( bool visible ) {
            std::lock_guard<std::mutex> lock( mutex_ );
            if( !status_.supported || status_.pending ) {
                return false;
            }
            status_.error.clear();
            if( status_.visible != visible ) {
                request_ = visible;
                status_.pending = true;
            }
            return true;
        }
        std::optional<bool> take() {
            std::lock_guard<std::mutex> lock( mutex_ );
            auto r = request_;
            request_.reset();
            return r;
        }
        void complete( bool actual, std::string error = {} ) {
            std::lock_guard<std::mutex> lock( mutex_ );
            status_.visible = actual;
            status_.pending = false;
            status_.error = std::move( error );
        }
    private:
        mutable std::mutex mutex_;
        window_status status_;
        std::optional<bool> request_;
};

// Startup policy, configured before SDL initialization, game thread only.
inline bool offscreen_start = false;
inline bool ai_unthrottled_present = false;
inline bool ai_no_sound = false;
} // namespace cdda_ai
