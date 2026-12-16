#include "transport.h"
#include "bridge.h"
#include "action_catalog.h"

#include <nlohmann/json.hpp>
#include <zmq.h>
#include <chrono>
#include <cerrno>
#include <stdexcept>
#include <utility>

namespace cdda_ai
{
namespace
{
using json = nlohmann::json;
using clock_type = std::chrono::steady_clock;
constexpr auto lease = std::chrono::seconds( 30 );

const char *name( phase p ) {
    switch( p ) {
        case phase::wait_client: return "wait_client";
        case phase::wait_action: return "wait_action";
        case phase::executing: return "executing";
        case phase::finalizing: return "finalizing";
        case phase::terminated: return "terminated";
        case phase::stopping: return "stopping";
    }
    return "unknown";
}
const char *name( mode m ) {
    switch( m ) {
        case mode::ai: return "ai";
        case mode::manual: return "manual";
        case mode::paused: return "paused";
    }
    return "unknown";
}
const char *name( outcome o ) {
    switch( o ) {
        case outcome::accepted: return "accepted";
        case outcome::in_progress: return "in_progress";
        case outcome::completed: return "completed";
        case outcome::not_ready: return "not_ready";
        case outcome::not_connected: return "not_connected";
        case outcome::wrong_episode: return "wrong_episode";
        case outcome::wrong_step: return "wrong_step";
        case outcome::conflicting_step: return "conflicting_step";
        case outcome::invalid_action: return "invalid_action";
        case outcome::paused: return "paused";
        case outcome::manual: return "manual";
        case outcome::busy: return "busy";
        case outcome::stopped: return "stopped";
    }
    return "unknown";
}

json snapshot( bridge &b ) {
    const auto s = b.get_status();
    const auto w = b.window.status();
    return { { "status", "ok" }, { "protocol_version", 0 }, { "phase", name( s.stage ) },
        { "mode", name( s.control ) }, { "connected", s.connected },
        { "world_loaded", s.world_loaded }, { "ready", s.ready },
        { "episode_id", s.episode }, { "next_step_id", s.next_step },
        { "auto_restart", b.auto_restart() }, { "managed_episodes", b.managed_episodes() },
        { "generation_error", b.generation_error() }, { "generation_stage", b.generation_stage() }, { "action_count", s.action_count }, { "action_manifest_version", action_manifest_version },
        { "action_manifest_hash", std::string( action_manifest_hash ) },
        { "in_flight", s.in_flight },
        { "window_control", w.supported }, { "window_visible", w.visible },
        { "window_pending", w.pending }, { "window_error", w.error },
        { "frame_width", observation_width() }, { "frame_height", observation_height() },
        { "frame_format", "RGB24" }, { "lease_seconds", lease.count() }, { "step_wait_ms", 20 }, { "highlight_v1", true } };
}

json error( const char *code ) {
    return { { "status", code } };
}

json describe( const result &r ) {
    json header = { { "status", "completed" }, { "episode_id", r.request.episode },
        { "step_id", r.request.step }, { "action_id", r.request.action },
        { "reward", r.data.reward }, { "terminated", r.data.terminated },
        { "truncated", r.data.truncated }, { "frame_width", observation_width() },
        { "frame_height", observation_height() }, { "frame_format", "RGB24" },
        { "capture_profile_id", r.data.capture_profile_id },
        { "info", { { "game_elapsed_seconds", r.data.elapsed_seconds },
                    { "reward_breakdown", r.data.breakdown }, { "reason", r.data.reason },
                    { "input_source", r.request.step == 0 ? ( r.data.terminated || r.data.truncated ? "none" : "initial" ) : "ai" } } } };
    if( !r.data.death_cause.empty() ) {
        header["info"]["death_cause"] = r.data.death_cause;
        header["info"]["death_detail"] = r.data.death_detail;
    }
    if( !r.data.timing.empty() ) {
        header["info"]["timing"] = r.data.timing;
    }
    if( !r.data.reward_version.empty() ) {
        auto &info = header["info"];
        info["reward_version"] = r.data.reward_version;
        info["reward_details"] = r.data.reward_details;
        info["needs"] = r.data.needs;
        info["reward_events"] = json::array();
        for( const auto &e : r.data.reward_events ) {
            info["reward_events"].push_back( { { "type", e.type }, { "amount", e.amount },
                { "game_seconds", e.game_seconds }, { "reward", e.reward } } );
        }
        info["omitted_reward_events"] = r.data.omitted_reward_events;
    }
    if( r.data.seed ) {
        header["info"]["seed"] = *r.data.seed;
    }
    return header;
}

bool receive_part( void *socket, std::string &out, bool &more ) {
    zmq_msg_t msg;
    if( zmq_msg_init( &msg ) != 0 ) {
        return false;
    }
    const int size = zmq_msg_recv( &msg, socket, 0 );
    if( size < 0 ) {
        zmq_msg_close( &msg );
        return false;
    }
    out.assign( static_cast<const char *>( zmq_msg_data( &msg ) ), zmq_msg_size( &msg ) );
    more = zmq_msg_more( &msg ) != 0;
    zmq_msg_close( &msg );
    return true;
}

bool send_response( void *socket, const std::string &route, const json &header,
                    const std::shared_ptr<const std::vector<std::uint8_t>> &frame = nullptr,
                    const std::shared_ptr<const highlight_frame> &highlight = nullptr ) {
    const std::string encoded = header.dump();
    if( zmq_send( socket, route.data(), route.size(), ZMQ_SNDMORE ) < 0 ||
        zmq_send( socket, encoded.data(), encoded.size(), frame ? ZMQ_SNDMORE : 0 ) < 0 ) {
        return false;
    }
    const bool extra = frame && highlight && !highlight->rgb.empty();
    if( frame && zmq_send( socket, frame->data(), frame->size(), extra ? ZMQ_SNDMORE : 0 ) < 0 ) {
        return false;
    }
    return !extra || zmq_send( socket, highlight->rgb.data(), highlight->rgb.size(), 0 ) >= 0;
}

void option( void *socket, int key, int value ) {
    if( zmq_setsockopt( socket, key, &value, sizeof( value ) ) != 0 ) {
        throw std::runtime_error( zmq_strerror( zmq_errno() ) );
    }
}
}

transport::transport( bridge &mailbox, std::uint16_t port, std::string token ) :
    mailbox_( mailbox )
{
    if( port == 0 || token.size() < 32 || token.size() > 256 ) {
        throw std::invalid_argument( "AI port or CDDA_AI_TOKEN invalid (token: 32-256 characters)" );
    }
    std::promise<std::string> startup;
    auto ready = startup.get_future();
    worker_ = std::thread( &transport::run, this, port, std::move( token ), std::move( startup ) );
    const std::string failure = ready.get();
    if( !failure.empty() ) {
        stop_ = true;
        worker_.join();
        throw std::runtime_error( failure );
    }
}

transport::~transport()
{
    stop_ = true;
    if( worker_.joinable() ) {
        worker_.join();
    }
}

void transport::run( std::uint16_t port, const std::string &token,
                     std::promise<std::string> startup )
{
    void *context = nullptr;
    void *socket = nullptr;
    bool started = false;
    try {
        context = zmq_ctx_new();
        if( !context ) {
            throw std::runtime_error( "ZeroMQ context creation failed" );
        }
        socket = zmq_socket( context, ZMQ_ROUTER );
        if( !socket ) {
            throw std::runtime_error( "ZeroMQ ROUTER creation failed" );
        }
        option( socket, ZMQ_LINGER, 0 );
        option( socket, ZMQ_RCVHWM, 16 );
        option( socket, ZMQ_SNDHWM, 16 );
        option( socket, ZMQ_SNDTIMEO, 100 );
        option( socket, ZMQ_ROUTER_MANDATORY, 1 );
        const std::int64_t max_message = 16384;
        if( zmq_setsockopt( socket, ZMQ_MAXMSGSIZE, &max_message, sizeof( max_message ) ) != 0 ) {
            throw std::runtime_error( "ZeroMQ message size limit failed" );
        }
        const std::string endpoint = "tcp://127.0.0.1:" + std::to_string( port );
        if( zmq_bind( socket, endpoint.c_str() ) != 0 ) {
            throw std::runtime_error( "Cannot bind " + endpoint + ": " + zmq_strerror( zmq_errno() ) );
        }
        startup.set_value( "" );
        started = true;
        std::string client;
        auto last_seen = clock_type::now();
        while( !stop_ ) {
            if( !client.empty() && clock_type::now() - last_seen >= lease ) {
                mailbox_.disconnect();
                client.clear();
            }
            zmq_pollitem_t item{ socket, 0, ZMQ_POLLIN, 0 };
            const int polled = zmq_poll( &item, 1, 50 );
            if( polled < 0 ) {
                if( zmq_errno() == EINTR ) {
                    continue;
                }
                throw std::runtime_error( "ZeroMQ poll failed" );
            }
            if( polled == 0 || !( item.revents & ZMQ_POLLIN ) ) {
                continue;
            }
            std::string route, payload, discarded;
            bool more = false;
            if( !receive_part( socket, route, more ) || !more ||
                !receive_part( socket, payload, more ) ) {
                continue;
            }
            const bool extra = more;
            while( more && receive_part( socket, discarded, more ) ) {}
            json header;
            std::shared_ptr<const std::vector<std::uint8_t>> frame;
            std::shared_ptr<const highlight_frame> highlight;
            bool wants_highlight = false;
            try {
                const json request = json::parse( payload, nullptr, false );
                if( extra || request.is_discarded() || !request.is_object() ||
                    !request.contains( "token" ) || !request["token"].is_string() ||
                    request["token"].get<std::string>() != token ) {
                    header = error( "unauthorized_or_invalid" );
                } else {
                    const std::string op = request.value( "command", "" );
                    wants_highlight = request.value( "highlight", false );
                    if( op == "hello" && ( client.empty() || client == route ) ) {
                        client = route;
                        last_seen = clock_type::now();
                        mailbox_.connect();
                        mailbox_.enable_highlights( wants_highlight );
                        header = snapshot( mailbox_ );
                    } else if( client.empty() || client != route ) {
                        header = error( "hello_required_or_client_busy" );
                    } else {
                        last_seen = clock_type::now();
                        if( op == "step" || op == "observe" || op == "reset" ) {
                            mailbox_.enable_highlights( wants_highlight );
                        }
                        if( op == "status" || op == "heartbeat" ) {
                            header = snapshot( mailbox_ );
                        } else if( op == "show_window" || op == "hide_window" ) {
                            const bool show = op == "show_window";
                            const auto w = mailbox_.window.status();
                            if( !w.supported ) {
                                header = error( "not_available" );
                            } else if( !show && mailbox_.get_status().control == mode::manual ) {
                                header = error( "manual" );
                            } else {
                                header = mailbox_.window.request( show ) ? snapshot( mailbox_ ) : error( "busy" );
                            }
                        } else if( op == "step" ) {
                            if( !request.contains( "episode_id" ) ||
                                !request["episode_id"].is_number_unsigned() ||
                                !request.contains( "step_id" ) ||
                                !request["step_id"].is_number_unsigned() ||
                                !request.contains( "action_id" ) ||
                                !request["action_id"].is_number_unsigned() ||
                                request["action_id"].get<std::uint64_t>() >
                                std::numeric_limits<std::uint32_t>::max() ) {
                                header = error( "invalid_request" );
                            } else {
                                command cmd{ request["episode_id"].get<std::uint64_t>(),
                                             request["step_id"].get<std::uint64_t>(),
                                             request["action_id"].get<std::uint32_t>() };
                                auto r = mailbox_.submit( cmd );
                                // Optional wire-v0 extension: older clients still get
                                // immediate accepted/in_progress replies.
                                if( !r.value && ( r.code == outcome::accepted || r.code == outcome::in_progress ) &&
                                    request.contains( "wait_ms" ) && request["wait_ms"].is_number_unsigned() ) {
                                    const auto ms = request["wait_ms"].get<std::uint64_t>();
                                    if( ms > 0 ) {
                                        auto completed = mailbox_.wait_completed( cmd,
                                            std::chrono::milliseconds( ms > 20 ? 20 : ms ) );
                                        if( completed ) {
                                            r = { outcome::completed, std::move( completed ) };
                                        }
                                    }
                                }
                                if( r.value ) {
                                    frame = std::shared_ptr<const std::vector<std::uint8_t>>(
                                                r.value, &r.value->data.rgb );
                                    if( wants_highlight ) {
                                        highlight = r.value->data.highlight;
                                    }
                                }
                                header = r.value ? describe( *r.value ) : error( name( r.code ) );
                                header["episode_id"] = cmd.episode;
                                header["step_id"] = cmd.step;
                                if( !r.value && r.code == outcome::not_ready ) {
                                    const auto failure = mailbox_.generation_error();
                                    if( !failure.empty() ) {
                                        header["generation_error"] = failure;
                                    }
                                }
                            }
                        } else if( op == "observe" ) {
                            const auto result = mailbox_.observe();
                            if( result ) {
                                frame = std::shared_ptr<const std::vector<std::uint8_t>>(
                                            result, &result->data.rgb );
                                if( wants_highlight ) {
                                    highlight = result->data.highlight;
                                }
                                header = describe( *result );
                            } else {
                                header = error( "not_ready" );
                            }
                        } else if( op == "frame" ) {
                            frame = mailbox_.latest_frame();
                            header = frame ? json{ { "status", "ok" }, { "frame_width", observation_width() },
                                { "frame_height", observation_height() }, { "frame_format", "RGB24" } } :
                                error( "not_ready" );
                        } else if( ( op == "pause" || op == "resume" || op == "set_mode" ) &&
                                   mailbox_.get_status().episode == 0 ) {
                            header = error( "not_ready" );
                        } else if( op == "pause" ) {
                            mailbox_.pause();
                            header = snapshot( mailbox_ );
                        } else if( op == "resume" ) {
                            header = mailbox_.resume() ? snapshot( mailbox_ ) : error( "cannot_resume" );
                        } else if( op == "set_mode" && request.value( "mode", "" ) == "manual" ) {
                            const auto w = mailbox_.window.status();
                            if( w.supported && ( !w.visible || w.pending ) ) {
                                header = error( "show_window_first" );
                            } else {
                                mailbox_.manual();
                                header = snapshot( mailbox_ );
                            }
                        } else if( op == "disconnect" ) {
                            mailbox_.disconnect();
                            client.clear();
                            header = snapshot( mailbox_ );
                        } else if( op == "reset" ) {
                            if( !request.contains( "episode_id" ) ||
                                !request["episode_id"].is_number_unsigned() ||
                                !request.contains( "request_id" ) || !request["request_id"].is_string() ) {
                                header = error( "invalid_request" );
                            } else {
                                const auto id = request["request_id"].get<std::string>();
                                const auto r = mailbox_.request_reset( id, request["episode_id"].get<std::uint64_t>() );
                                if( r.value ) {
                                    frame = std::shared_ptr<const std::vector<std::uint8_t>>(
                                                r.value, &r.value->data.rgb );
                                    if( wants_highlight ) {
                                        highlight = r.value->data.highlight;
                                    }
                                    header = describe( *r.value );
                                } else {
                                    header = { { "status", r.status } };
                                    if( !r.error.empty() ) {
                                        header["error"] = r.error;
                                    }
                                }
                                header["request_id"] = id;
                            }
                        } else if( op == "close" || op == "set_mode" ) {
                            // Must be wired to the game thread by the Episode/Input adapters.
                            header = error( "not_implemented" );
                        } else {
                            header = error( "unknown_command" );
                        }
                    }
                }
            } catch( const std::exception & ) {
                frame.reset();
                highlight.reset();
                header = error( "invalid_request" );
            }
            // A disconnected or slow client must not block game execution.
            // Fail closed on a send error; a new session can recover the cached response.
            header["instance_id"] = std::to_string( port );
            if( header.value( "terminated", false ) || header.value( "truncated", false ) ) {
                header["auto_restart"] = mailbox_.auto_restart() && header.value( "terminated", false );
            }
            if( wants_highlight && frame && header.value( "status", "" ) == "completed" ) {
                header["highlight_source"] = highlight ? ( highlight->human ? "human" : "ascii" ) : "unavailable";
                if( highlight ) {
                    header["highlight_width"] = highlight->width;
                    header["highlight_height"] = highlight->height;
                    header["highlight_reuses_agent"] = highlight->rgb.empty();
                }
            }
            if( !send_response( socket, route, header, frame, highlight ) ) {
                mailbox_.disconnect();
                client.clear();
            }
        }
    } catch( const std::exception &e ) {
        if( !started ) {
            startup.set_value( e.what() );
        }
    }
    mailbox_.disconnect();
    if( socket ) {
        zmq_close( socket );
    }
    if( context ) {
        zmq_ctx_term( context );
    }
}
} // namespace cdda_ai
