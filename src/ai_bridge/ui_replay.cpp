#include "ui_replay.h"
#include "frame_capture.h"
#include "game_binding.h"
#include "native_ascii_cells.h"
#include "native_map_capture.h"

#include "../cursesdef.h"
#include "../debug.h"
#include "../game.h"
#include "../map.h"
#include "../avatar.h"
#include "../omdata.h"
#include "../overmapbuffer.h"
#include "../output.h"
#include "../path_info.h"

#include <SDL3/SDL.h>
#include <imgui/imgui.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cdda_ai
{
namespace
{
struct replay_state {
    std::filesystem::path path;
    ui_layer_cache layers;
    int width = 0;
    int height = 0;
    bool open = false;
    bool valid = false;
    bool failed = false;
    std::uint64_t generation = 0;
    std::uint64_t dumped = 0;
};
thread_local replay_state state;
thread_local bool fixed_layout = false;
thread_local frame_source source = frame_source::ascii;

void require( bool ok, const char *what )
{
    if( !ok ) {
        throw std::runtime_error( std::string( what ) + ": " + SDL_GetError() );
    }
}

template<typename F>
void guarded( F operation ) noexcept
{
    if( !ui_replay_enabled() ) {
        return;
    }
    try {
        operation();
    } catch( const std::exception &err ) {
        state.failed = true;
        state.valid = false;
        DebugLog( D_ERROR, D_MAIN ) << "AI UI replay: " << err.what();
    } catch( ... ) {
        state.failed = true;
        state.valid = false;
    }
}

using texture_ptr = std::unique_ptr<SDL_Texture, decltype( &SDL_DestroyTexture )>;

texture_ptr copy_atlas( SDL_Renderer &renderer, const ImTextureData &data )
{
    if( !data.Pixels || data.Width <= 0 || data.Height <= 0 ||
        data.Width > 8192 || data.Height > 8192 ||
        ( data.Format != ImTextureFormat_RGBA32 && data.Format != ImTextureFormat_Alpha8 ) ) {
        throw std::runtime_error( "unsupported or unavailable ImGui atlas pixels" );
    }
    const std::size_t count = static_cast<std::size_t>( data.Width ) * data.Height;
    if( count > 16u * 1024u * 1024u ) {
        throw std::runtime_error( "ImGui atlas exceeds diagnostic size limit" );
    }
    std::vector<std::uint8_t> converted;
    const void *pixels = data.Pixels;
    if( data.Format == ImTextureFormat_Alpha8 ) {
        converted.assign( count * 4, 255 );
        for( std::size_t i = 0; i < count; ++i ) {
            converted[4 * i + 3] = data.Pixels[i];
        }
        pixels = converted.data();
    }
    texture_ptr texture( SDL_CreateTexture( &renderer, SDL_PIXELFORMAT_RGBA32,
                         SDL_TEXTUREACCESS_STATIC, data.Width, data.Height ), &SDL_DestroyTexture );
    require( static_cast<bool>( texture ), "create replay atlas" );
    require( SDL_UpdateTexture( texture.get(), nullptr, pixels, data.Width * 4 ),
             "upload replay atlas" );
    require( SDL_SetTextureBlendMode( texture.get(), SDL_BLENDMODE_BLEND ), "replay atlas blend" );
    require( SDL_SetTextureScaleMode( texture.get(), SDL_SCALEMODE_LINEAR ), "replay atlas filter" );
    return texture;
}

SDL_Rect clip_rect( const ImDrawCmd &cmd, const ImDrawData &data,
                    const ui_projection &projection )
{
    const ui_rect r = projection.project( {
        cmd.ClipRect.x - data.DisplayPos.x, cmd.ClipRect.y - data.DisplayPos.y,
        cmd.ClipRect.z - cmd.ClipRect.x, cmd.ClipRect.w - cmd.ClipRect.y
    } );
    if( !std::isfinite( r.x ) || !std::isfinite( r.y ) ||
        !std::isfinite( r.w ) || !std::isfinite( r.h ) ) {
        throw std::runtime_error( "non-finite ImGui clip" );
    }
    const int left = static_cast<int>( std::floor( std::clamp( r.x, 0.0f,
                                         static_cast<float>( capture_profile::width ) ) ) );
    const int top = static_cast<int>( std::floor( std::clamp( r.y, 0.0f,
                                        static_cast<float>( capture_profile::height ) ) ) );
    const int right = static_cast<int>( std::ceil( std::clamp( r.x + r.w, 0.0f,
                                          static_cast<float>( capture_profile::width ) ) ) );
    const int bottom = static_cast<int>( std::ceil( std::clamp( r.y + r.h, 0.0f,
                                           static_cast<float>( capture_profile::height ) ) ) );
    return { left, top, std::max( 0, right - left ), std::max( 0, bottom - top ) };
}

// Re-rasterize the already-finalized ImGui triangles. No second NewFrame,
// input, UI callbacks, or use of the human GPU textures. Atlas textures
// are reconstructed from ImGui's owned CPU pixels on the private renderer.
void render_imgui( SDL_Renderer &renderer, const ImDrawData &data )
{
    ui_projection projection( data.DisplaySize.x, data.DisplaySize.y );
    std::map<const ImTextureData *, texture_ptr> atlases;
    require( SDL_SetRenderDrawBlendMode( &renderer, SDL_BLENDMODE_BLEND ), "ImGui replay blend" );
    for( const ImDrawList *list : data.CmdLists ) {
        std::vector<SDL_Vertex> vertices;
        vertices.reserve( list->VtxBuffer.Size );
        for( const ImDrawVert &v : list->VtxBuffer ) {
            const ui_rect p = projection.project( { v.pos.x - data.DisplayPos.x,
                                                    v.pos.y - data.DisplayPos.y, 0, 0 } );
            if( !std::isfinite( p.x ) || !std::isfinite( p.y ) ) {
                throw std::runtime_error( "non-finite ImGui vertex" );
            }
            const auto channel = [&]( int shift ) {
                return static_cast<float>( ( v.col >> shift ) & 255u ) / 255.0f;
            };
            vertices.push_back( { { p.x, p.y }, { channel( IM_COL32_R_SHIFT ),
                                 channel( IM_COL32_G_SHIFT ), channel( IM_COL32_B_SHIFT ),
                                 channel( IM_COL32_A_SHIFT ) }, { v.uv.x, v.uv.y } } );
        }
        for( const ImDrawCmd &cmd : list->CmdBuffer ) {
            if( cmd.UserCallback ) {
                // Never execute renderer-specific callbacks again.
                continue;
            }
            if( cmd.ElemCount == 0 ) {
                continue;
            }
            const SDL_Rect clip = clip_rect( cmd, data, projection );
            if( clip.w == 0 || clip.h == 0 ) {
                continue;
            }
            const ImTextureData *atlas = cmd.TexRef._TexData;
            if( !atlas || !atlas->Pixels ) {
                // These are usually tiled item/portrait illustrations. A
                // human GPU texture cannot be shared across SDL renderers.
                continue;
            }
            auto texture = atlases.find( atlas );
            if( texture == atlases.end() ) {
                texture = atlases.emplace( atlas, copy_atlas( renderer, *atlas ) ).first;
            }
            if( cmd.IdxOffset > static_cast<unsigned>( list->IdxBuffer.Size ) ||
                cmd.ElemCount > static_cast<unsigned>( list->IdxBuffer.Size ) - cmd.IdxOffset ||
                cmd.ElemCount > static_cast<unsigned>( std::numeric_limits<int>::max() ) ) {
                throw std::runtime_error( "invalid ImGui index range" );
            }
            std::vector<int> indices;
            indices.reserve( cmd.ElemCount );
            for( unsigned i = 0; i < cmd.ElemCount; ++i ) {
                const std::size_t index = static_cast<std::size_t>( cmd.VtxOffset ) +
                                          list->IdxBuffer[cmd.IdxOffset + i];
                if( index >= vertices.size() ) {
                    throw std::runtime_error( "invalid ImGui vertex index" );
                }
                indices.push_back( static_cast<int>( index ) );
            }
            require( SDL_SetRenderClipRect( &renderer, &clip ), "ImGui replay clip" );
            require( SDL_RenderGeometry( &renderer, texture->second.get(), vertices.data(),
                                         static_cast<int>( vertices.size() ), indices.data(),
                                         static_cast<int>( indices.size() ) ), "ImGui replay geometry" );
        }
    }
    require( SDL_SetRenderClipRect( &renderer, nullptr ), "reset ImGui replay clip" );
    require( SDL_FlushRenderer( &renderer ), "flush ImGui replay" );
}
} // namespace

void configure_ui_replay( std::filesystem::path path )
{
    state = replay_state{};
    state.path = std::move( path );
}

void configure_fixed_ui_layout( bool enabled ) noexcept
{
    fixed_layout = enabled;
}
bool fixed_ui_layout_enabled() noexcept
{
    return fixed_layout;
}
void configure_frame_source( frame_source value ) noexcept
{
    source = value;
}
bool human_frame_enabled() noexcept
{
    return source == frame_source::human && current_game_bridge();
}
bool ui_replay_enabled() noexcept
{
    return !state.path.empty() ||
           ( current_game_bridge() && ( source == frame_source::ascii || ( !high_resolution_observation() && current_game_bridge()->highlights_enabled() ) ) );
}
void publish_human_frame( SDL_Renderer *renderer, int width, int height, bool highlight ) noexcept
{
    auto *bridge = current_game_bridge();
    const bool agent = human_frame_enabled();
    if( !bridge || ( !agent && !highlight ) || !renderer ) {
        return;
    }
    try {
        highlight_frame extra;
        // Bound optional readback even if the native target was configured huge.
        const bool capture = highlight && width > 0 && height > 0 &&
                             width <= 4096 && height <= 4096;
        if( !agent && !capture ) {
            return;
        }
        auto frame = frame_capture::read_game_target( *renderer, width, height,
                     capture && !high_resolution_observation() ? &extra : nullptr, agent );
        if( agent ) {
            bridge->publish_frame( std::move( frame.rgb ) );
            if( highlight && high_resolution_observation() ) {
                // The exact agent frame is also the operator highlight. No second readback or payload.
                extra.width = observation_width();
                extra.height = observation_height();
                extra.human = true;
                bridge->publish_highlight( std::make_shared<const highlight_frame>( extra ) );
            }
        }
        if( !extra.rgb.empty() ) {
            bridge->publish_highlight( std::make_shared<const highlight_frame>( std::move( extra ) ) );
        }
    } catch( const std::exception &err ) {
        DebugLog( D_ERROR, D_MAIN ) << "AI human capture: " << err.what();
    }
}

void ui_replay_begin( const std::vector<ui_layer_cache::owner> &owners, int width, int height ) noexcept
{
    guarded( [&] {
        ui_projection check( static_cast<float>( width ), static_cast<float>( height ) );
        ( void )check;
        state.valid = false;
        state.failed = false;
        if( state.width != width || state.height != height ) {
            state.layers.clear();
        }
        state.width = width;
        state.height = height;
        state.layers.begin( owners );
        state.open = true;
    } );
}

void ui_replay_begin_owner( const void *owner ) noexcept
{
    guarded( [&] {
        if( state.open && !state.failed ) {
            state.layers.redraw( reinterpret_cast<ui_layer_cache::owner>( owner ) );
        }
    } );
}
void ui_replay_end_owner() noexcept
{
    if( ui_replay_enabled() ) {
        state.layers.end_redraw();
    }
}
void ui_replay_remove_owner( const void *owner ) noexcept
{
    guarded( [&] {
        state.layers.remove( reinterpret_cast<ui_layer_cache::owner>( owner ) );
        // ImGui draw data may still contain the destroyed window.
        state.valid = false;
    } );
}
void ui_replay_abort() noexcept
{
    if( ui_replay_enabled() ) {
        state.open = state.valid = false;
        state.failed = true;
        state.layers.clear();
    }
}
void ui_replay_finish( const ImDrawData *data ) noexcept
{
    guarded( [&] {
        state.valid = state.open && !state.failed && data && data->Valid;
        state.open = false;
        if( state.valid ) {
            ++state.generation;
        }
    } );
}
void ui_replay_window( const catacurses::window &window, ui_rect rect ) noexcept
{
    guarded( [&] {
        if( state.width <= 0 || state.height <= 0 || state.failed ||
            rect.w <= 0 || rect.h <= 0 ) {
            return;
        }
        state.layers.add( snapshot_native_ascii_window( window, rect ) );
        ++state.generation;
    } );
}
void ui_replay_local_map( game &session, const map &here, ui_rect rect ) noexcept
{
    guarded( [&] {
        if( state.width <= 0 || state.height <= 0 || state.failed ) {
            return;
        }
        const ui_rect projected = ui_projection( static_cast<float>( state.width ),
                                  static_cast<float>( state.height ) ).project( rect );
        const int cols = std::clamp( static_cast<int>( std::lround( projected.w /
                                     capture_profile::cell_width ) ), 1, ascii_scene::cols );
        const int rows = std::clamp( static_cast<int>( std::lround( projected.h /
                                     capture_profile::cell_height ) ), 1, ascii_scene::rows );
        const auto cells = build_native_local_map( session, here, session.ter_view_p, cols, rows );
        state.layers.add( snapshot_native_ascii_window( cells, rect ) );
        ++state.generation;
    } );
}
void ui_replay_overmap( const tripoint_abs_omt &center, ui_rect rect ) noexcept
{
    guarded( [&] {
        if( state.width <= 0 || state.height <= 0 || state.failed ) {
            return;
        }
        const ui_rect projected = ui_projection( static_cast<float>( state.width ),
                                  static_cast<float>( state.height ) ).project( rect );
        const int cols = std::clamp( static_cast<int>( std::lround( projected.w /
                                     capture_profile::cell_width ) ), 1, ascii_scene::cols );
        const int rows = std::clamp( static_cast<int>( std::lround( projected.h /
                                     capture_profile::cell_height ) ), 1, ascii_scene::rows );
        const auto cells = catacurses::newwin( rows, cols, point::zero );
        werase( cells );
        const tripoint_abs_omt player = get_avatar().pos_abs_omt();
        for( int y = 0; y < rows; ++y ) {
            for( int x = 0; x < cols; ++x ) {
                const tripoint_abs_omt p = center + point( x - cols / 2, y - rows / 2 );
                const auto known = overmap_buffer.peek_seen_terrain( p );
                if( p == player ) {
                    mvwputch( cells, point( x, y ), c_white, '@' );
                } else if( known ) {
                    const auto &[id, vision] = *known;
                    mvwputch( cells, point( x, y ), id->get_color( vision ),
                              id->get_symbol( vision ) );
                } else {
                    mvwputch( cells, point( x, y ), c_dark_gray, '#' );
                }
            }
        }
        // Mark selection without modifying the map or revealing unseen terrain.
        mvwputch( cells, point( cols / 2, rows / 2 ), c_yellow, '+' );
        state.layers.add( snapshot_native_ascii_window( cells, rect ) );
        ++state.generation;
    } );
}
void ui_replay_unsupported( ui_rect rect, const char *reason ) noexcept
{
    guarded( [&] {
        if( state.width > 0 && state.height > 0 && !state.failed ) {
            state.layers.add( { rect, 0, 0, {}, false, reason } );
            ++state.generation;
        }
    } );
}

void ui_replay_dump_at_input( bool highlight_ascii ) noexcept
{
    if( ( source != frame_source::ascii && state.path.empty() && !highlight_ascii ) ||
        !ui_replay_enabled() || state.open || state.width <= 0 || state.height <= 0 ) {
        return;
    }
    try {
        const ImDrawData *data = ImGui::GetCurrentContext() ? ImGui::GetDrawData() : nullptr;
        const auto layers = state.layers.ordered();
        const ui_projection projection( static_cast<float>( state.width ),
                                        static_cast<float>( state.height ) );
        frame_capture backend;
        auto frame = backend.capture( [&]( SDL_Renderer &renderer ) {
            for( const ui_layer *layer : layers ) {
                const ui_rect rect = projection.project( layer->bounds );
                try {
                    if( layer->supported ) {
                        render_native_ascii_layer( renderer, *layer, rect,
                                                   PATH_INFO::fontdir() + "unifont.ttf" );
                    } else {
                        const SDL_FRect bounds{ rect.x, rect.y, rect.w, rect.h };
                        require( SDL_SetRenderDrawColor( &renderer, 0, 0, 0, 255 ), "layer color" );
                        require( SDL_RenderFillRect( &renderer, &bounds ), "layer clear" );
                    }
                } catch( const std::exception & ) {
                    // A broken individual layer is not a reason to block pixels.
                }
            }
            if( state.valid && data && data->Valid ) {
                try {
                    render_imgui( renderer, *data );
                } catch( const std::exception & ) {
                    // Send the portion already drawn. Do not retry UI callbacks.
                    SDL_SetRenderClipRect( &renderer, nullptr );
                }
            }
            return true;
        }, "ascii-rgb640x480-experimental" );
        // Explicit legacy diagnostic only; normal agent mode does no file I/O.
        if( !state.path.empty() && state.generation != state.dumped ) {
            try {
                frame_capture::save_bmp( frame, state.path );
                state.dumped = state.generation;
            } catch( const std::exception &err ) {
                DebugLog( D_ERROR, D_MAIN ) << "AI optional BMP export: " << err.what();
            }
        }
        if( auto *bridge = current_game_bridge() ) {
            if( highlight_ascii ) {
                auto extra = std::make_shared<highlight_frame>();
                if( source != frame_source::ascii ) {
                    extra->rgb = std::move( frame.rgb );
                }
                bridge->publish_highlight( std::move( extra ) );
            }
            if( source == frame_source::ascii ) {
                bridge->publish_frame( std::move( frame.rgb ) );
            }
        }
    } catch( const std::exception &err ) {
        DebugLog( D_ERROR, D_MAIN ) << "AI ASCII capture: " << err.what();
    }
}
} // namespace cdda_ai
