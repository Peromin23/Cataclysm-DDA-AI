#include "frame_capture.h"
#include "frame_pixels.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>

namespace cdda_ai
{
namespace
{
struct surface_deleter {
    void operator()( SDL_Surface *p ) const { SDL_DestroySurface( p ); }
};
struct renderer_deleter {
    void operator()( SDL_Renderer *p ) const { SDL_DestroyRenderer( p ); }
};
using surface_ptr = std::unique_ptr<SDL_Surface, surface_deleter>;
using renderer_ptr = std::unique_ptr<SDL_Renderer, renderer_deleter>;

[[noreturn]] void fail( const char *what )
{
    throw std::runtime_error( std::string( what ) + ": " + SDL_GetError() );
}

void require( bool ok, const char *what )
{
    if( !ok ) {
        fail( what );
    }
}

struct locked_surface {
    SDL_Surface *surface;
    bool locked = false;
    explicit locked_surface( SDL_Surface *s ) : surface( s ) {
        if( SDL_MUSTLOCK( surface ) ) {
            require( SDL_LockSurface( surface ), "SDL_LockSurface" );
            locked = true;
        }
    }
    ~locked_surface() {
        if( locked ) {
            SDL_UnlockSurface( surface );
        }
    }
};
}

struct frame_capture::impl {
    // Destruction order matters: renderer before its backing surface.
    surface_ptr surface;
    renderer_ptr renderer;
    impl() :
        surface( SDL_CreateSurface( capture_profile::width, capture_profile::height,
                                    SDL_PIXELFORMAT_RGBA32 ) )
    {
        if( !surface ) {
            fail( "SDL_CreateSurface" );
        }
        renderer.reset( SDL_CreateSoftwareRenderer( surface.get() ) );
        if( !renderer ) {
            fail( "SDL_CreateSoftwareRenderer" );
        }
    }
};

frame_capture::frame_capture() :
    impl_( std::make_unique<impl>() ), owner_( std::this_thread::get_id() )
{
}

frame_capture::~frame_capture() = default;

captured_frame frame_capture::capture( const draw_scene &draw, std::string profile_id )
{
    if( std::this_thread::get_id() != owner_ ) {
        throw std::logic_error( "capture must run on its owning game thread" );
    }
    if( capturing_ || !draw || profile_id.empty() ) {
        throw std::logic_error( "invalid or recursive capture" );
    }
    capturing_ = true;
    struct reset_flag {
        bool &flag;
        ~reset_flag() { flag = false; }
    } guard{ capturing_ };

    SDL_Renderer *r = impl_->renderer.get();
    // Reset state inherited from the previous scene. This renderer has no
    // window: nullptr target is the private 640x480 backing surface.
    require( SDL_SetRenderTarget( r, nullptr ), "SDL_SetRenderTarget" );
    require( SDL_SetRenderLogicalPresentation( r, capture_profile::width,
             capture_profile::height, SDL_LOGICAL_PRESENTATION_DISABLED ),
             "SDL_SetRenderLogicalPresentation" );
    require( SDL_SetRenderViewport( r, nullptr ), "SDL_SetRenderViewport" );
    require( SDL_SetRenderClipRect( r, nullptr ), "SDL_SetRenderClipRect" );
    require( SDL_SetRenderScale( r, 1.0f, 1.0f ), "SDL_SetRenderScale" );
    require( SDL_SetRenderDrawBlendMode( r, SDL_BLENDMODE_NONE ), "SDL_SetRenderDrawBlendMode" );
    require( SDL_SetRenderDrawColor( r, 0, 0, 0, 255 ), "SDL_SetRenderDrawColor" );
    require( SDL_RenderClear( r ), "SDL_RenderClear" );
    if( !draw( *r ) ) {
        throw std::runtime_error( "independent scene incomplete; no observation published" );
    }
    if( SDL_GetRenderTarget( r ) != nullptr ) {
        throw std::runtime_error( "scene left a texture bound; no observation published" );
    }

    // SDL3 returns an owned surface. Use explicit bounds to read the entire
    // image even when a scene changed its viewport or clip rectangle.
    require( SDL_SetRenderLogicalPresentation( r, capture_profile::width,
             capture_profile::height, SDL_LOGICAL_PRESENTATION_DISABLED ),
             "reset capture logical presentation" );
    require( SDL_SetRenderViewport( r, nullptr ), "reset capture viewport" );
    require( SDL_SetRenderClipRect( r, nullptr ), "reset capture clip" );
    require( SDL_SetRenderScale( r, 1.0f, 1.0f ), "reset capture scale" );
    // This is a private software renderer with a persistent backing surface.
    // Flush queued draws before reading it; convert directly into the wire buffer.
    require( SDL_FlushRenderer( r ), "SDL_FlushRenderer" );
    SDL_Surface *surface = impl_->surface.get();
    locked_surface lock( surface );
    std::vector<std::uint8_t> rgb( capture_profile::bytes );
    require( SDL_ConvertPixels( capture_profile::width, capture_profile::height,
                                surface->format, surface->pixels, surface->pitch,
                                SDL_PIXELFORMAT_RGB24, rgb.data(),
                                static_cast<int>( capture_profile::row_bytes ) ),
             "SDL_ConvertPixels" );
    return { std::move( rgb ), std::move( profile_id ) };
}

captured_frame frame_capture::read_game_target( SDL_Renderer &renderer, int width, int height,
        highlight_frame *highlight, bool agent )
{
    if( width <= 0 || height <= 0 ) {
        throw std::invalid_argument( "invalid game render target dimensions" );
    }
    const SDL_Rect bounds{ 0, 0, width, height };
    surface_ptr read( SDL_RenderReadPixels( &renderer, &bounds ) );
    if( !read ) {
        fail( "read game render target" );
    }
    // SDL can intersect the requested rectangle with the current viewport.
    // Never convert a partial surface as a full-size RGB buffer.
    if( read->w != width || read->h != height ) {
        throw std::runtime_error( "Incomplete AI render target readback" );
    }
    if( highlight ) {
        // A highlight is optional. Its failure must not invalidate agent pixels.
        try {
            const int limit_h = std::max( operator_capture_height(), observation_height() );
            const int limit_w = limit_h * 16 / 9;
            const double scale = std::min( { 1.0, double( limit_w ) / width,
                                             double( limit_h ) / height } );
            const int w = std::max( 1, static_cast<int>( width * scale ) );
            const int h = std::max( 1, static_cast<int>( height * scale ) );
            surface_ptr down;
            SDL_Surface *image = read.get();
            if( w != width || h != height ) {
                down.reset( SDL_CreateSurface( w, h, SDL_PIXELFORMAT_RGBA32 ) );
                if( !down ) {
                    fail( "create highlight surface" );
                }
                require( SDL_SetSurfaceBlendMode( read.get(), SDL_BLENDMODE_NONE ), "highlight blend" );
                require( SDL_BlitSurfaceScaled( read.get(), nullptr, down.get(), nullptr,
                                               SDL_SCALEMODE_LINEAR ), "scale highlight" );
                image = down.get();
            }
            locked_surface lock( image );
            highlight->rgb.resize( static_cast<std::size_t>( w ) * h * 3 );
            require( SDL_ConvertPixels( w, h, image->format, image->pixels, image->pitch,
                                        SDL_PIXELFORMAT_RGB24, highlight->rgb.data(), w * 3 ),
                     "convert highlight" );
            highlight->width = w;
            highlight->height = h;
            highlight->human = true;
        } catch( const std::exception & ) {
            highlight->rgb.clear();
        }
    }
    if( !agent ) {
        return {};
    }
    const int out_w = observation_width();
    const int out_h = observation_height();
    if( high_resolution_observation() && ( width != out_w || height != out_h ) ) {
        throw std::runtime_error( "AI high-resolution render target does not match observation profile" );
    }
    // Native-size capture avoids allocating and scaling a second SDL surface.
    if( width == out_w && height == out_h ) {
        locked_surface lock( read.get() );
        std::vector<std::uint8_t> rgb( observation_bytes() );
        require( SDL_ConvertPixels( out_w, out_h, read->format, read->pixels, read->pitch,
                                    SDL_PIXELFORMAT_RGB24, rgb.data(), out_w * 3 ),
                 "convert native game frame to RGB24" );
        return { std::move( rgb ), std::string( human_observation_profile() ), out_w, out_h };
    }
    surface_ptr scaled( SDL_CreateSurface( capture_profile::width, capture_profile::height,
                                           SDL_PIXELFORMAT_RGBA32 ) );
    if( !scaled ) {
        fail( "create scaled game frame" );
    }
    require( SDL_SetSurfaceBlendMode( read.get(), SDL_BLENDMODE_NONE ), "game frame blend" );
    require( SDL_BlitSurfaceScaled( read.get(), nullptr, scaled.get(), nullptr,
                                   SDL_SCALEMODE_LINEAR ), "scale game frame" );
    locked_surface lock( scaled.get() );
    std::vector<std::uint8_t> rgb( capture_profile::bytes );
    require( SDL_ConvertPixels( capture_profile::width, capture_profile::height,
                                scaled->format, scaled->pixels, scaled->pitch,
                                SDL_PIXELFORMAT_RGB24, rgb.data(),
                                static_cast<int>( capture_profile::row_bytes ) ),
             "convert game frame to RGB24" );
    return { std::move( rgb ), "human-rgb640x480-v1" };
}

void frame_capture::save_bmp( const captured_frame &frame, const std::filesystem::path &path )
{
    if( frame.width <= 0 || frame.height <= 0 || frame.width > highlight_frame::max_width ||
        frame.height > highlight_frame::max_height ||
        frame.rgb.size() != static_cast<std::size_t>( frame.width ) * frame.height * 3 ) {
        throw std::invalid_argument( "invalid frame size for BMP" );
    }
    const std::size_t row_bytes = static_cast<std::size_t>( frame.width ) * 3;
    surface_ptr surface( SDL_CreateSurface( frame.width, frame.height,
                                            SDL_PIXELFORMAT_RGB24 ) );
    if( !surface ) {
        fail( "SDL_CreateSurface for BMP" );
    }
    {
        locked_surface lock( surface.get() );
        for( int y = 0; y < frame.height; ++y ) {
            std::memcpy( static_cast<std::uint8_t *>( surface->pixels ) +
                         static_cast<std::size_t>( y ) * surface->pitch,
                         frame.rgb.data() + static_cast<std::size_t>( y ) * row_bytes,
                         row_bytes );
        }
    }
    require( SDL_SaveBMP( surface.get(), path.u8string().c_str() ), "SDL_SaveBMP" );
}
} // namespace cdda_ai
