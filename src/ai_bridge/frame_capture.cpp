#include "frame_capture.h"
#include "frame_pixels.h"

#include <SDL3/SDL.h>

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
    const SDL_Rect bounds{ 0, 0, capture_profile::width, capture_profile::height };
    surface_ptr read( SDL_RenderReadPixels( r, &bounds ) );
    if( !read ) {
        fail( "SDL_RenderReadPixels" );
    }
    surface_ptr rgb( SDL_ConvertSurface( read.get(), SDL_PIXELFORMAT_RGB24 ) );
    if( !rgb ) {
        fail( "SDL_ConvertSurface" );
    }
    if( rgb->w != capture_profile::width || rgb->h != capture_profile::height ||
        rgb->pitch < static_cast<int>( capture_profile::row_bytes ) ) {
        throw std::runtime_error( "unexpected offscreen surface dimensions" );
    }
    locked_surface lock( rgb.get() );
    const auto pitch = static_cast<std::size_t>( rgb->pitch );
    return { pack_rgb24( static_cast<const std::uint8_t *>( rgb->pixels ),
                         pitch * static_cast<std::size_t>( rgb->h ), pitch ),
             std::move( profile_id ) };
}

void frame_capture::save_bmp( const captured_frame &frame, const std::filesystem::path &path )
{
    if( frame.rgb.size() != capture_profile::bytes ) {
        throw std::invalid_argument( "invalid frame size for BMP" );
    }
    surface_ptr surface( SDL_CreateSurface( capture_profile::width, capture_profile::height,
                                            SDL_PIXELFORMAT_RGB24 ) );
    if( !surface ) {
        fail( "SDL_CreateSurface for BMP" );
    }
    {
        locked_surface lock( surface.get() );
        for( int y = 0; y < capture_profile::height; ++y ) {
            std::memcpy( static_cast<std::uint8_t *>( surface->pixels ) +
                         static_cast<std::size_t>( y ) * surface->pitch,
                         frame.rgb.data() + static_cast<std::size_t>( y ) * capture_profile::row_bytes,
                         capture_profile::row_bytes );
        }
    }
    require( SDL_SaveBMP( surface.get(), path.u8string().c_str() ), "SDL_SaveBMP" );
}
} // namespace cdda_ai
