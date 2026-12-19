// SDL-only fixture: two offscreen renderers, not CDDA game scenes.
#include "../../src/ai_bridge/frame_capture.h"
#include "../../src/ai_bridge/frame_pixels.h"
#include <SDL3/SDL.h>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>

using namespace cdda_ai;

void check( bool ok, const char *message )
{
    if( !ok ) {
        throw std::runtime_error( message );
    }
}

int main( int argc, char **argv )
{
    check( SDL_Init( 0 ), SDL_GetError() );
    struct quit {
        ~quit() { SDL_Quit(); }
    } cleanup;

    if( high_resolution_observation() ) {
        const int w = observation_width();
        const int h = observation_height();
        check( argc == 2 && h / wide_cell_height( h ) == 45, "wide layout height" );
        check( w % wide_cell_width( h ) == 0, "wide layout width" );
        std::unique_ptr<SDL_Surface, decltype( &SDL_DestroySurface )> surface(
            SDL_CreateSurface( w, h, SDL_PIXELFORMAT_RGBA32 ), &SDL_DestroySurface );
        check( bool( surface ), "wide surface" );
        std::unique_ptr<SDL_Renderer, decltype( &SDL_DestroyRenderer )> renderer(
            SDL_CreateSoftwareRenderer( surface.get() ), &SDL_DestroyRenderer );
        check( renderer && SDL_SetRenderDrawColor( renderer.get(), 1, 2, 3, 255 ) &&
               SDL_RenderClear( renderer.get() ) &&
               SDL_SetRenderDrawColor( renderer.get(), 4, 5, 6, 255 ) &&
               SDL_RenderPoint( renderer.get(), w - 1, h - 1 ), "wide draw" );
        const auto frame = frame_capture::read_game_target( *renderer, w, h );
        check( frame.width == w && frame.height == h && frame.rgb.size() == observation_bytes() &&
               frame.rgb.front() == 1 && frame.rgb.back() == 6, "wide edges" );
        frame_capture::save_bmp( frame, std::filesystem::path( argv[1] ) );
        std::unique_ptr<SDL_Surface, decltype( &SDL_DestroySurface )> bmp(
            SDL_LoadBMP( argv[1] ), &SDL_DestroySurface );
        check( bmp && bmp->w == w && bmp->h == h, "wide BMP dimensions" );
        return 0;
    }
    frame_capture first;
    frame_capture second;
    const auto draw = []( SDL_Renderer &renderer ) {
        const SDL_FRect upper{ 0, 0, 640, 240 };
        const SDL_FRect lower{ 0, 240, 640, 240 };
        return SDL_SetRenderDrawColor( &renderer, 255, 0, 0, 255 ) &&
               SDL_RenderFillRect( &renderer, &upper ) &&
               SDL_SetRenderDrawColor( &renderer, 0, 0, 255, 255 ) &&
               SDL_RenderFillRect( &renderer, &lower );
    };
    // Compare the optimized direct conversion against the former readback
    // path on exactly the same renderer contents.
    std::vector<std::uint8_t> reference;
    const auto a = first.capture( [&]( SDL_Renderer &renderer ) {
        if( !draw( renderer ) ) {
            return false;
        }
        SDL_Rect bounds{ 0, 0, 640, 480 };
        std::unique_ptr<SDL_Surface, decltype( &SDL_DestroySurface )> read(
            SDL_RenderReadPixels( &renderer, &bounds ), &SDL_DestroySurface );
        check( static_cast<bool>( read ), "reference readback" );
        std::unique_ptr<SDL_Surface, decltype( &SDL_DestroySurface )> rgb(
            SDL_ConvertSurface( read.get(), SDL_PIXELFORMAT_RGB24 ), &SDL_DestroySurface );
        check( static_cast<bool>( rgb ), "reference conversion" );
        const bool lock = SDL_MUSTLOCK( rgb.get() );
        if( lock ) {
            check( SDL_LockSurface( rgb.get() ), "reference lock" );
        }
        const auto pitch = static_cast<std::size_t>( rgb->pitch );
        reference = pack_rgb24( static_cast<const std::uint8_t *>( rgb->pixels ),
                                pitch * static_cast<std::size_t>( rgb->h ), pitch );
        if( lock ) {
            SDL_UnlockSurface( rgb.get() );
        }
        return true;
    }, "fixture-only" );
    check( a.rgb == reference, "direct conversion must match previous readback byte for byte" );
    // Human source reads a different-sized internal render target.
    {
        std::unique_ptr<SDL_Surface, decltype( &SDL_DestroySurface )> source(
            SDL_CreateSurface( 320, 240, SDL_PIXELFORMAT_RGBA32 ), &SDL_DestroySurface );
        check( static_cast<bool>( source ), "human fixture surface" );
        std::unique_ptr<SDL_Renderer, decltype( &SDL_DestroyRenderer )> renderer(
            SDL_CreateSoftwareRenderer( source.get() ), &SDL_DestroyRenderer );
        check( static_cast<bool>( renderer ), "human fixture renderer" );
        check( SDL_SetRenderDrawColor( renderer.get(), 15, 123, 241, 255 ) &&
               SDL_RenderClear( renderer.get() ), "human fixture draw" );
        highlight_frame highlight;
        const auto human = frame_capture::read_game_target( *renderer, 320, 240, &highlight );
        check( highlight.human && highlight.width == 320 && highlight.height == 240 &&
               highlight.rgb.size() == 320u * 240u * 3u && highlight.rgb[0] == 15 &&
               highlight.rgb[1] == 123 && highlight.rgb[2] == 241, "native highlight without upscaling" );
        highlight_frame extra_only;
        const auto empty = frame_capture::read_game_target( *renderer, 320, 240, &extra_only, false );
        check( empty.rgb.empty() && extra_only.rgb == highlight.rgb, "highlight without agent readback" );
        check( human.rgb.size() == capture_profile::bytes &&
               human.rgb[0] == 15 && human.rgb[1] == 123 && human.rgb[2] == 241,
               "scaled human RGB" );
    }
    const auto b = second.capture( []( SDL_Renderer &r ) {
        return SDL_SetRenderDrawColor( &r, 0, 255, 0, 255 ) && SDL_RenderClear( &r );
    }, "fixture-only" );
    const auto c = first.capture( draw, "fixture-only" );
    check( a.rgb.size() == capture_profile::bytes && a.rgb == c.rgb, "size/determinism" );
    check( a.rgb[0] == 255 && a.rgb[1] == 0 && a.rgb[2] == 0, "red first pixel" );
    const auto last = a.rgb.size() - 3;
    check( a.rgb[last] == 0 && a.rgb[last + 1] == 0 && a.rgb[last + 2] == 255,
           "blue last pixel" );
    check( b.rgb[0] == 0 && b.rgb[1] == 255 && b.rgb[2] == 0, "independent renderer" );
    bool rejected = false;
    try {
        ( void )first.capture( []( SDL_Renderer & ) { return false; }, "fixture-only" );
    } catch( const std::runtime_error & ) {
        rejected = true;
    }
    check( rejected, "incomplete scene rejected" );
    check( first.capture( draw, "fixture-only" ).rgb == a.rgb, "recover after failed callback" );
    if( argc > 1 ) {
        frame_capture::save_bmp( a, std::filesystem::path( argv[1] ) );
        std::unique_ptr<SDL_Surface, decltype( &SDL_DestroySurface )> bmp(
            SDL_LoadBMP( argv[1] ), &SDL_DestroySurface );
        check( bmp && bmp->w == 640 && bmp->h == 480, "BMP round trip dimensions" );
    }
    std::cout << "SDL capture fixture tests passed\n";
}
