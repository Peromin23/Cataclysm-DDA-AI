#pragma once
#include "glyph_fit.h"
#include <SDL3/SDL.h>
#include <memory>
namespace cdda_ai
{
using glyph_surface_ptr = std::unique_ptr<SDL_Surface, decltype( &SDL_DestroySurface )>;
inline std::vector<std::uint8_t> glyph_surface_alpha( SDL_Surface &source, int w, int h )
{
    glyph_surface_ptr rgba( SDL_ConvertSurface( &source, SDL_PIXELFORMAT_RGBA32 ), &SDL_DestroySurface );
    if( !rgba || rgba->w < 1 || rgba->h < 1 || rgba->w > 1024 || rgba->h > 1024 ) {
        throw std::runtime_error( "cannot convert glyph surface" );
    }
    const bool locked = SDL_MUSTLOCK( rgba.get() );
    if( locked && !SDL_LockSurface( rgba.get() ) ) { throw std::runtime_error( "cannot lock glyph" ); }
    struct unlock { SDL_Surface *p; bool locked; ~unlock() { if( locked ) { SDL_UnlockSurface( p ); } } } guard{ rgba.get(), locked };
    std::vector<std::uint8_t> alpha( static_cast<std::size_t>( rgba->w ) * rgba->h );
    const auto *pixels = static_cast<const std::uint8_t *>( rgba->pixels );
    for( int y = 0; y < rgba->h; ++y ) {
        for( int x = 0; x < rgba->w; ++x ) { alpha[y * rgba->w + x] = pixels[y * rgba->pitch + x * 4 + 3]; }
    }
    return fit_glyph_alpha( alpha, rgba->w, rgba->h, w, h );
}
inline glyph_surface_ptr color_glyph_surface( const std::vector<std::uint8_t> &alpha, int w, int h, SDL_Color color )
{
    glyph_surface_ptr out( SDL_CreateSurface( w, h, SDL_PIXELFORMAT_RGBA32 ), &SDL_DestroySurface );
    if( !out || alpha.size() != static_cast<std::size_t>( w ) * h ) { throw std::runtime_error( "cannot create fitted glyph" ); }
    const bool locked = SDL_MUSTLOCK( out.get() );
    if( locked && !SDL_LockSurface( out.get() ) ) { throw std::runtime_error( "cannot lock fitted glyph" ); }
    auto *pixels = static_cast<std::uint8_t *>( out->pixels );
    for( int y = 0; y < h; ++y ) {
        for( int x = 0; x < w; ++x ) {
            auto *p = pixels + y * out->pitch + x * 4;
            p[0] = color.r; p[1] = color.g; p[2] = color.b; p[3] = alpha[y * w + x];
        }
    }
    if( locked ) { SDL_UnlockSurface( out.get() ); }
    return out;
}
} // namespace cdda_ai
