#include "native_ascii_cells.h"

#include "ascii_scene.h"
#include "capture_profile.h"
#include "../cursesdef.h"
#include "../cursesport.h"

#include <SDL3/SDL.h>
#include <SDL3_ttf/SDL_ttf.h>

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace cdda_ai
{
namespace
{
// Fixed native CDDA default palette from data/raw/colors.json. Do not use
// windowsPalette (which may be customized for the human's visible window).
constexpr std::array<SDL_Color, 16> palette{{
    {0,0,0,255}, {255,0,0,255}, {0,110,0,255}, {97,56,28,255},
    {51,51,255,255}, {139,58,98,255}, {0,150,180,255}, {150,150,150,255},
    {99,99,99,255}, {255,150,150,255}, {0,255,0,255}, {255,255,0,255},
    {100,100,255,255}, {254,0,254,255}, {0,240,255,255}, {255,255,255,255}
}};

std::uint8_t normalize_color( catacurses::base_color index )
{
    const int value = static_cast<int>( index );
    if( value == 237 ) {
        return 8;
    }
    if( value < 0 || value >= static_cast<int>( palette.size() ) ) {
        throw std::runtime_error( "unsupported native ASCII palette index" );
    }
    return static_cast<std::uint8_t>( value );
}

void require( bool ok, const char *what )
{
    if( !ok ) {
        throw std::runtime_error( std::string( what ) + ": " + SDL_GetError() );
    }
}

using font_ptr = std::unique_ptr<TTF_Font, decltype( &TTF_CloseFont )>;
using texture_ptr = std::unique_ptr<SDL_Texture, decltype( &SDL_DestroyTexture )>;
using surface_ptr = std::unique_ptr<SDL_Surface, decltype( &SDL_DestroySurface )>;

struct glyph {
    texture_ptr texture;
    int width;
    int height;
};

void fill( SDL_Renderer &r, const SDL_FRect &rect, SDL_Color c )
{
    require( SDL_SetRenderDrawColor( &r, c.r, c.g, c.b, c.a ), "set ASCII color" );
    require( SDL_RenderFillRect( &r, &rect ), "fill ASCII background" );
}
} // namespace

void place_native_ascii_window( ascii_scene &scene, const catacurses::window &window,
                                int x, int y )
{
    const auto *win = window.get<cata_cursesport::WINDOW>();
    if( !win || win->width <= 0 || win->height <= 0 ||
        win->width > ascii_scene::cols || win->height > ascii_scene::rows ) {
        throw std::invalid_argument( "invalid native ASCII window" );
    }
    std::vector<ascii_cell> cells;
    cells.reserve( static_cast<std::size_t>( win->width ) * win->height );
    for( int row = 0; row < win->height; ++row ) {
        for( int col = 0; col < win->width; ++col ) {
            const auto &native = win->line[row].chars[col];
            // The native curses implementation marks the second cell of a
            // wide character with an empty string. Preserve that exact span.
            const std::uint8_t span = native.ch.empty() ? 0 :
                ( col + 1 < win->width && win->line[row].chars[col + 1].ch.empty() ? 2 : 1 );
            cells.push_back( { native.ch, normalize_color( native.FG ),
                               normalize_color( native.BG ), span } );
        }
    }
    scene.place( x, y, win->width, win->height, cells );
}

void render_native_ascii_scene( SDL_Renderer &renderer, const ascii_scene &scene,
                               const std::string &font_path )
{
    constexpr int cw = capture_profile::cell_width;
    constexpr int ch = capture_profile::cell_height;
    // TTF is initialized by CDDA. This font, its glyph surfaces and textures
    // belong exclusively to this render call/renderer.
    font_ptr font( TTF_OpenFont( font_path.c_str(), 16.0f ), &TTF_CloseFont );
    require( static_cast<bool>( font ), "open agent Unifont" );
    std::map<std::tuple<std::string, int>, glyph> glyphs;
    require( SDL_SetRenderDrawBlendMode( &renderer, SDL_BLENDMODE_NONE ), "ASCII blend mode" );
    for( int y = 0; y < ascii_scene::rows; ++y ) {
        for( int x = 0; x < ascii_scene::cols; ++x ) {
            const auto &cell = scene.at( x, y );
            const SDL_FRect cell_rect{ static_cast<float>( x * cw ),
                                        static_cast<float>( y * ch ),
                                        static_cast<float>( cw ), static_cast<float>( ch ) };
            fill( renderer, cell_rect, palette[cell.bg] );
        }
    }
    // Draw glyphs after all backgrounds so wide UTF-8 characters are not
    // overwritten by the continuation cell. Never read or mutate touched flags.
    for( int y = 0; y < ascii_scene::rows; ++y ) {
        for( int x = 0; x < ascii_scene::cols; ++x ) {
            const auto &cell = scene.at( x, y );
            if( cell.text.empty() || cell.text == " " ) {
                continue;
            }
            const int span = cell.span;
            const auto key = std::make_tuple( cell.text, static_cast<int>( cell.fg ) );
            auto it = glyphs.find( key );
            if( it == glyphs.end() ) {
                surface_ptr surface( TTF_RenderText_Blended( font.get(), cell.text.c_str(),
                                    cell.text.size(), palette[cell.fg] ), &SDL_DestroySurface );
                require( static_cast<bool>( surface ), "rasterize native ASCII glyph" );
                texture_ptr texture( SDL_CreateTextureFromSurface( &renderer, surface.get() ),
                                     &SDL_DestroyTexture );
                require( static_cast<bool>( texture ), "create agent glyph texture" );
                require( SDL_SetTextureBlendMode( texture.get(), SDL_BLENDMODE_BLEND ),
                         "agent glyph blending" );
                require( SDL_SetTextureScaleMode( texture.get(), SDL_SCALEMODE_NEAREST ),
                         "agent glyph scale mode" );
                it = glyphs.emplace( key, glyph{ std::move( texture ), surface->w, surface->h } ).first;
            }
            const auto &g = it->second;
            if( g.width <= 0 || g.height <= 0 ) {
                continue;
            }
            const float scale = std::min( static_cast<float>( cw * span ) / g.width,
                                          static_cast<float>( ch ) / g.height );
            const float width = g.width * scale;
            const float height = g.height * scale;
            const SDL_FRect dst{ x * cw + ( cw * span - width ) / 2,
                                 y * ch + ( ch - height ) / 2,
                                 width, height };
            require( SDL_RenderTexture( &renderer, g.texture.get(), nullptr, &dst ),
                     "draw agent glyph" );
        }
    }
    // Textures can be destroyed on return only after queued draws complete.
    require( SDL_FlushRenderer( &renderer ), "flush agent glyph draws" );
}
} // namespace cdda_ai
