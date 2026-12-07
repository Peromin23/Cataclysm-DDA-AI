#include "native_ascii_cells.h"

#include "capture_profile.h"
#include "../catacharset.h"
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

SDL_Color color( catacurses::base_color index )
{
    const int value = static_cast<int>( index );
    if( value == 237 ) {
        return palette[8];
    }
    if( value < 0 || value >= static_cast<int>( palette.size() ) ) {
        throw std::runtime_error( "unsupported native ASCII palette index" );
    }
    return palette[static_cast<std::size_t>( value )];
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

void render_native_ascii_cells( SDL_Renderer &renderer,
                                const catacurses::window &window,
                                const std::string &font_path )
{
    const auto *win = window.get<cata_cursesport::WINDOW>();
    constexpr int cw = capture_profile::cell_width;
    constexpr int ch = capture_profile::cell_height;
    constexpr int cols = capture_profile::width / cw;
    constexpr int rows = capture_profile::height / ch;
    if( !win || win->pos.x < 0 || win->pos.y < 0 ||
        win->width <= 0 || win->height <= 0 ||
        win->pos.x > cols || win->pos.y > rows ||
        win->width > cols - win->pos.x || win->height > rows - win->pos.y ) {
        throw std::invalid_argument( "native ASCII window is outside the agent grid" );
    }
    // TTF is initialized by CDDA. This font, its glyph surfaces and textures
    // belong exclusively to this render call/renderer.
    font_ptr font( TTF_OpenFont( font_path.c_str(), 16.0f ), &TTF_CloseFont );
    require( static_cast<bool>( font ), "open agent Unifont" );
    std::map<std::tuple<std::string, int>, glyph> glyphs;
    require( SDL_SetRenderDrawBlendMode( &renderer, SDL_BLENDMODE_NONE ), "ASCII blend mode" );
    for( int y = 0; y < win->height; ++y ) {
        for( int x = 0; x < win->width; ++x ) {
            const auto &cell = win->line[y].chars[x];
            const SDL_FRect cell_rect{ static_cast<float>( ( win->pos.x + x ) * cw ),
                                        static_cast<float>( ( win->pos.y + y ) * ch ),
                                        static_cast<float>( cw ), static_cast<float>( ch ) };
            fill( renderer, cell_rect, color( cell.BG ) );
        }
    }
    // Draw glyphs after all backgrounds so wide UTF-8 characters are not
    // overwritten by the continuation cell. Never read or mutate touched flags.
    for( int y = 0; y < win->height; ++y ) {
        for( int x = 0; x < win->width; ++x ) {
            const auto &cell = win->line[y].chars[x];
            if( cell.ch.empty() || cell.ch == " " ) {
                continue;
            }
            const int span = std::clamp( utf8_width( cell.ch ), 1, win->width - x );
            const auto key = std::make_tuple( cell.ch, static_cast<int>( cell.FG ) );
            auto it = glyphs.find( key );
            if( it == glyphs.end() ) {
                surface_ptr surface( TTF_RenderText_Blended( font.get(), cell.ch.c_str(),
                                    cell.ch.size(), color( cell.FG ) ), &SDL_DestroySurface );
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
            const SDL_FRect dst{ ( win->pos.x + x ) * cw + ( cw * span - width ) / 2,
                                 ( win->pos.y + y ) * ch + ( ch - height ) / 2,
                                 width, height };
            require( SDL_RenderTexture( &renderer, g.texture.get(), nullptr, &dst ),
                     "draw agent glyph" );
        }
    }
    // Textures can be destroyed on return only after queued draws complete.
    require( SDL_FlushRenderer( &renderer ), "flush agent glyph draws" );
}
} // namespace cdda_ai
