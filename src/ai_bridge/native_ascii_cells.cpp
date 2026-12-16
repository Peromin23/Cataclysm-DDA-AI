#include "native_ascii_cells.h"

#include "ascii_scene.h"
#include "capture_profile.h"
#include "glyph_surface.h"
#include <filesystem>
#include <cmath>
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

// CPU alpha masks persist; textures never outlive their renderer.
using mask_key = std::tuple<std::string, std::string, int, int>;
thread_local std::map<mask_key, std::vector<std::uint8_t>> glyph_masks;
thread_local std::size_t glyph_mask_bytes = 0;
constexpr std::size_t glyph_mask_limit = 8 * 1024 * 1024;

void fill( SDL_Renderer &r, const SDL_FRect &rect, SDL_Color c )
{
    require( SDL_SetRenderDrawColor( &r, c.r, c.g, c.b, c.a ), "set ASCII color" );
    require( SDL_RenderFillRect( &r, &rect ), "fill ASCII background" );
}
} // namespace

ui_layer snapshot_native_ascii_window( const catacurses::window &window, ui_rect bounds )
{
    const auto *win = window.get<cata_cursesport::WINDOW>();
    if( !win || win->width <= 0 || win->height <= 0 ||
        win->width > 1024 || win->height > 1024 ) {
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
    return { bounds, win->width, win->height, std::move( cells ), true, {} };
}

void place_native_ascii_window( ascii_scene &scene, const catacurses::window &window,
                                int x, int y )
{
    const auto layer = snapshot_native_ascii_window( window, {} );
    scene.place( x, y, layer.cols, layer.rows, layer.cells );
}

template<typename CellAt>
static void render_cells( SDL_Renderer &renderer, int cols, int rows, ui_rect bounds,
                          const std::string &font_path, CellAt cell_at )
{
    const float cw = bounds.w / cols;
    const float ch = bounds.h / rows;
    if( cw <= 0 || ch <= 0 ) { throw std::invalid_argument( "invalid projected cell size" ); }
    const std::string terminus = ( std::filesystem::path( font_path ).parent_path() / "Terminus.ttf" ).string();
    const bool have_terminus = std::filesystem::is_regular_file( terminus );
    std::map<std::pair<std::string, int>, font_ptr> fonts;
    std::map<std::tuple<std::string, int, int, int>, texture_ptr> glyphs;
    const auto cell_bounds = [&]( int x, int y, int span ) {
        const int l = static_cast<int>( std::lround( bounds.x + x * cw ) );
        const int t = static_cast<int>( std::lround( bounds.y + y * ch ) );
        const int r = static_cast<int>( std::lround( bounds.x + ( x + span ) * cw ) );
        const int b = static_cast<int>( std::lround( bounds.y + ( y + 1 ) * ch ) );
        return SDL_FRect{ float( l ), float( t ), float( r - l ), float( b - t ) };
    };
    require( SDL_SetRenderDrawBlendMode( &renderer, SDL_BLENDMODE_NONE ), "ASCII blend mode" );
    for( int y = 0; y < rows; ++y ) {
        for( int x = 0; x < cols; ++x ) {
            const auto &cell = cell_at( x, y );
            const auto cell_rect = cell_bounds( x, y, 1 );
            if( cell_rect.w > 0 && cell_rect.h > 0 ) { fill( renderer, cell_rect, palette[cell.bg] ); }
        }
    }
    // Draw glyphs after all backgrounds so wide UTF-8 characters are not
    // overwritten by the continuation cell. Never read or mutate touched flags.
    for( int y = 0; y < rows; ++y ) {
        for( int x = 0; x < cols; ++x ) {
            const auto &cell = cell_at( x, y );
            if( cell.text.empty() || cell.text == " " ) {
                continue;
            }
            const SDL_FRect dst = cell_bounds( x, y, std::max( 1, int( cell.span ) ) );
            const int w = static_cast<int>( dst.w ), h = static_cast<int>( dst.h );
            if( w < 1 || h < 1 ) { continue; }
            const auto &text = cell.text;
            // Box drawing uses exact joining strokes instead of font bearings.
            const int edges = text == "│" ? 5 : text == "─" ? 10 :
                              text == "└" ? 3 : text == "┌" ? 6 :
                              text == "┐" ? 12 : text == "┘" ? 9 :
                              text == "├" ? 7 : text == "┴" ? 11 :
                              text == "┤" ? 13 : text == "┬" ? 14 :
                              text == "┼" ? 15 : 0;
            if( edges ) {
                const int mx = w / 2, my = h / 2;
                const float cx = dst.x + mx, cy = dst.y + my;
                if( edges & 1 ) { fill( renderer, { cx, dst.y, 1, float( my + 1 ) }, palette[cell.fg] ); }
                if( edges & 2 ) { fill( renderer, { cx, cy, float( w - mx ), 1 }, palette[cell.fg] ); }
                if( edges & 4 ) { fill( renderer, { cx, cy, 1, float( h - my ) }, palette[cell.fg] ); }
                if( edges & 8 ) { fill( renderer, { dst.x, cy, float( mx + 1 ), 1 }, palette[cell.fg] ); }
                continue;
            }
            const auto key = std::make_tuple( text, int( cell.fg ), w, h );
            auto it = glyphs.find( key );
            if( it == glyphs.end() ) {
                const bool latin = text.size() == 1 && text[0] >= 32 && text[0] <= 126;
                const std::string &path = latin && have_terminus ? terminus : font_path;
                const mask_key mk( path, text, w, h );
                auto mask = glyph_masks.find( mk );
                if( mask == glyph_masks.end() ) {
                    const int points = std::clamp( h * 2, 8, 96 );
                    const auto fk = std::make_pair( path, points );
                    auto f = fonts.find( fk );
                    if( f == fonts.end() ) {
                        font_ptr opened( TTF_OpenFont( path.c_str(), float( points ) ), &TTF_CloseFont );
                        if( !opened && path != font_path ) { opened.reset( TTF_OpenFont( font_path.c_str(), float( points ) ) ); }
                        require( static_cast<bool>( opened ), "open agent font" );
                        f = fonts.emplace( fk, std::move( opened ) ).first;
                    }
                    surface_ptr raw( TTF_RenderText_Blended( f->second.get(), text.c_str(), text.size(),
                                     SDL_Color{ 255, 255, 255, 255 } ), &SDL_DestroySurface );
                    require( static_cast<bool>( raw ), "rasterize native ASCII glyph" );
                    auto alpha = glyph_surface_alpha( *raw, w, h );
                    if( glyph_masks.size() >= 2048 || glyph_mask_bytes + alpha.size() > glyph_mask_limit ) {
                        glyph_masks.clear(); glyph_mask_bytes = 0;
                    }
                    glyph_mask_bytes += alpha.size();
                    mask = glyph_masks.emplace( mk, std::move( alpha ) ).first;
                }
                auto surface = color_glyph_surface( mask->second, w, h, palette[cell.fg] );
                texture_ptr texture( SDL_CreateTextureFromSurface( &renderer, surface.get() ), &SDL_DestroyTexture );
                require( static_cast<bool>( texture ), "create fitted agent glyph texture" );
                require( SDL_SetTextureBlendMode( texture.get(), SDL_BLENDMODE_BLEND ), "agent glyph blending" );
                require( SDL_SetTextureScaleMode( texture.get(), SDL_SCALEMODE_NEAREST ), "agent glyph 1:1" );
                it = glyphs.emplace( key, std::move( texture ) ).first;
            }
            require( SDL_RenderTexture( &renderer, it->second.get(), nullptr, &dst ), "draw fitted agent glyph" );
        }
    }
    // Textures can be destroyed on return only after queued draws complete.
    require( SDL_FlushRenderer( &renderer ), "flush agent glyph draws" );
}
void render_native_ascii_scene( SDL_Renderer &renderer, const ascii_scene &scene,
                               const std::string &font_path )
{
    render_cells( renderer, ascii_scene::cols, ascii_scene::rows,
                  { 0, 0, capture_profile::width, capture_profile::height }, font_path,
                  [&]( int x, int y ) -> const ascii_cell & { return scene.at( x, y ); } );
}

void render_native_ascii_layer( SDL_Renderer &renderer, const ui_layer &layer,
                                ui_rect bounds, const std::string &font_path )
{
    if( !layer.supported || layer.cols <= 0 || layer.rows <= 0 ||
        layer.cells.size() != static_cast<std::size_t>( layer.cols ) * layer.rows ) {
        throw std::invalid_argument( "invalid native UI layer" );
    }
    render_cells( renderer, layer.cols, layer.rows, bounds, font_path,
                  [&]( int x, int y ) -> const ascii_cell & {
        return layer.cells[static_cast<std::size_t>( y ) * layer.cols + x];
    } );
}
} // namespace cdda_ai
