// SDL3/TTF fixture using the same fitted glyph code as the game.
#include "../../src/ai_bridge/glyph_surface.h"
#include <SDL3_ttf/SDL_ttf.h>
#include <iostream>
#include <memory>
using namespace cdda_ai;
void check( bool ok, const char *what ) { if( !ok ) { throw std::runtime_error( what ); } }
int main( int argc, char **argv )
{
    check( argc == 3, "font path and output path required" );
    check( SDL_Init( 0 ) && TTF_Init(), "SDL/TTF init" );
    {
        glyph_surface_ptr canvas( SDL_CreateSurface( 640, 480, SDL_PIXELFORMAT_RGBA32 ), &SDL_DestroySurface );
        check( bool( canvas ), "canvas" );
        check( SDL_FillSurfaceRect( canvas.get(), nullptr, SDL_MapSurfaceRGB( canvas.get(), 0, 0, 0 ) ), "clear canvas" );
        const std::string lines[] = {"ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz",
            "0123456789 !?.,:;+-=/%()[]", "Inventory: leather jacket", "Health: 100   Stamina: 85%",
            "Water: 2.50 L   Food: 3", "Swap inventory letters", "Smartphone (off)  55/55 battery"};
        std::unique_ptr<TTF_Font, decltype( &TTF_CloseFont )> font( TTF_OpenFont( argv[1], 24.0f ), &TTF_CloseFont );
        check( bool( font ), "open bundled font" );
        for( int row = 0; row < 8; ++row ) {
            for( int x = 0; x < int( lines[row].size() ); ++x ) {
                if( lines[row][x] == ' ' ) { continue; }
                char c = lines[row][x];
                glyph_surface_ptr raw( TTF_RenderText_Blended( font.get(), &c, 1, {255,255,255,255} ), &SDL_DestroySurface );
                check( bool( raw ), "rasterize fixture" );
                for( int mode = 0; mode < 2; ++mode ) {
                    const int w = mode ? 16 : 8, h = mode ? 24 : 12;
                    auto alpha = glyph_surface_alpha( *raw, w, h );
                    check( std::any_of( alpha.begin(), alpha.end(), []( auto a ) { return a > 0; } ), "nonblank glyph disappeared" );
                    auto fitted = color_glyph_surface( alpha, w, h, {255,255,255,255} );
                    SDL_Rect dest{ 8 + x * w, ( mode ? 150 : 8 ) + row * h, w, h };
                    check( SDL_SetSurfaceBlendMode( fitted.get(), SDL_BLENDMODE_BLEND ) &&
                           SDL_BlitSurface( fitted.get(), nullptr, canvas.get(), &dest ), "draw fixture glyph" );
                }
            }
        }
        check( SDL_SaveBMP( canvas.get(), argv[2] ), "save glyph preview" );
    }
    TTF_Quit(); SDL_Quit();
    std::cout << "SDL_ttf glyph fixture passed\n";
}
