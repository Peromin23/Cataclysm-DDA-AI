#include "../../src/ai_bridge/ascii_scene.h"

#include <iostream>
#include <limits>
#include <stdexcept>

using namespace cdda_ai;

void check( bool ok, const char *what )
{
    if( !ok ) {
        throw std::runtime_error( what );
    }
}

int main()
{
    ascii_scene scene;
    check( ascii_scene::cols == 80 && ascii_scene::rows == 40, "fixed grid" );
    const ascii_cell grass{ ".", 2, 0, 1 };
    const ascii_cell text{ "@", 15, 0, 1 };
    const ascii_cell wide{ "界", 15, 4, 2 };
    const ascii_cell tail{ "", 15, 4, 0 };
    const ascii_cell popup{ "?", 11, 1, 1 };
    scene.place( 0, 0, 80, 40, std::vector<ascii_cell>( 3200, grass ) );
    scene.place( 39, 20, 1, 1, { text } );
    check( scene.at( 39, 20 ) == text && scene.at( 38, 20 ) == grass, "layer" );
    scene.place( 1, 1, 2, 1, { wide, tail } );
    scene.place( 2, 1, 1, 1, { popup } );
    check( scene.at( 1, 1 ).text == " " && scene.at( 1, 1 ).span == 1 &&
           scene.at( 1, 1 ).bg == 4 && scene.at( 2, 1 ) == popup, "left partial glyph" );
    scene.place( 1, 1, 2, 1, { wide, tail } );
    scene.place( 1, 1, 1, 1, { popup } );
    check( scene.at( 2, 1 ).text == " " && scene.at( 2, 1 ).span == 1 &&
           scene.at( 2, 1 ).bg == 4, "right partial glyph" );
    for( const auto &layer : { std::vector<ascii_cell>{ tail },
                              std::vector<ascii_cell>{ wide },
                              std::vector<ascii_cell>{ ascii_cell{ "x", 16, 0, 1 } } } ) {
        bool rejected = false;
        try {
            scene.place( 0, 0, 1, 1, layer );
        } catch( const std::invalid_argument & ) {
            rejected = true;
        }
        check( rejected && scene.at( 0, 0 ) == grass, "invalid layer atomic validation" );
    }
    bool rejected = false;
    try {
        scene.place( 79, 39, std::numeric_limits<int>::max(), 1, { text } );
    } catch( const std::invalid_argument & ) {
        rejected = true;
    }
    check( rejected, "geometry overflow" );
    ascii_scene other;
    check( other.at( 39, 20 ).text == " ", "independent scenes" );
    std::cout << "ASCII scene composition tests passed\n";
}
