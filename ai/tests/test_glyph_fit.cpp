#include "../../src/ai_bridge/glyph_fit.h"
#include <cassert>
#include <iostream>
using cdda_ai::fit_glyph_alpha;
int main()
{
    for( int phase = 0; phase < 16; ++phase ) {
        std::vector<std::uint8_t> src( 16 * 24 );
        for( int y = 0; y < 24; ++y ) { src[y * 16 + phase] = 255; }
        auto out = fit_glyph_alpha( src, 16, 24, 8, 12 );
        assert( out.size() == 96 );
        for( int y = 0; y < 12; ++y ) { assert( out[y * 8 + phase / 2] == 128 ); }
    }
    for( int phase = 0; phase < 24; ++phase ) {
        std::vector<std::uint8_t> src( 16 * 24 );
        for( int x = 0; x < 16; ++x ) { src[phase * 16 + x] = 255; }
        auto out = fit_glyph_alpha( src, 16, 24, 8, 12 );
        for( int x = 0; x < 8; ++x ) { assert( out[( phase / 2 ) * 8 + x] == 128 ); }
    }
    std::vector<std::uint8_t> full( 16 * 24, 255 );
    assert( fit_glyph_alpha( full, 16, 24, 16, 24 ) == full );
    const auto smaller = fit_glyph_alpha( full, 16, 24, 8, 12 );
    assert( std::all_of( smaller.begin(), smaller.end(), []( auto a ) { return a == 255; } ) );
    const auto fitted = fit_glyph_alpha( full, 16, 24, 16, 16 );
    assert( fitted.size() == 256 && fitted.front() == 0 && fitted[8] == 255 );
    bool rejected = false;
    try { fit_glyph_alpha( full, 1, 1, 1, 1 ); } catch( const std::invalid_argument & ) { rejected = true; }
    assert( rejected );
    std::cout << "glyph coverage: 40/40 thin-stroke phases preserved; no crop\n";
}
