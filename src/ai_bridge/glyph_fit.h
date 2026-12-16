#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace cdda_ai
{
// Area-weighted alpha coverage. Fit the entire glyph, never crop or upscale.
inline std::vector<std::uint8_t> fit_glyph_alpha(
    const std::vector<std::uint8_t> &src, int sw, int sh, int cw, int ch )
{
    if( sw < 1 || sh < 1 || cw < 1 || ch < 1 || sw > 1024 || sh > 1024 ||
        cw > 1024 || ch > 1024 || src.size() != static_cast<std::size_t>( sw ) * sh ) {
        throw std::invalid_argument( "invalid glyph geometry" );
    }
    const double scale = std::min( { 1.0, double( cw ) / sw, double( ch ) / sh } );
    const int dw = std::clamp( int( std::lround( sw * scale ) ), 1, cw );
    const int dh = std::clamp( int( std::lround( sh * scale ) ), 1, ch );
    const int ox = ( cw - dw ) / 2, oy = ( ch - dh ) / 2;
    std::vector<std::uint8_t> out( static_cast<std::size_t>( cw ) * ch );
    const std::uint64_t area = static_cast<std::uint64_t>( sw ) * sh;
    for( int y = 0; y < dh; ++y ) {
        const int top = y * sh, bottom = ( y + 1 ) * sh;
        for( int x = 0; x < dw; ++x ) {
            const int left = x * sw, right = ( x + 1 ) * sw;
            std::uint64_t sum = 0;
            for( int sy = top / dh; sy < ( bottom + dh - 1 ) / dh; ++sy ) {
                const int wy = std::min( bottom, ( sy + 1 ) * dh ) - std::max( top, sy * dh );
                for( int sx = left / dw; sx < ( right + dw - 1 ) / dw; ++sx ) {
                    const int wx = std::min( right, ( sx + 1 ) * dw ) - std::max( left, sx * dw );
                    sum += static_cast<std::uint64_t>( src[sy * sw + sx] ) * wx * wy;
                }
            }
            out[( y + oy ) * cw + x + ox] = static_cast<std::uint8_t>( ( sum + area / 2 ) / area );
        }
    }
    return out;
}
} // namespace cdda_ai
