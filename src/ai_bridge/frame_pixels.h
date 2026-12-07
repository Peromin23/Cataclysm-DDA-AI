#pragma once

#include "capture_profile.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cdda_ai
{
// Pack top-down RGB24 rows; do not copy SDL surface pitch padding.
inline std::vector<std::uint8_t> pack_rgb24( const std::uint8_t *data,
        std::size_t size, std::size_t pitch )
{
    constexpr auto row = capture_profile::row_bytes;
    constexpr auto height = capture_profile::height;
    if( !data || pitch < row ||
        pitch > ( std::numeric_limits<std::size_t>::max() - row ) / ( height - 1 ) ||
        size < pitch * ( height - 1 ) + row ) {
        throw std::invalid_argument( "invalid RGB24 surface layout" );
    }
    std::vector<std::uint8_t> result( capture_profile::bytes );
    for( std::size_t y = 0; y < height; ++y ) {
        std::copy_n( data + y * pitch, row, result.data() + y * row );
    }
    return result;
}
} // namespace cdda_ai
