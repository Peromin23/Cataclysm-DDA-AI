#include "../../src/ai_bridge/frame_pixels.h"
#include <iostream>

using namespace cdda_ai;

void check( bool ok, const char *message )
{
    if( !ok ) {
        throw std::runtime_error( message );
    }
}

int main()
{
    constexpr auto pitch = capture_profile::row_bytes + 13;
    std::vector<std::uint8_t> pixels( pitch * capture_profile::height, 0xFE );
    for( int y = 0; y < capture_profile::height; ++y ) {
        for( int x = 0; x < capture_profile::width; ++x ) {
            const auto offset = static_cast<std::size_t>( y ) * pitch + 3 * x;
            pixels[offset] = static_cast<std::uint8_t>( x % 250 );
            pixels[offset + 1] = static_cast<std::uint8_t>( y % 250 );
            pixels[offset + 2] = 123;
        }
    }
    const auto packed = pack_rgb24( pixels.data(), pixels.size(), pitch );
    check( packed.size() == 921600, "frame size" );
    for( int y = 0; y < capture_profile::height; ++y ) {
        for( int x = 0; x < capture_profile::width; ++x ) {
            const auto offset = static_cast<std::size_t>( y ) * capture_profile::row_bytes + 3 * x;
            check( packed[offset] == x % 250 && packed[offset + 1] == y % 250 &&
                   packed[offset + 2] == 123, "row order, channels or pitch" );
        }
    }
    for( const auto bad_pitch : { std::size_t{0}, capture_profile::row_bytes - 1,
                                 std::numeric_limits<std::size_t>::max() } ) {
        bool threw = false;
        try {
            ( void )pack_rgb24( pixels.data(), pixels.size(), bad_pitch );
        } catch( const std::invalid_argument & ) {
            threw = true;
        }
        check( threw, "bad pitch must be rejected" );
    }
    bool threw = false;
    try {
        ( void )pack_rgb24( pixels.data(), 3, pitch );
    } catch( const std::invalid_argument & ) {
        threw = true;
    }
    check( threw, "truncated input rejected" );
    std::cout << "frame pixel tests passed\n";
}
