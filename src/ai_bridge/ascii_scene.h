#pragma once

#include "capture_profile.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace cdda_ai
{
// Native UI adapter supplies UTF-8 and the number of logical cells occupied.
// span=0 is the continuation of a preceding width-two glyph.
struct ascii_cell {
    std::string text = " ";
    std::uint8_t fg = 0;
    std::uint8_t bg = 0;
    std::uint8_t span = 1;

    bool operator==( const ascii_cell &other ) const {
        return text == other.text && fg == other.fg && bg == other.bg && span == other.span;
    }
};

// Fixed independent logical canvas. Layers are opaque cell rectangles,
// composed back to front. No game/UI callbacks and no SDL resources here.
class ascii_scene
{
    public:
        static constexpr int cols = capture_profile::width / capture_profile::cell_width;
        static constexpr int rows = capture_profile::height / capture_profile::cell_height;
        static_assert( capture_profile::width % capture_profile::cell_width == 0 &&
                       capture_profile::height % capture_profile::cell_height == 0,
                       "capture grid must divide frame exactly" );

        ascii_scene() : cells_( cols * rows ) {}

        const ascii_cell &at( int x, int y ) const {
            if( x < 0 || y < 0 || x >= cols || y >= rows ) {
                throw std::out_of_range( "ASCII cell outside scene" );
            }
            return cells_[index( x, y )];
        }

        // Rectangles must already be laid out in agent coordinates. Reject
        // unsupported/overflowing layers rather than silently crop menus.
        void place( int x, int y, int width, int height,
                    const std::vector<ascii_cell> &layer ) {
            if( x < 0 || y < 0 || width <= 0 || height <= 0 ||
                x > cols || y > rows || width > cols - x || height > rows - y ||
                layer.size() != static_cast<std::size_t>( width ) * height ) {
                throw std::invalid_argument( "invalid ASCII layer geometry" );
            }
            // Validate all input before mutating the scene.
            for( int row = 0; row < height; ++row ) {
                for( int col = 0; col < width; ++col ) {
                    const auto &cell = layer[static_cast<std::size_t>( row ) * width + col];
                    if( cell.fg >= 16 || cell.bg >= 16 || cell.span > 2 ) {
                        throw std::invalid_argument( "invalid ASCII cell" );
                    }
                    if( cell.span == 0 ) {
                        if( !cell.text.empty() || col == 0 ||
                            layer[static_cast<std::size_t>( row ) * width + col - 1].span != 2 ) {
                            throw std::invalid_argument( "orphan continuation cell" );
                        }
                    } else if( cell.text.empty() ||
                               ( cell.span == 2 && ( col + 1 == width ||
                                 layer[static_cast<std::size_t>( row ) * width + col + 1].span != 0 ) ) ) {
                        throw std::invalid_argument( "incomplete ASCII glyph" );
                    }
                }
            }

            // Preserve a valid glyph grid when a popup covers only one half
            // of a wide glyph. The uncovered half becomes a blank with its
            // original background color.
            for( int row = y; row < y + height; ++row ) {
                if( cells_[index( x, row )].span == 0 ) {
                    blank( x - 1, row );
                }
                const int right = x + width - 1;
                if( cells_[index( right, row )].span == 2 ) {
                    blank( right + 1, row );
                }
                for( int col = 0; col < width; ++col ) {
                    cells_[index( x + col, row )] =
                        layer[static_cast<std::size_t>( row - y ) * width + col];
                }
            }
        }

    private:
        static std::size_t index( int x, int y ) {
            return static_cast<std::size_t>( y ) * cols + x;
        }
        void blank( int x, int y ) {
            auto &cell = cells_[index( x, y )];
            cell.text = " ";
            cell.span = 1;
        }
        std::vector<ascii_cell> cells_;
};
} // namespace cdda_ai
