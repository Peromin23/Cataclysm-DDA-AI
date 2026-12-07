#pragma once
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <cstdint>
#include <iterator>
#include <locale>
#include <array>
#include <utility>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace cdda_ai
{
namespace fs = std::filesystem;

// Locale-independent 128-bit identifier: exactly 32 lowercase hex digits.
inline std::string format_session_nonce( const std::array<std::uint32_t, 4> &words ) {
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    result.reserve( 32 );
    for( const auto word : words ) {
        for( int shift = 28; shift >= 0; shift -= 4 ) {
            result += digits[( word >> shift ) & 0x0f];
        }
    }
    return result;
}

// A per-process directory is created exclusively. No existing world is
// adopted by this manager, even if its name looks like an AI world.
inline bool link_or_reparse( const fs::path &p ) {
    if( fs::is_symlink( fs::symlink_status( p ) ) ) {
        return true;
    }
#ifdef _WIN32
    const auto attrs = GetFileAttributesW( p.c_str() );
    if( attrs == INVALID_FILE_ATTRIBUTES ) {
        throw std::runtime_error( "cannot inspect world path" );
    }
    return ( attrs & FILE_ATTRIBUTE_REPARSE_POINT ) != 0;
#else
    return false;
#endif
}

class episode_storage
{
    public:
        episode_storage( const fs::path &parent, std::string nonce ) :
            nonce_( std::move( nonce ) ) {
            if( nonce_.empty() || nonce_.find_first_not_of( "0123456789abcdef" ) != std::string::npos ) {
                throw std::invalid_argument( "invalid session nonce" );
            }
            fs::create_directories( parent );
            const auto base = fs::canonical( parent );
            root_ = base / ( "ai_session_" + nonce_ );
            if( !fs::create_directory( root_ ) || link_or_reparse( root_ ) ||
                fs::canonical( root_ ) != root_ ) {
                throw std::runtime_error( "cannot exclusively create AI save root" );
            }
        }
        const fs::path &root() const { return root_; }
        std::string name( std::uint64_t number ) const {
            return "ai_episode_" + std::to_string( number );
        }
        fs::path reserve( std::uint64_t number ) const {
            const auto p = root_ / name( number );
            if( !fs::create_directory( p ) ) {
                throw std::runtime_error( "episode directory already exists" );
            }
            std::ofstream marker( p / ".cdda_ai_owner", std::ios::binary | std::ios::trunc );
            marker.imbue( std::locale::classic() );
            marker << nonce_ << ":" << number;
            marker.close();
            if( !marker ) {
                throw std::runtime_error( "cannot write AI ownership marker" );
            }
            return p;
        }
        // Check the whole tree, including Windows junctions. Never recurse
        // through reparse points. Refuse on errors, rather than deleting.
        bool may_delete( std::uint64_t number ) const {
            try {
                const auto p = root_ / name( number );
                if( !fs::is_directory( root_ ) || link_or_reparse( root_ ) ||
                    fs::canonical( root_ ) != root_ || !fs::is_directory( p ) ||
                    link_or_reparse( p ) || fs::canonical( p ) != p ) {
                    return false;
                }
                const auto marker = p / ".cdda_ai_owner";
                if( !fs::is_regular_file( marker ) || link_or_reparse( marker ) ||
                    fs::file_size( marker ) > 256 ) {
                    return false;
                }
                std::ifstream in( marker, std::ios::binary );
                if( !in ) {
                    return false;
                }
                const std::string owner( ( std::istreambuf_iterator<char>( in ) ),
                                         std::istreambuf_iterator<char>() );
                if( owner != nonce_ + ":" + std::to_string( number ) ) {
                    return false;
                }
                for( const auto &entry : fs::recursive_directory_iterator( p ) ) {
                    if( link_or_reparse( entry.path() ) ) {
                        return false;
                    }
                }
                return true;
            } catch( const std::exception & ) {
                return false;
            }
        }
    private:
        std::string nonce_;
        fs::path root_;
};
} // namespace cdda_ai
