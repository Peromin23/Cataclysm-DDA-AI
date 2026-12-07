#include "../../src/ai_bridge/episode_storage.h"
#include <chrono>
#include <iostream>
#include <stdexcept>

using namespace cdda_ai;
void check( bool ok, const char *why ) {
    if( !ok ) {
        throw std::runtime_error( why );
    }
}
struct grouped_numbers : std::numpunct<char> {
    char do_thousands_sep() const override { return ','; }
    std::string do_grouping() const override { return "\3"; }
};

int main() {
    const auto old_locale = std::locale();
    std::locale::global( std::locale( std::locale::classic(), new grouped_numbers ) );
    check( format_session_nonce( { 0u, 0xabcdef01u, 0xffffffffu, 1u } ) ==
           "00000000abcdef01ffffffff00000001", "nonce independent of locale" );
    const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto parent = fs::temp_directory_path() / ( "cdda-ai-storage-" + std::to_string( suffix ) );
    check( fs::create_directory( parent ), "exclusive test root" );
    struct cleanup {
        fs::path path;
        ~cleanup() { std::error_code ec; fs::remove_all( path, ec ); }
    } guard{ parent };
    const auto unrelated = parent / "personal_world";
    fs::create_directory( unrelated );
    std::ofstream( unrelated / "keep" ) << "do not remove";
    episode_storage one( parent, "1234abcd" );
    episode_storage two( parent, "abcd1234" );
    check( one.root() != two.root(), "independent sessions" );
    bool collision = false;
    try {
        episode_storage duplicate( parent, "1234abcd" );
    } catch( const std::exception & ) {
        collision = true;
    }
    check( collision, "existing session never adopted" );
    one.reserve( 1234567 );
    check( one.may_delete( 1234567 ), "ownership marker independent of locale" );
    std::locale::global( old_locale );
    const auto owned = one.reserve( 1 );
    std::ofstream( owned / "map" ) << "test";
    check( one.may_delete( 1 ) && !two.may_delete( 1 ), "ownership checked" );
    fs::create_directory( one.root() / one.name( 2 ) );
    check( !one.may_delete( 2 ), "missing marker" );
    const auto bad = one.reserve( 3 );
    std::ofstream( bad / ".cdda_ai_owner" ) << "bad";
    check( !one.may_delete( 3 ), "wrong marker" );
    std::error_code ec;
    fs::create_directory_symlink( unrelated, owned / "link", ec );
    if( !ec ) {
        check( !one.may_delete( 1 ), "linked world subtree refused" );
        fs::remove( owned / "link" );
    }
    check( one.may_delete( 1 ), "safe tree accepted" );
    fs::remove_all( owned );
    check( fs::exists( unrelated / "keep" ), "personal data untouched" );
    std::cout << "episode storage tests passed\n";
}
