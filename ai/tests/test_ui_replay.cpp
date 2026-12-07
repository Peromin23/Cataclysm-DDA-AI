#include "../../src/ai_bridge/ui_replay_types.h"
#include <iostream>

using namespace cdda_ai;
void check( bool ok, const char *why ) {
    if( !ok ) { throw std::runtime_error( why ); }
}
ui_layer layer( float x, char c ) {
    ui_layer l;
    l.bounds = { x, 0, 10, 10 };
    l.cols = l.rows = 1;
    l.cells = { { std::string( 1, c ), 15, 0, 1 } };
    return l;
}
int main() {
    ui_layer_cache cache;
    cache.begin( { 1, 2 } );
    cache.redraw( 1 ); cache.add( layer( 0, 'a' ) ); cache.end_redraw();
    cache.redraw( 2 ); cache.add( layer( 10, 'b' ) ); cache.end_redraw();
    check( cache.ordered().size() == 2, "initial order" );
    cache.begin( { 1, 2 } );
    cache.redraw( 2 ); cache.add( layer( 10, 'c' ) ); cache.end_redraw();
    auto v = cache.ordered();
    check( v.size() == 2 && v[0]->cells[0].text == "a" &&
           v[1]->cells[0].text == "c", "retain non-redrawn owner" );
    cache.remove( 2 );
    check( cache.ordered().size() == 1, "closed popup removed" );
    cache.begin( { 3 } );
    check( cache.ordered().empty(), "disabled lower layers removed" );
    cache.add( layer( 0, 'x' ) ); cache.add( layer( 0, 'y' ) );
    check( cache.ordered().size() == 1 &&
           cache.ordered()[0]->cells[0].text == "y", "direct refresh replacement" );
    ui_projection p( 1280, 960 );
    auto r = p.project( { 20, 40, 100, 200 } );
    check( r.x == 10 && r.y == 20 && r.w == 50 && r.h == 100, "projection" );
    bool rejected = false;
    try { ui_projection invalid( 0, 1 ); } catch( const std::invalid_argument & ) { rejected = true; }
    check( rejected, "zero viewport rejected" );
    std::cout << "UI replay layer tests passed\n";
}
