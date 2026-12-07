#include "../../src/ai_bridge/window_control.h"
#include <cassert>
#include <thread>

int main()
{
    cdda_ai::window_control w;
    assert( !w.request( false ) );
    w.configure( true, false );
    assert( !w.status().visible && w.status().supported );
    assert( w.request( false ) && !w.status().pending );
    std::thread network( [&] {
        assert( w.request( true ) );
        assert( !w.request( false ) );
    } );
    network.join();
    assert( w.status().pending && !w.status().visible );
    assert( w.take() == true );
    assert( !w.take().has_value() );
    assert( w.status().pending );
    w.complete( true );
    assert( w.status().visible && !w.status().pending );
    assert( w.request( false ) );
    assert( w.take() == false );
    w.complete( true, "SDL failure" );
    assert( w.status().visible && !w.status().pending && w.status().error == "SDL failure" );
    assert( w.request( true ) && w.status().error.empty() );
    assert( w.request( false ) );
    assert( w.take() == false );
    w.complete( false );
    assert( !w.status().visible );
    w.configure( false, true );
    assert( !w.request( false ) );
}
