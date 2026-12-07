#pragma once

#include <string>

struct SDL_Renderer;
namespace catacurses
{
class window;
}

namespace cdda_ai
{
// Render an existing native curses cell window onto the independent fixed
// capture grid. No refresh, resize, UI callback or global renderer access.
// Window coordinates are expressed in the *agent* grid, not human pixels.
void render_native_ascii_cells( SDL_Renderer &renderer,
                                const catacurses::window &window,
                                const std::string &font_path );
} // namespace cdda_ai
