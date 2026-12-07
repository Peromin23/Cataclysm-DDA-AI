#pragma once

#include <string>

struct SDL_Renderer;
namespace catacurses
{
class window;
}

namespace cdda_ai
{
class ascii_scene;

// Snapshot a native cell window into explicit *agent* coordinates.
// Does not refresh it or consult the human viewport/renderer.
void place_native_ascii_window( ascii_scene &scene, const catacurses::window &window,
                                int x, int y );

// Rasterize the already composed scene, without re-running UI callbacks.
void render_native_ascii_scene( SDL_Renderer &renderer, const ascii_scene &scene,
                               const std::string &font_path );
} // namespace cdda_ai
