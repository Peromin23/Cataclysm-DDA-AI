#pragma once

#include "ui_replay_types.h"
#include <filesystem>
#include "../coords_fwd.h"
#include <vector>

namespace catacurses { class window; }
class game;
class map;
struct ImDrawData;
struct SDL_Renderer;

namespace cdda_ai
{
// Experimental operator diagnostic. Offscreen native glyphs and ImGui
// geometry. Publishes to the bridge independently of episode readiness.
void configure_ui_replay( std::filesystem::path path );
enum class frame_source { ascii, human };
void configure_frame_source( frame_source source ) noexcept;
bool human_frame_enabled() noexcept;
void publish_human_frame( SDL_Renderer *renderer, int width, int height, bool highlight = false ) noexcept;
bool ui_replay_enabled() noexcept;
void configure_fixed_ui_layout( bool enabled ) noexcept;
bool fixed_ui_layout_enabled() noexcept;
inline constexpr int fixed_source_cell_width = 16;
inline constexpr int fixed_source_cell_height = 24;
void ui_replay_overmap( const tripoint_abs_omt &center, ui_rect rect ) noexcept;
void ui_replay_begin( const std::vector<ui_layer_cache::owner> &owners, int width, int height ) noexcept;
void ui_replay_begin_owner( const void *owner ) noexcept;
void ui_replay_end_owner() noexcept;
void ui_replay_remove_owner( const void *owner ) noexcept;
void ui_replay_abort() noexcept;
void ui_replay_finish( const ImDrawData *data ) noexcept;
void ui_replay_window( const catacurses::window &window, ui_rect rect ) noexcept;
void ui_replay_local_map( game &session, const map &here, ui_rect rect ) noexcept;
void ui_replay_unsupported( ui_rect rect, const char *reason ) noexcept;
void ui_replay_dump_at_input( bool highlight_ascii = false ) noexcept;
} // namespace cdda_ai
