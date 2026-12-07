#pragma once

#include "ui_replay_types.h"
#include <filesystem>
#include <vector>

namespace catacurses { class window; }
class game;
class map;
struct ImDrawData;

namespace cdda_ai
{
// Experimental operator diagnostic. Offscreen native glyphs and ImGui
// geometry, never window pixels. No bridge publication.
void configure_ui_replay( std::filesystem::path path );
bool ui_replay_enabled() noexcept;
void ui_replay_begin( const std::vector<ui_layer_cache::owner> &owners, int width, int height ) noexcept;
void ui_replay_begin_owner( const void *owner ) noexcept;
void ui_replay_end_owner() noexcept;
void ui_replay_remove_owner( const void *owner ) noexcept;
void ui_replay_abort() noexcept;
void ui_replay_finish( const ImDrawData *data ) noexcept;
void ui_replay_window( const catacurses::window &window, ui_rect rect ) noexcept;
void ui_replay_local_map( game &session, const map &here, ui_rect rect ) noexcept;
void ui_replay_unsupported( ui_rect rect, const char *reason ) noexcept;
void ui_replay_dump_at_input() noexcept;
} // namespace cdda_ai
