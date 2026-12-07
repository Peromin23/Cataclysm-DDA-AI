# Offscreen rendering — experimental desktop mode

## Launch

InstanceManager defaults to `offscreen: true`, `fixed_layout: true`,
`sound: false` in ai/config/environment.json. The standalone launcher keeps
visible windows by default for interactive debugging. Both expose ASCII /
Human frame source independently. Fixed layout is required by the manager
for hidden mode. CLI --ai-offscreen implies fixed layout and requires AI
port, AI control and managed auto episodes. --ai-no-sound selects SDL dummy
audio driver before SDL initialization (the mixer can still consume CPU).
Sound is selected at process launch and is not toggled by show/hide.

A desktop graphics subsystem and supported SDL renderer are still required.
This is not a server-grade headless or dummy-video mode.

## Rendering and control

For fixed-layout managed AI on desktop, the game creates an ordinary
windowed SDL window at the same logical 80x40 grid and 1280x960 UI source
buffer, with no fullscreen/maximize or high-DPI flag and no VSync request.
Offscreen additionally creates it with SDL_WINDOW_HIDDEN from the outset.
The software/GPU renderer, display buffer, textures, recovery, native
Curses replay and ImGui remain in use. The normal presentation target
unbind/flush and recovery still run; the window blit/present is skipped
while hidden or minimized. The same selected capture source publishes
640x480 RGB24, without saving frames or adding quality flags.
No attempt is made to unload tilesets, remove decorative drawing or
guarantee bit-identical pixels across focus changes. Such optimizations
require real benchmark and visual verification.

Show/hide is an authenticated operator command sent on the owning
connection, never part of the 136-action catalogue. The bridge mailbox
holds a single pending request; CheckMessages consumes it on the SDL game
thread, calls SDL_ShowWindow / SDL_HideWindow and SDL_SyncWindow, and reports
the last confirmed state/error. No new episode, FIFO reset or synthetic
action. Normal resize continues to change only presentation dimensions
in fixed layout. OS focus events are filtered from virtual AI input where
possible. Explicit manual takeover still uses Ctrl+F10 when visible;
show first, return to AI before hiding. Window state refers to SDL hidden
flag, not minimization or occlusion.

```python
with InstanceManager("ai/config/environment.json") as manager:
    env = manager.vector_env
    observations, infos = env.reset()
    env.call_at(0, "show_window")
    env.call_at(0, "hide_window")
```

The Python command waits up to 10 seconds for confirmation, plus socket
request duration. If a timeout occurs, the queued request may still apply;
inspect status before retrying. If a transport receive timed out, retry its
outstanding request before submitting a different one. The manager
serializes operator commands with steps/resets; a long action may delay
show/hide. Standalone GUI has Show/Hide selected window and a Window column.

## Verification

The standalone test was compiled and run successfully in the local
environment with:
```sh
g++ -std=c++17 -Wall -Wextra -Werror -pedantic -pthread ai/tests/test_window_control.cpp -o test_window_control
./test_window_control
```
Both exact tested Git blobs match the committed versions:
6d010703a4a9be0393da93d62e1019f499e84768 (header),
ead78f495d3e27829e32142bbde362717b4b6402 (test).
Test exercises mailbox transitions, cross-thread request, busy/no-op,
error acknowledgement and disabled control. CMake registers the test.
Python launch-option tests were added but not executed here. No full
repository checkout or SDL3 dev SDK is available in this runtime.
Actual hidden SDL startup, runtime toggle, frame parity, text input,
renderer recovery, error dialogs during startup, four-process throughput,
CPU/RAM/VRAM usage and Windows target behavior remain unverified.
The hidden mode can conceal startup modal dialogs before the bridge is
available; use visible mode for diagnosis if startup stalls.
No numerical performance claim is made.

Next: compile the full AI-enabled SDL binary, run single-process visible
and hidden smoke tests with fixed seed and input sequence; compare received
frames, terminal/reset behavior and throughput. Repeat with four instances
and both sources. Run the normal non-AI regression. Benchmark the trainer
after the environment path is stable.
