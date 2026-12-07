"""Regenerate the C++ manifest from the single canonical JSON catalogue."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
manifest = json.loads((ROOT / "ai/config/actions.json").read_text(encoding="utf-8"))
actions = manifest["actions"]
assert [a["id"] for a in actions] == list(range(len(actions)))
assert len({a["name"] for a in actions}) == len(actions)
rows = "\n".join(
    "    { " + ", ".join((json.dumps(a["name"], ensure_ascii=True), str(a["keycode"]),
                          str(a["keychar"]), json.dumps(a["text"], ensure_ascii=True),
                          str(a["shift"]).lower())) + " },"
    for a in actions
)
content = """// Generated from ai/config/actions.json by ai/tools/generate_actions.py.
#pragma once
#include <array>
#include <cstdint>
#include <string_view>

namespace cdda_ai
{
struct action_key {
    std::string_view name;
    int keycode;
    int keychar;
    std::string_view text;
    bool shift;
};
""" + f"inline constexpr unsigned action_manifest_version = {manifest['version']};\n" + \
    f"inline constexpr std::array<action_key, {len(actions)}> action_keys{{{{\n" + rows + """
}};
inline constexpr const action_key *action_at( std::uint32_t id ) {
    return id < action_keys.size() ? &action_keys[id] : nullptr;
}
} // namespace cdda_ai
"""
path = ROOT / "src/ai_bridge/action_catalog.h"
if "--check" in sys.argv:
    if path.read_text(encoding="utf-8") != content:
        raise SystemExit("Generated action catalogue is out of sync")
else:
    path.write_text(content, encoding="utf-8")
