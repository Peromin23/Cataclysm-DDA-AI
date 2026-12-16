"""Validate project CI YAML before a release can pass quick qualification."""
from pathlib import Path
import yaml

class UniqueLoader(yaml.BaseLoader):
    pass

def unique_mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if key in result:
            raise ValueError(f"duplicate YAML key {key!r} at line {key_node.start_mark.line+1}")
        result[key] = loader.construct_object(value_node)
    return result

UniqueLoader.add_constructor("tag:yaml.org,2002:map", unique_mapping)
root = Path(__file__).resolve().parents[2]
for path in sorted((root / ".github/workflows").glob("cdda-ai-*.yml")):
    with path.open(encoding="utf-8") as stream:
        loader = UniqueLoader(stream)
        try:
            workflow = loader.get_single_data()
        finally:
            loader.dispose()
    if not isinstance(workflow, dict) or not isinstance(workflow.get("jobs"), dict) or "on" not in workflow:
        raise ValueError(f"Invalid workflow structure: {path}")
    print("Validated", path.name)
