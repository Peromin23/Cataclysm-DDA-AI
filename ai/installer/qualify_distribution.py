"""Validate exact staged packages before publishing a release."""
import json
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch

import launcher


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def qualify(out, manifest, head):
    out=Path(out).resolve()
    manifest=launcher.validate_manifest(manifest)
    require(manifest["agent"]["version"]==head, "Wrong agent revision")
    report={"agent":head,"game":manifest["game"]["version"],
            "backend":"cpu","status":"failed","checks":[]}
    def passed(name):
        report["checks"].append(name)
    try:
        # Seed the ordinary download cache with exact candidate assets.
        # The launcher checks SHA-256; reused public game assets download normally.
        with tempfile.TemporaryDirectory(prefix="cdda-qualification-") as tmp:
            root=Path(tmp)
            (root/"downloads").mkdir()
            for kind in ("agent","game"):
                asset=manifest[kind]
                source=out/asset["url"].rsplit("/",1)[1]
                if not source.is_file():
                    require(kind=="game", "Missing staged agent archive")
                    continue
                require(source.stat().st_size==asset["size"], "Candidate size mismatch")
                require(launcher.sha256(source)==asset["sha256"], "Candidate SHA-256 mismatch")
                shutil.copyfile(source,root/"downloads"/f"{kind}-{asset['version']}.zip")
            passed("staged archive integrity")
            # Substitute only release discovery; real install/runtime/unpack/activation.
            with patch.object(launcher,"latest",return_value=manifest):
                state=launcher.install(root,"cpu",print)
                require(state["manifest"]==manifest,"Wrong installed manifest")
                agent,game,python=launcher.validate_active(root,launcher.config_object(root/"active.json"))
                config=launcher.configure_data(root,agent,game)
                env=launcher.child_env()
                env["CDDA_AI_DATA_DIR"]=str(root/"data")
                launcher.run([python,agent/"ai/tools/agent_gui.py","--config",config,"--ui-check"],print,env=env,cwd=root/"data")
                passed("clean CPU install and Studio UI check")
                data=launcher.config_object(config)
                data["instance_count"]=1
                launcher.atomic_json(config,data)
                again=launcher.install(root,"cpu",print)
                require(again["manifest"]==manifest,"Reinstall manifest mismatch")
                require(launcher.config_object(config)["instance_count"]==1,"User settings lost")
                launcher.validate_active(root,again)
                passed("idempotent reinstall preserving user configuration")
        report["status"]="passed"
    except Exception as exc:
        report["error"]=str(exc)
        raise
    finally:
        (out/"qualification.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
