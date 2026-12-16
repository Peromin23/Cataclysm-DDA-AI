"""Publish immutable versioned installer/agent/game packages from Windows CI."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile
import os

from qualify_distribution import qualify

REPO="Peromin23/Cataclysm-DDA-AI"
ROOT=Path(__file__).resolve().parents[2]


def gh(*args):
    return subprocess.check_output(["gh",*args],text=True,encoding="utf-8")


def api(path):
    return json.loads(gh("api",f"repos/{REPO}/{path}"))


def compatible(binary,head):
    if binary==head:return True
    c=api(f"compare/{binary}...{head}")
    paths=c.get("files",[])
    return c.get("status") in ("ahead","identical") and len(paths)<300 and all(
        x["filename"].startswith(("ai/",".github/")) or x["filename"] in (
            "README.md", "README.ru.md", "CHANGELOG.md", "CONTRIBUTING.md",
            "CODE_OF_CONDUCT.md", "ISSUES.md", "SECURITY.md") for x in paths)


def asset(path,version,tag,display_version):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(1024*1024),b""):h.update(data)
    return dict(version=version,display_version=display_version,sha256=h.hexdigest(),size=path.stat().st_size,
                url=f"https://github.com/{REPO}/releases/download/{tag}/{path.name}")


def zip_tree(source,dest,prefix=""):
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(source.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix!=".pyc":
                z.write(p,prefix+p.relative_to(source).as_posix())


def bump(version):
    major,minor,patch=map(int,version.split("."))
    return f"{major}.{minor}.{patch+1}"


def release_manifests():
    releases=api("releases?per_page=50")
    def key(r):
        tag=r["tag_name"]
        if re.fullmatch(r"ai-v[0-9]+\.[0-9]+\.[0-9]+",tag):
            return (1,tuple(map(int,tag[4:].split("."))),"")
        return (0,(),r["published_at"] or "")
    result=[]
    for release in sorted(releases,key=key,reverse=True):
        tag=release["tag_name"]
        if release["draft"] or not (re.fullmatch(r"ai-v[0-9]+\.[0-9]+\.[0-9]+",tag)
                                    or re.fullmatch(r"ai-package-[0-9a-f]{40}",tag)):
            continue
        if not any(a["name"]=="distribution.json" for a in release["assets"]):continue
        with tempfile.TemporaryDirectory() as tmp:
            gh("release","download",tag,"--repo",REPO,"--pattern","distribution.json","--dir",tmp)
            m=json.loads((Path(tmp)/"distribution.json").read_text(encoding="utf-8"))
        result.append((tag,m))
    return result


def change_notes(previous, head):
    """Derive a bounded change list from the actual source range."""
    if not previous:
        return "- Initial versioned distribution."
    comparison=api(f"compare/{previous}...{head}")
    commits=comparison.get("commits", [])
    lines=[]
    for commit in commits[-30:]:
        message=commit["commit"]["message"].splitlines()[0].strip()
        message=message.replace("@","＠").replace("<","&lt;").replace(">","&gt;")
        lines.append(f"- {message} ({commit['sha'][:9]})")
    lines.reverse()
    if not lines:
        lines=["- No commit subjects returned; consult the source comparison."]
    lines.append(f"\n[Full comparison](https://github.com/{REPO}/compare/{previous}...{head})")
    return "\n".join(lines)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--head",required=True)
    p.add_argument("--game-commit",help="Require this previously verified compatible game revision")
    p.add_argument("--installer",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--require-current-head",action="store_true",help="Refuse stale scheduled releases")
    p.add_argument("--qualify-only",action="store_true",help="Validate candidate without creating a release")
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--full-qualification",action="store_true")
    modes.add_argument("--fast-qualification",action="store_true")
    args=p.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    manifests=release_manifests()
    previous=next((m for _,m in manifests if m["format"]==2),None)
    if previous and previous["agent"]["version"]==args.head and not args.qualify_only:
        print("This commit is already published")
        return
    release_version=bump(previous["release_version"]) if previous else "0.2.0"
    agent_version=bump(previous["agent"]["display_version"]) if previous else "0.2.0"
    # VERSION is an explicit installer version, independent of agent releases.
    version_match=re.search(r'^VERSION = "([0-9]+\.[0-9]+\.[0-9]+)"',
                            (ROOT/"ai/installer/launcher.py").read_text(encoding="utf-8"),re.M)
    if not version_match:raise RuntimeError("Installer version missing")
    installer_version=version_match[1]
    tag="ai-v"+release_version
    old=None
    for old_tag,m in manifests:
        if (not args.game_commit or m["game"]["version"]==args.game_commit) and compatible(m["game"]["version"],args.head):
            old=m["game"];break
    files=[]
    game=old
    if old and "display_version" not in old:
        # Migrate the already published binary byte-for-byte, without rebuilding.
        path=out/"CDDA-AI-Game-v0.1.0.zip"
        gh("release","download",old_tag,"--repo",REPO,"--pattern",old["url"].rsplit("/",1)[1],"--output",str(path))
        game=asset(path,old["version"],tag,"0.1.0")
        if game["sha256"]!=old["sha256"] or game["size"]!=old["size"]:
            raise RuntimeError("Existing game archive checksum mismatch")
        files.append(path)
    # Prefer newest compatible artifact, unless it is already distributed.
    for a in api("actions/artifacts?per_page=100")["artifacts"]:
        if a["expired"] or not a["name"].startswith("cdda-ai-windows-"):continue
        binary=a["name"].removeprefix("cdda-ai-windows-")
        if args.game_commit and binary!=args.game_commit:continue
        if not compatible(binary,args.head):continue
        if game and game["version"]==binary:break
        versions=[tuple(map(int,m["game"]["display_version"].split(".")))
                  for _,m in manifests if "display_version" in m["game"]]
        game_version=bump(".".join(map(str,max(versions)))) if versions else ("0.1.1" if game else "0.1.0")
        with tempfile.TemporaryDirectory() as tmp:
            gh("run","download",str(a["workflow_run"]["id"]),"--repo",REPO,"--name",a["name"],"--dir",tmp)
            tree=Path(tmp)
            if not (tree/"data/json").is_dir() or len(list(tree.rglob("cataclysm-tiles.exe")))!=1:
                raise RuntimeError("Invalid game artifact")
            path=out/f"CDDA-AI-Game-v{game_version}.zip"
            zip_tree(tree,path)
        game=asset(path,binary,tag,game_version);files.append(path);break
    if game is None or (args.game_commit and game["version"]!=args.game_commit):
        raise RuntimeError("No requested compatible binary. Run the existing Windows build workflow, then package again.")
    agent=out/f"CDDA-AI-Agent-v{agent_version}.zip"
    zip_tree(ROOT/"ai",agent,"ai/")
    # Include the exact packaging workflow in the distributed Python source.
    with zipfile.ZipFile(agent,"a",compression=zipfile.ZIP_DEFLATED) as z:
        z.write(ROOT/".github/workflows/cdda-ai-distribution.yml",".github/workflows/cdda-ai-distribution.yml")
    files.append(agent)
    for name in ("LICENSE","NOTICE.md","WEIGHTS-LICENSE.md"):
        target=out/("AI-"+name)
        shutil.copyfile(ROOT/"ai"/name,target)
        files.append(target)
    manifest=dict(format=2,release_version=release_version,installer_version=installer_version,
                  agent=asset(agent,args.head,tag,agent_version),game=game,
                  licenses={"agent":"AGPL-3.0-only","installer":"AGPL-3.0-only","project_weights":"AGPL-3.0-only","game":"CC-BY-SA-3.0"},
                  python="3.12.10",torch="2.14.1",backends=["cpu","cu126","cu130"])
    path=out/"distribution.json"
    path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    files.append(path)
    installer=out/"CDDA-AI-Setup.exe"
    shutil.copyfile(args.installer,installer);files.append(installer)
    # Qualify the exact candidate before any public release or tag is created.
    qualify(out, manifest, args.head)
    files.append(out/"qualification.json")
    if args.qualify_only:
        print("Candidate qualification passed; no release published")
        return
    previous_head=previous["agent"]["version"] if previous else None
    changes=change_notes(previous_head,args.head)
    qualification = (
        "Exact-revision quick tests, security audit, real-game integration, four CPU PPO updates and recovery fault injection passed. Optional capture/performance checks depend on requested markers."
        if args.full_qualification else
        "Quick Python/C++ and synthetic PPO tests, security audit, Studio construction, and short real-game ASCII and Full HD smoke checks passed. Extended PPO, recovery and performance trials are not release gates."
        if args.fast_qualification else
        "Candidate package qualification only; consult CI for separate game, model and security checks."
    )
    notes=(f"## Components\n\nGame v{game['display_version']} — {game['version'][:9]}\n"
           f"Agent v{agent_version} — {args.head[:9]}\n"
           f"Installer v{installer_version}\n\n"
           f"## Changes\n\n{changes}\n\n"
           f"[Changelog](https://github.com/{REPO}/blob/{args.head}/CHANGELOG.md)\n\n"
           f"## Qualification\n\n{qualification} Candidate CPU clean installation, Studio startup and idempotent reinstall are verified before publication. CUDA and gameplay-quality qualification remain separate.\n\n"
           f"[Exact-revision CI checks](https://github.com/{REPO}/commit/{args.head}/checks) · [Distribution run](https://github.com/{REPO}/actions/runs/{os.environ.get('GITHUB_RUN_ID','')})\n\n"
           "## Download and sources\n\n"
           f"Game archive: {game['url']}\n"
           f"AI source (exact revision): https://github.com/{REPO}/tree/{args.head}/ai\n"
           f"Game source (exact revision): https://github.com/{REPO}/tree/{game['version']}\n"
           "Python agent, installer and project-distributed weights: AGPL-3.0-only; see AI-LICENSE and notices. Game: CC BY-SA 3.0 and original third-party licenses.\n"
           "Download CDDA-AI-Setup.exe to install or update. Legacy v1.0 setup users must download this new EXE once.")
    if args.require_current_head and api("branches/main")["commit"]["sha"]!=args.head:
        raise RuntimeError("Branch moved during qualification; refusing stale release")
    gh("release","create",tag,"--repo",REPO,"--target",args.head,"--draft","--prerelease",
       "--title","CDDA AI v"+release_version,"--notes",notes)
    gh("release","upload",tag,*map(str,files),"--repo",REPO)
    gh("release","edit",tag,"--repo",REPO,"--draft=false","--prerelease")
    print("Published https://github.com/"+REPO+"/releases/tag/"+tag)


if __name__=="__main__":
    main()
