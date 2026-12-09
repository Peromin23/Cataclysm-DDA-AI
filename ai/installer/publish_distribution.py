"""Publish immutable versioned installer/agent/game packages from Windows CI."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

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
        x["filename"].startswith(("ai/",".github/")) or x["filename"]=="README.md" for x in paths)


def asset(path,version,tag):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(1024*1024),b""):h.update(data)
    return dict(version=version,sha256=h.hexdigest(),size=path.stat().st_size,
                url=f"https://github.com/{REPO}/releases/download/{tag}/{path.name}")


def zip_tree(source,dest,prefix=""):
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(source.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix!=".pyc":
                z.write(p,prefix+p.relative_to(source).as_posix())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--head",required=True)
    p.add_argument("--installer",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    tag="ai-package-"+args.head
    # Search existing durable package releases before falling back to expiring artifacts.
    old=None
    for release in api("releases?per_page=50"):
        if release["draft"] or not release["tag_name"].startswith("ai-package-"):continue
        if not any(a["name"]=="distribution.json" for a in release["assets"]):continue
        try:
            with tempfile.TemporaryDirectory() as tmp:
                gh("release","download",release["tag_name"],"--repo",REPO,"--pattern","distribution.json","--dir",tmp)
                m=json.loads((Path(tmp)/"distribution.json").read_text(encoding="utf-8"))
            if compatible(m["game"]["version"],args.head):
                old=m["game"];break
        except Exception as exc:
            print("Cannot reuse previous game:",exc)
    files=[]
    game=old
    # Prefer newest compatible artifact, unless it is already distributed.
    for a in api("actions/artifacts?per_page=100")["artifacts"]:
        if a["expired"] or not a["name"].startswith("cdda-ai-windows-"):continue
        binary=a["name"].removeprefix("cdda-ai-windows-")
        if not compatible(binary,args.head):continue
        if old and old["version"]==binary:break
        with tempfile.TemporaryDirectory() as tmp:
            gh("run","download",str(a["workflow_run"]["id"]),"--repo",REPO,"--name",a["name"],"--dir",tmp)
            tree=Path(tmp)
            if not (tree/"data/json").is_dir() or len(list(tree.rglob("cataclysm-tiles.exe")))!=1:
                raise RuntimeError("Invalid game artifact")
            path=out/f"game-{binary}.zip"
            zip_tree(tree,path)
        game=asset(path,binary,tag);files.append(path);break
    if game is None:
        raise RuntimeError("No compatible binary. Run the existing Windows build workflow, then package again.")
    agent=out/f"agent-{args.head}.zip"
    zip_tree(ROOT/"ai",agent,"ai/")
    files.append(agent)
    manifest=dict(format=1,agent=asset(agent,args.head,tag),game=game,
                  python="3.12.10",torch="2.7.1",backends=["cpu","cu128","cu126","cu118"])
    path=out/"distribution.json"
    path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    files.append(path)
    installer=out/"CDDA-AI-Setup.exe"
    shutil.copyfile(args.installer,installer);files.append(installer)
    # Draft first: clients never see a partially uploaded distribution.
    gh("release","create",tag,"--repo",REPO,"--target",args.head,"--draft","--prerelease",
       "--title","CDDA AI "+args.head[:9],"--notes","Windows installer and versioned AI packages.")
    gh("release","upload",tag,*map(str,files),"--repo",REPO)
    gh("release","edit",tag,"--repo",REPO,"--draft=false","--prerelease")
    print("Published https://github.com/"+REPO+"/releases/tag/"+tag)


if __name__=="__main__":
    main()
