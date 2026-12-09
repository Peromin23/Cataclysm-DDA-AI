"""CDDA AI Installer: versioned components, isolated Python, persistent user data."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import urllib.request
from urllib.parse import urlsplit
import uuid
import zipfile

REPO = "Peromin23/Cataclysm-DDA-AI"
CHANNEL = "ai-package-"
VERSION = "1.1.4"
SEMVER = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\Z")
RELEASE_PREFIX = "ai-v"
DEFAULT_ROOT = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "CDDA AI"
SHA = re.compile(r"[0-9a-f]{40}\Z")
HASH = re.compile(r"[0-9a-f]{64}\Z")
PYTHON = re.compile(r"3\.\d{1,2}\.\d{1,3}\Z")
TORCH = re.compile(r"\d+\.\d+\.\d+\Z")
BACKENDS = ("cpu", "cu126", "cu130", "cu128", "cu118")


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("w",encoding="utf-8") as f:
            json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


JSON_LIMIT = 16 * 1024**2


def parse_json(raw):
    def invalid(value):
        raise ValueError("Nonfinite JSON number")

    def finite(value):
        number = float(value)
        if not math.isfinite(number):
            invalid(value)
        return number

    def unique_pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    if len(raw) > JSON_LIMIT:
        raise ValueError("JSON exceeds size limit")
    return json.loads(raw, parse_constant=invalid, parse_float=finite,
                      object_pairs_hook=unique_pairs)


def read_json(path):
    with Path(path).open("rb") as stream:
        return parse_json(stream.read(JSON_LIMIT + 1))


def validate_download_url(url):
    parts=urlsplit(url)
    host=parts.hostname or ""
    if (parts.scheme!="https" or parts.username is not None or parts.password is not None
            or parts.port not in (None,443)
            or not (host in ("github.com","api.github.com","www.python.org")
                    or host.endswith(".githubusercontent.com"))):
        raise ValueError("Untrusted download URL")
    return url


class TrustedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_download_url(newurl)
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def request(url, headers=None):
    validate_download_url(url)
    opener=urllib.request.build_opener(TrustedRedirect())
    return opener.open(urllib.request.Request(url,headers={
        "User-Agent":"CDDA-AI-Installer/"+VERSION, **(headers or {})}),timeout=60)


def get_json(url):
    with request(url) as response:
        return parse_json(response.read(JSON_LIMIT + 1))


def validate_manifest(m):
    if m.get("format") not in (1,2):
        raise ValueError("Неподдерживаемый формат пакета; обновите установщик.")
    if m["format"]==2:
        for key in ("release_version","installer_version"):
            if not SEMVER.fullmatch(m[key]):
                raise ValueError("Некорректная версия релиза")
    for key in ("agent","game"):
        a=m[key]
        if not SHA.fullmatch(a["version"]) or not HASH.fullmatch(a["sha256"]):
            raise ValueError("Неверная версия или контрольная сумма")
        if m["format"]==1:
            pattern=rf"https://github\.com/{REPO}/releases/download/{CHANNEL}[0-9a-f]{{40}}/{key}-{a['version']}\.zip"
        else:
            if not SEMVER.fullmatch(a["display_version"]):
                raise ValueError("Некорректная версия компонента")
            v=re.escape(a["display_version"])
            pattern=rf"https://github\.com/{REPO}/releases/download/{RELEASE_PREFIX}{SEMVER.pattern[:-2]}/CDDA-AI-{key.title()}-v{v}\.zip"
        if not re.fullmatch(pattern,a["url"]) or type(a["size"]) is not int or not 1<=a["size"]<=16*1024**3:
            raise ValueError("Неверный адрес пакета")
    if not PYTHON.fullmatch(m["python"]) or not TORCH.fullmatch(m["torch"]):
        raise ValueError("Неподдерживаемая версия Python/PyTorch")
    if not isinstance(m.get("backends"),list) or not set(m["backends"])<=set(BACKENDS) or "cpu" not in m["backends"]:
        raise ValueError("Неизвестный backend")
    return m


def release_key(release):
    tag=release["tag_name"]
    if tag.startswith(RELEASE_PREFIX) and SEMVER.fullmatch(tag[len(RELEASE_PREFIX):]):
        return (1,tuple(map(int,tag[len(RELEASE_PREFIX):].split("."))),"")
    if re.fullmatch(CHANNEL+r"[0-9a-f]{40}",tag):
        return (0,(),release["published_at"] or "")
    return None


def latest():
    releases=get_json(f"https://api.github.com/repos/{REPO}/releases?per_page=50")
    candidates=[r for r in releases if not r["draft"] and release_key(r) is not None]
    for release in sorted(candidates,key=release_key,reverse=True):
        assets={a["name"]:a["browser_download_url"] for a in release["assets"]}
        if "distribution.json" in assets:
            m=validate_manifest(get_json(assets["distribution.json"]))
            if m["format"]==2 and release["tag_name"]!=RELEASE_PREFIX+m["release_version"]:
                raise ValueError("Манифест не соответствует версии релиза")
            return m
    raise RuntimeError("В GitHub Releases пока нет опубликованного AI-пакета.")


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def download(url,path,log,expected_hash=None,expected_size=None):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file() and expected_hash and sha256(path)==expected_hash:
        return path
    partial=path.with_suffix(path.suffix+".part")
    for attempt in range(3):
        try:
            offset=partial.stat().st_size if partial.exists() and expected_hash else 0
            if expected_size and offset>=expected_size:
                if offset==expected_size and sha256(partial)==expected_hash:
                    os.replace(partial,path)
                    return path
                partial.unlink(missing_ok=True)
                offset=0
            with request(url,{"Range":f"bytes={offset}-"} if offset else {}) as response:
                resume=offset>0 and response.status==206
                if resume and not response.headers.get("Content-Range","").startswith(f"bytes {offset}-"):
                    raise IOError("Неверный Content-Range")
                if not resume:
                    offset=0
                total=expected_size or (int(response.headers.get("Content-Length","0"))+offset)
                current=offset
                last=0
                with partial.open("ab" if resume else "wb") as f:
                    while True:
                        block=response.read(1024*1024)
                        if not block:
                            break
                        f.write(block)
                        current+=len(block)
                        if current>(expected_size or 2*1024**3):
                            raise IOError("Размер пакета превышен")
                        if time.monotonic()-last>1:
                            log(f"{path.name}: {current/1048576:.1f} / {total/1048576:.1f} МиБ")
                            last=time.monotonic()
            if total and current!=total:
                raise IOError("Неполная загрузка")
            if expected_hash and sha256(partial)!=expected_hash:
                partial.unlink(missing_ok=True)
                raise IOError("SHA-256 не совпадает")
            os.replace(partial,path)
            return path
        except Exception as exc:
            log(f"Попытка {attempt+1}/3: {exc}")
            if attempt==2:
                raise
            time.sleep(2*(attempt+1))


def unpack(archive,dest):
    dest=Path(dest).resolve()
    dest.mkdir(parents=True,exist_ok=False)
    try:
        with zipfile.ZipFile(archive) as z:
            entries=z.infolist()
            total=sum(e.file_size for e in entries)
            if len(entries)>200000 or total>32*1024**3 or total+1024**3>shutil.disk_usage(dest).free:
                raise ValueError("Превышен лимит распаковки или свободного места")
            seen=set()
            reserved={"CON","PRN","AUX","NUL","CONIN$","CONOUT$"}|{f"{prefix}{n}" for prefix in ("COM","LPT") for n in range(1,10)}
            for item in entries:
                name=item.filename.replace("\\","/")
                p=PurePosixPath(name)
                if (p.is_absolute() or ".." in p.parts or not p.parts
                        or any(any(ch in x for ch in '<>:"|?*') or any(ord(ch)<32 for ch in x) or x.endswith((".", " ")) or x.split(".",1)[0].upper() in reserved for x in p.parts)
                        or (item.external_attr>>16)&0o170000==0o120000):
                    raise ValueError("Опасный путь в ZIP: "+name)
                target=dest.joinpath(*p.parts)
                if not target.resolve().is_relative_to(dest):
                    raise ValueError("ZIP выходит за каталог")
                key=str(target).casefold()
                if key in seen:
                    raise ValueError("Повторяющийся путь в ZIP")
                seen.add(key)
                if item.is_dir():
                    target.mkdir(parents=True,exist_ok=True)
                else:
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(item) as a,target.open("xb") as b:
                        shutil.copyfileobj(a,b)
    except BaseException:
        shutil.rmtree(dest,ignore_errors=True)
        raise


def child_env():
    env=dict(os.environ)
    for k in ("PYTHONHOME","PYTHONPATH","TCL_LIBRARY","TK_LIBRARY","VIRTUAL_ENV"):
        env.pop(k,None)
    return env


def run(cmd,log,env=None,cwd=None):
    log("▶ "+" ".join(map(str,cmd)))
    # PyInstaller's bundled DLL directory must not affect system children.
    if sys.platform=="win32" and getattr(sys,"frozen",False):
        import ctypes
        ctypes.windll.kernel32.SetDllDirectoryW(None)
    p=subprocess.Popen([str(x) for x in cmd],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                       text=True,encoding="utf-8",errors="replace",env=env or child_env(),
                       cwd=cwd,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    for line in p.stdout:
        log(line.rstrip())
    if p.wait()!=0:
        raise RuntimeError(f"Команда завершилась с кодом {p.returncode}")


def install_python(root,version,log):
    target=root/"python"/version
    exe=target/"python.exe"
    def valid(p):
        try:
            result=subprocess.check_output([str(p),"-c","import sys,tkinter,venv; print(sys.version.split()[0])"],
                  env=child_env(),creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),text=True)
            return result.strip()==version
        except (OSError,subprocess.CalledProcessError):
            return False
    if valid(exe):
        return exe
    # Reuse an exact compatible existing user installation if Python Setup
    # would enter maintenance mode. Do not modify its packages or PATH.
    try:
        existing=subprocess.check_output(["py","-3."+version.split(".")[1],"-c","import sys; print(sys.executable)"],
                   env=child_env(),creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),text=True).strip()
        if existing and valid(Path(existing)):
            return Path(existing)
    except (OSError,subprocess.CalledProcessError):
        pass
    setup=download(f"https://www.python.org/ftp/python/{version}/python-{version}-amd64.exe",
                   root/"downloads"/f"python-{version}-amd64.exe",log)
    env=child_env()
    env["CDDA_PYTHON_SETUP"]=str(setup)
    run(["powershell.exe","-NoProfile","-NonInteractive","-Command",
         "$s=Get-AuthenticodeSignature -LiteralPath $env:CDDA_PYTHON_SETUP; if ($s.Status -ne 'Valid' -or $s.SignerCertificate.Subject -notmatch 'Python Software Foundation') { throw 'Invalid Python installer signature' }"],log,env=env)
    target.parent.mkdir(parents=True,exist_ok=True)
    run([setup,"/quiet","InstallAllUsers=0",f"TargetDir={target}","PrependPath=0","Include_launcher=0",
         "Include_test=0","Include_doc=0","Include_tcltk=1","Include_pip=1","Shortcuts=0"],log)
    if not valid(exe):
        raise RuntimeError("Python не найден в выбранном каталоге после установки.")
    return exe


def component(root,kind,asset,log):
    dest=root/kind/asset["version"]
    marker=dest/".installed.json"
    if marker.is_file() and read_json(marker).get("sha256")==asset["sha256"]:
        return dest
    if dest.exists():
        raise RuntimeError("Неполный каталог версии; удалите только его: "+str(dest))
    archive=download(asset["url"],root/"downloads"/f"{kind}-{asset['version']}.zip",
                     log,asset["sha256"],asset["size"])
    stage=dest.with_name(dest.name+".stage-"+uuid.uuid4().hex[:8])
    unpack(archive,stage)
    try:
        if kind=="agent" and not (stage/"ai/tools/agent_gui.py").is_file():
            raise ValueError("Пакет агента неполон")
        if kind=="game" and (len(list(stage.rglob("cataclysm-tiles.exe")))!=1 or not (stage/"data/json").is_dir()):
            raise ValueError("Пакет игры неполон")
        atomic_json(stage/".installed.json",asset)
        os.replace(stage,dest)
    finally:
        if stage.exists():
            shutil.rmtree(stage,ignore_errors=True)
    archive.unlink(missing_ok=True)
    return dest


def runtime_version(m,backend,agent):
    h=hashlib.sha256()
    for path in sorted((agent/"ai").glob("requirements*.txt")):
        h.update(path.name.encode()); h.update(path.read_bytes())
    return f"{m['python']}-{m['torch']}-{backend}-{h.hexdigest()[:16]}"


def runtime(root,m,backend,agent,log):
    python=install_python(root,m["python"],log)
    req=agent/"ai/requirements-environment.txt"
    version=runtime_version(m,backend,agent)
    dest=root/"runtime"/version
    exe=dest/"Scripts/python.exe"
    marker=dest/".ready.json"
    if not marker.is_file() or not exe.is_file():
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True,exist_ok=True)
        run([python,"-m","venv",dest],log)
        run([exe,"-m","pip","install","--upgrade","-r",req,"pillow"],log)
        run([exe,"-m","pip","install","torch=="+m["torch"],"--index-url",
             "https://download.pytorch.org/whl/"+backend],log)
        run([exe,"-m","pip","check"],log)
        run([exe,"-c","import tkinter,torch,zmq,numpy,PIL,psutil; print(torch.__version__, torch.cuda.is_available())"],log)
        atomic_json(marker,{"version":version})
    # Check GUI before activating an agent update. CPU runner cannot validate a GPU.
    run([exe,agent/"ai/tools/agent_gui.py","--ui-check"],log,cwd=agent)
    return exe


@contextmanager
def data_lease(data):
    """Same cooperative OS lock as Studio. Never remove the lock file."""
    data.mkdir(parents=True,exist_ok=True)
    with (data/".studio.lock").open("a+b") as lock:
        lock.seek(0,os.SEEK_END)
        if not lock.tell():
            lock.write(b"0"); lock.flush()
        lock.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Каталог данных используется Studio. Закройте Studio.") from exc
        yield
        # Closing the descriptor releases the OS lock, even on error.


def config_object(path):
    value=read_json(path)
    if not isinstance(value,dict):
        raise ValueError("JSON configuration must be an object: "+str(path))
    return value


def configure_data(root,agent,game,*,update_existing=True):
    data=root/"data"
    data.mkdir(parents=True,exist_ok=True)
    for name in ("rewards.json","character.json"):
        target=data/name
        if not target.exists():
            atomic_json(target,config_object(agent/"ai/config"/name))
    path=data/"environment.json"
    existed=path.exists()
    defaults=config_object(agent/"ai/config/environment.json")
    config=config_object(path) if existed else defaults
    config={**defaults,**{k:v for k,v in config.items() if k in defaults}}
    game_exe=next(game.rglob("cataclysm-tiles.exe"))
    config.update(executable=str(game_exe),instances_directory=str(data/"instances"),
                  reward_config=str(data/"rewards.json"),character_profile=str(data/"character.json"))
    if update_existing or not existed:
        atomic_json(path,config)
    return path


def install(root,backend,log):
    root=root.resolve()
    root.mkdir(parents=True,exist_ok=True)
    with data_lease(root/"data"):
        return _install_locked(root,backend,log)


def _install_locked(root,backend,log):
    m=latest()
    if backend not in m["backends"]:
        raise ValueError("Выбранный backend недоступен в этом выпуске")
    log(f"Агент: {m['agent'].get('display_version',m['agent']['version'][:9])} | Игра: {m['game'].get('display_version',m['game']['version'][:9])}")
    if m.get("installer_version") and tuple(map(int,m["installer_version"].split(".")))>tuple(map(int,VERSION.split("."))):
        log("Доступна новая версия установщика: "+m["installer_version"]+" — GitHub Releases.")
    if shutil.disk_usage(root).free<3*1024**3:
        raise RuntimeError("Меньше 3 ГиБ свободного места; освободите диск.")
    game=component(root,"game",m["game"],log)
    agent=component(root,"agent",m["agent"],log)
    python=runtime(root,m,backend,agent,log)
    data=root/"data"
    config=configure_data(root,agent,game,update_existing=False)
    state={"manifest":m,"backend":backend,"agent":str(agent),"game":str(game),
           "python":str(python),"config":str(config)}
    atomic_json(root/"active.json",state)
    log("Установка завершена. Studio готова к запуску.")
    return state


def validate_active(root,state):
    """Reject inconsistent local activation records before executing a child."""
    m=validate_manifest(state["manifest"])
    backend=state["backend"]
    if backend not in m["backends"]:
        raise ValueError("Invalid active backend")
    agent=root/"agent"/m["agent"]["version"]
    game=root/"game"/m["game"]["version"]
    python=root/"runtime"/runtime_version(m,backend,agent)/"Scripts/python.exe"
    config=root/"data"/"environment.json"
    for key,expected in (("agent",agent),("game",game),("python",python),("config",config)):
        actual=Path(state[key])
        if not actual.is_absolute() or actual.resolve()!=expected.resolve():
            raise ValueError("Invalid active path: "+key)
    for directory,key in ((agent,"agent"),(game,"game")):
        marker=config_object(directory/".installed.json")
        if marker.get("sha256")!=m[key]["sha256"]:
            raise ValueError("Installed component does not match manifest: "+key)
    if not python.is_file() or not (agent/"ai/tools/agent_gui.py").is_file():
        raise ValueError("Active runtime or agent is incomplete")
    return agent,game,python


def start_studio(root,log):
    root=root.resolve()
    s=config_object(root/"active.json")
    agent,game,python=validate_active(root,s)
    env=child_env()
    env["CDDA_AI_DATA_DIR"]=str(root/"data")
    # Update the shared configuration only when no Studio owns it. Release
    # before spawning; Studio acquires its own lease on startup.
    with data_lease(root/"data"):
        config=configure_data(root,agent,game)
    run([python,agent/"ai/tools/agent_gui.py","--config",config],log,env=env,cwd=root/"data")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ui-check",action="store_true")
    args=parser.parse_args()
    window=tk.Tk()
    window.title("CDDA AI "+VERSION+" — установка и обновление")
    window.geometry("760x510")
    root_var=tk.StringVar(value=str(DEFAULT_ROOT))
    backend=tk.StringVar(value="cu126")
    status=tk.StringVar(value="Выберите каталог и нажмите «Установить / обновить».")
    messages=queue.Queue()
    busy=False
    ttk.Label(window,text="CDDA AI Studio",font=("Segoe UI",18,"bold")).pack(anchor="w",padx=16,pady=(14,4))
    form=ttk.Frame(window,padding=12); form.pack(fill="x")
    form.columnconfigure(1,weight=1)
    ttk.Label(form,text="Каталог установки").grid(row=0,column=0,sticky="w")
    entry=ttk.Entry(form,textvariable=root_var);entry.grid(row=0,column=1,sticky="ew",padx=8)
    def browse():
        p=filedialog.askdirectory()
        if p:root_var.set(p)
    choose=ttk.Button(form,text="…",command=browse);choose.grid(row=0,column=2)
    ttk.Label(form,text="PyTorch").grid(row=1,column=0,sticky="w",pady=8)
    combo=ttk.Combobox(form,textvariable=backend,values=BACKENDS,state="readonly");combo.grid(row=1,column=1,sticky="w",padx=8)
    ttk.Label(form,text="cu126 / cu130 — NVIDIA; CPU — без CUDA. Старые backend только для прежних релизов.").grid(row=2,column=0,columnspan=3,sticky="w")
    bar=ttk.Frame(window,padding=8);bar.pack(fill="x")
    logbox=tk.Text(window,height=16,wrap="word",state="disabled")
    logbox.pack(fill="both",expand=True,padx=12,pady=4)
    ttk.Label(window,textvariable=status,wraplength=730).pack(fill="x",padx=12,pady=8)
    def log(s): messages.put(("log",str(s)))
    def job(fn):
        nonlocal busy
        if busy:return
        try:
            path=Path(root_var.get()).expanduser().resolve()
            if not root_var.get().strip():raise ValueError("Укажите каталог")
        except Exception as exc:
            messagebox.showerror("CDDA AI",str(exc));return
        selected=backend.get()
        busy=True
        status.set("Выполняется…")
        def worker():
            try:
                # A cross-process lock prevents concurrent update/Studio use.
                import msvcrt
                path.mkdir(parents=True,exist_ok=True)
                with (path/".launcher.lock").open("a+b") as lock:
                    lock.seek(0)
                    if not lock.read(1):
                        lock.seek(0);lock.write(b"0");lock.flush()
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
                    try:fn(path,selected,log)
                    finally:
                        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
                messages.put(("done","Готово"))
            except Exception as exc:
                messages.put(("error",str(exc)))
        threading.Thread(target=worker,daemon=False).start()
    update=ttk.Button(bar,text="Установить / обновить",command=lambda:job(install));update.pack(side="left",padx=4)
    launch=ttk.Button(bar,text="Запустить Studio",command=lambda:job(lambda p,b,l:start_studio(p,l)));launch.pack(side="left",padx=4)
    folder=ttk.Button(bar,text="Открыть данные",command=lambda:os.startfile(str(Path(root_var.get())/"data")));folder.pack(side="left",padx=4)
    def show_licenses():
        base=Path(getattr(sys,"_MEIPASS",Path(__file__).resolve().parents[1]))
        files=[base/"NOTICE.md",base/"LICENSE",base/"WEIGHTS-LICENSE.md"]
        dialog=tk.Toplevel(window)
        dialog.title("Лицензии CDDA AI")
        dialog.geometry("800x560")
        panel=ttk.Frame(dialog,padding=10)
        panel.pack(fill="both",expand=True)
        text=tk.Text(panel,wrap="word")
        scroll=ttk.Scrollbar(panel,orient="vertical",command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right",fill="y")
        text.pack(side="left",fill="both",expand=True)
        for file in files:
            if file.is_file():
                text.insert("end",file.read_text(encoding="utf-8")+"\n\n")
        if not files[0].is_file():
            text.insert("end","Cataclysm-DDA-AI contributors\nAGPL-3.0-only\nhttps://github.com/Peromin23/Cataclysm-DDA-AI\n")
        text.configure(state="disabled")
    ttk.Button(bar,text="Лицензии",command=show_licenses).pack(side="right",padx=4)
    def tick():
        nonlocal busy
        while not messages.empty():
            kind,value=messages.get_nowait()
            if kind=="log":
                logbox.configure(state="normal");logbox.insert("end",value+"\n");logbox.see("end");logbox.configure(state="disabled")
            else:
                busy=False;status.set(value)
                if kind=="error":messagebox.showerror("CDDA AI",value)
        for w in (update,launch,choose,entry):
            w.configure(state="disabled" if busy else "normal")
        combo.configure(state="disabled" if busy else "readonly")
        window.after(100,tick)
    def close():
        if busy:messagebox.showinfo("CDDA AI","Сначала дождитесь операции или закройте Studio.")
        else:window.destroy()
    window.protocol("WM_DELETE_WINDOW",close)
    tick()
    if args.ui_check:
        window.after(200,window.destroy)
    window.mainloop()


if __name__=="__main__":
    main()
