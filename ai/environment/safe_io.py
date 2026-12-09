"""Filesystem and bounded NumPy input helpers. No executable deserialization."""
import atexit
import json
import math
import os
from pathlib import Path
import stat
import tempfile
import zipfile

import numpy as np


def linked(path):
    """Reject symlinks and Windows reparse points, including older Python."""
    st=Path(path).lstat()
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st,"st_file_attributes",0)&0x400)


def require_plain(path):
    path=Path(path).absolute()
    for part in reversed((path,*path.parents)):
        if linked(part):
            raise ValueError(f"Linked/reparse path is not allowed: {part}")
    return path


def read_json(path,limit=2*1024**2):
    path=require_plain(path)
    with path.open("rb") as stream:
        raw=stream.read(limit+1)
    if len(raw)>limit:
        raise ValueError("JSON file exceeds limit")
    def invalid(value):
        raise ValueError("Nonfinite JSON number")
    def finite(value):
        x=float(value)
        if not math.isfinite(x):invalid(value)
        return x
    def pairs(items):
        result={}
        for k,v in items:
            if k in result:raise ValueError("Duplicate JSON key")
            result[k]=v
        return result
    return json.loads(raw,parse_constant=invalid,parse_float=finite,object_pairs_hook=pairs)


def atomic_json(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    require_plain(path.parent)
    if path.exists() or path.is_symlink():
        require_plain(path)
    fd,tmp=tempfile.mkstemp(prefix=".json-",suffix=".tmp",dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as stream:
            json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False,default=str)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)


class DataRootLease:
    """Exclusive cooperative OS lock; releases automatically on process exit.
    Never unlink the lock file: another process may hold its inode/handle."""
    def __init__(self,root):
        root=Path(root).absolute()
        root.mkdir(parents=True,exist_ok=True)
        require_plain(root)
        path=root/".studio.lock"
        if path.exists() or path.is_symlink():
            require_plain(path)
        self.stream=path.open("a+b")
        try:
            self.stream.seek(0,os.SEEK_END)
            if self.stream.tell()==0:
                self.stream.write(b"0");self.stream.flush()
            self.stream.seek(0)
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close()
            raise RuntimeError(f"Data directory is already in use: {root}") from exc
        atexit.register(self.close)

    def close(self):
        if not self.stream.closed:
            self.stream.close()


def load_npz(path,rules,max_bytes):
    """Validate every NPY header BEFORE allocation, then read bounded arrays.
    rules maps member names to functions (shape,dtype)->bool."""
    path=require_plain(path)
    with zipfile.ZipFile(path) as z:
        entries=z.infolist()
        names=[e.filename for e in entries]
        if len(names)!=len(rules) or set(names)!={k+".npy" for k in rules}:
            raise ValueError("Unexpected/duplicate NPZ members")
        if sum(e.file_size for e in entries)>max_bytes:
            raise ValueError("NPZ exceeds uncompressed limit")
        result={}
        for entry in entries:
            key=entry.filename[:-4]
            with z.open(entry) as stream:
                version=np.lib.format.read_magic(stream)
                if version==(1,0):
                    shape,order,dtype=np.lib.format.read_array_header_1_0(stream,max_header_size=10000)
                elif version==(2,0):
                    shape,order,dtype=np.lib.format.read_array_header_2_0(stream,max_header_size=10000)
                else:
                    raise ValueError("Unsupported NPY version")
                if dtype.hasobject or not rules[key](shape,dtype):
                    raise ValueError("Invalid NPY shape/dtype: "+key)
                size=math.prod(shape)*dtype.itemsize
                if size>max_bytes or stream.tell()+size!=entry.file_size:
                    raise ValueError("Invalid NPY declared size: "+key)
                array=np.empty(shape,dtype=dtype,order="F" if order else "C")
                view=memoryview(array.ravel(order="F" if order else "C")).cast("B")
                offset=0
                while offset<size:
                    n=stream.readinto(view[offset:min(size,offset+1024**2)])
                    if not n:raise ValueError("Incomplete NPY array")
                    offset+=n
                if stream.read(1):raise ValueError("Unexpected NPY suffix")
                result[key]=array
        return result
