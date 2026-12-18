"""Persistent per-session statistics, separate from policy/checkpoints. SQLite only."""
import json
from pathlib import Path
import sqlite3
import time
import uuid
from contextlib import closing

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(
 id TEXT PRIMARY KEY, started REAL NOT NULL, ended REAL,
 policy TEXT NOT NULL, metadata TEXT NOT NULL, status TEXT NOT NULL,
 base_steps INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS samples(
 id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id),
 stamp REAL NOT NULL, steps INTEGER NOT NULL, data TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS samples_run ON samples(run_id,id);
CREATE TABLE IF NOT EXISTS episodes(
 id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id),
 steps INTEGER NOT NULL, slot INTEGER NOT NULL, generation TEXT NOT NULL,
 episode TEXT NOT NULL, length_steps INTEGER NOT NULL, seconds REAL NOT NULL,
 reward REAL NOT NULL, reason TEXT NOT NULL, terminated INTEGER NOT NULL,
 truncated INTEGER NOT NULL, diagnostic TEXT NOT NULL DEFAULT '{}');
CREATE INDEX IF NOT EXISTS episodes_run ON episodes(run_id,id);
CREATE TABLE IF NOT EXISTS events(
 id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id),
 stamp REAL NOT NULL, steps INTEGER NOT NULL, kind TEXT NOT NULL, data TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS events_run ON events(run_id,id);
CREATE TABLE IF NOT EXISTS gameplay_events(
 id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id),
 steps INTEGER NOT NULL, slot INTEGER NOT NULL, generation TEXT NOT NULL,
 episode TEXT NOT NULL, seconds REAL NOT NULL, kind TEXT NOT NULL,
 amount REAL NOT NULL, reward REAL NOT NULL);
CREATE INDEX IF NOT EXISTS gameplay_range ON gameplay_events(run_id,steps);
CREATE INDEX IF NOT EXISTS gameplay_episode ON gameplay_events(run_id,generation,episode,slot);
CREATE INDEX IF NOT EXISTS episodes_steps ON episodes(run_id,steps);
"""

def encode(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,default=str,sort_keys=True)

class RunHistory:
    def __init__(self,path,policy,metadata,base_steps):
        path=Path(path).expanduser().resolve()
        path.parent.mkdir(parents=True,exist_ok=True)
        self.id=uuid.uuid4().hex
        self.gameplay_pending=[]
        self.db=sqlite3.connect(path,timeout=1)
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.executescript(SCHEMA)
            with self.db:
                # Additive migration preserves existing training history.
                if "diagnostic" not in {row[1] for row in self.db.execute("PRAGMA table_info(episodes)")}:
                    self.db.execute("ALTER TABLE episodes ADD COLUMN diagnostic TEXT NOT NULL DEFAULT '{}'")
                self.db.execute("INSERT INTO runs VALUES(?,?,NULL,?,?,?,?)",
                                (self.id,time.time(),policy,encode(metadata),"running",base_steps))
        except BaseException:
            self.db.close()
            raise

    def gameplay(self, steps, slot, generation, episode, seconds, events):
        for event in events:
            self.gameplay_pending.append((self.id,steps,slot,str(generation),str(episode),
                float(seconds),str(event["type"]),float(event.get("amount",1)),float(event.get("reward",0))))
        if len(self.gameplay_pending)>=256:
            with self.db:
                self._flush_gameplay()

    def _flush_gameplay(self):
        if self.gameplay_pending:
            self.db.executemany("INSERT INTO gameplay_events(run_id,steps,slot,generation,episode,seconds,kind,amount,reward) VALUES(?,?,?,?,?,?,?,?,?)",self.gameplay_pending)
            self.gameplay_pending.clear()

    def sample(self,steps,data):
        with self.db:
            self._flush_gameplay()
            self.db.execute("INSERT INTO samples(run_id,stamp,steps,data) VALUES(?,?,?,?)",
                            (self.id,time.time(),steps,encode(data)))

    def episode(self,steps,e,terminated,truncated):
        with self.db:
            self._flush_gameplay()
            self.db.execute("""INSERT INTO episodes(run_id,steps,slot,generation,episode,length_steps,
                 seconds,reward,reason,terminated,truncated,diagnostic) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                 (self.id,steps,e["slot"],str(e["generation"]),str(e["episode"]),e["steps"],
                  e["seconds"],e["reward"],str(e["reason"]),int(terminated),int(truncated),
                  encode(dict(e.get("diagnostic", {}), cause=e.get("cause", e.get("diagnostic", {}).get("cause", "unknown") if e["reason"] in ("death","crash") else e["reason"]),
                              last_action=e.get("last_action")))))

    def event(self,steps,kind,data):
        with self.db:
            self.db.execute("INSERT INTO events(run_id,stamp,steps,kind,data) VALUES(?,?,?,?,?)",
                            (self.id,time.time(),steps,kind,encode(data)))

    def close(self,status="stopped"):
        try:
            with self.db:
                self._flush_gameplay()
                self.db.execute("UPDATE runs SET ended=?,status=? WHERE id=?",(time.time(),status,self.id))
        finally:
            self.db.close()


class SessionHistory:
    """Own journal lifecycle and sampling; no policy or game dependencies."""

    def __init__(self, notify, factory=RunHistory, clock=time.monotonic):
        self.notify = notify
        self.factory = factory
        self.clock = clock
        self.log = None
        self.reset()

    def reset(self):
        if self.log is not None:
            raise RuntimeError("Close active history before resetting")
        self.error = ""
        self.sample_at = 0.
        self.last_steps = -1
        self.resources = {}
        self.ram = None
        self.memory = []

    def open(self, path, policy, metadata, base_steps):
        if self.log is not None:
            raise RuntimeError("History already open")
        self.log = self.factory(path, policy, metadata, base_steps)

    def fail(self, exc):
        self.error = str(exc)
        self.notify("История SQLite отключена: " + self.error)
        history, self.log = self.log, None
        if history is not None:
            try:
                history.close("logging_error")
            except Exception:
                pass

    def call(self, name, *args):
        if self.log is not None:
            try:
                getattr(self.log, name)(*args)
            except Exception as exc:
                self.fail(exc)

    def sample(self, steps, build, *, force=False, resources=None, ram=None, memory=None):
        """Evaluate the supplied snapshot builder only when a sample is due."""
        if self.log is None:
            return
        if resources is not None:
            self.resources = resources
        if ram is not None:
            self.ram = ram
        if memory is not None:
            self.memory = memory
        now = self.clock()
        if not force and (now-self.sample_at < 5 or steps == self.last_steps):
            return
        try:
            rate = ((steps-self.last_steps)/(now-self.sample_at)
                    if self.last_steps >= 0 and steps > self.last_steps and now > self.sample_at
                    else None)
            data = build(now, rate, self.resources, self.ram, self.memory)
            self.call("sample", steps, data)
            self.sample_at = now
            self.last_steps = steps
        except Exception as exc:
            self.fail(exc)

    def close(self, status="stopped"):
        history, self.log = self.log, None
        if history is not None:
            try:
                history.close(status)
            except Exception as exc:
                self.fail(exc)


def _reader(path):
    # Read-only: do not create a new DB or change settings from the UI thread.
    db=sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro",uri=True,timeout=1)
    db.row_factory=sqlite3.Row
    return closing(db)

def list_runs(path,limit=200):
    if not Path(path).is_file():
        return []
    with _reader(path) as db:
        rows=db.execute("""SELECT r.*, (SELECT data FROM samples WHERE run_id=r.id ORDER BY id DESC LIMIT 1) AS latest,
            COALESCE((SELECT steps FROM samples WHERE run_id=r.id ORDER BY id DESC LIMIT 1),r.base_steps) AS latest_steps,
            (SELECT COUNT(*) FROM episodes WHERE run_id=r.id) AS completed,
            (SELECT AVG(seconds) FROM episodes WHERE run_id=r.id AND terminated=1 AND reason!='crash' AND reason NOT GLOB 'practice_*') AS mean_life,
            (SELECT COUNT(*) FROM episodes WHERE run_id=r.id AND reason='crash') AS crashes
            FROM runs r ORDER BY started DESC LIMIT ?""",(limit,)).fetchall()
        return [dict(dict(r),metadata=json.loads(r["metadata"]),latest=json.loads(r["latest"] or "{}")) for r in rows]

def read_run(path,run_id,limit=500):
    with _reader(path) as db:
        r=db.execute("SELECT * FROM runs WHERE id=?",(run_id,)).fetchone()
        if r is None:
            raise ValueError("Unknown run")
        queries = {
            "samples": "SELECT * FROM samples WHERE run_id=? ORDER BY id DESC LIMIT ?",
            "episodes": "SELECT * FROM episodes WHERE run_id=? ORDER BY id DESC LIMIT ?",
            "events": "SELECT * FROM events WHERE run_id=? ORDER BY id DESC LIMIT ?",
        }
        def tail(table,decode=False):
            rows=[dict(x) for x in db.execute(queries[table],(run_id,limit))]
            rows.reverse()
            if decode:
                for x in rows:
                    x["data"]=json.loads(x["data"])
            return rows
        episodes = tail("episodes")
        for episode in episodes:
            episode["diagnostic"] = json.loads(episode.get("diagnostic") or "{}")
            episode["cause"] = episode["diagnostic"].get("cause", "unknown" if episode["reason"] in ("death","crash") else episode["reason"])
            episode["last_action"] = episode["diagnostic"].get("last_action")
        # Rolling average of the last 20 observed terminal non-crash lives.
        curve=[dict(x) for x in db.execute("""SELECT steps,mean_seconds FROM (
              SELECT id,steps,AVG(seconds) OVER (ORDER BY id ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) mean_seconds
              FROM episodes WHERE run_id=? AND terminated=1 AND reason!='crash' AND reason NOT GLOB 'practice_*')
              ORDER BY id DESC LIMIT ?""",(run_id,limit))]
        curve.reverse()
        reasons=[dict(x) for x in db.execute("SELECT reason,COUNT(*) count FROM episodes WHERE run_id=? GROUP BY reason",(run_id,))]
        first=db.execute("SELECT data FROM samples WHERE run_id=? ORDER BY id LIMIT 1",(run_id,)).fetchone()
        return dict(run=dict(dict(r),metadata=json.loads(r["metadata"])),baseline=json.loads(first[0]) if first else {},samples=tail("samples",True),
                    episodes=episodes,events=tail("events",True),survival=curve,reasons=reasons)
