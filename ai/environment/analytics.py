"""Read-only, bounded analytics over session history; never used by the policy."""
import json
import math
import statistics
from .history import _reader

SURVIVAL_HOURS=(1,6,12,24,48,72,168)
NEEDS=("health","hydration","nutrition","alertness")

def summarize(path,run_id,mode="session",count=100000):
    if mode not in ("session","steps","episodes") or type(count) is not int or count<1:
        raise ValueError("Invalid analytics range")
    with _reader(path) as db:
        run=db.execute("SELECT * FROM runs WHERE id=?",(run_id,)).fetchone()
        if run is None:
            raise ValueError("Unknown session")
        base=int(run["base_steps"])
        last=db.execute("SELECT steps,data FROM samples WHERE run_id=? ORDER BY id DESC LIMIT 1",(run_id,)).fetchone()
        end=int(last["steps"]) if last else base
        ep_end=db.execute("SELECT MAX(steps) FROM episodes WHERE run_id=?",(run_id,)).fetchone()[0]
        end=max(end,ep_end or base)
        has_events=db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='gameplay_events'").fetchone() is not None
        if has_events:
            ev_end=db.execute("SELECT MAX(steps) FROM gameplay_events WHERE run_id=?",(run_id,)).fetchone()[0]
            end=max(end,ev_end or base)
        start=max(base,end-count) if mode=="steps" else base
        ep_sql="SELECT * FROM episodes WHERE run_id=? AND steps>? AND steps<=?"
        ep_params=(run_id,start,end)
        if mode=="episodes":
            # Use identities of the last N completed episodes, not just a
            # global step interval (multiple games run concurrently).
            ep_sql="SELECT * FROM episodes WHERE run_id=? ORDER BY id DESC LIMIT ?"
            ep_params=(run_id,count)
        lengths=[]
        reasons={}
        eligible=0
        total=0
        behavior=dict(steps=0,no_time=0,idle_max=0,rewards={},actions={},covered=0)
        for row in db.execute(ep_sql,ep_params):
            total+=1
            diag=json.loads(row["diagnostic"] or "{}") if "diagnostic" in row.keys() else {}
            if "behavior" in diag:
                b=diag["behavior"]
                behavior["covered"]+=1
                behavior["steps"]+=sum(b.get("actions",{}).values())
                behavior["no_time"]+=b.get("no_time",0)
                behavior["idle_max"]=max(behavior["idle_max"],b.get("idle_max",0))
                for key in ("actions","rewards"):
                    for k,v in b.get(key,{}).items():behavior[key][k]=behavior[key].get(k,0)+v
            reason=row["reason"]
            cause=diag.get("cause") or reason
            label=reason+(": "+cause if cause!=reason else "")
            reasons[label]=reasons.get(label,0)+1
            if row["terminated"] and reason!="crash" and not reason.startswith("practice_"):
                lengths.append(float(row["seconds"]))
                eligible+=1
        life=dict(completed=total,terminal=eligible,mean=statistics.mean(lengths) if lengths else None,
                  median=statistics.median(lengths) if lengths else None,maximum=max(lengths,default=None),
                  minimum=min(lengths,default=None),thresholds={str(h):sum(s>=3600*h for s in lengths) for h in SURVIVAL_HOURS},
                  reasons=reasons)
        skills=[]
        milestones=[]
        events=[]
        if has_events:
            # Keep all SQL statements static; every external value is bound.
            if mode=="episodes":
                params=(run_id,count,run_id)
                skills_sql="""WITH selected AS (SELECT generation,episode,slot FROM episodes WHERE run_id=? ORDER BY id DESC LIMIT ?)
                    SELECT g.kind,COUNT(*) n,SUM(g.amount) amount,SUM(g.reward) reward,MIN(g.steps) first,MAX(g.steps) last
                    FROM gameplay_events g WHERE g.run_id=? AND EXISTS
                    (SELECT 1 FROM selected e WHERE e.generation=g.generation AND e.episode=g.episode AND e.slot=g.slot)
                    GROUP BY g.kind ORDER BY g.kind"""
                counts_sql="""WITH selected AS (SELECT generation,episode,slot FROM episodes WHERE run_id=? ORDER BY id DESC LIMIT ?)
                    SELECT kind,COUNT(*) n FROM (SELECT DISTINCT g.kind,g.generation,g.episode,g.slot
                    FROM gameplay_events g WHERE g.run_id=? AND EXISTS
                    (SELECT 1 FROM selected e WHERE e.generation=g.generation AND e.episode=g.episode AND e.slot=g.slot))
                    GROUP BY kind"""
                events_sql="""WITH selected AS (SELECT generation,episode,slot FROM episodes WHERE run_id=? ORDER BY id DESC LIMIT ?)
                    SELECT g.steps,g.slot,g.generation,g.episode,g.seconds,g.kind,g.amount,g.reward FROM gameplay_events g
                    WHERE g.run_id=? AND EXISTS
                    (SELECT 1 FROM selected e WHERE e.generation=g.generation AND e.episode=g.episode AND e.slot=g.slot)
                    AND (g.kind LIKE 'achievement.%' OR g.kind LIKE 'event.practical.%' OR g.kind LIKE 'event.theoretical.%'
                    OR g.kind LIKE 'gameplay.%' OR g.kind LIKE 'observed.recovery.%') ORDER BY g.id DESC LIMIT 100"""
            else:
                params=(run_id,start,end)
                skills_sql="""SELECT g.kind,COUNT(*) n,SUM(g.amount) amount,SUM(g.reward) reward,MIN(g.steps) first,MAX(g.steps) last
                    FROM gameplay_events g WHERE g.run_id=? AND g.steps>? AND g.steps<=? GROUP BY g.kind ORDER BY g.kind"""
                counts_sql="""SELECT kind,COUNT(*) n FROM (SELECT DISTINCT g.kind,g.generation,g.episode,g.slot
                    FROM gameplay_events g WHERE g.run_id=? AND g.steps>? AND g.steps<=?) GROUP BY kind"""
                events_sql="""SELECT g.steps,g.slot,g.generation,g.episode,g.seconds,g.kind,g.amount,g.reward
                    FROM gameplay_events g WHERE g.run_id=? AND g.steps>? AND g.steps<=?
                    AND (g.kind LIKE 'achievement.%' OR g.kind LIKE 'event.practical.%' OR g.kind LIKE 'event.theoretical.%'
                    OR g.kind LIKE 'gameplay.%' OR g.kind LIKE 'observed.recovery.%') ORDER BY g.id DESC LIMIT 100"""
            skills=[dict(row) for row in db.execute(skills_sql,params)]
            episode_counts={r["kind"]:r["n"] for r in db.execute(counts_sql,params)}
            for row in skills:
                row["episodes"]=episode_counts.get(row["kind"],0)
            milestones=[dict(r) for r in db.execute("SELECT kind,MIN(steps) steps FROM gameplay_events WHERE run_id=? AND (kind LIKE 'achievement.%' OR kind LIKE 'event.practical.%' OR kind LIKE 'event.theoretical.%' OR kind LIKE 'gameplay.%') GROUP BY kind ORDER BY steps",(run_id,))]
            events=[dict(r) for r in db.execute(events_sql,params)]
        # Cumulative counters at actual stored sample boundaries. For episode
        # scopes global action counters cannot be assigned to exact episodes.
        counters=None
        needs={k:dict(min=None,max=None,mean=None,count=0) for k in NEEDS}
        if mode!="episodes" and last:
            first=db.execute("SELECT steps,data FROM samples WHERE run_id=? AND steps<=? ORDER BY id DESC LIMIT 1",(run_id,start)).fetchone()
            if first is None:
                first=db.execute("SELECT steps,data FROM samples WHERE run_id=? ORDER BY id LIMIT 1",(run_id,)).fetchone()
            if first:
                a,b=json.loads(first["data"]),json.loads(last["data"])
                n=int(last["steps"])-int(first["steps"])
                def delta_map(key):
                    av,bv=a.get(key,{}),b.get(key,{})
                    return {k:float(bv.get(k,0))-float(av.get(k,0)) for k in set(av)|set(bv)}
                counters=dict(start=int(first["steps"]),end=int(last["steps"]),steps=n,
                    no_time=b.get("no_time_steps",0)-a.get("no_time_steps",0),
                    game_seconds=b.get("game_seconds",0)-a.get("game_seconds",0),
                    reward=b.get("totals",{}).get("total_reward",0)-a.get("totals",{}).get("total_reward",0),
                    rewards=delta_map("rewards"),actions=delta_map("actions"),
                    training=dict(b.get("training") or {},**b.get("gru",{})))
                counts=[v for v in counters["actions"].values() if v>0]
                s=sum(counts)
                counters["action_entropy"]=-sum(v/s*math.log(v/s) for v in counts) if s else None
        if mode=="episodes" and behavior["covered"]:
            counts=[v for v in behavior["actions"].values() if v>0]
            s=sum(counts)
            counters=dict(behavior,start=None,end=None,reward=sum(behavior["rewards"].values()),training={},
                          action_entropy=-sum(v/s*math.log(v/s) for v in counts) if s else None)
        # Stream samples without building an unbounded in-memory chart.
        # For episode mode match the recorded generation/episode identity.
        selected=None
        if mode=="episodes":
            selected={(str(r["generation"]),str(r["episode"]),r["slot"]) for r in db.execute(ep_sql,ep_params)}
        sums={k:0. for k in NEEDS}
        for sample in db.execute("SELECT data FROM samples WHERE run_id=? AND steps>=? AND steps<=?",(run_id,start,end)):
            for agent in json.loads(sample["data"]).get("needs",[]):
                if selected is not None and (str(agent.get("generation")),str(agent.get("episode")),agent.get("slot")) not in selected:
                    continue
                for k,v in agent.get("values",{}).items():
                    if k not in needs or not isinstance(v,(int,float)) or not math.isfinite(v):continue
                    r=needs[k]
                    r["min"]=v if r["min"] is None else min(r["min"],v)
                    r["max"]=v if r["max"] is None else max(r["max"],v)
                    r["count"]+=1
                    sums[k]+=v
        for k,r in needs.items():
            if r["count"]:r["mean"]=sums[k]/r["count"]
        return dict(run_id=run_id,mode=mode,start=start,end=end,base=base,life=life,skills=skills,
                    milestones=milestones,events=events,counters=counters,needs=needs,episode_behavior=behavior,telemetry_available=has_events)
