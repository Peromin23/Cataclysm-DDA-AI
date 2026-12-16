"""Run real CDDA integration trials and save reproducible, frame-free reports."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ai"))
from environment import InstanceManager, VectorError
from environment.instance_manager import InstanceLost, load_config

from environment.frame_buffer import OBSERVATION_SHAPES, observation_shape
SHAPE = (10, 3, 480, 640)
PROFILES = ("smoke", "performance", "scaling", "stress", "recovery", "deterministic", "model")


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")


def digest(frame):
    return hashlib.sha256(np.ascontiguousarray(frame)).hexdigest()


def initial_check(obs, info):
    require(obs.shape in OBSERVATION_SHAPES and obs.dtype == np.uint8, "Observation shape/dtype")
    require(info["step_id"] == 0 and info["input_source"] == "initial", "Initial identity")
    require(all(np.array_equal(obs[0], frame) for frame in obs[1:]), "Initial FIFO replication")
    require(bool(info.get("capture_profile_id")), "Capture profile missing")
    require(bool(info.get("reward_version")), "Reward version missing")


def transition_check(old, new, prev, info, reward):
    require(new.shape == old.shape and new.shape in OBSERVATION_SHAPES and new.dtype == np.uint8, "Observation shape/dtype")
    require(np.array_equal(old[1:], new[:-1]), "FIFO chronology")
    for key in ("generation_id", "episode_id", "instance_id", "capture_profile_id"):
        require(info[key] == prev[key], "Transition identity changed: " + key)
    require(info["step_id"] == prev["step_id"] + 1 and info["input_source"] == "ai", "Step sequence")
    require(math.isfinite(float(reward)), "Nonfinite reward")
    require(math.isfinite(info["game_elapsed_seconds"]) and info["game_elapsed_seconds"] >= 0, "Invalid game time")
    breakdown = info["reward_breakdown"]
    require(set(breakdown) == {"state", "change", "event", "survival"}, "Reward breakdown categories")
    require(math.isclose(float(reward), sum(breakdown.values()), rel_tol=1e-6, abs_tol=1e-5), "Reward breakdown sum")


def stats(values):
    if not values:
        return None
    a = np.asarray(values, dtype=float)
    return dict(mean=float(a.mean()), median=float(np.median(a)), p95=float(np.percentile(a, 95)),
                p99=float(np.percentile(a, 99)), maximum=float(a.max()))


def hardware():
    result = dict(platform=platform.platform(), python=sys.version, numpy=np.__version__,
                  cpu=platform.processor(), logical_cpus=os.cpu_count())
    try:
        import psutil
        import zmq
        result.update(ram_bytes=psutil.virtual_memory().total, psutil=psutil.__version__, pyzmq=zmq.__version__)
    except ImportError:
        pass
    try:
        result["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=5).strip()
        result["git_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True, timeout=5).strip())
    except (OSError, subprocess.SubprocessError):
        result["git_commit"] = None
    return result


def gpu_sample():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                                       "--format=csv,noheader,nounits"], text=True, timeout=3,
                                      stderr=subprocess.DEVNULL)
        return [{"index": int(p[0]), "name": p[1].strip(), "used_mib": float(p[2]), "total_mib": float(p[3]),
                 "util_percent": float(p[4])} for p in csv.reader(out.splitlines())]
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def csv_writer(path, fields):
    f = path.open("w", encoding="utf-8", newline="")
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    return f, w


def idle_check(env, i):
    a = env.call_at(i, "status")
    time.sleep(.2)
    b = env.call_at(i, "status")
    require((a["episode_id"], a["next_step_id"]) == (b["episode_id"], b["next_step_id"]), "Idle identity advanced")
    env.call_at(i, "pause")
    try:
        require(env.call_at(i, "status")["mode"] == "paused", "Pause not acknowledged")
    finally:
        env.call_at(i, "resume")


def visibility_check(env, i):
    a = env.call_at(i, "status")
    if not a.get("window_control"):
        return "not available"
    visible = a["window_visible"]
    env.call_at(i, "hide_window" if visible else "show_window")
    try:
        b = env.call_at(i, "status")
        require(b["window_visible"] is not visible, "Window did not change")
        require((a["episode_id"], a["next_step_id"]) == (b["episode_id"], b["next_step_id"]), "Window change reset episode")
        frame = env.call_at(i, "render")
        require(frame is not None and frame.shape == (env.observation_space.shape[-2],env.observation_space.shape[-1],3), "Frame unavailable after visibility change")
    finally:
        env.call_at(i, "show_window" if visible else "hide_window")
    return "passed"


def trial(args, cfg, directory, label, reference=None, stop=None):
    directory.mkdir()
    dump(directory / "configuration.json", cfg)
    for k in ("character_profile", "reward_config"):
        shutil.copyfile(cfg[k], directory / (k + ".json"))
    fields = ["batch", "slot", "generation_id", "episode_id", "step_id", "action", "reward",
              "terminated", "truncated", "game_seconds", "batch_ms", "model_ms", "engine_ms", "ui_ms", "capture_ms",
              "client_ms", "fifo_ms", "value", "log_prob", "frame_sha256"]
    epfields = ["slot", "generation_id", "episode_id", "steps", "reward", "game_seconds", "reason"]
    f, rows = csv_writer(directory / "performance.csv", fields)
    ef, episodes = csv_writer(directory / "episodes.csv", epfields)
    summary = dict(label=label, instances=cfg["instance_count"], frame_source=cfg["frame_source"], observation_height=cfg.get("observation_height",480),
                   offscreen=cfg["offscreen"], status="failed", checks={}, steps=0, episodes=0, resets=0)
    timings, inference, startup, resets = [], [], [], []
    engine, ui, capture, client, fifo = [], [], [], [], []
    fingerprints = []
    per_slot = []
    resource_points = []
    errors = directory / "errors.jsonl"
    samples = directory / "resources.jsonl"
    start = None
    def save_preview(frame, index):
        if getattr(args, "preview_frames", False):
            from PIL import Image
            Image.fromarray(np.ascontiguousarray(frame.transpose(1,2,0))).save(directory / f"preview-{index:03d}.png")
    try:
        t = time.perf_counter()
        with InstanceManager(cfg) as manager:
            env = manager.vector_env
            batch, infos = env.reset()
            startup.append((time.perf_counter()-t)*1000)
            n = env.num_envs
            require(batch.shape == (n,)+observation_shape(cfg.get('observation_height',480)), "Vector observation shape")
            require(len({i["generation_id"] for i in infos}) == n, "Duplicate generation")
            require(len({i["instance_id"] for i in infos}) == n, "Duplicate instance")
            for i, (o, info) in enumerate(zip(batch, infos)):
                initial_check(o, info)
                if args.profile == "deterministic":
                    fingerprints.append(("initial", i, digest(o[-1]), info.get("seed")))
            summary["checks"]["initial_fifo_isolation"] = "passed"
            save_preview(batch[0,-1],0)
            model = None
            if args.model:
                from environment.model_adapter import ModelAdapter
                model = ModelAdapter(args.model, env.action_space.n, args.device, args.checkpoint, args.action_seed)
                summary["model_device"] = str(model.device)
                summary["torch_version"] = model.torch.__version__
                summary["model_parameters"] = sum(p.numel() for p in model.model.parameters())
                def weight_digest():
                    h = hashlib.sha256()
                    for name, tensor in model.model.state_dict().items():
                        h.update(name.encode("utf-8"))
                        h.update(tensor.detach().cpu().contiguous().reshape(-1).view(model.torch.uint8).numpy().tobytes())
                    return h.hexdigest()
                initial_weights = weight_digest()
                summary["initial_weights_sha256"] = initial_weights
                require(not model.model.training, "Model must be in eval mode")
            if args.profile in ("smoke", "recovery"):
                idle_check(env, 0)
                summary["checks"]["idle_identity_pause"] = "passed"
                require(env.call_at(0, "verify_disconnect"), "Disconnect test")
                summary["checks"]["disconnect_reconnect"] = "passed"
                summary["checks"]["visibility"] = visibility_check(env, 0)
                old_id = infos[0]["episode_id"]
                peer_status = [env.call_at(i, "status") for i in range(1, n)]
                batch[0], infos[0] = env.reset_at(0)
                initial_check(batch[0], infos[0])
                require(infos[0]["episode_id"] != old_id, "Reset did not change episode")
                summary["checks"]["explicit_reset"] = "passed"
                for i, before in enumerate(peer_status, 1):
                    after = env.call_at(i, "status")
                    require(after["connected"] and after["mode"] == before["mode"] and
                            (after["episode_id"], after["next_step_id"]) ==
                            (before["episode_id"], before["next_step_id"]),
                            "Healthy peer changed or lost lease during reset")
                if peer_status:
                    summary["checks"]["peer_lease_during_reset"] = "passed"
            if args.profile == "recovery":
                # Only a child created/owned by this manager, while idle.
                previous = [i["generation_id"] for i in infos]
                peer_status = [env.call_at(i, "status") for i in range(1, n)]
                with manager._lock:
                    manager.slots[0].process.kill()
                    manager.slots[0].process.wait(timeout=10)
                try:
                    env.step([0] * n)
                except VectorError as exc:
                    require(set(exc.errors)=={0} and set(exc.results)==set(range(1,n)),
                            "Crash must return exactly the confirmed healthy peer transitions")
                    loss=exc.errors[0]
                    require(isinstance(loss,InstanceLost) and loss.generation_id==previous[0]
                            and loss.exit_code is not None and loss.exit_code!=0,
                            "Crash must identify the lost process, without a fabricated transition")
                    peer_rows=dict(exc.results)
                    for i,(obs,reward,terminated,truncated,info) in peer_rows.items():
                        transition_check(batch[i],obs,infos[i],info,reward)
                        require(not (terminated and truncated) and not info.get("synthetic_terminal"),
                                "Invalid healthy peer transition")
                        batch[i],infos[i]=obs,dict(info,previous_action=0)
                    summary["checks"]["partial_batch_no_fake_transition"]="passed"
                else:
                    raise AssertionError("Process loss not detected")
                batch[0], infos[0] = manager.recover_at(0)
                initial_check(batch[0], infos[0])
                require(infos[0]["generation_id"] != previous[0], "Generation not changed")
                require(all(s.generation_id == previous[i] for i,s in enumerate(manager.slots) if i), "Healthy slot replaced")
                summary["checks"]["owned_process_recovery"] = "passed"
                for i, before in enumerate(peer_status, 1):
                    after = env.call_at(i, "status")
                    require(after["connected"] and after["mode"] == before["mode"] and
                            (after["episode_id"], after["next_step_id"]) ==
                            (before["episode_id"], before["next_step_id"]+1),
                            "Healthy peer must advance exactly once and keep its lease during recovery")
                    if peer_rows[i][2] or peer_rows[i][3]:
                        batch[i],infos[i]=env.reset_at(i)
                        initial_check(batch[i],infos[i])
                if peer_status:
                    summary["checks"]["peer_lease_during_recovery"] = "passed"
            rng = [np.random.default_rng(args.action_seed + i) for i in range(n)]
            scripted = None
            if getattr(args, "scripted", False):
                manifest = json.loads((ROOT / "ai/config/actions.json").read_text(encoding="utf-8"))
                ids = {action["name"]: action["id"] for action in manifest["actions"]}
                names = [".", ".", "i", "ESCAPE", "UP", "ESCAPE", "DOWN", "ESCAPE", ".", "."]
                scripted = [ids[name] for name in names]
                summary["scripted_actions"] = names
            accum = [dict(steps=0, reward=0., game_seconds=0.) for _ in range(n)]
            per_slot = [0]*n
            start = time.perf_counter()
            last_sample = -1e9
            iteration = 0
            while (not args.steps or iteration < args.steps) and (not args.duration or time.perf_counter()-start < args.duration):
                if stop and stop.exists():
                    summary["status"] = "stopped"
                    break
                t = time.perf_counter()
                if model:
                    actions, values, log_probs = model.select(batch, infos)
                    model_ms = (time.perf_counter()-t)*1000
                    inference.append(model_ms)
                else:
                    actions = ([scripted[iteration % len(scripted)]] * n if scripted
                               else [int(g.integers(env.action_space.n)) for g in rng])
                    values = log_probs = [None]*n
                    model_ms = 0.
                t = time.perf_counter()
                new, reward, terminated, truncated, nxt = env.step(actions)
                batch_ms = (time.perf_counter()-t)*1000
                timings.append(batch_ms)
                if iteration in (2,4):
                    save_preview(new[0,-1],iteration+1)
                for i in range(n):
                    transition_check(batch[i], new[i], infos[i], nxt[i], reward[i])
                    require(not (terminated[i] and truncated[i]), "Conflicting terminal flags")
                    info = nxt[i]
                    info["previous_action"]=int(actions[i])
                    metrics = info.get("timing", {})
                    frame_hash = digest(new[i,-1]) if args.profile == "deterministic" else ""
                    if args.profile == "deterministic":
                        fingerprints.append((i, int(actions[i]), frame_hash, float(reward[i]),
                                             float(info["game_elapsed_seconds"]), bool(terminated[i]), bool(truncated[i])))
                    for dest, key in ((engine, "engine_ms"), (ui, "ui_ms"), (capture, "capture_ms"),
                                      (client, "client_ms"), (fifo, "fifo_ms")):
                        if key in metrics:
                            dest.append(float(metrics[key]))
                    rows.writerow(dict(batch=iteration, slot=i, **{k: info[k] for k in ("generation_id","episode_id","step_id")},
                                       action=int(actions[i]), reward=float(reward[i]), terminated=bool(terminated[i]),
                                       truncated=bool(truncated[i]), game_seconds=info["game_elapsed_seconds"],
                                       batch_ms=batch_ms, model_ms=model_ms, value=None if values[i] is None else float(values[i]),
                                       log_prob=None if log_probs[i] is None else float(log_probs[i]),
                                       frame_sha256=frame_hash, **{k:metrics[k] for k in ("engine_ms","ui_ms","capture_ms","client_ms","fifo_ms") if k in metrics}))
                    if (args.profile in ("smoke", "recovery") and
                        not terminated[i] and not truncated[i] and
                        "duplicate_step" not in summary["checks"]):
                        require(env.call_at(i, "verify_last_step"), "Duplicate step")
                        summary["checks"]["duplicate_step"] = "passed"
                    a = accum[i]
                    a["steps"] += 1
                    a["reward"] += float(reward[i])
                    a["game_seconds"] += info["game_elapsed_seconds"]
                    summary["steps"] += 1
                    per_slot[i] += 1
                    if terminated[i] or truncated[i]:
                        episodes.writerow(dict(slot=i, generation_id=info["generation_id"], episode_id=info["episode_id"],
                                               **a, reason=info.get("reason")))
                        summary["episodes"] += 1
                        t = time.perf_counter()
                        new[i], nxt[i] = env.reset_at(i)
                        resets.append((time.perf_counter()-t)*1000)
                        initial_check(new[i], nxt[i])
                        if args.profile == "deterministic":
                            fingerprints.append(("reset", i, digest(new[i,-1]), nxt[i].get("seed")))
                        require(nxt[i]["episode_id"] != info["episode_id"], "Terminal reset identity")
                        accum[i] = dict(steps=0,reward=0.,game_seconds=0.)
                        summary["resets"] += 1
                batch, infos = new, nxt
                iteration += 1
                elapsed = time.perf_counter()-start
                if elapsed-last_sample >= 2:
                    telemetry = manager.snapshot()
                    gpu = gpu_sample()
                    rss = [r.get("rss_bytes") for r in telemetry]
                    cpu = [r.get("cpu_percent") for r in telemetry]
                    resource_points.append(dict(seconds=elapsed, steps=summary["steps"],
                        rss_mib=sum(rss)/1048576 if all(v is not None for v in rss) else None,
                        cpu_percent=sum(cpu) if all(v is not None for v in cpu) else None,
                        gpu_mib=sum(g["used_mib"] for g in gpu) if gpu else None,
                        gpu_percent=max(g["util_percent"] for g in gpu) if gpu else None))
                    with samples.open("a", encoding="utf-8") as sf:
                        sf.write(json.dumps(dict(seconds=elapsed, steps=summary["steps"], slots=telemetry, gpu=gpu), default=str)+"\n")
                    f.flush()
                    ef.flush()
                    last_sample = elapsed
                    print(label, "steps", summary["steps"], "rate", round(summary["steps"]/max(.001,elapsed),2), flush=True)
            if args.profile in ("smoke", "recovery") and "duplicate_step" not in summary["checks"]:
                summary["checks"]["duplicate_step"] = "not exercised"
            if model:
                summary["final_weights_sha256"] = weight_digest()
                require(initial_weights == summary["final_weights_sha256"], "Model weights changed during inference")
                require(not model.model.training, "Model switched to training mode")
                summary["checks"]["model_weights_unchanged"] = "passed"
                summary["checks"]["batched_model_inference"] = "passed" if inference and summary["steps"] else "not exercised"
            summary["checks"]["fifo_reward_step_sequence"] = "passed" if summary["steps"] else "not exercised"
            summary["checks"]["natural_death_or_truncation"] = "observed" if summary["episodes"] else "not exercised"
            if reference is not None:
                mismatch = sum(a != b for a,b in zip(reference,fingerprints)) + abs(len(reference)-len(fingerprints))
                summary["checks"]["deterministic_exact_match"] = "passed" if mismatch == 0 else "failed"
                summary["fingerprint_mismatches"] = mismatch
                require(mismatch == 0, "Deterministic replay differs")
            if summary["status"] != "stopped":
                summary["status"] = "passed"
            summary["measured_seconds"] = time.perf_counter()-start
    except Exception as exc:
        record = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        if isinstance(exc, VectorError):
            record["slot_errors"] = {str(i): dict(type=type(e).__name__, message=str(e),
                traceback="".join(traceback.format_exception(type(e), e, e.__traceback__)))
                for i,e in exc.errors.items()}
            record["successful_slots"] = list(exc.results)
        with errors.open("a", encoding="utf-8") as err:
            err.write(json.dumps(record)+"\n")
        print(label, "FAILED:", exc, flush=True)
        for i, error in record.get("slot_errors", {}).items():
            print("SLOT", i, error["type"], error["message"], flush=True)
            print(error["traceback"], flush=True)
    finally:
        f.close()
        ef.close()
    summary["measured_seconds"] = summary.get("measured_seconds", 0 if start is None else time.perf_counter()-start)
    summary["steps_per_sec"] = summary["steps"]/max(.001, summary["measured_seconds"])
    summary["per_slot_steps"] = per_slot
    summary["per_slot_steps_per_sec"] = [s/max(.001, summary["measured_seconds"]) for s in per_slot]
    summary["resources"] = resource_points
    summary["resource_peaks"] = {key: max((p[key] for p in resource_points if p[key] is not None), default=None)
                                for key in ("rss_mib", "cpu_percent", "gpu_mib", "gpu_percent")}
    # An observed trend, not proof of a memory leak or its absence.
    rss_points = [(p["seconds"],p["rss_mib"]) for p in resource_points if p["rss_mib"] is not None]
    summary["rss_slope_mib_per_min"] = (float(np.polyfit(*zip(*rss_points),1)[0])*60
                                       if len(rss_points) >= 3 else None)
    summary["batch_ms"] = stats(timings)
    summary["inference_ms"] = stats(inference)
    summary["startup_ms"] = stats(startup)
    summary["reset_ms"] = stats(resets)
    for name, data in (("engine_ms", engine),("ui_ms",ui),("capture_ms",capture),("client_ms",client),("fifo_ms",fifo)):
        summary[name] = stats(data)
    dump(directory / "summary.json", summary)
    return summary, fingerprints


def report(path, summaries):
    # Self-contained HTML: no external scripts, no saved pixels.
    data = json.dumps(summaries, ensure_ascii=False).replace("<", "\\u003c")
    html_text = """<!doctype html><meta charset="utf-8"><title>CDDA AI Benchmark</title>
<style>body{font:15px system-ui;margin:32px;max-width:1100px;color:#24313b}table{border-collapse:collapse;width:100%}td,th{padding:9px;border-bottom:1px solid #ccc;text-align:left}canvas{width:100%;height:220px}pre{white-space:pre-wrap}select{padding:6px}</style>
<h1>CDDA AI Benchmark</h1><p>Actual completed transitions; rates include validation, reporting, inference and episode resets.</p>
<table id="table"><thead><tr><th>Trial</th><th>Status</th><th>Steps</th><th>Steps/s</th><th>P95 batch ms</th></tr></thead><tbody></tbody></table>
<h2>Throughput</h2><canvas id="chart" width="1000" height="230"></canvas>
<h2>Details</h2><select id="trial"></select>
<select id="metric"><option value="rate">Steps/s (interval)</option><option value="rss_mib">Game RSS MiB</option><option value="cpu_percent">Game CPU % (sum)</option><option value="gpu_mib">Global GPU MiB</option><option value="gpu_percent">Global GPU utilization %</option></select>
<canvas id="timeline" width="1000" height="230"></canvas><pre id="details"></pre>
<script>const data=DATA;const tbody=document.querySelector('tbody'),sel=document.querySelector('select');
data.forEach((s,i)=>{let r=tbody.insertRow();[s.label,s.status,s.steps,s.steps_per_sec.toFixed(2),s.batch_ms?.p95.toFixed(2)??'—'].forEach(v=>r.insertCell().textContent=v);sel.add(new Option(s.label,i));});
const metric=document.querySelector('#metric');
const show=()=>{const s=data[+sel.value];document.querySelector('pre').textContent=JSON.stringify({...s,resources:undefined},null,2);
const c=document.querySelector('#timeline'),ctx=c.getContext('2d');ctx.clearRect(0,0,c.width,c.height);
const p=s.resources.map((r,i)=>[r.seconds,metric.value==='rate'?(i?(r.steps-s.resources[i-1].steps)/Math.max(.001,r.seconds-s.resources[i-1].seconds):r.steps/Math.max(.001,r.seconds)):r[metric.value]]).filter(r=>r[1]!==null);
if(!p.length){ctx.fillText('No data',30,30);return}
let maxX=Math.max(1,...p.map(r=>r[0])),maxY=Math.max(1,...p.map(r=>r[1]));ctx.strokeStyle='#24736d';ctx.beginPath();
p.forEach((r,i)=>{const a=40+r[0]/maxX*920,b=190-r[1]/maxY*160;i?ctx.lineTo(a,b):ctx.moveTo(a,b)});ctx.stroke();ctx.fillText(maxY.toFixed(1),5,30);ctx.fillText(maxX.toFixed(1)+' s',920,215);
};sel.onchange=show;metric.onchange=show;show();
const c=document.querySelector('canvas'),x=c.getContext('2d'),m=Math.max(1,...data.map(s=>s.steps_per_sec));data.forEach((s,i)=>{const w=900/Math.max(1,data.length),h=s.steps_per_sec/m*175;x.fillStyle=s.status==='passed'?'#24736d':'#b45309';x.fillRect(50+i*w,190-h,w*.7,h);x.fillStyle='#24313b';x.fillText(s.steps_per_sec.toFixed(1),50+i*w,185-h);x.fillText(String(i+1),50+i*w,210);});</script>"""
    path.write_text(html_text.replace("DATA", data), encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(ROOT/"ai/config/environment.json"))
    p.add_argument("--profile", choices=PROFILES, default="smoke")
    p.add_argument("--instances", type=int)
    p.add_argument("--counts", type=int, nargs="+", default=[1,2,4,8])
    p.add_argument("--duration", type=float)
    p.add_argument("--steps", type=int)
    p.add_argument("--frame-source", choices=("ascii","human"))
    p.add_argument("--observation-height", type=int, choices=(480,720,1080))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--offscreen", dest="offscreen", action="store_true")
    mode.add_argument("--visible", dest="offscreen", action="store_false")
    p.set_defaults(offscreen=None)
    p.add_argument("--action-seed", type=int, default=123)
    p.add_argument("--scripted", action="store_true",
                   help="Repeat a fixed test sequence by action names, no trained model")
    p.add_argument("--model", help="Trusted Python module:factory, factory(action_count)")
    p.add_argument("--checkpoint")
    p.add_argument("--device", default="auto")
    p.add_argument("--output", default=str(ROOT/"benchmarks"))
    p.add_argument("--instances-directory", type=Path,
                   help="Separate short game-profile root, useful on Windows")
    p.add_argument("--stop-file", type=Path)
    p.add_argument("--no-timing", action="store_true")
    p.add_argument("--preview-frames", action="store_true", help="Save only slot 0 initial, third and fifth raw RGB observations as PNG (requires Pillow)")
    args = p.parse_args(argv)
    if args.action_seed < 0:
        p.error("--action-seed must be nonnegative")
    if args.profile == "model" and not args.model:
        p.error("--profile model requires --model module:factory")
    if args.model and args.scripted:
        p.error("--scripted cannot be combined with --model")
    if args.model and args.profile == "deterministic":
        p.error("Deterministic comparison uses fixed random actions, not a model")
    if args.steps is None and args.duration is None:
        if args.profile in ("smoke","recovery","deterministic"):
            args.steps = 30 if args.profile != "deterministic" else 100
        else:
            args.duration = 1800 if args.profile == "stress" else 60
    if args.profile == "deterministic" and (not args.steps or args.duration is not None):
        p.error("Deterministic profile needs a fixed --steps count without duration")
    if ((args.steps is not None and args.steps < 1) or
        (args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0))):
        p.error("Positive finite limits required")
    base = json.loads(Path(args.config).read_text(encoding="utf-8"))
    counts = args.counts if args.profile == "scaling" else [args.instances if args.instances is not None else (1 if args.profile in ("smoke","deterministic") else base.get("instance_count",4))]
    if any(n < 1 or n > 16 for n in counts):
        p.error("Choose 1–16 instances")
    if args.profile == "deterministic":
        counts *= 2
    path = Path(args.output).resolve()/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:8])
    path.mkdir(parents=True)
    dump(path/"hardware.json", hardware())
    shutil.copyfile(ROOT/"ai/config/actions.json", path/"actions.json")
    dump(path/"configuration.json", vars(args))
    old_timing = os.environ.get("CDDA_AI_TIMING")
    os.environ["CDDA_AI_TIMING"] = "0" if args.no_timing else "1"
    summaries, reference = [], None
    try:
        for index,n in enumerate(counts):
            if args.stop_file and args.stop_file.exists():
                break
            instance_root = (args.instances_directory.resolve() / f"{index+1:02d}"
                             if args.instances_directory else path/"instances")
            overrides = dict(base, instance_count=n, seed_mode="sequence", fixed_layout=True,
                             instances_directory=str(instance_root), restart_on_crash=args.profile=="recovery")
            if args.frame_source:
                overrides["frame_source"]=args.frame_source
            if args.observation_height is not None:
                overrides["observation_height"]=args.observation_height
            if args.offscreen is not None:
                overrides["offscreen"]=args.offscreen
            if args.profile=="deterministic":
                overrides["offscreen"]=index==1
            cfg = load_config(overrides)
            if not cfg["reward_config"].is_file():
                raise FileNotFoundError(cfg["reward_config"])
            label=f"{index+1:02d}-{n}-{'hidden' if cfg['offscreen'] else 'visible'}-{cfg['frame_source']}"
            result, fingerprints = trial(args,cfg,path/label,label,reference,args.stop_file)
            summaries.append(result)
            if args.profile=="deterministic" and index==0:
                reference=fingerprints
            dump(path/"summary.json", summaries)
            report(path/"report.html", summaries)
            if result["status"]!="passed":
                break
    finally:
        if old_timing is None:
            os.environ.pop("CDDA_AI_TIMING",None)
        else:
            os.environ["CDDA_AI_TIMING"]=old_timing
    print("REPORT:",path/"report.html",flush=True)
    return 0 if summaries and all(s["status"]=="passed" for s in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
