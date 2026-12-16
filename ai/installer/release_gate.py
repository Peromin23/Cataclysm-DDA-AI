"""Wait for required CI jobs on exactly the scheduled commit; fail closed."""
import json
import os
import subprocess
import time

FULL=os.environ.get("FULL_QUALIFICATION")=="true"
REQUIRED={
    "cdda-ai-tests.yml": {"test","model","security"},
    "cdda-ai-windows.yml": {"game-smoke"} if FULL else {"release-smoke"},
}
if FULL:
    REQUIRED["cdda-ai-training.yml"]={"training","recovery"}
REPO=os.environ["GITHUB_REPOSITORY"]
HEAD=os.environ["GITHUB_SHA"]


def api(path):
    return json.loads(subprocess.check_output(
        ["gh","api",f"repos/{REPO}/{path}"],text=True,timeout=60))


def main():
    deadline=time.monotonic()+340*60
    while time.monotonic()<deadline:
        if api("branches/main")["commit"]["sha"]!=HEAD:
            raise RuntimeError("Branch moved; refusing stale release")
        pending=[]
        for workflow, required in REQUIRED.items():
            runs=api(f"actions/workflows/{workflow}/runs?head_sha={HEAD}&event=push&per_page=20")["workflow_runs"]
            runs=[r for r in runs if r["head_sha"]==HEAD and r["head_branch"]=="main"]
            if not runs:
                pending.append(workflow+": waiting for run")
                continue
            run=max(runs,key=lambda r:r["id"])
            if run["status"]!="completed":
                pending.append(f"{workflow}: {run['status']}")
                continue
            if run["conclusion"]!="success":
                raise RuntimeError(f"{workflow} {run['id']} ended {run['conclusion']}")
            jobs=api(f"actions/runs/{run['id']}/jobs?per_page=100")["jobs"]
            actual={j["name"]:j["conclusion"] for j in jobs}
            if any(actual.get(job)!="success" for job in required):
                raise RuntimeError(f"{workflow} required jobs not successful: {actual}")
            print(f"PASS {workflow} {run['id']}",flush=True)
        if not pending:
            return
        print("Waiting:", "; ".join(pending),flush=True)
        time.sleep(15)
    raise RuntimeError("Qualification gate timed out")


if __name__=="__main__":
    main()
