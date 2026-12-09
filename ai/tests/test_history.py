"""Persistent history tests; no game, Torch or GUI required."""
import tempfile
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from environment.history import RunHistory,list_runs,read_run

class HistoryTests(unittest.TestCase):
    def test_persistence_resume_and_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"history.sqlite3"
            self.assertEqual(list_runs(p),[])
            h=RunHistory(p,"training",{"architecture":{"memory_enabled":True},"reward":{"version":"v2"}},100)
            key=h.id
            h.sample(100,{"training":{"updates":5}})
            for i,(seconds,reason,term,trunc) in enumerate(((12,"death",True,False),(24,"death",True,False),(100,"crash",True,False),(500,"manual_override",False,True)),1):
                h.episode(100+i,dict(slot=1,generation="g",episode=i,steps=1,seconds=seconds,reward=-1,reason=reason),term,trunc)
            h.event(104,"ppo",{"updates":6})
            h.event(104,"rollback",{"update":5})
            h.sample(104,{"training":{"updates":5}})
            # Reader can inspect while the writer connection is open.
            row=list_runs(p)[0]
            self.assertEqual(row["completed"],4)
            self.assertEqual(row["crashes"],1)
            self.assertEqual(row["mean_life"],18)
            self.assertEqual(row["base_steps"],100)
            self.assertEqual(row["latest_steps"],104)
            h.close()
            h2=RunHistory(p,"random",{},0)
            h2.sample(0,{})
            h2.close()
            self.assertEqual(len(list_runs(p)),2)
            result=read_run(p,key)
            self.assertEqual(result["run"]["status"],"stopped")
            self.assertEqual([x["mean_seconds"] for x in result["survival"]],[12,18])
            self.assertEqual([x["kind"] for x in result["events"]],["ppo","rollback"])
            self.assertEqual(result["samples"][-1]["steps"],104)
            self.assertEqual(len(read_run(p,key,limit=1)["episodes"]),1)

if __name__=="__main__":
    unittest.main()
