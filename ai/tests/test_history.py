"""Persistent history tests; no game, Torch or GUI required."""
import tempfile
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from environment.history import RunHistory,SessionHistory,list_runs,read_run

class HistoryTests(unittest.TestCase):
    def test_session_sampling_and_failure_isolation(self):
        class Log:
            def __init__(self,*args):
                self.samples=[]
                self.status=None
            def sample(self,steps,data):
                self.samples.append((steps,data))
            def event(self,*args):
                raise OSError("disk full")
            def close(self,status):
                self.status=status
        now=[10.]
        notices=[]
        h=SessionHistory(notices.append,factory=Log,clock=lambda:now[0])
        h.open("unused","training",{},0)
        log=h.log
        builds=[]
        def build(stamp,rate,resources,ram,memory):
            builds.append(stamp)
            return dict(rate=rate,resources=resources,ram=ram,memory=memory)
        h.sample(0,build,force=True)
        now[0]=12.
        h.sample(4,build,resources={"rss":1},ram=2,memory=[3])
        self.assertEqual(builds,[10.])
        now[0]=15.
        h.sample(10,build)
        self.assertEqual(log.samples[-1],(10,dict(rate=2.,resources={"rss":1},ram=2,memory=[3])))
        now[0]=20.
        h.sample(10,build)
        self.assertEqual(builds,[10.,15.])
        h.call("event",10,"test",{})
        self.assertIsNone(h.log)
        self.assertEqual(log.status,"logging_error")
        self.assertIn("disk full",h.error)
        h.sample(20,build,force=True)
        self.assertEqual(builds,[10.,15.])
        h.reset()
        self.assertEqual(h.error,"")

    def test_persistence_resume_and_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"history.sqlite3"
            self.assertEqual(list_runs(p),[])
            h=RunHistory(p,"training",{"architecture":{"memory_enabled":True},"reward":{"version":"v2"}},100)
            key=h.id
            h.sample(100,{"training":{"updates":5}})
            for i,(seconds,reason,term,trunc) in enumerate(((12,"death",True,False),(24,"death",True,False),(100,"crash",True,False),(500,"manual_override",False,True)),1):
                h.episode(100+i,dict(slot=1,generation="g",episode=i,steps=1,seconds=seconds,reward=-1,reason=reason,
                    cause="dehydration" if reason=="death" else reason, diagnostic={"message":"test"}, last_action="."),term,trunc)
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
            self.assertEqual(result["episodes"][0]["cause"],"dehydration")
            self.assertEqual(result["episodes"][0]["diagnostic"]["message"],"test")
            self.assertEqual(result["episodes"][0]["last_action"],".")

if __name__=="__main__":
    unittest.main()
