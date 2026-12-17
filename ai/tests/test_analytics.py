import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from environment.history import RunHistory
from environment.analytics import summarize

class AnalyticsTests(unittest.TestCase):
    def test_scopes_and_concurrent_episodes(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"history.sqlite3"
            h=RunHistory(path,"training",{},100)
            try:
                def sample(step,n):
                    h.sample(step,dict(actions={"x":n},no_time_steps=n//2,game_seconds=n*2,totals={"total_reward":n},needs=[
                        dict(slot=1,generation="g1",episode="a",values={"health":90}),
                        dict(slot=2,generation="g2",episode="b",values={"health":10})]))
                def evt(step,slot,generation,episode,kind):
                    h.gameplay(step,slot,generation,episode,3600,[dict(type=kind,amount=1,reward=0)])
                def ep(step,slot,generation,episode,seconds,reason):
                    h.episode(step,dict(slot=slot,generation=generation,episode=episode,steps=10,seconds=seconds,
                        reward=0,reason=reason),True,False)
                sample(100,0)
                evt(110,1,"g1","a","achievement.sleep")
                evt(120,2,"g2","b","achievement.drink")
                sample(125,25)
                ep(130,2,"g2","b",3600,"death")
                evt(135,1,"g1","a","achievement.sleep")
                ep(140,1,"g1","a",86400,"death")
                ep(145,3,"g3","c",1,"crash")
                sample(150,50)
                result=summarize(path,h.id,"session",1)
                self.assertEqual(result["life"]["mean"],(86400+3600)/2)
                self.assertEqual(result["life"]["terminal"],2)
                self.assertEqual(result["life"]["thresholds"]["24"],1)
                self.assertEqual(result["counters"]["steps"],50)
                result=summarize(path,h.id,"episodes",2)
                self.assertEqual(result["life"]["completed"],2)
                self.assertEqual(result["life"]["terminal"],1)
                self.assertEqual({r["kind"]:r["n"] for r in result["skills"]},{"achievement.sleep":2})
                self.assertEqual(result["needs"]["health"]["mean"],90)
                self.assertIsNone(result["counters"])
                result=summarize(path,h.id,"steps",20)
                self.assertEqual(result["life"]["completed"],2)
                self.assertEqual({r["kind"]:r["n"] for r in result["skills"]},{"achievement.sleep":1})
                self.assertEqual(result["counters"]["start"],125)
            finally:h.close()
    def test_old_database(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"history.sqlite3"
            h=RunHistory(path,"training",{},0)
            rid=h.id
            h.close()
            with sqlite3.connect(path) as db:db.execute("DROP TABLE gameplay_events")
            result=summarize(path,rid)
            self.assertFalse(result["telemetry_available"])
            self.assertEqual(result["skills"],[])
            self.assertIsNone(result["life"]["median"])

if __name__=="__main__":unittest.main()
