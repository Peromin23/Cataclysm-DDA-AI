from pathlib import Path
import sys
import tempfile
import time
from threading import Event
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from studio_runtime import Controller, Latest, Phase, ReadTasks, start_with_snapshot
from studio_settings import forecast,load_settings,save_settings
from environment.ppo import PPOConfig
from dataclasses import asdict


class Var:
    def __init__(self,value):self.value=value
    def get(self):return self.value
    def set(self,value):self.value=value


class StudioTests(unittest.TestCase):
    def test_menu_profile_and_legacy_idle_preview(self):
        from studio_panels import StudioPanels, MENU_REWARDS, idle_total
        import json
        with tempfile.TemporaryDirectory() as tmp:
            panels=StudioPanels.__new__(StudioPanels)
            panels.root_path=Path(tmp)
            panels.status,panels.reward_label,panels.idle_preview=Var(""),Var(""),Var("")
            panels.activity_defaults={}
            panels.reward_fields={k:Var("") for k in MENU_REWARDS}
            cfg=Path(tmp)/"environment.json"
            cfg.write_text('{"reward_config":"weights.json"}',encoding="utf-8")
            panels.config=Var(str(cfg))
            out=Path(tmp)/"weights.json"
            prior=json.loads((Path(__file__).resolve().parents[1]/"config/rewards.json").read_text())
            prior["visit_new_tile"]=0.007
            out.write_text(json.dumps(prior),encoding="utf-8")
            panels.reload_rewards()
            panels.menu_profile()
            panels.preview_idle()
            self.assertIn("49 → -1.44",panels.idle_preview.get())
            self.assertEqual(json.loads(out.read_text()),prior)
            panels.save_rewards()
            self.assertEqual(json.loads(out.read_text()),prior | MENU_REWARDS)
            panels.reward_fields["idle_penalty"].set("-")
            panels.preview_idle()
            self.assertIn("Проверьте",panels.idle_preview.get())
        self.assertAlmostEqual(idle_total(101,100,-.001,0),-.001)
        self.assertEqual(idle_total(30,30,-.01,-.05),0)
        for n,expected in [(1,0),(2,-.03),(71,-2.1),(72,-2.14),(271,-10.1),(272,-10.15)]:
            self.assertAlmostEqual(idle_total(n,1,-.03,-.05),expected)

    def test_sequential_demo_viewing_does_not_reread_prefix(self):
        from unittest.mock import patch
        from demo_panel import demo_loader
        from test_demonstrations import recording,read_meta,iter_chunks
        with tempfile.TemporaryDirectory() as tmp:
            path=recording(tmp,n=5)
            with patch("demo_panel.iter_chunks",wraps=iter_chunks) as stream:
                load=demo_loader(path,read_meta(path),[{"name":"a"},{"name":"b"}])
                for i in range(5):
                    self.assertEqual(int(load(i)[1][0,0,0]),20+i)
                self.assertEqual(stream.call_count,1)
                self.assertEqual(int(load(1)[1][0,0,0]),21)
                self.assertEqual(stream.call_count,2)

    def test_world_modes_preserve_fixed_seeds(self):
        from studio_settings import apply_world_mode
        for supplied,random,expected in (({},False,"sequence"),({"seed_mode":"random"},False,"sequence"),
                ({"seed_mode":"fixed","seed":0},False,"fixed"),({"seed_mode":"fixed"},True,"random")):
            config=dict(supplied)
            apply_world_mode(config, random)
            self.assertEqual(config["seed_mode"], expected)
            if "seed" in supplied:
                self.assertEqual(config["seed"], supplied["seed"])

    def test_gui_tick_retains_pending_hot_settings_in_outer_scope(self):
        # The real Tk loop reads and clears the pending request. If Python
        # treats it as local, the first active tick raises before refreshing
        # the preview or enabling the Run button.
        import symtable
        path = Path(__file__).resolve().parents[1] / "tools" / "agent_gui.py"
        root = symtable.symtable(path.read_text(encoding="utf-8"), str(path), "exec")
        def walk(scope):
            yield scope
            for child in scope.get_children():
                yield from walk(child)
        ticks = [scope for scope in walk(root) if scope.get_name() == "tick_once"]
        self.assertEqual(len(ticks), 1)
        request = ticks[0].lookup("hot_request")
        self.assertTrue(request.is_free())
        self.assertTrue(request.is_nonlocal())
        self.assertTrue(request.is_assigned())

    def test_startup_returns_verified_snapshot_before_ready(self):
        events=[]
        class FakeSession:
            def __init__(self):
                self.calls=[]
                self.closed=False
                self.events_at_snapshot=None
            def start(self,config,**options):
                self.calls.append(("start",config,options))
                options["progress"]({"phase":"ready"})
            def snapshot(self,**options):
                self.calls.append(("snapshot",options))
                self.events_at_snapshot=list(events)
                return {"ready":True,"rows":[]}
            def close(self):
                self.closed=True

        session=FakeSession()
        result=start_with_snapshot(session,{"executable":"game.exe"},
                                   {"policy":"model","progress":events.append},
                                   {"index":0,"history":9,"include_frame":False})
        self.assertTrue(result["ready"])
        self.assertEqual([call[0] for call in session.calls],["start","snapshot"])
        self.assertEqual(session.events_at_snapshot,[])
        self.assertEqual(events,[{"phase":"ready"}])
        self.assertFalse(session.closed)

    def test_unready_initial_snapshot_reports_recovery_phase(self):
        events=[]
        class UnreadySession:
            def start(self,config,**options):
                options["progress"]({"phase":"ready"})
            def snapshot(self,**options):
                return {"ready":False,"rows":[]}
            def close(self):
                raise AssertionError("A valid unready snapshot must remain recoverable")

        result=start_with_snapshot(UnreadySession(),{}, {"progress":events.append}, {})
        self.assertFalse(result["ready"])
        self.assertEqual(events,[{"phase":"fault"}])

    def test_failed_initial_snapshot_closes_started_session(self):
        class BrokenSession:
            def __init__(self):
                self.closed=False
            def start(self,config,**options):
                pass
            def snapshot(self,**options):
                raise RuntimeError("initial status unavailable")
            def close(self):
                self.closed=True

        session=BrokenSession()
        with self.assertRaisesRegex(RuntimeError,"initial status unavailable"):
            start_with_snapshot(session,{}, {}, {})
        self.assertTrue(session.closed)

    def test_controller_permissions_and_cancellation(self):
        c=Controller()
        self.addCleanup(c.shutdown)
        self.assertEqual(c.phase(False),Phase.IDLE)
        self.assertTrue(c.permissions(False,False)["start"])
        gate=Event()
        self.addCleanup(gate.set)
        self.assertTrue(c.submit("start",gate.wait))
        self.assertEqual(c.phase(False),Phase.STARTING)
        self.assertFalse(c.submit("start",lambda:None))
        c.stop()
        self.assertTrue(c.stop_event.is_set())
        self.assertEqual(c.phase(False),Phase.STOPPING)
        gate.set()
        c.pending.result(timeout=3)
        self.assertIsNotNone(c.completed())
        c.stopping=False
        self.assertTrue(c.submit("start",lambda:None))
        c.pending.result(timeout=3)
        c.completed()
        self.assertFalse(c.stop_event.is_set())
        c.active=True
        self.assertFalse(c.submit("resource_delete",lambda:None))
        self.assertFalse(c.permissions(False,False)["run"])
        self.assertTrue(c.permissions(True,False)["run"])
        self.assertTrue(c.permissions(True,False)["step"])
        c.resume()
        self.assertFalse(c.permissions(True,False)["reset"])
        self.assertTrue(c.permissions(True,False)["run"])
        c.pause()
        self.assertTrue(c.run_cancel.is_set())
        self.assertTrue(c.permissions(False,False,True)["recover"])
        self.assertFalse(c.permissions(False,False,True)["reset"])
        c.closing=True
        self.assertFalse(c.submit("step",lambda:None))

    def test_latest_progress_and_bounded_reads(self):
        box=Latest()
        for i in range(1000):box.put(i)
        self.assertEqual(box.take(),999)
        self.assertIsNone(box.take())
        reads=ReadTasks(limit=1)
        self.addCleanup(reads.close)
        gate=Event()
        self.addCleanup(gate.set)
        done=[]; errors=[]
        self.assertTrue(reads.request("a",lambda:(gate.wait(),1)[1],done.append,errors.append))
        self.assertTrue(reads.request("a",lambda:2,done.append,errors.append))
        self.assertTrue(reads.request("a",lambda:3,done.append,errors.append))
        self.assertFalse(reads.request("b",lambda:0,done.append,errors.append))
        gate.set()
        deadline=time.monotonic()+3
        while reads.pending and time.monotonic()<deadline:
            reads.poll()
            time.sleep(.005)
        self.assertEqual(done,[3])
        self.assertEqual(len(errors),1)

    def test_settings_and_forecast(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"studio-settings.json"
            vars={"mode":Var("training"),"memory":Var(False)}
            save_settings(p,vars)
            vars["mode"].set("manual");vars["memory"].set(True)
            load_settings(p,vars)
            self.assertEqual(vars["mode"].get(),"training")
            self.assertIs(vars["memory"].get(),False)
            p.write_text('{"version":1,"values":{"mode":42,"memory":"yes"}}')
            load_settings(p,vars)
            self.assertEqual(vars["mode"].get(),"training")
            self.assertIs(vars["memory"].get(),False)
        model=dict(gru_hidden_size=256,memory_enabled=False,memory_slots=512,memory_dimension=256)
        ppo=asdict(PPOConfig())
        b=forecast(4,"training",ppo,model,dict(enabled=False,frames=32),1)
        self.assertEqual(b["transitions"],1024)
        self.assertEqual(b["evaluation_slots"],1)
        self.assertGreater(b["typical_bytes"],forecast(1,"training",ppo,model,dict(enabled=False,frames=32))["typical_bytes"])
        self.assertEqual(forecast(4,"manual",{},model,{})["slots"],1)


if __name__=="__main__":
    unittest.main()
