"""Autonomy limits and recovery budget."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from environment.autonomy import Autonomy, AutonomyConfig, StopRequested


class AutonomyTests(unittest.TestCase):
    def test_budget(self):
        a=Autonomy(AutonomyConfig(retries=2),0,0)
        self.assertTrue(a.attempt())
        self.assertTrue(a.attempt())
        self.assertFalse(a.attempt())
        a.note_update(0)
        self.assertFalse(a.attempt())
        a.note_update(1)
        self.assertTrue(a.attempt())
        self.assertFalse(Autonomy(AutonomyConfig(enabled=False),0,0).attempt())

    def test_limits(self):
        a=Autonomy(AutonomyConfig(max_steps=100,min_disk_mib=0,min_ram_mib=0),50,0)
        s=SimpleNamespace(total_steps=150,trainer=SimpleNamespace(updates=0))
        with self.assertRaises(StopRequested):
            a.guard(s)
        a=Autonomy(AutonomyConfig(max_updates=2,min_disk_mib=0,min_ram_mib=0),0,3)
        s.trainer.updates=5
        with self.assertRaises(StopRequested):
            a.guard(s)
        a=Autonomy(AutonomyConfig(min_disk_mib=10,min_ram_mib=0),0,0)
        s.checkpoints=SimpleNamespace(directory=Path(__file__).parent)
        s.manager=SimpleNamespace(config={})
        with patch("environment.autonomy.shutil.disk_usage",return_value=SimpleNamespace(free=0)):
            with self.assertRaises(StopRequested):
                a.guard(s,force=True)

    def test_checkpoint_retry_keeps_live_rollout(self):
        from environment.agent_session import AgentSession
        session=AgentSession()
        session.autonomy=Autonomy(AutonomyConfig(min_disk_mib=0,min_ram_mib=0),0,0)
        session.trainer=SimpleNamespace(updates=4,failed=False)
        session.checkpoints=SimpleNamespace(directory=Path(__file__).parent)
        session.checkpoint_error="storage temporarily unavailable"
        with patch.object(session,"rollback") as rollback, patch.object(session,"step") as step, \
                patch.object(session.checkpoints,"save",create=True,return_value="saved.pt") as save:
            self.assertEqual(session.supervised_step(),{})
            self.assertFalse(session.checkpoint_error)
            save.assert_called_once()
            rollback.assert_not_called()
            step.assert_not_called()

    def test_supervised_recovery_does_not_repeat_unknown_action(self):
        from environment.agent_session import AgentSession
        session=AgentSession()
        session.autonomy=Autonomy(AutonomyConfig(retries=2,min_disk_mib=0,min_ram_mib=0),0,0)
        session.trainer=SimpleNamespace(updates=0,failed=False,discard=lambda:None)
        session.checkpoints=SimpleNamespace(directory=Path(__file__).parent)
        session.faults={0:'uncertain transition'}
        calls=[]
        def recover(index,force=False,automatic=False):
            calls.append((index,force,automatic))
            session.faults.pop(index)
        session.recover=recover
        session.step=lambda: self.fail('must not dispatch another action during recovery')
        self.assertEqual(session.supervised_step(),{})
        self.assertEqual(calls,[(0,True,True)])
        self.assertFalse(session.faults)
