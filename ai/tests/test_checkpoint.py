"""Checkpoint round-trip on disposable tiny networks; no game or production weights."""
import importlib.util
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from environment.checkpoint import CheckpointManager, architecture, atomic_torch_save, compatibility
from environment.ppo import PPOConfig, PPOTrainer


class RewardCompatibilityTests(unittest.TestCase):
    def test_zero_activity_rewards_preserve_old_checkpoint_compatibility(self):
        old = {"rewards": {"death": -100, "idle_penalty": -.001}}
        zero = {"rewards": dict(old["rewards"], kill_hostile=0, discover_new_tile=0.0, pulp_corpse=0)}
        active = {"rewards": dict(zero["rewards"], kill_hostile=2)}
        self.assertEqual(compatibility(old), compatibility(zero))
        self.assertNotEqual(compatibility(old), compatibility(active))
        self.assertIn("kill_hostile", zero["rewards"])


@unittest.skipUnless(importlib.util.find_spec("torch"),"optional torch")
class CheckpointTests(unittest.TestCase):
    def test_rotation_keeps_manual_files_and_latest_on_timestamp_ties(self):
        import torch
        from unittest.mock import patch
        adapter=SimpleNamespace(torch=torch,model=torch.nn.Linear(2,1),device=torch.device("cpu"),
                                precision="fp32",clear_cache=lambda:None)
        trainer=PPOTrainer(adapter,PPOConfig(),1)
        with tempfile.TemporaryDirectory() as tmp:
            manual=Path(tmp)/"update-manual.pt"
            manual.write_bytes(b"keep")
            cm=CheckpointManager(tmp,{},keep=1)
            rng=np.random.default_rng()
            with patch("environment.checkpoint.uuid.uuid4",side_effect=[
                    SimpleNamespace(hex="ffffffff"),SimpleNamespace(hex="00000000")]):
                first=cm.save(trainer,rng,{})
                import os
                os.utime(first,(2000000000,2000000000))
                last=cm.save(trainer,rng,{})
            self.assertEqual(manual.read_bytes(),b"keep")
            self.assertFalse(Path(first).exists())
            self.assertTrue(Path(last).exists())

    def test_bad_rollback_preserves_live_rollout(self):
        import torch
        from environment.agent_session import AgentSession
        adapter=SimpleNamespace(torch=torch,model=torch.nn.Linear(2,1),device=torch.device("cpu"),
                                precision="fp32",clear_cache=lambda:None)
        session=AgentSession()
        session.model=adapter
        trainer=session.trainer=PPOTrainer(adapter,PPOConfig(),1)
        trainer.buffer.rows.append("in progress")
        with tempfile.TemporaryDirectory() as tmp:
            session.checkpoints=CheckpointManager(tmp,{"manifest":"current"})
            old=CheckpointManager(tmp,{"manifest":"other"})
            path=old.save(trainer,np.random.default_rng(),{})
            with self.assertRaisesRegex(ValueError,"metadata mismatch"):
                session.rollback(path)
            self.assertIs(session.trainer,trainer)
            self.assertEqual(trainer.buffer.rows,["in progress"])
            self.assertFalse(trainer.failed)

    def test_changed_demos_reject_rollback_before_discard(self):
        import torch
        from unittest.mock import patch
        from environment.agent_session import AgentSession
        adapter=SimpleNamespace(torch=torch,model=torch.nn.Linear(2,1),device=torch.device("cpu"),
                                precision="fp32",clear_cache=lambda:None)
        session=AgentSession()
        session.model=adapter
        session.expert_paths=["demo"]
        session.records=[{}]
        trainer=session.trainer=PPOTrainer(adapter,PPOConfig(),1)
        trainer.buffer.rows.append("in progress")
        with tempfile.TemporaryDirectory() as tmp:
            session.checkpoints=CheckpointManager(tmp,dict(capture_profiles=["fake"],
                expert_dataset=[dict(path="demo",sha256="a"*64)]))
            path=session.checkpoints.save(trainer,np.random.default_rng(),{})
            def changed(candidate, paths, profiles):
                candidate.expert_items=[("demo",{})]
                return [dict(path="demo",sha256="b"*64)]
            with patch.object(PPOTrainer,"configure_expert",changed), self.assertRaisesRegex(ValueError,"изменена"):
                session.rollback(path)
            self.assertIs(session.trainer,trainer)
            self.assertEqual(trainer.buffer.rows,["in progress"])

    def test_roundtrip_and_rotation(self):
        import torch
        def trainer():
            model=torch.nn.Linear(2,1)
            adapter=SimpleNamespace(torch=torch,model=model,device=torch.device("cpu"),
                                    precision="fp32",clear_cache=lambda:None)
            return PPOTrainer(adapter,PPOConfig(),1)
        with tempfile.TemporaryDirectory() as tmp:
            a=trainer()
            a.optimizer.zero_grad()
            a.model(torch.ones(1,2)).sum().backward()
            a.optimizer.step()
            a.updates=3
            a.trained_steps=768
            a.metrics={"actor_loss":.1}
            rng=np.random.default_rng(42)
            meta={"manifest":"test","architecture":{"pool":(4,4)}}
            cm=CheckpointManager(tmp,meta,keep=2)
            cm.save(a,rng,{"total_steps":800})
            cm.save(a,rng,{"total_steps":800})
            saved=cm.save(a,rng,{"total_steps":800})
            self.assertEqual(len(list(Path(tmp).glob("update-*.pt"))),2)
            expected=(random.random(),np.random.random(),rng.random(),a.rng.random(),torch.rand(1))
            b=trainer()
            other=np.random.default_rng(9)
            stats=cm.restore(saved,b,other)
            self.assertEqual(stats,{"total_steps":800})
            self.assertEqual((b.updates,b.trained_steps),(3,768))
            self.assertEqual(b.metrics,a.metrics)
            for x,y in zip(a.model.parameters(),b.model.parameters()):
                torch.testing.assert_close(x,y)
            for x,y in zip(a.optimizer.state.values(),b.optimizer.state.values()):
                for key in x:
                    torch.testing.assert_close(x[key],y[key])
            actual=(random.random(),np.random.random(),other.random(),b.rng.random(),torch.rand(1))
            self.assertEqual(expected[:4],actual[:4])
            torch.testing.assert_close(expected[4],actual[4])
            with self.assertRaises(ValueError):
                CheckpointManager(tmp,{"manifest":"different"}).restore(saved,b,other)

    def test_resume_changed_rewards_requires_explicit_consent(self):
        import torch
        def trainer():
            model=torch.nn.Linear(2,1)
            adapter=SimpleNamespace(torch=torch,model=model,device=torch.device("cpu"),
                                    precision="fp32",clear_cache=lambda:None)
            return PPOTrainer(adapter,PPOConfig(),1)
        with tempfile.TemporaryDirectory() as tmp:
            old=trainer()
            old.model(torch.ones(1,2)).sum().backward()
            old.optimizer.step()
            old.updates=3
            old.trained_steps=768
            rng=np.random.default_rng(42)
            meta=dict(manifest_hash="test",rewards={"death":-100,"idle_penalty":-.001})
            path=CheckpointManager(tmp,meta).save(old,rng,{"total_steps":800})
            target=dict(meta,rewards={"death":-100,"idle_penalty":-.01})
            cm=CheckpointManager(Path(tmp)/"new",target)
            new=trainer()
            with self.assertRaisesRegex(ValueError,"rewards"):
                cm.restore(path,new,rng,portable=True)
            stats=cm.restore(path,new,rng,portable=True,allow_reward_mismatch=True)
            self.assertTrue(cm.resume_rewards_changed)
            self.assertEqual(stats,{"total_steps":800})
            self.assertEqual((new.updates,new.trained_steps),(3,768))
            for x,y in zip(old.model.parameters(),new.model.parameters()):
                torch.testing.assert_close(x,y)
                torch.testing.assert_close(old.optimizer.state[x]["exp_avg"],new.optimizer.state[y]["exp_avg"])
            with self.assertRaisesRegex(ValueError,"manifest_hash"):
                CheckpointManager(tmp,dict(target,manifest_hash="changed")).restore(
                    path,new,rng,portable=True,allow_reward_mismatch=True)
            next_path=cm.save(new,rng,stats)
            cm.restore(next_path,trainer(),rng,portable=True)
            self.assertFalse(cm.resume_rewards_changed)
            self.assertEqual(cm.read(next_path,torch)["metadata"]["rewards"],target["rewards"])

    def test_portable_and_export(self):
        import torch
        def trainer(config,slots):
            model=torch.nn.Linear(2,1)
            adapter=SimpleNamespace(torch=torch,model=model,device=torch.device("cpu"),
                                    precision="fp32",clear_cache=lambda:None)
            return PPOTrainer(adapter,config,slots)
        with tempfile.TemporaryDirectory() as tmp:
            old=trainer(PPOConfig(),4)
            old.model(torch.ones(1,2)).sum().backward()
            old.optimizer.step()
            old.updates=2
            old.trained_steps=2048
            rng=np.random.default_rng(42)
            meta=dict(factory="cdda_agent:create_model",architecture={},slots=4,
                      precision="fp32",device_type="cpu",manifest_hash="test")
            path=CheckpointManager(tmp,meta).save(old,rng,{})
            new=trainer(PPOConfig(horizon=32,learning_rate=.001),2)
            target=dict(meta,architecture={"adaptive_pool_size":[4,4],"gru_hidden_size":256,"mlp_heads":False},slots=2)
            cm=CheckpointManager(tmp,target)
            with self.assertRaises(ValueError):
                cm.restore(path,new,rng)
            cm.restore(path,new,rng,portable=True)
            self.assertEqual(new.updates,2)
            self.assertEqual(new.trained_steps,2048)
            self.assertEqual(new.optimizer.param_groups[0]["lr"],.001)
            for x,y in zip(old.model.parameters(),new.model.parameters()):
                torch.testing.assert_close(x,y)
                torch.testing.assert_close(old.optimizer.state[x]["exp_avg"],new.optimizer.state[y]["exp_avg"])
            with self.assertRaises(ValueError):
                CheckpointManager(tmp,dict(target,manifest_hash="changed")).restore(path,new,rng,portable=True)
            export=atomic_torch_save(torch,new.model.state_dict(),Path(tmp)/"weights.pt")
            self.assertEqual(set(torch.load(export,weights_only=True)),set(new.model.state_dict()))
            # CPU CI verifies portability metadata; a real CUDA round-trip is optional.
            if torch.cuda.is_available():
                device=torch.device("cuda")
                model=torch.nn.Linear(2,1).to(device)
                adapter=SimpleNamespace(torch=torch,model=model,device=device,precision="fp16",clear_cache=lambda:None)
                gpu=PPOTrainer(adapter,PPOConfig(),2)
                CheckpointManager(tmp,dict(target,device_type="cuda",precision="fp16")).restore(path,gpu,rng,portable=True)
                gpu.optimizer.zero_grad()
                gpu.model(torch.ones(1,2,device=device)).sum().backward()
                gpu.optimizer.step()

if __name__=="__main__":
    unittest.main()
