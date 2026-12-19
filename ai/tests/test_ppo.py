"""PPO math and tiny synthetic optimizer test; never launches CDDA."""
import importlib.util
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from environment.ppo import PPOConfig, RolloutBuffer, PPOTrainer, advantages


def info(step,episode=1):
    return dict(instance_id="1",generation_id="g",episode_id=episode,
                capture_profile_id="p",step_id=step)


class MathTests(unittest.TestCase):
    def test_gae_boundaries_and_storage(self):
        b=RolloutBuffer()
        x=np.zeros((3,1,2,2),np.uint8)
        y=x.copy(); y[-1]=1
        z=y.copy(); z[:-1]=y[1:]; z[-1]=2
        b.add(0,x,info(0),(y,1,False,False,info(1)),0,0.,0.)
        b.add(0,y,info(1),(z,2,False,True,info(2)),0,0.,0.)
        b.add(0,x,info(0,2),(y,9,True,False,info(1,2)),0,0.,0.)
        b.add(1,x,info(0),(y,7,True,False,info(1)),0,0.,0.)
        a,r=advantages(b.rows,[0,3,100,100],.9,.8)
        np.testing.assert_allclose(a,[1+.72*4.7,4.7,9,7])
        np.testing.assert_allclose(a,r)
        self.assertEqual(len(b.frames),5)
        np.testing.assert_array_equal(b.pixels([b.rows[1].window])[0],y)
        self.assertEqual(b.rows[2].next_window,())
    def test_latest_pixels_matches_history_without_aliasing(self):
        b=RolloutBuffer()
        b.frames=[np.full((3,2,2),i,np.uint8) for i in range(4)]
        windows=[(0,1,2),(1,2,3),(3,3,3)]
        expected=b.pixels(windows)[:,-1]
        actual=b.latest_pixels(windows)
        np.testing.assert_array_equal(actual,expected)
        self.assertEqual(actual.dtype,np.uint8)
        self.assertTrue(actual.flags.c_contiguous)
        actual[0].fill(99)
        self.assertEqual(int(b.frames[2][0,0,0]),2)
        np.testing.assert_array_equal(b.latest_pixels([(2,),(3,)]),expected[:2])

    def test_frame_dedup_collision_and_storage(self):
        from unittest.mock import patch
        b=RolloutBuffer(deduplicate=True)
        x=np.zeros((3,2,2),np.uint8)
        y=np.ones_like(x)
        with patch("environment.ppo.zlib.crc32",return_value=0):
            self.assertEqual(b._frame(x),0)
            self.assertEqual(b._frame(y),1)
            self.assertEqual(b._frame(x.copy()),0)
        self.assertEqual(b.frame_reuses,1)
        self.assertEqual(len(b.frames),2)
        x.fill(7)
        np.testing.assert_array_equal(b.frames[0],0)
        b.clear()
        self.assertEqual(b.frame_reuses,0)

    def test_config(self):
        for args in (dict(gamma=0),dict(epochs=0),dict(microbatch=17),dict(clip=1)):
            with self.assertRaises(ValueError):
                PPOConfig(**args)


@unittest.skipUnless(importlib.util.find_spec("torch"),"optional torch")
class OptimizerTests(unittest.TestCase):
    def test_deduplicated_encoder_gradients(self):
        import torch
        from cdda_agent import CDDAAgent
        class Net(CDDAAgent):
            @property
            def deterministic_frame_encoder(self):
                return self.share
        model=Net(num_actions=2,cnn_feature_size=4,gru_hidden_size=4)
        model.cnn=torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(4,4))
        adapter=SimpleNamespace(torch=torch,model=model,device=torch.device("cpu"),
                                precision="fp32",clear_cache=lambda:None,recurrent=True)
        trainer=PPOTrainer(adapter,PPOConfig(horizon=3,epochs=1,minibatch=3,microbatch=2),1)
        trainer.buffer.frames=[np.full((1,2,2),i,np.uint8) for i in (0,100)]
        h=np.zeros((1,4),np.float32)
        windows=[(0,),(1,),(0,)]
        def run(share):
            model.share=share
            model.zero_grad(set_to_none=True)
            logits,values=trainer._recurrent_forward(windows,h,previous_actions=[-1,0,1])
            (logits.square().sum()+values.square().sum()).backward()
            return logits.detach().clone(),values.detach().clone(),[p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
        old=run(False)
        new=run(True)
        torch.testing.assert_close(old[0],new[0])
        torch.testing.assert_close(old[1],new[1])
        for a,b in zip(old[2],new[2]):
            torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
        self.assertEqual(trainer.training_frame_reuses,1)

    def test_recurrent_training_and_bootstrap(self):
        import torch
        from cdda_agent import CDDAAgent
        model=CDDAAgent(num_actions=2,cnn_feature_size=4,gru_hidden_size=4)
        model.cnn=torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(4,4))
        adapter=SimpleNamespace(torch=torch,model=model,device=torch.device("cpu"),
                                precision="fp32",clear_cache=lambda:None,recurrent=True)
        snapshots={}
        adapter.transition_memory=lambda i:snapshots[(i["instance_id"],i["episode_id"],i["step_id"])]
        trainer=PPOTrainer(adapter,PPOConfig(horizon=3,epochs=2,minibatch=3,sequence_length=2),2)
        expected={}
        for slot in range(2):
            h=model.initial_hidden(1)
            for step in range(3):
                x=np.full((3,1,2,2),step+slot,np.uint8)
                y=x.copy(); y[-1]=step+slot+1
                a,b=info(step),info(step+1)
                a["instance_id"]=b["instance_id"]=str(slot)
                before=h.detach().numpy()[:,0].copy()
                with torch.no_grad():
                    logits,v,h=model.forward_step(torch.from_numpy(x[-1:]).float()/255,h)
                    lp=torch.distributions.Categorical(logits=logits).log_prob(torch.tensor([0]))
                    _,nv,_=model.forward_step(torch.from_numpy(y[-1:]).float()/255,h)
                snapshots[(str(slot),1,step)]=(before,h.detach().numpy()[:,0].copy())
                terminal=step==2 and slot==0
                truncated=step==2 and slot==1
                trainer.record(slot,x,a,(y,float(step+1),terminal,truncated,b),0,v.item(),lp.item())
                if step==2:
                    expected[len(trainer.buffer.rows)-1]=0. if terminal else nv.item()
        boot=trainer._bootstrap()
        for i,v in expected.items():
            self.assertAlmostEqual(boot[i],v,places=5)
        for segments in trainer._minibatches(trainer.buffer.rows):
            for ix in segments:
                self.assertLessEqual(len(ix),2)
                for i,j in zip(ix,ix[1:]):
                    self.assertEqual(trainer.buffer.rows[i].next_key,trainer.buffer.rows[j].key)
        before=[p.detach().clone() for p in model.parameters()]
        metrics=trainer.update()
        self.assertEqual(metrics["optimizer_steps"],4)
        self.assertEqual(trainer.trained_steps,6)
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,model.parameters())))
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))

    def test_bank_ppo_segment_snapshots_and_gradients(self):
        import torch
        from cdda_agent import CDDAAgent
        torch.manual_seed(22)
        model=CDDAAgent(num_actions=2,cnn_feature_size=4,gru_hidden_size=4,
                        memory_enabled=True,memory_slots=8,memory_dimension=4,memory_read_heads=2)
        model.cnn=torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(4,4))
        with torch.no_grad():model.action_projection.weight.fill_(.02)
        adapter=SimpleNamespace(torch=torch,model=model,device=torch.device("cpu"),
                                precision="fp32",clear_cache=lambda:None,recurrent=True,bank_enabled=True)
        snapshots={}
        def snap(i):
            return snapshots[(i["instance_id"],i["episode_id"],i["step_id"])]
        adapter.transition_memory=lambda i:snap(i)[:2]
        adapter.transition_bank=lambda i,*,before,after: (snap(i)[2] if before else None,
                                                           snap(i)[3] if after else None)
        trainer=PPOTrainer(adapter,PPOConfig(horizon=5,epochs=2,minibatch=4,sequence_length=3),2)
        states=[model.initial_hidden(1) for _ in range(2)]
        expected={}
        for step in range(5):
            for slot in range(2):
                h=states[slot]
                x=np.full((3,1,2,2),step*40+slot*15,np.uint8)
                y=x.copy(); y[-1]=(step+1)*40+slot*15
                a,b=info(step),info(step+1)
                a["instance_id"]=b["instance_id"]=str(slot)
                before,bank_before=(t.detach().numpy()[:,0].copy() for t in h)
                a["previous_action"]=(step-1)%2 if step else -1
                b["previous_action"]=step%2
                with torch.no_grad():
                    logits,v,h=model.forward_step(torch.from_numpy(x[-1:]).float()/255,h,torch.tensor([a["previous_action"]]))
                    lp=torch.distributions.Categorical(logits=logits).log_prob(torch.tensor([step%2]))
                    _,nv,_=model.forward_step(torch.from_numpy(y[-1:]).float()/255,h,torch.tensor([b["previous_action"]]))
                states[slot]=h
                after,bank_after=(t.detach().numpy()[:,0].copy() for t in h)
                snapshots[(str(slot),1,step)]=(before,after,bank_before,bank_after)
                terminal=step==4 and slot==0
                truncated=step==4 and slot==1
                trainer.record(slot,x,a,(y,float(step+1),terminal,truncated,b),step%2,v.item(),lp.item())
                if step==4:
                    expected[len(trainer.buffer.rows)-1]=0. if terminal else nv.item()
        rows=trainer.buffer.rows
        self.assertEqual(sum(r.bank_before is not None for r in rows),4)
        self.assertEqual(sum(r.bank_after is not None for r in rows),1)
        boot=trainer._bootstrap()
        for i,v in expected.items():
            self.assertAlmostEqual(boot[i],v,places=5)
        visited=[]
        with torch.no_grad():
            for batch in trainer._minibatches(rows):
                self.assertLessEqual(sum(map(len,batch)),4)
                for ix in batch:
                    self.assertIsNotNone(rows[ix[0]].bank_before)
                    logits,values=trainer._recurrent_forward([rows[i].window for i in ix],
                        rows[ix[0]].hidden_before,rows[ix[0]].bank_before,[rows[i].previous_action for i in ix])
                    logp=torch.distributions.Categorical(logits=logits).log_prob(
                        torch.tensor([rows[i].action for i in ix]))
                    np.testing.assert_allclose(logp.numpy(),[rows[i].log_prob for i in ix],atol=1e-5)
                    np.testing.assert_allclose(values.numpy(),[rows[i].value for i in ix],atol=1e-5)
                    visited.extend(ix.tolist())
        self.assertEqual(sorted(visited),list(range(10)))
        weights=model.memory_bank.write_value.weight.detach().clone()
        metrics=trainer.update()
        self.assertEqual(trainer.trained_steps,10)
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        self.assertFalse(torch.equal(weights,model.memory_bank.write_value.weight))
        self.assertGreater(metrics["bank_grad_norm"],0.)
        self.assertFalse(trainer.buffer.rows)

    def test_stop_before_optimizer_can_still_save_completed_updates(self):
        import torch
        from threading import Event
        from environment.autonomy import StopRequested
        adapter=SimpleNamespace(torch=torch,model=torch.nn.Linear(2,1),device=torch.device("cpu"),
                                precision="fp32",clear_cache=lambda:None)
        trainer=PPOTrainer(adapter,PPOConfig(horizon=1),1)
        trainer.updates=3
        trainer.buffer.rows.append(object())
        cancel=Event()
        cancel.set()
        with self.assertRaises(StopRequested):
            trainer.update(cancel=cancel)
        self.assertFalse(trainer.failed)
        self.assertEqual(trainer.updates,3)
        self.assertFalse(trainer.buffer.rows)

    def test_cancel_partial_update_never_checkpointable(self):
        import torch
        from threading import Event
        from environment.autonomy import StopRequested
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.actor=torch.nn.Linear(12,2)
                self.critic=torch.nn.Linear(12,1)
            def forward(self,x):
                x=x.flatten(1)
                return self.actor(x),self.critic(x)
        model=Net()
        adapter=SimpleNamespace(torch=torch,model=model,device=torch.device("cpu"),
                                precision="fp32",clear_cache=lambda:None)
        trainer=PPOTrainer(adapter,PPOConfig(horizon=2,epochs=3,minibatch=1),1)
        x=np.zeros((3,1,2,2),np.uint8)
        y=x.copy();y[-1]=255
        z=y.copy();z[:-1]=y[1:];z[-1]=100
        for i,(before,after) in enumerate(((x,y),(y,z))):
            with torch.no_grad():
                logits,v=model(torch.from_numpy(before[None]).float()/255)
                lp=torch.distributions.Categorical(logits=logits).log_prob(torch.tensor([0]))
            trainer.record(0,before,info(i),(after,float(i+1),i==1,False,info(i+1)),0,v.item(),lp.item())
        cancel=Event()
        progress=[]
        def notify(p):
            progress.append(p)
            if p["minibatches"]==1:cancel.set()
        with self.assertRaises(StopRequested):
            trainer.update(progress=notify,cancel=cancel)
        self.assertTrue(trainer.failed)
        self.assertEqual(trainer.updates,0)
        self.assertEqual(trainer.trained_steps,0)
        self.assertFalse(trainer.buffer.rows)
        self.assertEqual(progress[-1]["minibatches"],1)
        with self.assertRaises(RuntimeError):trainer.update()

    def test_tiny_training(self):
        import torch
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.actor=torch.nn.Linear(12,2)
                self.critic=torch.nn.Linear(12,1)
            def forward(self,x):
                x=x.flatten(1)
                return self.actor(x),self.critic(x)
        torch.manual_seed(7)
        model=Net()
        adapter=SimpleNamespace(torch=torch,model=model,device=torch.device("cpu"),
                                precision="fp32",clear_cache=lambda:None)
        trainer=PPOTrainer(adapter,PPOConfig(horizon=2,epochs=2,minibatch=2),1)
        x=np.zeros((3,1,2,2),np.uint8)
        y=x.copy(); y[-1]=255
        z=y.copy(); z[:-1]=y[1:]; z[-1]=100
        for step,obs,nxt,reward,done in ((0,x,y,1,False),(1,y,z,-2,True)):
            with torch.no_grad():
                logits,v=model(torch.from_numpy(obs[None]).float()/255)
                lp=torch.distributions.Categorical(logits=logits).log_prob(torch.tensor([0]))
            trainer.record(0,obs,info(step),(nxt,reward,done,False,info(step+1)),0,v.item(),lp.item())
        before=[v.detach().clone() for v in model.parameters()]
        self.assertTrue(trainer.due)
        metrics=trainer.update()
        self.assertEqual(trainer.updates,1)
        self.assertEqual(trainer.trained_steps,2)
        self.assertEqual(metrics["optimizer_steps"],2)
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,model.parameters())))
        self.assertFalse(trainer.buffer.rows)
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))


if __name__=="__main__":
    unittest.main()
