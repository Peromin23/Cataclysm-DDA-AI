"""Optional PyTorch tests for the restored CDDAAgent and its adapter."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch not installed")
class ModelTests(unittest.TestCase):
    def test_original_architecture(self):
        import torch
        from cdda_agent import CDDAAgent
        model = CDDAAgent(num_actions=20).eval()
        with torch.inference_mode():
            logits, values = model(torch.zeros(2, 10, 3, 480, 640))
        self.assertEqual(tuple(logits.shape), (2, 20))
        self.assertEqual(tuple(values.shape), (2, 1))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(values).all())

    def test_stateful_equivalence_and_reset(self):
        import torch
        from environment.model_adapter import ModelAdapter
        a = ModelAdapter("cdda_agent:create_model",20,device="cpu",cache=True,
                         deduplicate=True,max_frames=2)
        pixels=np.zeros((2,10,3,480,640),dtype=np.uint8)
        infos=[dict(instance_id=str(i),generation_id="g",episode_id=1,
                    capture_profile_id="p",step_id=0) for i in range(2)]
        h=None
        for step in range(3):
            pixels[0,-1]=step
            pixels[1,-1]=step+7
            for info in infos:
                info["step_id"]=step
            with torch.inference_mode():
                logits,value,h=a.model.forward_step(torch.from_numpy(pixels[:,-1]).float()/255,h)
            actual=a.predict(pixels[:,-1] if step%2 else pixels,infos)
            torch.testing.assert_close(actual[0],logits,atol=1e-5,rtol=1e-4)
            torch.testing.assert_close(actual[1],value,atol=1e-5,rtol=1e-4)
            for i,info in enumerate(infos):
                np.testing.assert_allclose(a.transition_memory(info)[1],h[:,i].cpu().numpy(),atol=1e-5)
        count=a.encoded_frames
        full=a.predict(pixels,infos)
        latest=a.predict(pixels[:,-1],infos)
        torch.testing.assert_close(full[0],latest[0])
        torch.testing.assert_close(full[1],latest[1])
        self.assertEqual(a.encoded_frames,count)
        actions,values,probs=a.select_latest([p[-1] for p in pixels],infos,deterministic=True)
        np.testing.assert_array_equal(actions,full[0].argmax(dim=-1).cpu().numpy())
        np.testing.assert_allclose(values,full[1].reshape(-1).cpu().numpy())
        a.prepare_transition_memory(infos)
        for i,info in enumerate(infos):
            np.testing.assert_allclose(a.transition_memory(info)[1],h[:,i].cpu().numpy(),atol=1e-5)
        with self.assertRaises(ValueError):
            a.predict(pixels[:,-1].astype(np.float32),infos)
        with self.assertRaises(ValueError):
            a.predict(pixels[:,-1,:,:,:-1],infos)
        a.clear_cache()
        infos[0].update(episode_id=2,step_id=0)
        infos[1]["step_id"]=3
        a.predict(pixels,infos)
        np.testing.assert_allclose(a.transition_memory(infos[0])[0],0)
        np.testing.assert_allclose(a.transition_memory(infos[1])[0],h[:,1].cpu().numpy(),atol=1e-5)
        a.reset_memory()
        a.predict(pixels,infos)
        np.testing.assert_allclose(a.transition_memory(infos[1])[0],0)

    def test_trainable_bank_and_sequence_equivalence(self):
        import torch
        from cdda_agent import CDDAAgent
        torch.manual_seed(17)
        model=CDDAAgent(num_actions=3,cnn_feature_size=8,gru_hidden_size=8,
                        memory_enabled=True,memory_slots=8,memory_dimension=4,memory_read_heads=2)
        features=torch.randn(2,6,8)
        state=model.initial_hidden(2)
        logits,values,after=model.recurrent_features(features,state)
        # Read-before-write: empty bank has no effect on the first action.
        first,_=model.temporal.sequence(features[:,:1],state[0])
        base_logits,base_values=model.actor_critic(first)
        torch.testing.assert_close(logits[:,:1],base_logits)
        torch.testing.assert_close(values[:,:1],base_values)
        with torch.no_grad():
            h=model.initial_hidden(2)
            steps=[]
            for t in range(features.shape[1]):
                a,b,h=model.recurrent_features(features[:,t:t+1],h)
                steps.append(a)
            torch.testing.assert_close(torch.cat(steps,dim=1),logits)
            for x,y in zip(h,after):
                torch.testing.assert_close(x,y)
        # Reward/actor gradients on later actions reach the earlier writes.
        (logits[:,-1].square().sum()+values[:,-1].square().sum()).backward()
        for layer in (model.memory_bank.query,model.memory_bank.read_gate,model.memory_bank.fusion,
                      model.memory_bank.write_key,model.memory_bank.write_value,
                      model.memory_bank.write_gate,model.memory_bank.write_address):
            grad=layer.weight.grad
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad.abs().sum()),0.)
        self.assertEqual(tuple(after[1].shape),(8,2,9))
        self.assertTrue((after[1][:,:,-1]>=0).all() and (after[1][:,:,-1]<=1).all())

    def test_bank_adapter_identity_and_weight_upgrade(self):
        import tempfile
        import torch
        from environment.model_adapter import ModelAdapter
        from environment.checkpoint import FORMAT,architecture
        from environment.env import load_manifest
        from environment.frame_buffer import SHAPE
        factory="cdda_agent:create_model"
        base_options=dict(cnn_feature_size=8,gru_hidden_size=8)
        bank_options=dict(base_options,memory_enabled=True,memory_slots=8,memory_dimension=4,memory_read_heads=2)
        count=20
        base=ModelAdapter(factory,count,device="cpu",model_options=base_options)
        self.assertIsNone(base.model.memory_bank)
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/"weights.pt"
            torch.save(dict(format=FORMAT,metadata=dict(factory=factory,
                architecture=architecture(factory,base_options),manifest_hash=load_manifest()[2],
                observation_shape=list(SHAPE)),model=base.model.state_dict()),file)
            a=ModelAdapter(factory,count,device="cpu",checkpoint=str(file),model_options=bank_options,cache=True)
            for k,v in base.model.state_dict().items():
                torch.testing.assert_close(v,a.model.state_dict()[k])
            file=Path(tmp)/"bank.pt"
            torch.save(a.model.state_dict(),file)
            with self.assertRaises((ValueError,RuntimeError)):
                ModelAdapter(factory,count,device="cpu",checkpoint=str(file),model_options=base_options)
        # Fast tiny encoder; full-size observation/identity interface remains unchanged.
        a.model.cnn=torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d((1,1)),
                                        torch.nn.Flatten(),torch.nn.Linear(3,8))
        pixels=np.zeros((2,10,3,480,640),np.uint8)
        pixels[1,-1]=127
        infos=[dict(instance_id=str(i),generation_id="g",episode_id=1,
                    capture_profile_id="p",step_id=0) for i in range(2)]
        a.predict(pixels,infos)
        first=[a.transition_bank(i,before=True,after=True) for i in infos]
        diagnostics=[a.memory_diagnostics(i,include_cells=True) for i in infos]
        for d in diagnostics:
            self.assertEqual(d["slots"],8)
            self.assertEqual(d["effective_read"],0.)
            self.assertGreater(d["write_gate"],0.)
            self.assertAlmostEqual(sum(d["write"]),d["write_gate"],places=5)
            self.assertAlmostEqual(sum(d["occupancy"]),d["occupied"],places=5)
        for before,after in first:
            np.testing.assert_array_equal(before,0)
            self.assertGreater(float(np.abs(after).sum()),0)
        a.predict(pixels,infos)
        for i,d in zip(infos,diagnostics):
            self.assertEqual(a.memory_diagnostics(i,include_cells=True),d)
        for i,(_,after) in zip(infos,first):
            np.testing.assert_array_equal(a.transition_bank(i,before=False,after=True)[1],after)
        a.clear_cache()
        infos[0].update(episode_id=2,step_id=0)
        infos[1]["step_id"]=1
        a.predict(pixels,infos)
        np.testing.assert_array_equal(a.transition_bank(infos[0],before=True,after=False)[0],0)
        np.testing.assert_array_equal(a.transition_bank(infos[1],before=True,after=False)[0],first[1][1])
        a.reset_memory()
        self.assertIsNone(a.memory_diagnostics(infos[1]))
        a.predict(pixels,infos)
        np.testing.assert_array_equal(a.transition_bank(infos[1],before=True,after=False)[0],0)

    def test_delayed_recall_probe_smoke(self):
        from argparse import Namespace
        from tools.memory_probe import run
        args=Namespace(device="cpu",seed=3,classes=3,hidden=8,slots=4,dimension=4,
                       updates=2,batch=4,eval_examples=5,threads=2,lr=.001,
                       tbptt=4,train_delays=[1,2],delays=[0,5],ablate=True,output=None)
        result=run(args)
        self.assertEqual(len(result["results"]),2)
        self.assertEqual(result["chance"],1/3)
        for row in result["results"]:
            self.assertTrue(np.isfinite(row["loss"]))
            self.assertEqual([r["examples"] for r in row["scores"]],[5,5])
            self.assertTrue(all(0<=r["accuracy"]<=1 for r in row["scores"]))
        self.assertIn("bank_ablated_accuracy",result["results"][1]["scores"][0])

    def test_previous_action_and_old_weight_migration(self):
        import tempfile
        import torch
        from cdda_agent import CDDAAgent
        from environment.model_adapter import ModelAdapter
        with tempfile.TemporaryDirectory() as tmp:
            model=CDDAAgent(num_actions=3,cnn_feature_size=8,gru_hidden_size=8)
            features=torch.randn(1,3,8)
            ids=torch.tensor([[-1,0,1]])
            a,_,_=model.recurrent_features(features)
            b,_,_=model.recurrent_features(features,previous_actions=ids)
            torch.testing.assert_close(a,b)
            old={k:v for k,v in model.state_dict().items() if not k.startswith(("action_embedding.","action_projection."))}
            path=Path(tmp)/"legacy.pt"
            torch.save(old,path)
            adapter=ModelAdapter("cdda_agent:create_model",3,"cpu",str(path),model_options=dict(cnn_feature_size=8,gru_hidden_size=8))
            for k,v in old.items():torch.testing.assert_close(v,adapter.model.state_dict()[k])
            with torch.no_grad():adapter.model.action_projection.weight.fill_(.02)
            c,_,_=adapter.model.recurrent_features(features,previous_actions=ids)
            d,_,_=adapter.model.recurrent_features(features,previous_actions=torch.tensor([[-1,1,0]]))
            torch.testing.assert_close(c[:,0],d[:,0])
            self.assertFalse(torch.allclose(c[:,1:],d[:,1:]))

    def test_manifest_and_adapter(self):
        from environment.model_adapter import ModelAdapter
        count = len(json.loads((AI / "config/actions.json").read_text(encoding="utf-8"))["actions"])
        adapter = ModelAdapter("cdda_agent:create_model", count, device="cpu")
        actions, values, log_probs = adapter.select(np.zeros((1, 10, 3, 480, 640), dtype=np.uint8))
        self.assertEqual(actions.shape, (1,))
        self.assertEqual(values.shape, (1,))
        self.assertEqual(log_probs.shape, (1,))
        self.assertTrue(0 <= actions[0] < count)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue(np.isfinite(log_probs).all())


if __name__ == "__main__":
    unittest.main()
