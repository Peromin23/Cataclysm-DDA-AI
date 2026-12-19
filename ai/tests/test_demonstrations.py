"""Round-trip demonstrations and real tiny offline BC; no CDDA executable."""
import importlib.util
import tempfile
from pathlib import Path
import sys
import unittest
from threading import Event
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from environment.demonstrations import DemoWriter,FRAME_SHAPE,iter_chunks,list_demos,read_meta,split_demos
from environment.human_input import action_from_key
from environment.env import load_manifest
from environment.behavior_cloning import BCConfig,Cancelled,train


def info(step,episode=1,seed=123):
    return dict(instance_id="15001",generation_id="g",episode_id=episode,step_id=step,
                capture_profile_id="p",seed=seed,input_source="ai" if step else "initial",
                reward_breakdown={"state":.25},game_elapsed_seconds=2)


def recording(root,episode=1,seed=123,n=3,start=0):
    before=np.full(FRAME_SHAPE,episode,np.uint8)
    w=DemoWriter(root,info(start,episode,seed),before,chunk_size=2,min_free_bytes=0)
    for i in range(n):
        after=np.full(FRAME_SHAPE,i+20,np.uint8)
        row=(after[None],.25,i==n-1,False,info(start+i+1,episode,seed))
        w.append(before,info(start+i,episode,seed),i%2,row)
        before=after
    w.close("death")
    return w.path


class DemoTests(unittest.TestCase):
    def test_roundtrip_and_group_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=recording(tmp,1,123,start=7)
            b=recording(tmp,2,123)
            c=recording(tmp,3,456)
            m=read_meta(a)
            self.assertEqual(m["steps"],3)
            self.assertEqual(m["start_step"],7)
            self.assertEqual(m["source"],"human")
            self.assertEqual(len(m["chunks"]),2)
            d,e=list(iter_chunks(a))
            np.testing.assert_array_equal(d["actions"],[0,1])
            np.testing.assert_array_equal(d["steps"],[7,8])
            np.testing.assert_array_equal(d["frames"][-1],e["frames"][0])
            self.assertEqual(int(d["frames"][0,0,0,0]),1)
            self.assertEqual(int(e["frames"][-1,0,0,0]),22)
            self.assertTrue(e["terminated"][-1])
            self.assertEqual(len(list_demos(tmp)),3)
            train_set,val_set=split_demos([a,b,c,a],.2,42)
            self.assertFalse({m["seed"] for _,m in train_set}&{m["seed"] for _,m in val_set})
            self.assertEqual(len(train_set)+len(val_set),3)
            with self.assertRaises(ValueError):
                split_demos([a,b],.2,1)
            self.assertEqual(len(split_demos([a],0,1)[0]),1)
            # Unindexed file (interrupted publication) is never treated as training data.
            (a/"chunk-00000002.npz").write_bytes(b"unfinished")
            self.assertEqual(sum(len(x["actions"]) for x in iter_chunks(a)),3)

    def test_reject_unconfirmed_and_noncontiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            x=np.zeros(FRAME_SHAPE,np.uint8)
            w=DemoWriter(tmp,info(0),x,chunk_size=2,min_free_bytes=0)
            for invalid in (dict(info(2)),dict(info(1),synthetic_terminal=True),
                            dict(info(1),generation_id="another"),dict(info(1),input_source="manual")):
                with self.assertRaises(ValueError):
                    w.append(x,info(0),0,(x[None],0.,False,False,invalid))
            w.close()
            self.assertEqual(list_demos(tmp),[])

    def test_keyboard_manifest(self):
        ids={a["name"]:a["id"] for a in load_manifest()[0]}
        for key,char,state,name in (("a","a",0,"a"),("A","A",1,"A"),
                 ("exclam","!",1,"!"),("Up","",0,"UP"),("KP_Up","8",0,"KP_8"),
                 ("Return","\\r",0,"ENTER"),("F11","",0,"F11"),("Tab","\\t",0,"TAB")):
            self.assertEqual(action_from_key(key,char,state),ids[name])
        for key,char,state in (("a","a",4),("a","a",8),("ISO_Left_Tab","",1),("Cyrillic_a","а",0),("Shift_L","",1)):
            self.assertIsNone(action_from_key(key,char,state))


@unittest.skipUnless(importlib.util.find_spec("torch"),"optional torch")
class BCTests(unittest.TestCase):
    def test_auxiliary_bc_with_ppo(self):
        import torch
        from environment.model_adapter import ModelAdapter
        from environment.ppo import PPOTrainer,PPOConfig
        with tempfile.TemporaryDirectory() as tmp:
            demo=recording(tmp,n=2)
            count=len(load_manifest()[0])
            adapter=ModelAdapter("cdda_agent:create_model",count,"cpu",model_options=dict(cnn_feature_size=8,gru_hidden_size=8))
            adapter.model.cnn=torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d((1,1)),torch.nn.Flatten(),torch.nn.Linear(3,8))
            trainer=PPOTrainer(adapter,PPOConfig(horizon=2,epochs=1,minibatch=2,sequence_length=2,bc_coef=.2),1)
            signature=trainer.configure_expert([demo],["p"])
            self.assertEqual(len(signature),1)
            self.assertEqual(len(signature[0]["sha256"]),64)
            x=np.zeros((10,)+FRAME_SHAPE,np.uint8)
            for i in range(2):
                a,b=info(i),info(i+1)
                a["previous_action"]=i-1
                b["previous_action"]=i
                logits,v=adapter.predict(x[None],[a])
                lp=torch.distributions.Categorical(logits=logits).log_prob(torch.tensor([i]))
                y=np.concatenate((x[1:],np.full((1,)+FRAME_SHAPE,i+1,np.uint8)))
                trainer.record(0,x,a,(y,.25,i==1,False,b),i,float(v.item()),float(lp.item()))
                x=y
            result=trainer.update()
            self.assertGreater(result["bc_loss"],0)
            self.assertEqual(trainer.trained_steps,2)

    def test_ppo_resume_after_moving_expert_recordings(self):
        from environment.agent_session import AgentSession
        from test_agent_session import FakeManager
        class Manager(FakeManager):
            def info(self, i):
                return dict(super().info(i), capture_profile_id="p")
        with tempfile.TemporaryDirectory() as tmp:
            a,b=recording(tmp,1,1,n=1),recording(tmp,2,2,n=1)
            session=AgentSession(manager_factory=Manager)
            opts=dict(policy="training", device="cpu",checkpoint_directory=tmp,
                      training_options=dict(bc_coef=.1,horizon=1,minibatch=2,epochs=1),
                      autonomy_options=dict(min_ram_mib=0,min_disk_mib=0),
                      replay_options=dict(enabled=False),
                      inference_options=dict(model_options=dict(cnn_feature_size=8,gru_hidden_size=8,
                                                                  adaptive_pool_size=(1,1))))
            try:
                session.start({},**opts,demonstration_paths=[a,b])
                session.step()
                cp=session.stop()["checkpoint"]
                moved=a.rename(Path(tmp)/"moved")
                session.start({},**opts,demonstration_paths=[b,moved],resume=cp)
                self.assertEqual(session.trainer.updates,1)
                self.assertEqual([p for p,_ in session.trainer.expert_items],[moved,b])
                session.step()
                self.assertEqual(session.trainer.updates,2)
                session.rollback(cp)
                self.assertEqual(session.trainer.updates,1)
            finally:
                session.close()

    def test_epoch_resume(self):
        from threading import Event
        with tempfile.TemporaryDirectory() as tmp:
            a=recording(tmp,1,111,n=2)
            b=recording(tmp,2,222,n=2)
            out=Path(tmp)/"resumed.pt"
            options=dict(cnn_feature_size=8,gru_hidden_size=8,adaptive_pool_size=(1,1))
            cfg=BCConfig(epochs=2,sequence_length=2,microbatch=1,validation_fraction=.5,seed=7)
            cancel=Event()
            def progress(row):
                if row["phase"]=="metrics" and row["epoch"]==1:cancel.set()
            with self.assertRaises(Cancelled):
                train([a,b],out,config=cfg,device="cpu",model_options=options,cancel=cancel,progress=progress)
            cp=out.with_suffix(".pt.bc-resume.pt")
            self.assertTrue(cp.is_file())
            self.assertFalse(out.is_file())
            from environment.library import model_info
            details=model_info(cp)
            self.assertEqual(details["bc_config"]["epochs"],2)
            self.assertEqual(details["precision"],"fp32")
            moved=a.rename(Path(tmp)/"relocated")
            with self.assertRaisesRegex(ValueError,"запись отсутствует"):
                train([moved],out,config=cfg,device="cpu",model_options=options,resume=str(cp))
            from dataclasses import replace
            with self.assertRaisesRegex(ValueError,"learning_rate"):
                train([b,moved],out,config=replace(cfg,learning_rate=.01),device="cpu",model_options=options,resume=str(cp))
            result=train([b,moved],out,config=cfg,device="cpu",model_options=options,resume=str(cp))
            self.assertIn(str(moved),result["train"]+result["validation"])
            self.assertEqual(model_info(out)["metadata"]["observation_shape"],[10,*FRAME_SHAPE])
            import torch
            uninterrupted=Path(tmp)/"baseline.pt"
            train([moved,b],uninterrupted,config=cfg,device="cpu",model_options=options)
            reference=torch.load(uninterrupted,weights_only=True)
            for name,tensor in torch.load(out,weights_only=True).items():
                torch.testing.assert_close(tensor,reference[name],rtol=0,atol=0)
            self.assertEqual([x["epoch"] for x in result["epochs"]],[1,2])
            self.assertFalse(cp.exists())
            self.assertTrue(out.is_file())

    def test_train_export_and_cancel(self):
        import torch
        from environment.model_adapter import ModelAdapter
        with tempfile.TemporaryDirectory() as tmp:
            a=recording(tmp,1,111,n=2)
            b=recording(tmp,2,222,n=2)
            options=dict(cnn_feature_size=8,gru_hidden_size=8,adaptive_pool_size=(1,1),
                         memory_enabled=True,memory_slots=4,memory_dimension=4)
            cfg=BCConfig(epochs=1,sequence_length=2,microbatch=1,validation_fraction=.5,seed=7)
            factory="cdda_agent:create_model"
            count=len(load_manifest()[0])
            initial=ModelAdapter(factory,count,"cpu",seed=7,model_options=options)
            output=Path(tmp)/"trained.pt"
            report=train([a,b],output,config=cfg,device="cpu",model_options=options)
            self.assertEqual(report["train_steps"],2)
            self.assertEqual(report["validation_steps"],2)
            self.assertEqual(report["selected_epoch"],1)
            self.assertTrue(output.is_file() and output.with_suffix(".pt.json").is_file())
            actual=ModelAdapter(factory,count,"cpu",checkpoint=str(output),model_options=options)
            self.assertFalse(torch.equal(initial.model.actor_critic.actor.weight,actual.model.actor_critic.actor.weight))
            self.assertFalse(torch.equal(initial.model.memory_bank.write_value.weight,actual.model.memory_bank.write_value.weight))
            self.assertTrue(torch.equal(initial.model.actor_critic.critic.weight,actual.model.actor_critic.critic.weight))
            cancel=Event()
            cancel.set()
            with self.assertRaises(Cancelled):
                train([a,b],Path(tmp)/"cancelled.pt",config=cfg,device="cpu",cancel=cancel,model_options=options)
            self.assertFalse((Path(tmp)/"cancelled.pt").exists())

if __name__=="__main__":
    unittest.main()
