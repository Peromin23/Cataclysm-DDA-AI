"""Portable demo archives, conservative deletion and persistent queue."""
import tempfile
import time
from pathlib import Path
import sys
import unittest
import zipfile
import json
from threading import Event
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from environment.library import (export_demos,import_demos,annotate_demo,demo_annotation,
    cleanup,cleanup_candidates,delete_demo,delete_world,stopped_worlds,resource_inventory)
from environment.demonstrations import read_meta,iter_chunks,atomic_json
from environment.experiment_queue import ExperimentQueue
from test_demonstrations import recording

class LibraryTests(unittest.TestCase):
    def test_archive_roundtrip_and_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=recording(root/"demos",n=2)
            annotate_demo(a,"Food","Find water",["food"])
            out=root/"demo.zip"
            export_demos([a],out)
            b=Path(import_demos(out,root/"imported")[0])
            self.assertEqual(read_meta(b)["steps"],2)
            self.assertEqual(demo_annotation(b)["title"],"Food")
            self.assertEqual(sum(len(x["actions"]) for x in iter_chunks(b)),2)
            evil=root/"evil.zip"
            with zipfile.ZipFile(evil,"w") as z:
                z.writestr("../escaped.txt","bad")
            with self.assertRaises(ValueError):import_demos(evil,root/"imported")
            self.assertFalse((root/"escaped.txt").exists())
            delete_demo(a,root)
            self.assertFalse(a.exists())
            self.assertTrue(b.exists())

    def test_retention_and_stopped_worlds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            r=root/"checkpoints"/"run"
            r.mkdir(parents=True)
            p=[r/f"update-{i:012d}-aaaaaaaa.pt" for i in range(4)]
            for i,f in enumerate(p):
                f.write_bytes(b"x")
                import os
                os.utime(f,(100+i,100+i))
            best=r/"best.pt";best.write_bytes(b"x")
            world=root/"instances"/"15001"/("a"*32);world.mkdir(parents=True)
            atomic_json(world/".cdda-ai-stopped.json",dict(format="cdda-ai-owned-world-v1",
                        generation=world.name,port=15001,keep_worlds=False,ended=1))
            kept=root/"instances"/"15001"/("b"*32);kept.mkdir()
            atomic_json(kept/".cdda-ai-stopped.json",dict(format="cdda-ai-owned-world-v1",
                        generation=kept.name,port=15001,keep_worlds=True,ended=1))
            active=root/"instances"/"15001"/("c"*32);active.mkdir()
            self.assertEqual(set(cleanup_candidates(root,keep=1,protected=[p[0]],world_days=1)),{p[1],p[2],world})
            cleanup(root,keep=1,protected=[p[0]],world_days=1)
            self.assertTrue(best.exists() and p[0].exists() and p[3].exists() and kept.exists() and active.exists())
            self.assertFalse(world.exists())
            with self.assertRaises(ValueError):delete_world(active,root,allow_kept=True)
            with self.assertRaises(ValueError):delete_world(kept,root)
            delete_world(kept,root,allow_kept=True)
            self.assertTrue(resource_inventory(root))

    def test_queue_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            q=ExperimentQueue(tmp)
            s=dict(config={"instance_count":1},checkpoint="old.pt",training_options={"horizon":2})
            j=q.add("A",s,2,3,7)
            s["config"]["instance_count"]=5
            self.assertEqual(j["settings"]["config"]["instance_count"],1)
            self.assertEqual(q.protected(),["old.pt"])
            q.jobs[0]["status"]="running";q.save()
            q=ExperimentQueue(tmp)
            self.assertEqual(q.jobs[0]["status"],"interrupted")
            q.remove([j["id"]])
            self.assertEqual(ExperimentQueue(tmp).jobs,[])

if __name__=="__main__":
    unittest.main()
