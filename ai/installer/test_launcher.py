import tempfile
from pathlib import Path
import unittest
import zipfile
import launcher


class LauncherTests(unittest.TestCase):
    def test_json_is_bounded_and_unambiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"config.json"
            p.write_bytes(b'{"version": 1}')
            self.assertEqual(launcher.read_json(p),{"version":1})
            for raw in (b'{"version":1,"version":2}', b'{"value":NaN}',
                        b'{"value":Infinity}', b'{"value":1e999}'):
                p.write_bytes(raw)
                with self.assertRaises(ValueError):launcher.read_json(p)
            with p.open("wb") as stream:
                stream.truncate(launcher.JSON_LIMIT+1)
            with self.assertRaises(ValueError):launcher.read_json(p)

    def test_extract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            z=root/"test.zip"
            with zipfile.ZipFile(z,"w") as f:f.writestr("ai/test.py","abc")
            launcher.unpack(z,root/"ok")
            self.assertEqual((root/"ok/ai/test.py").read_text(),"abc")
            with zipfile.ZipFile(z,"w") as f:f.writestr("../escape","bad")
            with self.assertRaises(ValueError):launcher.unpack(z,root/"bad")
            self.assertFalse((root/"escape").exists())

    def test_manifest(self):
        tag="ai-package-"+"a"*40
        def a(kind):
            return dict(version="a"*40,sha256="b"*64,size=1,
                        url=f"https://github.com/{launcher.REPO}/releases/download/{tag}/{kind}-"+("a"*40)+".zip")
        m=dict(format=1,agent=a("agent"),game=a("game"),python="3.12.10",torch="2.7.1",backends=["cpu"])
        self.assertEqual(launcher.validate_manifest(m),m)
        m["agent"]["url"]="https://example.com/evil.zip"
        with self.assertRaises(ValueError):launcher.validate_manifest(m)


    def test_readable_manifest_and_order(self):
        def a(kind,version,tag):
            return dict(version="a"*40,display_version=version,sha256="b"*64,size=1,
                        url=f"https://github.com/{launcher.REPO}/releases/download/{tag}/CDDA-AI-{kind}-v{version}.zip")
        m=dict(format=2,release_version="0.2.1",installer_version="1.1.0",
               agent=a("Agent","0.2.1","ai-v0.2.1"),game=a("Game","0.1.0","ai-v0.2.0"),
               python="3.12.10",torch="2.7.1",backends=["cpu"])
        self.assertEqual(launcher.validate_manifest(m),m)
        self.assertGreater(launcher.release_key(dict(tag_name="ai-v0.2.10")),
                           launcher.release_key(dict(tag_name="ai-v0.2.9")))
        m["game"]["display_version"]="0.1.1"
        with self.assertRaises(ValueError):launcher.validate_manifest(m)
