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

    def test_data_lease_and_nonmutating_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            data=root/"data"
            agent=root/"agent"
            game=root/"game"
            configs=agent/"ai/config"
            configs.mkdir(parents=True)
            game.mkdir()
            (game/"cataclysm-tiles.exe").touch()
            launcher.atomic_json(configs/"environment.json", {"executable":"default","instance_count":4})
            for name in ("rewards.json","character.json"):
                launcher.atomic_json(configs/name, {})
            with launcher.data_lease(data):
                with self.assertRaises(RuntimeError):
                    with launcher.data_lease(data):
                        pass
                p=launcher.configure_data(root,agent,game)
                custom={"executable":"old-game","instance_count":7,"extra":"preserve until launch"}
                launcher.atomic_json(p,custom)
                before=p.read_bytes()
                launcher.configure_data(root,agent,game,update_existing=False)
                self.assertEqual(p.read_bytes(),before)
            with launcher.data_lease(data):
                launcher.configure_data(root,agent,game)
            cfg=launcher.read_json(p)
            self.assertEqual(cfg["instance_count"],7)
            self.assertEqual(cfg["executable"],str(game/"cataclysm-tiles.exe"))

    def test_active_paths_are_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            def asset(kind):
                return dict(version="a"*40,sha256="b"*64,size=1,
                            url=f"https://github.com/{launcher.REPO}/releases/download/ai-package-"+("a"*40)+f"/{kind}-"+("a"*40)+".zip")
            manifest=dict(format=1,agent=asset("agent"),game=asset("game"),
                          python="3.12.10",torch="2.7.1",backends=["cpu"])
            agent=root/"agent"/manifest["agent"]["version"]
            game=root/"game"/manifest["game"]["version"]
            (agent/"ai/tools").mkdir(parents=True)
            (agent/"ai/tools/agent_gui.py").touch()
            game.mkdir(parents=True)
            for path,key in ((agent,"agent"),(game,"game")):
                launcher.atomic_json(path/".installed.json",manifest[key])
            python=root/"runtime"/launcher.runtime_version(manifest,"cpu",agent)/"Scripts/python.exe"
            python.parent.mkdir(parents=True)
            python.touch()
            state=dict(manifest=manifest,backend="cpu",agent=str(agent),game=str(game),
                       python=str(python),config=str(root/"data/environment.json"))
            self.assertEqual(launcher.validate_active(root,state),(agent,game,python))
            with self.assertRaises(ValueError):
                launcher.validate_active(root,dict(state,python=str(root/"external.exe")))
            launcher.atomic_json(agent/".installed.json",{"sha256":"wrong"})
            with self.assertRaises(ValueError):
                launcher.validate_active(root,state)

    def test_download_url_and_redirect_policy(self):
        import urllib.request
        from unittest.mock import patch
        good="https://github.com/Peromin23/Cataclysm-DDA-AI/releases/download/test/agent.zip"
        for url in (good,"https://api.github.com/repos/example/test",
                    "https://release-assets.githubusercontent.com/example",
                    "https://www.python.org/ftp/python/test.exe"):
            self.assertEqual(launcher.validate_download_url(url),url)
        for url in ("file:///tmp/test", "http://github.com/test",
                    "https://github.com.evil.example/test",
                    "https://evil.example/test","https://user@github.com/test",
                    "https://github.com:444/test"):
            with self.assertRaises(ValueError):launcher.validate_download_url(url)
            with self.assertRaises(ValueError):launcher.TrustedRedirect().redirect_request(
                urllib.request.Request(good),None,302,"",{},url)
        with patch("urllib.request.build_opener") as opener:
            with self.assertRaises(ValueError):launcher.request("file:///tmp/test")
            opener.assert_not_called()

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


class QualificationTests(unittest.TestCase):
    def test_bad_candidate_never_installs_and_records_failure(self):
        import json
        from unittest.mock import patch
        import qualify_distribution
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            def asset(kind, revision):
                return dict(version=revision, sha256="b"*64, size=1, display_version="0.2.3",
                            url=f"https://github.com/{launcher.REPO}/releases/download/ai-v0.2.3/CDDA-AI-{kind}-v0.2.3.zip")
            m=dict(format=2,release_version="0.2.3",installer_version="1.1.4",
                   agent=asset("Agent","a"*40),game=asset("Game","c"*40),
                   python="3.12.10",torch="2.14.1",backends=["cpu"])
            (out/"CDDA-AI-Agent-v0.2.3.zip").write_bytes(b"x")
            with patch.object(launcher,"install") as install:
                with self.assertRaisesRegex(RuntimeError,"SHA-256"):
                    qualify_distribution.qualify(out,m,"a"*40)
                install.assert_not_called()
            self.assertEqual(json.loads((out/"qualification.json").read_text(encoding="utf-8"))["status"],"failed")
