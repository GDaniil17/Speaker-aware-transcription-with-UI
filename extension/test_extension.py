import contextlib
import json
import shutil
import subprocess
import threading
import time
import unittest
import wave
from http.client import HTTPConnection
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

import server
from build import ROOT


class ExtensionTests(unittest.TestCase):
    def test_build(self):
        for browser in ("chromium", "firefox"):
            with ZipFile(ROOT / "dist" / (browser + ".zip")) as bundle:
                self.assertIsNone(bundle.testzip())
                manifest = json.loads(bundle.read("manifest.json"))
                self.assertEqual(manifest["host_permissions"], ["http://127.0.0.1/*"])
                self.assertIn(
                    "scripts" if browser == "firefox" else "service_worker", manifest["background"]
                )
                self.assertEqual(
                    set(bundle.namelist()),
                    {"manifest.json", "popup.html", "popup.js", "background.js", "player.js"},
                )
                self.assertIn(b"function paired(", bundle.read("player.js"))
                if shutil.which("node"):
                    for path in bundle.namelist():
                        if path.endswith(".js"):
                            subprocess.run(["node", "--check"], input=bundle.read(path), check=True)

    @unittest.skipUnless(shutil.which("node"), "Node is not installed")
    def test_read_ahead(self):
        checks = r"""
const assert=require('node:assert');
const base='https://a.example/v/index.m3u8';
const media=n=>'#EXTM3U\n'+'#EXTINF:6.0,\nseg.ts\n'.repeat(n)+'#EXT-X-ENDLIST';
const {segments}=parseHls(media(40),base);
assert.equal(segments[2].url,'https://a.example/v/seg.ts');
assert.equal(segments[2].start,12);
assert.equal(parseHls('<html>',base),null);
assert.equal(parseHls(media(2).replace('#EXT-X-ENDLIST',''),base),null);
assert.equal(parseHls(media(2).replace('#EXTINF','#EXT-X-KEY:METHOD=AES-128,URI="k"\n#EXTINF'),base),null);
const master='#EXTM3U\n#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="a",NAME="x, y",DEFAULT=YES,'+
 'URI="en.m3u8"\n'+
 '#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="a",NAME="z",URI="ja.m3u8"\n'+
 '#EXT-X-STREAM-INF:BANDWIDTH=900\nhi.m3u8\n#EXT-X-STREAM-INF:BANDWIDTH=100\nlo.m3u8';
const url=s=>'https://a.example/v/'+s;
assert.deepEqual(parseHls(master,base).playlists,[url('en.m3u8'),url('lo.m3u8')]);
assert.deepEqual(parseHls(master,base,[url('en.m3u8'),url('ja.m3u8')]).playlists[0],url('ja.m3u8'));
const done=new Set();
let b=nextBlock(segments,done,13);
assert.deepEqual([b.from,b.start,b.end],[2,12,24]);
for(let i=b.from;i<b.to;i++)done.add(i);
b=nextBlock(segments,done,13);
assert.equal(b.start,24);
for(let i=0;i<40;i++)done.add(i);
assert.equal(nextBlock(segments,done,13),null);
const rows=[{start:1,end:2,text:'a'},{start:2.2,end:3,text:'b'}];
assert.deepEqual([0.5,1,2.1,2.3,3.5,3.7].map(t=>textAt(rows,t)),['','a','a','b','b','']);
"""
        code = (ROOT / "browser/ahead.js").read_text(encoding="utf8") + checks
        subprocess.run(["node", "-"], input=code.encode(), check=True)

    def test_media_decoding(self):
        stream = BytesIO()
        with wave.open(stream, "wb") as wav:
            wav.setparams((2, 2, 48000, 0, "NONE", ""))
            wav.writeframes(bytes(48000 * 4))
        pcm = server.decode(["-i", "pipe:0"], stream.getvalue())
        self.assertAlmostEqual(len(pcm), 32000, delta=200)
        with self.assertRaises(subprocess.SubprocessError):
            server.decode(["-i", "pipe:0"], b"#EXTM3U\n#EXTINF:1,\nfile:///etc/hosts\n")
        item = {"url": "http://127.0.0.1/a.mp4", "start": 0, "duration": 8, "referer": "x"}
        for bad in ({}, {"duration": 900}, {"referer": "a\r\nb"}):
            with self.assertRaises(ValueError):
                server.decode_url(json.dumps(item | bad))

    def test_silence_filter(self):
        rows = [
            {"start": 0, "end": 7.4, "text": "speech"},
            {"start": 8, "end": 30, "text": "invented"},
        ]
        fitted = server.fit_to_speech(rows, [(5.7, 7.3)])
        self.assertEqual([r["text"] for r in fitted], ["speech"])
        self.assertAlmostEqual(fitted[0]["start"], 5.5)
        self.assertAlmostEqual(fitted[0]["end"], 7.4)
        self.assertEqual(server.speech_spans(bytes(96000)), [])
        self.assertEqual(
            server.speech_pieces([(0.2, 3), (4, 6), (12, 23.9)], 24), [(0, 6.4), (11.6, 24)]
        )

    def test_gigaam_detector(self):
        import numpy as np

        from vad.gigaam import speech_probs

        self.assertEqual(server.gigaam_spans(bytes(96000)), [])
        self.assertEqual(server.gigaam_spans(b""), [])
        # Independent 10-second windows and one probability per 40 ms.
        self.assertEqual(len(speech_probs(np.zeros(16000 * 24, dtype=np.float32))), 600)
        server.validate("cohere", "ja", "gigaam")
        with self.assertRaises(ValueError):
            server.validate("cohere", "ja", "other")

    def test_speech_only_decoding(self):
        spans = [(1, 2), (8, 9)]
        rows = [{"start": 0.4, "end": 1.4, "text": "x"}]
        with (
            patch.object(server, "gigaam_spans", return_value=spans),
            patch.object(server, "release_other"),
            patch("speaker_engine.engines.cohere.load_model", return_value=(None, MagicMock())),
            patch.object(server, "decode_speech", return_value=rows) as decode,
        ):
            result = server.recognize(b"\1\0" * 16000 * 12, "cohere", "en", "gigaam")
        self.assertEqual([round(r["start"], 2) for r in result], [1.0, 8.0])
        self.assertEqual(decode.call_count, 2)

    def test_model_loading(self):
        loader = server.Loader()
        with (
            patch.object(server, "recognize", return_value=[]) as recognize,
            patch.object(loader, "download", side_effect=[OSError("offline"), None]),
            patch.object(server, "ROOT", Path(self.enterContext(TemporaryDirectory()))),
            contextlib.redirect_stdout(StringIO()),
            contextlib.redirect_stderr(StringIO()),
        ):

            def settle(stage):
                for _ in range(200):
                    if loader.info["stage"] == stage:
                        return
                    time.sleep(0.01)
                self.fail(loader.info)

            loader.request("cohere")
            settle("error")
            self.assertFalse(loader.ready("cohere"))
            loader.request("cohere")
            settle("ready")
            recognize.assert_called_once()
            self.assertTrue(loader.ready("cohere"))
            self.assertFalse(loader.ready("whisper"))

    def test_local_only(self):
        with server.ThreadingHTTPServer((server.HOST, 0), server.Handler) as http:
            http.key = "test"
            thread = threading.Thread(target=http.serve_forever)
            thread.start()
            try:
                with (
                    patch.object(server, "PORT", http.server_port),
                    patch.object(server, "recognize", return_value=[]) as recognize,
                    patch.object(server, "LOADER") as loader,
                ):

                    def send(data, key="test", host=None):
                        headers = {
                            "Authorization": "Bearer " + key,
                            "Model": "whisper",
                            "Language": "ja",
                        }
                        if host:
                            headers["Host"] = host
                        conn = HTTPConnection(*http.server_address, timeout=3)
                        conn.request("POST", "/pcm", data, headers)
                        reply = conn.getresponse()
                        reply.read()
                        conn.close()
                        return reply.status

                    loader.info = {"text": "Loading", "stage": "load"}
                    audio = bytes(96000)
                    loader.ready.return_value = False
                    self.assertEqual(send(audio), 503)
                    loader.request.assert_called_once_with("whisper")
                    loader.ready.return_value = True
                    self.assertEqual(send(audio, key="wrong"), 403)
                    self.assertEqual(send(audio, host="example.org"), 403)
                    self.assertEqual(send(bytes(160002)), 400)
                    self.assertEqual(send(bytes(3201)), 400)
                    self.assertEqual(send(audio), 200)
                    recognize.assert_called_once_with(audio, "whisper", "ja", "")
            finally:
                http.shutdown()
                thread.join()
