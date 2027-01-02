#!/usr/bin/env python3
"""Unit tests, without a model or network: python triage/laptop/test_laptop.py

This file also plays llama-server: the tests start it with the same arguments as the real one.
"""
import contextlib
import email
import hashlib
import http.server
import io
import json
import os
import pathlib
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import urllib.response
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import container  # noqa: E402
import laptop  # noqa: E402
import llama  # noqa: E402
import pipeline  # noqa: E402
import prompts  # noqa: E402
import test_triage  # noqa: E402
from check import STDLIB  # noqa: E402
from test_triage import CANARY, Answers, adv  # noqa: E402


def play_llama_server(args):
    folder, key, host = pathlib.Path(os.environ["FAKE_FOLDER"]), os.environ.get("LLAMA_API_KEY"), args[args.index("--host") + 1]
    with open(folder / "starts.jsonl", "a") as f:
        f.write(json.dumps({"args": args, "env": sorted(k for k in os.environ if k.startswith(("LLAMA", "GGML")))}) + "\n")
    if (folder / "no start").exists():
        print(f"vk::Device::allocateMemory: ErrorOutOfDeviceMemory {CANARY}", flush=True)
        os._exit(1)
    ready = time.time() + 0.5

    class Handler(http.server.BaseHTTPRequestHandler):
        def reply(self, status, data):
            data = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

        def do_GET(self):
            self.reply(200 if time.time() > ready else 503, {})

        def do_POST(self):
            if key and self.headers.get("Authorization") != f"Bearer {key}":
                return self.reply(401, {})
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with open(folder / "requests.jsonl", "a") as f:
                f.write(json.dumps(body) + "\n")
            text = body["messages"][1]["content"]
            if "crash always" in text or ("crash once" in text and not (folder / "crashed").exists()):
                (folder / "crashed").touch()
                os._exit(3)
            if "too long" in text:
                return self.reply(400, {"error": {"type": "exceed_context_size_error", "message": text}})
            if "slow" in text:
                time.sleep(30)
            if "effect" in body["response_format"]["json_schema"]["schema"]["properties"]:
                answer = {"explanation": CANARY, "effect": "runs_code", "chosen_by_caller": True}
            else:
                answer = {**Answers.good, "explanation": CANARY, "package": CANARY, "functions": [{"module": "evil.mod", "name": "run"}, {"module": CANARY, "name": CANARY}]}
            self.reply(200, {"choices": [{"message": {"content": CANARY if "unreadable" in text else json.dumps(answer), "reasoning_content": CANARY}, "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": 20, "completion_tokens": 10}, "timings": {"cache_n": 12, "prompt_n": 8, "prompt_ms": 1.5, "predicted_n": 10, "predicted_ms": 2}})
    if host.endswith(".sock"):
        type("SocketFile", (socketserver.ThreadingMixIn, socketserver.UnixStreamServer), {})(host, Handler).serve_forever()
    http.server.ThreadingHTTPServer((host, int(args[args.index("--port") + 1])), Handler).serve_forever()


def gguf(path, tokens):
    """A file with nothing but the header of a model."""
    text = lambda s: struct.pack("<Q", len(s.encode())) + s.encode()
    parts = [text("general.architecture") + struct.pack("<I", 8) + text("qwen4"), text("some.number") + struct.pack("<II", 4, 7),
             text("some.list") + struct.pack("<IIQ2f", 9, 6, 2, 1, 2), text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens)) + b"".join(map(text, tokens)),
             text("tokenizer.ggml.token_type") + struct.pack(f"<IIQ{len(tokens)}i", 9, 5, len(tokens), *tokens.values())]
    pathlib.Path(path).write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(parts)) + b"".join(parts))


class WithServer(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.folder = pathlib.Path(d.name)
        gguf(self.folder / "model.gguf", {"the": 1, "<|im_start|>": 3, "<think>": 4, "<|new token|>": 4, "\n": 4})
        popen = subprocess.Popen
        for patch in (mock.patch.dict(os.environ, {"FAKE_FOLDER": d.name, "LLAMA_ARG_HOST": "0.0.0.0", "GGML_VK_DISABLE_COOPMAT": "1"}),
                      mock.patch.object(llama.subprocess, "Popen", lambda command, **k: popen([sys.executable, __file__, "llama-server", *command[1:]], **k))):
            patch.start()
            self.addCleanup(patch.stop)
        self.model_ = llama.Model("Test model", "", "", [("x/model.gguf", 1, "")], laptop.QWEN4, ("--lazy-mode", "on"))

    def server(self, **options):
        return llama.Server("llama-server", self.folder / "model.gguf", self.model_, self.folder / "logs/llama.log", **options)

    def read(self, name):
        return [json.loads(line) for line in (self.folder / name).read_text().splitlines()]

    @staticmethod
    def job(*texts):
        return {"schema": prompts.READ_SCHEMA, "effort": "low", "max_tokens": 1400, "items": [{"id": t, "system": "S", "user": t} for t in texts]}


class Model(WithServer):
    def test_questions(self):
        with self.server(at_once=2) as s, contextlib.redirect_stdout(io.StringIO()):
            got = {a["id"]: a for a in s.ask("read", self.job("a", "b", "too long", "c"))}
            with self.assertRaises(urllib.error.HTTPError) as e:  # another program on this computer doesn't know the key
                urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f"http://127.0.0.1:{s.port}/v1/chat/completions", b"{}")
            e.exception.close()
            process = s.process
        self.assertEqual(e.exception.code, 401)
        self.assertIsNotNone(process.poll())
        self.assertEqual({k: (a["finish"], a["tokens_in"]) for k, a in got.items()}, {"a": ("stop", 20), "b": ("stop", 20), "c": ("stop", 20), "too long": ("too_long", 0)})
        self.assertEqual(s.work["cache_n"], 36)
        start, asked = self.read("starts.jsonl"), self.read("requests.jsonl")[0]
        self.assertEqual(start[0]["args"][start[0]["args"].index("--host") + 1], "127.0.0.1")
        self.assertEqual(start[0]["env"], ["GGML_VK_DISABLE_COOPMAT", "LLAMA_API_KEY"])  # the user's own settings are left out, except for the driver's
        self.assertNotIn(s.key, " ".join(start[0]["args"]))  # other programs can see the arguments
        self.assertEqual((asked["temperature"], asked["chat_template_kwargs"], asked["reasoning_budget_tokens"]), (0, {"reasoning_effort": "low"}, 900))
        self.assertEqual(asked["response_format"]["json_schema"]["schema"], prompts.READ_SCHEMA)

    def test_control_tokens_are_refused(self):
        with self.server() as s:
            got = {a["id"]: a["finish"] for a in s.ask("read", self.job("plain\ntext", "x <|new token|> y", "<think>"))}
        self.assertEqual(got, {"plain\ntext": "stop", "x <|new token|> y": "control_tokens", "<think>": "control_tokens"})
        self.assertEqual(len(self.read("requests.jsonl")), 1)

    def test_restarts_after_a_crash(self):
        log = io.StringIO()
        with self.server(at_once=2) as s, contextlib.redirect_stdout(log):
            got = {a["id"]: a["finish"] for a in s.ask("read", self.job("a", "crash once", "b", "c"))}
        self.assertEqual(got, dict.fromkeys(("a", "b", "c", "crash once"), "stop"))
        self.assertEqual(len(self.read("starts.jsonl")), 2)
        self.assertEqual(log.getvalue(), "  llama-server stopped; starting it again\n")

    def test_a_question_that_always_crashes_is_given_up(self):
        with self.server(at_once=1) as s, contextlib.redirect_stdout(io.StringIO()):
            got = {a["id"]: a["finish"] for a in s.ask("read", self.job("crash always", "b"))}
        self.assertEqual(got, {"crash always": "error", "b": "stop"})

    def test_failed_start_says_why(self):
        (self.folder / "no start").touch()
        with self.assertRaises(SystemExit) as e:
            self.server().__enter__()
        self.assertIn("enough memory", str(e.exception))
        self.assertNotIn(CANARY, str(e.exception))

    def test_interruption_ends_the_server(self):
        s = self.server(at_once=1)
        with self.assertRaises(KeyboardInterrupt), s:
            for _ in s.ask("read", self.job("a", "slow")):
                raise KeyboardInterrupt
        self.assertIsNotNone(s.process.poll())


class Commands(WithServer):
    """The command line, with the whole pipeline behind it."""

    def main(self, *args):
        with mock.patch.dict(laptop.MODELS, {"qwen4": self.model_}), mock.patch.object(llama, "program", lambda data: "llama-server"):
            laptop.main([*args, "--data", str(self.folder / "data")])

    def test_run_table_delete(self):
        def start(d):
            real = self.folder / "data/real"
            real.mkdir(parents=True)
            (self.folder / "data/models").mkdir()
            os.replace(self.folder / "model.gguf", self.folder / "data/models/model.gguf")
            os.replace(f"{d}/in.json", real / "advisories.json")
            self.main("run")
            self.main("table", f"{d}/table.json")
            for name in ("clean.json", "report.html", "report.csv"):
                os.replace(real / name, f"{d}/{name}")
            self.assertEqual(pathlib.Path(d, "table.json").read_bytes(), pathlib.Path(d, "clean.json").read_bytes())
            with self.assertRaises(SystemExit):
                self.main("table", str(HERE / "clean.json"))
            self.assertIn(CANARY, (real / "answers-qwen4.json").read_text())
            self.main("delete")
            self.assertFalse(real.exists())
            self.assertTrue((self.folder / "data/models/model.gguf").exists())
        end_to_end = test_triage.EndToEnd()
        log, texts = end_to_end.triage(start)
        end_to_end.verify(log, texts)
        self.assertIn("Summaries are by Test model", texts["report.html"])
        for other in self.folder.rglob("*"):  # nothing is left outside the folder that was deleted
            if other.is_file() and other.name != "requests.jsonl":
                self.assertNotIn(CANARY.encode(), other.read_bytes(), other)

    def test_data_stays_out_of_this_repository(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            laptop.main(["run", "--data", str(HERE / "data")])

    def test_setup_picks_the_fastest_way(self):
        data = self.folder / "data"
        reports = [adv(f"Missing detection of evil.mod.run {i}", gid=f"TEST-aaaa-bbbb-{i:04d}") for i in range(8)]
        (data / "test/testset").mkdir(parents=True)
        (data / "models").mkdir()
        os.replace(self.folder / "model.gguf", data / "models/model.gguf")
        (data / "test/testset/advisories.json").write_text(json.dumps(reports))
        (data / "test/testset/key.json").write_text(json.dumps({r["ghsa_id"]: {"set": "published" if i < 6 else "wrong", "claims": ["unlisted_function"], "functions": ["evil.mod.run"]}
                                                                for i, r in enumerate(reports)}))
        log = io.StringIO()
        with mock.patch.object(llama, "devices", lambda exe: [("Intel(R) Arc(TM) Graphics", 18432)]), mock.patch.object(laptop, "known_reports", lambda a: data / "test"), contextlib.redirect_stdout(log):
            self.main("setup")
        self.assertIn("Graphics: Intel(R) Arc(TM) Graphics, 18.0 GB for the model", log.getvalue())
        self.assertIn("8 at a time", log.getvalue())
        self.assertIn("8 of 8 read correctly", log.getvalue())
        self.assertNotIn("Many answers are wrong", log.getvalue())
        asked = [r["messages"][1]["content"] for r in self.read("requests.jsonl")]
        self.assertEqual((len(asked), len(set(asked))), (40, 40))  # llama-server wouldn't read a question again that it knows already
        self.assertIn(json.loads((data / "settings.json").read_text())["at_once"], (1, 2, 4, 8))


@unittest.skipIf(os.name == "nt", "these parts run in the containers, which have Linux")
class InContainers(WithServer):
    def model(self, **options):
        """What runs in the model's container."""
        server = self.server(cpu=True, file=self.folder / "logs/llama.sock", threads=3, **options)

        def run():
            with contextlib.suppress(SystemExit):
                llama.keep_running(server)
        thread = threading.Thread(target=run)
        thread.start()

        def end():
            server.starts = 9
            server.stop()
            thread.join()
        self.addCleanup(end)
        return end

    def test_model_in_another_container(self):
        (self.folder / "logs").mkdir()
        (self.folder / "logs/llama.sock").touch()  # left by an earlier run
        end = self.model()
        with llama.Elsewhere(self.folder / "logs", self.folder / "model.gguf", self.model_, 2) as s, contextlib.redirect_stdout(io.StringIO()):
            got = {a["id"]: a["finish"] for a in s.ask("read", self.job("a", "crash once", "b", "c"))}
        self.assertEqual(got, dict.fromkeys(("a", "b", "c", "crash once"), "stop"))
        starts = self.read("starts.jsonl")
        self.assertEqual(len(starts), 2)
        self.assertNotIn("--port", starts[0]["args"])
        self.assertEqual(starts[0]["args"][starts[0]["args"].index("--threads") + 1], "3")
        end()
        with self.assertRaises(SystemExit), s:  # it has given up
            pass

    def test_failed_start_says_why_in_the_other_container(self):
        (self.folder / "logs").mkdir()
        (self.folder / "no start").touch()
        self.model()
        with self.assertRaises(SystemExit) as e, llama.Elsewhere(self.folder / "logs", self.folder / "model.gguf", self.model_):
            pass
        self.assertIn("enough memory for the model. Close other programs, or give the containers more memory", str(e.exception))
        self.assertNotIn(CANARY, str(e.exception))

    def test_lookup(self):
        asked = []

        class Internet:
            def open(self, request, timeout):
                asked.append((request.method, request.full_url, dict(request.header_items())))
                name = request.full_url.rsplit("/", 1)[-1]
                if name == "down":
                    raise urllib.error.URLError(ConnectionRefusedError(111, "no"))
                headers = email.message_from_string("Content-Length: 5\nX-Other: 1\n" + ("Location: https://evil.example/\n" if name == "moved" else ""))
                answer = urllib.response.addinfourl(io.BytesIO(b"" if request.method == "HEAD" else b"hello"), headers, request.full_url, {"moved": 301, "gone": 404}.get(name, 200))
                if answer.status != 200:
                    raise urllib.error.HTTPError(request.full_url, answer.status, "", headers, answer)
                return answer
        path = str(self.folder / "lookup.sock")
        with mock.patch.object(container.Lookup, "opener", Internet()):
            threading.Thread(target=container.lookup, args=(None, path), daemon=True).start()
            while not os.path.exists(path):
                time.sleep(0.01)
            time.sleep(0.05)
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), container.ThroughLookup(path))

            def get(url, **options):
                try:
                    with opener.open(urllib.request.Request(url, headers={"Range": "bytes=0-4", "X-Report": CANARY}, **options), timeout=9) as r:
                        return r.status, r.read(), r.headers["Content-Length"], r.headers["X-Other"]
                except urllib.error.HTTPError as e:
                    e.close()
                    return e.code if e.code != 502 else e.reason
            self.assertEqual(get("https://pypi.org/pypi/x/json"), (200, b"hello", "5", None))
            self.assertEqual(get("https://pypi.org/x.whl", method="HEAD"), (200, b"", "5", None))
            with contextlib.closing(llama.SocketFile(path, 9)) as c:
                c.request("GET", "@evil.example/", headers={"Host": "pypi.org"})
                self.assertEqual(c.getresponse().status, 403)
            self.assertEqual([get(f"https://{x}") for x in ("pypi.org/gone", "pypi.org/down", "evil.example/", "pypi.org.evil.example/", "pypi.org/moved")], [404, "ConnectionRefusedError 111", 403, 403, 403])
        self.assertEqual([a[:2] for a in asked], [("GET", "https://pypi.org/pypi/x/json"), ("HEAD", "https://pypi.org/x.whl"), *(("GET", f"https://pypi.org/{x}") for x in ("gone", "down", "moved"))])
        self.assertIn(("Range", "bytes=0-4"), asked[0][2].items())
        self.assertNotIn(CANARY, str(asked))


class Podman(unittest.TestCase):
    """The side on Windows, with a stand-in for Podman."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.data, self.calls, self.answers = pathlib.Path(d.name), [], {"info": json.dumps({"host": {"memTotal": 2e9}}).encode()}
        for patch in (mock.patch.object(container.shutil, "which", lambda name: name), mock.patch.object(container.subprocess, "run", self.podman)):
            patch.start()
            self.addCleanup(patch.stop)

    def podman(self, command, stdin=None, **_):
        step = command[command.index(container.IMAGE) + 1] if command[1] == "run" else command[1]
        self.calls.append((step, command, stdin and stdin.read()))
        answer = self.answers.get(step, b"{}")
        return subprocess.CompletedProcess(command, answer if isinstance(answer, int) else 0, b"" if isinstance(answer, int) else answer, b"")

    def main(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            container.main([*args, "--data", str(self.data)])
        return out.getvalue()

    def test_what_reads_reports_has_no_network(self):
        for name, options in container.CONTAINERS.items():
            volumes = [o.removeprefix("--volume=").split(":") for o in options if o.startswith("--volume=")]
            self.assertTrue(volumes and all(v[0].startswith("triage-") for v in volumes), name)  # no folder of this computer
            self.assertEqual(container.MAY[name][0], "--network=none" not in options)
            self.assertEqual(container.MAY[name][1], [v[1] for v in volumes if v[2:] != ["ro"]])
            if {"triage-data", "triage-real", "triage-ask"} & {v[0] for v in volumes}:
                self.assertIn("--network=none", options)

    def test_run(self):
        (self.data / "real").mkdir()
        (self.data / "real/advisories.json").write_text(CANARY)
        pipeline.save_json(str(self.data / "container.json"), {"model": "tiny", "threads": {"tiny": 5}})
        # the answer of a container that a report has taken over
        script = f"<script>{CANARY}</script>"
        function = {"module": "os", "name": "system", "status": "found", "dist": STDLIB, "verdict": "suspicious", "verdict_then": "suspicious", "effect": "runs_code", "chosen_by_caller": True,
                    "why": script, "where": script}
        row = {"created": None, "flags": [], "claim": "unlisted_function", "title": "=1+1", "explanation": script, "hidden": [script], "bucket": script, "duplicate_of": script, "note": script,
               "functions": [function, {**function, "name": script}]}
        self.answers["results"] = json.dumps({"picklescan": script, "rows": [{**row, "id": f"TEST-aaaa-bbbb-000{i}"} for i in range(2)]}).encode()
        out = self.main("run", "--at-once", "2")
        self.assertIn("2 GB of memory", out)
        self.assertEqual([c[0] for c in self.calls], ["info", "build", "rm", "receive", "volume", "lookup", "serve", "sort", "rm", "results"])
        self.assertEqual(self.calls[3][2], CANARY.encode())
        self.assertNotIn(CANARY, out + str([c[1] for c in self.calls]))
        self.assertEqual(self.calls[6][1][-4:], ["--model", "tiny", "--threads", "5"])
        self.assertEqual(self.calls[7][1][-6:], ["--model", "tiny", "--effort", "low", "--at-once", "2"])
        got = {p.name: p.read_text(encoding="utf-8") for p in (self.data / "real").iterdir()}
        self.assertEqual(sorted(got), ["advisories.json", "clean.json", "report.csv", "report.html"])
        self.assertIn("content=\"default-src 'none'; style-src 'unsafe-inline'\"", got["report.html"])
        self.assertNotIn("<script", got["report.html"])
        self.assertIn("&lt;script&gt;" + CANARY, got["report.html"])
        self.assertIn(",'=1+1,", got["report.csv"])
        self.assertNotIn(CANARY, got["clean.json"])
        self.assertEqual([(r["bucket"], r.get("duplicate_of"), r["functions_not_shown"]) for r in json.loads(got["clean.json"])],
                         [("confirmed_gap", None, 1), ("duplicate", "TEST-aaaa-bbbb-0000", 1)])

    def test_failures(self):
        with self.assertRaises(SystemExit) as e:
            self.main("run")
        self.assertIn("run `export` first", str(e.exception))
        self.answers["sort"] = 3
        (self.data / "real").mkdir()
        (self.data / "real/advisories.json").write_text("[]")
        with self.assertRaises(SystemExit) as e:
            self.main("run")
        self.assertEqual((e.exception.code, self.calls[-1][0]), (3, "rm"))  # the other containers are removed
        self.answers["info"] = 125
        for step in ("run", "delete"):
            with self.assertRaises(SystemExit) as e:
                self.main(step)
            self.assertIn("podman machine start", str(e.exception))
        self.assertTrue((self.data / "real").exists())
        del self.answers["info"]
        self.answers["volume"] = 2
        with self.assertRaises(SystemExit):
            self.main("delete")  # says "deleted" only if that's true
        del self.answers["volume"]
        self.assertIn("Deleted the reports", self.main("delete"))
        self.assertIn("triage-real", self.calls[-1][1])
        self.assertFalse((self.data / "real").exists())

    def test_open_walls_stop_the_setup(self):
        good = {"is root": False, "has rights": False, "folders of Windows": [], "network": True, "writes to": ["/data/models"]}
        self.answers |= {"missing": b"[]", "walls": json.dumps({**good, "has rights": True}).encode()}
        with self.assertRaises(SystemExit) as e:
            self.main("setup")
        self.assertIn("triage-download isn't closed as it should be: {'has rights': True}", str(e.exception))
        self.assertEqual(self.calls[-1][0], "walls")


class Log(unittest.TestCase):
    def test_where_the_model_is(self):
        with tempfile.TemporaryDirectory() as d:
            log = pathlib.Path(d, "log")
            log.write_text("0.00.575.725 I add: tensor per_layer_token_embd.weight (size = 1000 MiB) lazy read enabled\n"
                           "0.03.533.143 I load_tensors:      Vulkan0 model buffer size =  2000.00 MiB\n"
                           "0.03.533.153 I load_tensors:  Vulkan_Host model buffer size =   500.50 MiB\n"
                           "0.03.533.153 I load_tensors:   CPU_Mapped model buffer size =  1000.57 MiB\n")
            self.assertEqual([round(gb * 1e9 / 2**20) for gb in llama.split(log)], [2000, 501, 1000])


class Windows(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "only on Windows")
    def test_server_ends_with_the_script(self):
        code = "import subprocess, sys, llama, os; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); llama.die_together(p); print(p.pid, flush=True); os._exit(0)"
        script = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True, timeout=30)
        self.assertRegex(script.stdout, r"^\d+\s*$", script.stderr)
        time.sleep(1)
        self.assertNotIn(script.stdout.strip(), subprocess.run(["tasklist", "/FI", f"PID eq {script.stdout.strip()}"], capture_output=True, text=True).stdout)


class Downloads(unittest.TestCase):
    """A web server that breaks the connection after 100,000 bytes."""
    content = bytes(range(256)) * 1000

    def setUp(self):
        d, test = tempfile.TemporaryDirectory(), self
        self.addCleanup(d.cleanup)
        self.path, self.ranges = pathlib.Path(d.name, "sub/file.bin"), []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                if self.path != "/file":
                    self.send_error(404)
                    return
                test.ranges.append(self.headers.get("Range"))
                at = int((self.headers.get("Range") or "bytes=0-")[6:-1])
                self.send_response(206 if at else 200)
                self.send_header("Content-Length", str(len(test.content) - at))
                self.end_headers()
                self.wfile.write(test.content[at:at + 100_000])
        web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=web.serve_forever, daemon=True).start()
        self.addCleanup(web.server_close)
        self.addCleanup(web.shutdown)
        self.url = f"http://127.0.0.1:{web.server_port}"
        patch = mock.patch.dict(os.environ, {"no_proxy": "127.0.0.1"})
        patch.start()
        self.addCleanup(patch.stop)

    def fetch(self, name="/file", sha256=hashlib.sha256(content).hexdigest()):
        with contextlib.redirect_stdout(io.StringIO()):
            return llama.download(self.url + name, self.path, len(self.content), sha256, pause=0)

    def test_goes_on_after_an_interruption(self):
        self.assertEqual(self.fetch().read_bytes(), self.content)
        self.assertEqual(self.ranges, [None, "bytes=100000-", "bytes=200000-"])
        self.fetch()
        self.assertEqual(len(self.ranges), 3)  # it's there already

    def test_goes_on_with_what_an_earlier_run_left(self):
        self.path.parent.mkdir()
        self.path.with_name("file.bin.part").write_bytes(self.content[:150_000])
        self.assertEqual(self.fetch().read_bytes(), self.content)
        self.assertEqual(self.ranges[0], "bytes=150000-")

    def test_another_file_is_deleted(self):
        with self.assertRaises(SystemExit) as e:
            self.fetch(sha256="0" * 64)
        self.assertIn("checksum", str(e.exception))
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_missing_file(self):
        with self.assertRaises(SystemExit) as e:
            self.fetch("/other")
        self.assertIn("HTTP 404", str(e.exception))


if __name__ == "__main__":
    if sys.argv[1:2] == ["llama-server"]:
        play_llama_server(sys.argv[2:])
    unittest.main()
