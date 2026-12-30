"""Every script must check for an internet connection and stop unless someone accepts it.

Run with:  python3 -m unittest discover tests      (standard library only)
The connection is faked: a pretend `curl` and `timeout`, first on PATH, always succeed or always fail.
"""
import os
import pty
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMMANDS = [
    ["assistant.sh", "install"], ["assistant.sh", "serve"], ["assistant.sh", "stop"], ["assistant.sh", "aider"],
    ["assistant.sh", "opencode"], ["assistant.sh", "doctor"],
    ["ml.sh", "install"], ["ml.sh", "run", "--", "true"], ["ml.sh", "convert", "x.json"], ["ml.sh", "kernel"],
    ["ml.sh", "doctor"], ["run-ml", "true"], ["run-upstream", "true"],
    ["clef.sh", "install"], ["clef.sh", "serve"], ["clef.sh", "stop"], ["clef.sh", "decide", "x.json"],
    ["clef.sh", "doctor"], ["container.sh", "assistant.sh", "install"], ["bundle.sh", "pack", "x.tar"], ["setup.sh", "serve"], ["setup.sh", "run", "true"],
    ["python3", "tools/hf_get.py", "a/b"], ["python3", "tools/clef_decide.py", "--model-dir", "x", "x.json"],
    ["python3", "tools/clef_server.py", "--model-dir", "x", "--port", "1", "--api-key-file", "x"],
]


class OnlineCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def env(self, connected: bool, **extra) -> dict:
        for name in ("curl", "timeout", "apptainer"):  # apptainer: container.sh stops earlier without it
            f = Path(self.tmp.name) / name
            f.write_text(f"#!/bin/sh\nexit {0 if connected else 1}\n")
            f.chmod(0o755)
        env = {k: v for k, v in os.environ.items() if not k.startswith("ISOENV_")}
        return dict(env, PATH=f"{self.tmp.name}:{env['PATH']}", **extra)

    def run_no_terminal(self, cmd, env):
        cmd = cmd if cmd[0] == "python3" else [str(ROOT / cmd[0]), *cmd[1:]]
        return subprocess.run(cmd, env=env, cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              start_new_session=True)

    def test_every_script_is_listed(self):
        scripts = {p.name for p in ROOT.iterdir() if p.is_file() and os.access(p, os.X_OK)}
        scripts |= {f"tools/{p.name}" for p in (ROOT / "tools").glob("*.py")}
        self.assertEqual(scripts - {c[1] if c[0] == "python3" else c[0] for c in COMMANDS}, set())

    def test_connected_without_terminal_stops(self):
        for cmd in COMMANDS:
            with self.subTest(cmd=cmd):
                r = self.run_no_terminal(cmd, self.env(True))
                self.assertEqual(r.returncode, 3, r.stderr)
                self.assertIn("connected to the internet", r.stderr)

    def check(self, env, *args):
        return self.run_no_terminal(["lib/online-check.sh", *args, "a test"], env)

    def test_check_results(self):
        self.assertEqual(self.check(self.env(False)).stdout, "offline\n")
        self.assertEqual(self.check(self.env(False), "--needs-internet").returncode, 3)
        self.assertEqual(self.check(self.env(True, ISOENV_ACCEPT_ONLINE="1")).stdout, "online-accepted\n")
        self.assertEqual(self.check(self.env(True, ISOENV_ACCEPT_ONLINE="0")).returncode, 3)

    def answer(self, text: str, **extra) -> int:
        """Type an answer on a terminal; returns the check's exit code."""
        env = self.env(True, **extra)
        pid, fd = pty.fork()
        if pid == 0:
            os.execve(str(ROOT / "lib" / "online-check.sh"), ["online-check.sh", "a test"], env)
        os.write(fd, text.encode())
        try:
            while os.read(fd, 1024):
                pass
        except OSError:
            pass
        return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])

    def test_answers(self):
        for text, code in (("y\n", 0), ("YES\n", 0), ("n\n", 3), ("\n", 3), ("yep\n", 3)):
            with self.subTest(answer=text):
                self.assertEqual(self.answer(text), code)
        self.assertEqual(self.answer("y\n", ISOENV_NO_PROMPT="1"), 3)  # the assistant cannot say yes


if __name__ == "__main__":
    unittest.main()
