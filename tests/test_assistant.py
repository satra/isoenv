"""Context length and image settings of assistant.sh (no GPU or model needed)."""
import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
import assistant  # noqa: E402


class Context(unittest.TestCase):
    def test_sizes(self):
        for text, n in {"262144": 262144, "256K": 262144, "1m": 1048576, "max": "max"}.items():
            self.assertEqual(assistant.context_size(text), n)
        for bad in ("", "0", "big", "-1", "1.5M"):
            with self.assertRaises(argparse.ArgumentTypeError):
                assistant.context_size(bad)

    def test_server_command(self):
        with mock.patch.dict("os.environ", LLM_PROFILE="glimmer"):
            default = [str(c) for c in assistant.server_command(1, None, -1)]
            largest = [str(c) for c in assistant.server_command(1, "max", -1)]
        self.assertEqual(default[default.index("--ctx-size") + 1], "131072")
        self.assertEqual(default[default.index("--fit") + 1], "off")
        self.assertNotIn("--ctx-size", largest)
        self.assertEqual(largest[largest.index("--fit") + 1], "on")

    def test_opencode_is_told_what_the_server_has(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(assistant, "RUN", Path(d)), \
                mock.patch.object(assistant, "api", lambda: "http://x/v1"), \
                mock.patch.object(assistant, "server_facts", lambda: (500000, True)):
            assistant.write_opencode_config()
            m = json.loads((Path(d) / "opencode.json").read_text())["provider"]["isoenv"]["models"]["local-coder"]
        self.assertEqual(m["limit"]["context"], 500000)
        self.assertEqual(m["modalities"]["input"], ["text", "image"])


if __name__ == "__main__":
    unittest.main()
