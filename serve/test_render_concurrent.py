"""Concurrent first requests must not observe a partially initialized memo."""
import concurrent.futures
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import Service


class ConcurrentRenderTest(unittest.TestCase):
    def test_first_requests_initialize_complete_memo_pairs(self):
        started = threading.Event()
        release = threading.Event()

        class SlowPromptMemo:
            def __init__(self, tok, literals):
                if not started.is_set():
                    started.set()
                    if not release.wait(10):
                        raise RuntimeError("test did not release first memo constructor")

            def usable(self):
                return False

        service = Service.__new__(Service)
        service.literals = {}
        service.tok = SimpleNamespace(encode=lambda text, **kwargs: list(map(ord, text)))
        service.template = SimpleNamespace(render=lambda messages, **kwargs: messages[0]["content"])
        with patch.dict(os.environ, {"MAYA_PROMPT_MEMO": "1"}), \
                patch("serve.server.PromptMemo", SlowPromptMemo), \
                concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(service.render_ids, [{"content": "alpha"}], [], {})
            try:
                self.assertTrue(started.wait(10))
                second = pool.submit(service.render_ids, [{"content": "beta"}], [], {})
                self.assertEqual(second.result(timeout=10), list(map(ord, "beta")))
            finally:
                release.set()
            self.assertEqual(first.result(timeout=10), list(map(ord, "alpha")))


if __name__ == "__main__":
    unittest.main()
