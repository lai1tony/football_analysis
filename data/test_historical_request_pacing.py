from __future__ import annotations

import json
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import config_service


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return b'{"choices":[{"message":{"content":"OK"},"finish_reason":"stop"}]}'


class HistoricalRequestPacingTests(unittest.TestCase):
    def setUp(self):
        for mapping in (config_service._OPENAI_REQUEST_LOCKS, config_service._OPENAI_LAST_REQUEST_AT):
            state = patch.dict(mapping, {}, clear=True)
            state.start()
            self.addCleanup(state.stop)

    def request(self, message="test", **kwargs):
        return config_service.request_openai_compatible_chat(
            "https://example.com/v1", "key", "model",
            messages=[{"role": "user", "content": message}], **kwargs,
        )

    def test_paced_requests_overlap_and_keep_start_interval(self):
        first_started = threading.Event()
        second_started = threading.Event()
        starts = []
        state_lock = threading.Lock()

        def urlopen(request, timeout):
            with state_lock:
                starts.append(time.monotonic())
                position = len(starts)
            if position == 1:
                first_started.set()
                self.assertTrue(second_started.wait(2), "The network request held the pacing lock")
            else:
                second_started.set()
            return FakeResponse()

        with patch("config_service.urllib.request.urlopen", side_effect=urlopen), ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.request, pace_requests=True, min_interval_seconds=0.04)
            self.assertTrue(first_started.wait(2))
            second = pool.submit(self.request, pace_requests=True, min_interval_seconds=0.04)
            self.assertEqual(first.result(timeout=3)["content"], "OK")
            self.assertEqual(second.result(timeout=3)["content"], "OK")
        self.assertEqual(len(starts), 2)
        self.assertGreaterEqual(starts[1] - starts[0], 0.03)

    def test_normal_serialized_requests_remain_serial(self):
        first_started = threading.Event()
        second_started = threading.Event()
        release_first = threading.Event()
        calls = 0
        state_lock = threading.Lock()

        def urlopen(request, timeout):
            nonlocal calls
            with state_lock:
                calls += 1
                position = calls
            if position == 1:
                first_started.set()
                self.assertTrue(release_first.wait(2))
            else:
                second_started.set()
            return FakeResponse()

        with patch("config_service.urllib.request.urlopen", side_effect=urlopen), ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.request, serialize_requests=True)
            self.assertTrue(first_started.wait(2))
            second = pool.submit(self.request, serialize_requests=True)
            try:
                self.assertFalse(second_started.wait(0.05))
            finally:
                release_first.set()
            self.assertEqual(first.result(timeout=3)["content"], "OK")
            self.assertEqual(second.result(timeout=3)["content"], "OK")
        self.assertEqual(calls, 2)

    def test_paced_retry_backoff_does_not_block_another_request(self):
        retry_waiting = threading.Event()
        other_finished = threading.Event()
        attempts = {"retry": 0, "other": 0}
        state_lock = threading.Lock()

        def urlopen(request, timeout):
            message = json.loads(request.data)["messages"][0]["content"]
            with state_lock:
                attempts[message] += 1
                attempt = attempts[message]
            if message == "retry" and attempt == 1:
                raise TimeoutError("temporary timeout")
            if message == "other":
                other_finished.set()
            return FakeResponse()

        def backoff(seconds):
            retry_waiting.set()
            self.assertTrue(other_finished.wait(2), "Retry backoff held the pacing lock")

        with (
            patch("config_service.urllib.request.urlopen", side_effect=urlopen),
            patch("config_service.time.sleep", side_effect=backoff),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            first = pool.submit(self.request, "retry", pace_requests=True, max_retries=1)
            self.assertTrue(retry_waiting.wait(2))
            second = pool.submit(self.request, "other", pace_requests=True)
            self.assertEqual(second.result(timeout=3)["content"], "OK")
            self.assertEqual(first.result(timeout=3)["content"], "OK")
        self.assertEqual(attempts, {"retry": 2, "other": 1})
