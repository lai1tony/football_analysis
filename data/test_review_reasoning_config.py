from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

import app as app_module
import config_service
import prediction_engine


class FakeHTTPResponse:
    def __init__(self, content: str = "OK"):
        self.content = content

    def read(self) -> bytes:
        return json.dumps({
            "choices": [{
                "message": {"content": self.content},
                "finish_reason": "stop",
            }],
        }).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class ReviewReasoningConfigTests(unittest.TestCase):
    def test_reasoning_effort_normalizes_values_and_defaults_to_high(self) -> None:
        for value, expected in (("low", "low"), ("medium", "medium"), ("high", "high"),
                                ("xhigh", "xhigh"), (" XHIGH ", "xhigh"),
                                (" LOW ", "low"), ("", "xhigh"), ("invalid", "xhigh")):
            with self.subTest(value=value):
                self.assertEqual(config_service.get_review_reasoning_effort(value), expected)
        with patch.dict(os.environ, {"COLLECTION_REVIEW_REASONING_EFFORT": "medium"}):
            self.assertEqual(config_service.get_review_reasoning_effort(), "medium")
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(config_service.get_review_reasoning_effort(), "xhigh")

    def test_config_page_selects_default_and_saved_reasoning_effort(self) -> None:
        for value, expected in ((None, "xhigh"), ("low", "low"), ("medium", "medium"),
                                ("high", "high"), ("xhigh", "xhigh"), ("invalid", "xhigh")):
            config = {} if value is None else {"COLLECTION_REVIEW_REASONING_EFFORT": value}
            with (
                self.subTest(value=value),
                patch("app._ensure_db_initialized"),
                patch("app.load_env_config", return_value=config),
            ):
                response = app_module.app.test_client().get("/config")
            self.assertEqual(response.status_code, 200)
            page = response.get_data(as_text=True)
            self.assertIn(f'value="{expected}" selected', page)
            self.assertIn('value="xhigh"', page)
            self.assertIn("极高", page)
            self.assertIn("默认极高", page)
            self.assertIn('name="COLLECTION_REVIEW_REASONING_EFFORT"', page)
            self.assertIn("reasoning_effort: document.getElementById('COLLECTION_REVIEW_REASONING_EFFORT').value", page)

    def test_config_save_persists_validated_reasoning_effort(self) -> None:
        for value, expected in (("low", "low"), ("medium", "medium"), ("high", "high"),
                                ("xhigh", "xhigh"), ("", "xhigh"), ("invalid", "xhigh")):
            with (
                self.subTest(value=value),
                patch("app.load_env_config", return_value={"UNRELATED": "keep"}),
                patch("app.save_env_config") as save,
                patch("app.reload_env_to_os"),
            ):
                response = app_module.app.test_client().post(
                    "/config/save", data={"COLLECTION_REVIEW_REASONING_EFFORT": value},
                )
            self.assertEqual(response.status_code, 302)
            self.assertEqual(save.call_args.args[0]["COLLECTION_REVIEW_REASONING_EFFORT"], expected)
            self.assertEqual(save.call_args.args[0]["UNRELATED"], "keep")

    def test_review_test_route_passes_unsaved_reasoning_effort(self) -> None:
        with patch("app.test_collection_api", return_value={"success": True}) as probe:
            response = app_module.app.test_client().post("/config/test-collection", data={
                "base_url": "https://example.com/v1", "api_key": "key", "model": "model",
                "max_tokens": "1234", "reasoning_effort": "xhigh",
            })
        self.assertEqual(response.status_code, 200)
        probe.assert_called_once_with(
            "https://example.com/v1", "key", "model", max_tokens="1234", reasoning_effort="xhigh",
        )

    def test_prediction_and_connectivity_send_reasoning_effort_and_temperature(self) -> None:
        row = {
            "match_id": "reasoning-1", "issue": "20261220",
            "match_time": "2026-12-20 20:00:00", "collected_at": "2026-12-20 10:00:00",
            "asian_handicap_summary": "500亚盘单公司 初盘 0.90/平手/0.95 -> 即时 0.88/平手/0.98",
        }
        for effort in ("low", "medium", "high", "xhigh", ""):
            with (
                self.subTest(effort=effort),
                patch.dict(os.environ, {
                    "COLLECTION_BASE_URL": "https://example.com/v1",
                    "COLLECTION_APIKEY": "key", "COLLECTION_MODEL": "model",
                    "LLM_REVIEW_ENABLED": "true", "COLLECTION_REVIEW_REASONING_EFFORT": effort,
                }),
                patch("config_service._wait_for_request_slot"),
                patch("config_service.urllib.request.urlopen", side_effect=[
                    FakeHTTPResponse('{"wdl":3,"reason":"胜平负依据"}'),
                    FakeHTTPResponse('{"handicap_side":"home","reason":"让球依据"}'),
                    FakeHTTPResponse(),
                ]) as request,
            ):
                prediction_engine.run_review_model_prediction(row)
                result = config_service.test_collection_api(
                    "https://example.com/v1", "key", "model", reasoning_effort=effort,
                )
            self.assertTrue(result["success"], result)
            self.assertEqual(request.call_count, 3)
            for call in request.call_args_list:
                payload = json.loads(call.args[0].data)
                self.assertEqual(payload["temperature"], 0.5)
                self.assertEqual(payload["reasoning_effort"], effort or "xhigh")

    def test_json_format_fallback_preserves_reasoning_effort_and_temperature(self) -> None:
        with (
            patch.dict(os.environ, {"COLLECTION_REVIEW_REASONING_EFFORT": "xhigh"}),
            patch("prediction_engine.request_openai_compatible_chat", side_effect=[
                RuntimeError("response_format json_object unsupported"), {"content": "{}"},
            ]) as request,
        ):
            prediction_engine._request_review_response(
                "https://example.com/v1", "key", "model", messages=[],
            )
        self.assertEqual(request.call_count, 2)
        for call in request.call_args_list:
            self.assertEqual(call.kwargs["temperature"], 0.5)
            self.assertEqual(call.kwargs["extra_payload"], {"reasoning_effort": "xhigh"})
        self.assertNotIn("response_format", request.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()
