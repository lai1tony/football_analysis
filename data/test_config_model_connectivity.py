import io
import json
import urllib.error
from unittest import TestCase
from unittest.mock import patch

import config_service
import app as app_module


class FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def read(self) -> bytes:
        return self.payload

    def __enter__(self) -> "FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class SummaryModelConnectivityTests(TestCase):
    def test_settings_route_uses_posted_summary_model_configuration(self) -> None:
        with patch(
            "app.test_openai_api",
            return_value={"success": True, "message": "连接成功，摘要模型可用"},
        ) as mock_test:
            response = app_module.app.test_client().post(
                "/config/test-openai",
                data={
                    "base_url": "https://example.com/v1",
                    "api_key": "key",
                    "model": "summary-model",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["success"])
        mock_test.assert_called_once_with(
            "https://example.com/v1",
            "key",
            "summary-model",
        )

    def test_summary_api_accepts_plain_text_from_openai_compatible_models(self) -> None:
        with patch(
            "config_service.request_openai_compatible_chat",
            return_value={"content": "OK"},
        ) as mock_request:
            result = config_service.test_openai_api("https://example.com/v1", "key", "model")

        self.assertTrue(result["success"])
        self.assertEqual(result["response"], "OK")
        self.assertNotIn("response_format", mock_request.call_args.kwargs)

    def test_summary_api_rejects_empty_response(self) -> None:
        with patch(
            "config_service.request_openai_compatible_chat",
            side_effect=config_service.ChatProtocolError(
                "模型返回空响应",
                "endpoint=https://example.com/v1/chat/completions",
            ),
        ):
            result = config_service.test_openai_api("https://example.com/v1", "key", "model")

        self.assertFalse(result["success"])
        self.assertIn("空响应", result["message"])

    def test_summary_api_posts_to_normalized_endpoint_with_bounded_probe_settings(self) -> None:
        requests = []

        def fake_urlopen(request, timeout):
            requests.append((request, timeout, json.loads(request.data.decode("utf-8"))))
            return FakeHTTPResponse(
                {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}
            )

        with patch("config_service.urllib.request.urlopen", side_effect=fake_urlopen):
            result = config_service.test_openai_api("https://example.com/v1/", "test-key", "summary-model")

        self.assertTrue(result["success"])
        self.assertEqual(len(requests), 1)
        request, timeout, payload = requests[0]
        self.assertEqual(request.full_url, "https://example.com/v1/chat/completions")
        self.assertEqual(request.get_header("User-agent"), "football-analysis/1.0")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(timeout, 20)
        self.assertEqual(payload["max_tokens"], 128)
        self.assertEqual(payload["messages"][-1]["content"], "请只回复 OK，不要输出推理过程。")

    def test_summary_api_explains_cloudflare_1010_rejection(self) -> None:
        def reject_request(request, timeout):
            raise urllib.error.HTTPError(
                request.full_url,
                403,
                "Forbidden",
                {},
                io.BytesIO(b"error code: 1010"),
            )

        with patch("config_service.urllib.request.urlopen", side_effect=reject_request):
            result = config_service.test_openai_api("https://example.com/v1", "key", "model")

        self.assertFalse(result["success"])
        self.assertIn("Cloudflare 1010", result["message"])
        self.assertIn("服务提供方放行", result["message"])

    def test_summary_api_accepts_a_full_chat_completions_url(self) -> None:
        calls = []

        def fake_urlopen(request, timeout):
            calls.append(request.full_url)
            return FakeHTTPResponse(
                {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}
            )

        with patch("config_service.urllib.request.urlopen", side_effect=fake_urlopen):
            result = config_service.test_openai_api(
                "https://example.com/v1/chat/completions/",
                "key",
                "model",
            )

        self.assertTrue(result["success"])
        self.assertEqual(calls, ["https://example.com/v1/chat/completions"])

    def test_strict_chat_request_retries_reasoning_only_json_response(self) -> None:
        response_content = '{"wdl":3,"handicap_side":"home","reason":"test"}'
        responses = [
            {
                "choices": [
                    {
                        "message": {"content": "", "reasoning_content": response_content},
                        "finish_reason": "stop",
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {"content": response_content},
                        "finish_reason": "stop",
                    }
                ]
            },
        ]
        calls = []

        def fake_urlopen(request, timeout):
            calls.append(request.full_url)
            return FakeHTTPResponse(responses[len(calls) - 1])

        with (
            patch("config_service.urllib.request.urlopen", side_effect=fake_urlopen),
            patch("config_service.time.sleep"),
        ):
            response = config_service.request_openai_compatible_chat(
                "https://example.com/v1",
                "key",
                "model",
                messages=[{"role": "user", "content": "test"}],
                max_retries=1,
                require_non_empty_content=True,
            )

        self.assertEqual(response["content"], response_content)
        self.assertEqual(len(calls), 2)

    def test_strict_chat_request_retries_truncated_json_response(self) -> None:
        response_content = '{"wdl":3,"handicap_side":"home","reason":"test"}'
        responses = [
            {"choices": [{"message": {"content": response_content}, "finish_reason": "length"}]},
            {"choices": [{"message": {"content": response_content}, "finish_reason": "stop"}]},
        ]
        calls = []

        def fake_urlopen(request, timeout):
            calls.append(request.full_url)
            return FakeHTTPResponse(responses[len(calls) - 1])

        with (
            patch("config_service.urllib.request.urlopen", side_effect=fake_urlopen),
            patch("config_service.time.sleep"),
        ):
            response = config_service.request_openai_compatible_chat(
                "https://example.com/v1",
                "key",
                "model",
                messages=[{"role": "user", "content": "test"}],
                max_retries=1,
                require_non_empty_content=True,
            )

        self.assertEqual(response["content"], response_content)
        self.assertEqual(len(calls), 2)

    def test_non_strict_chat_request_does_not_use_reasoning_as_content(self) -> None:
        def fake_urlopen(request, timeout):
            return FakeHTTPResponse(
                {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "reasoning_content": '{"wdl":3,"handicap_side":"home","reason":"test"}',
                            },
                            "finish_reason": "stop",
                        }
                    ]
                }
            )

        with patch("config_service.urllib.request.urlopen", side_effect=fake_urlopen):
            response = config_service.request_openai_compatible_chat(
                "https://example.com/v1",
                "key",
                "model",
                messages=[{"role": "user", "content": "test"}],
                require_non_empty_content=False,
            )

        self.assertEqual(response["content"], "")

    def test_review_api_uses_current_prediction_json_probe(self) -> None:
        expected_prompt = (
            "请按复核预测格式只输出 JSON："
            '{"wdl":3,"handicap_side":"home","reason":"连通性测试"}'
        )
        with patch(
            "config_service.request_openai_compatible_chat",
            return_value={"content": '{"wdl":3,"handicap_side":"home","reason":"test"}'},
        ) as mock_request:
            result = config_service.test_collection_api("https://example.com/v1", "key", "model")

        self.assertTrue(result["success"])
        self.assertEqual(mock_request.call_args.kwargs["messages"][0]["content"], expected_prompt)

    def test_summary_api_retries_empty_http_response(self) -> None:
        responses = [
            {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]},
            {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]},
        ]
        calls = []

        def fake_urlopen(request, timeout):
            calls.append(request.full_url)
            return FakeHTTPResponse(responses[len(calls) - 1])

        with (
            patch("config_service.urllib.request.urlopen", side_effect=fake_urlopen),
            patch("config_service.time.sleep"),
        ):
            result = config_service.test_openai_api("https://example.com/v1", "key", "model")

        self.assertTrue(result["success"])
        self.assertEqual(result["response"], "OK")
        self.assertEqual(len(calls), 2)

    def test_summary_api_retries_nonempty_truncated_http_response(self) -> None:
        responses = [
            {"choices": [{"message": {"content": "O"}, "finish_reason": "length"}]},
            {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]},
        ]
        calls = []

        def fake_urlopen(request, timeout):
            calls.append(request.full_url)
            return FakeHTTPResponse(responses[len(calls) - 1])

        with (
            patch("config_service.urllib.request.urlopen", side_effect=fake_urlopen),
            patch("config_service.time.sleep"),
        ):
            result = config_service.test_openai_api("https://example.com/v1", "key", "model")

        self.assertTrue(result["success"])
        self.assertEqual(result["response"], "OK")
        self.assertEqual(len(calls), 2)

    def test_summary_api_retries_reasoning_only_http_response(self) -> None:
        responses = [
            {
                "choices": [
                    {
                        "message": {"content": "", "reasoning_content": "thinking only"},
                        "finish_reason": "stop",
                    }
                ]
            },
            {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]},
        ]
        calls = []

        def fake_urlopen(request, timeout):
            calls.append(request.full_url)
            return FakeHTTPResponse(responses[len(calls) - 1])

        with (
            patch("config_service.urllib.request.urlopen", side_effect=fake_urlopen),
            patch("config_service.time.sleep"),
        ):
            result = config_service.test_openai_api("https://example.com/v1", "key", "model")

        self.assertTrue(result["success"])
        self.assertEqual(result["response"], "OK")
        self.assertEqual(len(calls), 2)

    def test_summary_api_reports_incomplete_reply_after_one_retry(self) -> None:
        calls = []

        def fake_urlopen(request, timeout):
            calls.append(request.full_url)
            return FakeHTTPResponse(
                {"choices": [{"message": {"content": "O"}, "finish_reason": "length"}]}
            )

        with (
            patch("config_service.urllib.request.urlopen", side_effect=fake_urlopen),
            patch("config_service.time.sleep"),
        ):
            result = config_service.test_openai_api("https://example.com/v1", "key", "model")

        self.assertFalse(result["success"])
        self.assertIn("截断", result["message"])
        self.assertEqual(len(calls), 2)

    def test_summary_api_falls_back_to_versioned_endpoint(self) -> None:
        calls = []

        def fake_urlopen(request, timeout):
            calls.append(request.full_url)
            if len(calls) == 1:
                raise urllib.error.HTTPError(
                    request.full_url,
                    404,
                    "Not Found",
                    {},
                    io.BytesIO(b"not found"),
                )
            return FakeHTTPResponse(
                {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}
            )

        with patch("config_service.urllib.request.urlopen", side_effect=fake_urlopen):
            result = config_service.test_openai_api("https://example.com", "key", "model")

        self.assertTrue(result["success"])
        self.assertEqual(
            calls,
            [
                "https://example.com/chat/completions",
                "https://example.com/v1/chat/completions",
            ],
        )
