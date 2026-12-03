import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from services.gateway import create_app


def application(tmp_path, responder, **kwargs):
    return TestClient(create_app(serving_url="http://serving:8080/serve/sentiment", db_path=tmp_path / "quality.sqlite3", transport=httpx.MockTransport(responder), **kwargs))


def prediction(version="green", model_id="clearml-model-id"):
    return {"prediction": 1, "probability_positive": 0.812, "model_version": version, "model_id": model_id}


def test_raw_text_and_identity_pass_through(tmp_path):
    observed = []

    def serving(request):
        observed.append((str(request.url), json.loads(request.content)))
        return httpx.Response(200, json=prediction())

    client = application(tmp_path, serving)
    text = "  PERFECT <b>product</b>!!  "
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    assert observed == [("http://serving:8080/serve/sentiment", {"text": text})]
    assert response.json().items() >= prediction().items()
    assert response.json()["endpoint"].endswith("/serve/sentiment")
    assert response.json()["request_id"]
    assert 'sentiment_requests_total{outcome="success",route="/predict"} 1.0' in client.get("/metrics").text


@pytest.mark.parametrize("failure", ["http", "schema", "timeout"])
def test_upstream_failure_has_no_local_fallback(tmp_path, failure):
    def serving(request):
        if failure == "timeout":
            raise httpx.ReadTimeout("unavailable", request=request)
        if failure == "http":
            return httpx.Response(503, text="private internal error")
        return httpx.Response(200, json={"prediction": 1})

    client = application(tmp_path, serving)
    response = client.post("/predict", json={"text": "Excellent"})
    assert response.status_code == 502
    assert "prediction" not in response.json()
    assert "private" not in response.text
    metrics = client.get("/metrics").text
    assert 'sentiment_requests_total{outcome="error",route="/predict"} 1.0' in metrics
    assert 'sentiment_request_duration_seconds_count{route="/predict"} 1.0' in metrics


def test_labeled_quality_counts_truth_deduplicates_and_rejects_conflicts(tmp_path):
    client = application(tmp_path, lambda _: httpx.Response(200, json=prediction()))
    sample = {"text": "Excellent", "label": 0, "sample_id": "amazon-42", "label_source": "prepared/test.jsonl SHA256:example"}
    first = client.post("/evaluate", json=sample)
    repeated = client.post("/evaluate", json=sample)
    assert first.status_code == 200
    assert first.json()["correct"] is False
    assert first.json()["quality_counted"] is True
    assert repeated.json()["quality_counted"] is False
    metrics = client.get("/metrics").text
    assert 'sentiment_labeled_total{correct="false",model_id="clearml-model-id",model_version="green"} 1.0' in metrics
    assert 'sentiment_labeled_total{correct="true",model_id="clearml-model-id",model_version="green"} 0.0' in metrics
    assert 'sentiment_confusion_total{model_id="clearml-model-id",model_version="green",prediction="1",truth="0"} 1.0' in metrics
    for truth, predicted in (("0", "0"), ("1", "0"), ("1", "1")):
        assert f'sentiment_confusion_total{{model_id="clearml-model-id",model_version="green",prediction="{predicted}",truth="{truth}"}} 0.0' in metrics
    assert client.post("/evaluate", json={**sample, "label": 1}).status_code == 409


def test_replayed_warmup_after_restart_initializes_zero_quality_series(tmp_path):
    responder = lambda _: httpx.Response(200, json=prediction())
    sample = {"text": "Excellent", "label": 1, "sample_id": "persisted-review", "label_source": "test"}
    assert application(tmp_path, responder).post("/evaluate", json=sample).json()["quality_counted"] is True
    restarted = application(tmp_path, responder)
    assert restarted.post("/evaluate", json=sample).json()["quality_counted"] is False
    metrics = restarted.get("/metrics").text
    for truth in ("0", "1"):
        for predicted in ("0", "1"):
            assert f'sentiment_confusion_total{{model_id="clearml-model-id",model_version="green",prediction="{predicted}",truth="{truth}"}} 0.0' in metrics
    assert 'sentiment_labeled_total{correct="true",model_id="clearml-model-id",model_version="green"} 0.0' in metrics
    assert 'sentiment_labeled_total{correct="false",model_id="clearml-model-id",model_version="green"} 0.0' in metrics


def test_unlabeled_predictions_do_not_change_quality(tmp_path):
    client = application(tmp_path, lambda _: httpx.Response(200, json=prediction()))
    client.post("/predict", json={"text": "Excellent"})
    lines = client.get("/metrics").text.splitlines()
    assert not any(line.startswith("sentiment_labeled_total{") for line in lines)
    assert client.post("/evaluate", json={"text": "Excellent"}).status_code == 422
    assert client.post("/evaluate", json={"text": "Excellent", "label": 3, "label_source": "test"}).status_code == 422


def test_demo_alert_is_explicit_and_reversible(tmp_path):
    responder = lambda _: httpx.Response(200, json=prediction())
    disabled = application(tmp_path, responder, demo_mode=False)
    assert disabled.post("/demo/alert", json={"enabled": True}).status_code == 403
    client = application(tmp_path, responder, demo_mode=True)
    response = client.post("/demo/alert", json={"enabled": True, "duration_seconds": 5})
    assert response.status_code == 200
    assert response.json()["automatically_restores_at"]
    assert "sentiment_demo_threshold_breach 1.0" in client.get("/metrics").text
    assert client.post("/demo/alert", json={"enabled": False}).status_code == 200
    assert "sentiment_demo_threshold_breach 0.0" in client.get("/metrics").text


def test_demo_alert_restores_without_manual_request(tmp_path):
    client = application(tmp_path, lambda _: httpx.Response(200, json=prediction()), demo_mode=True)
    client.post("/demo/alert", json={"enabled": True, "duration_seconds": 5})
    time.sleep(5.1)
    assert "sentiment_demo_threshold_breach 0.0" in client.get("/metrics").text


def test_blank_text_rejected_before_upstream(tmp_path):
    def serving(_):
        pytest.fail("blank input must not reach serving")
    client = application(tmp_path, serving)
    assert client.post("/predict", json={"text": " \n "}).status_code == 422


def test_docs_follow_reverse_proxy_prefix(tmp_path):
    client = application(tmp_path, lambda request: httpx.Response(200, json=prediction()))
    direct = client.get("/docs")
    assert direct.status_code == 200 and "'/openapi.json'" in direct.text
    proxied = client.get("/docs", headers={"X-Forwarded-Prefix": "/api"})
    assert proxied.status_code == 200 and "'/api/openapi.json'" in proxied.text
    assert client.get("/openapi.json", headers={"X-Forwarded-Prefix": "/api"}).json()["servers"] == [{"url": "/api"}]
    assert client.post("/predict", json={"text": "ok"}, headers={"X-Forwarded-Prefix": "/api"}).status_code == 200
