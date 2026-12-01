import json
import os
import queue
import threading

import cv2
import numpy as np
import paho.mqtt.client as mqtt
import pytest
import torch
from fastapi.testclient import TestClient
from test_patchcore import tiny_backbone

from idd import api
from idd.export import export_onnx
from idd.patchcore import PatchCore
from idd.preprocess import to_input


@pytest.fixture
def client(tmp_path, monkeypatch):
    """API with a tiny exported model fit on dark, slightly noisy images."""
    rng = np.random.default_rng(0)
    good = [rng.integers(0, 25, (80, 80, 3), dtype=np.uint8) for _ in range(4)]
    batch = torch.stack([torch.from_numpy(to_input(img, 64)) for img in good])  # same path as the API
    model = PatchCore(backbone=tiny_backbone, coreset_ratio=0.5).fit([batch])
    export_onnx(model, tmp_path / "model.onnx", size=64)
    monkeypatch.setenv("IDD_MODEL", str(tmp_path / "model.onnx"))
    api.session.cache_clear()
    yield TestClient(api.app)
    api.session.cache_clear()


def png(image: np.ndarray) -> bytes:
    return cv2.imencode(".png", image)[1].tobytes()


def test_inspect_flags_the_bright_image(client, monkeypatch):
    monkeypatch.setenv("IDD_THRESHOLD", "1.0")
    dark = np.full((80, 80, 3), 12, np.uint8)
    bright = dark.copy()
    bright[20:50, 20:50] = 255

    good = client.post("/inspect", files={"image": ("good.png", png(dark))}).json()
    bad = client.post("/inspect", files={"image": ("bad.png", png(bright))}).json()

    assert bad["score"] > good["score"]
    assert (good["is_defect"], bad["is_defect"]) == (False, True)


def test_inspect_rejects_a_non_image(client):
    response = client.post("/inspect", files={"image": ("x.png", b"not an image")})
    assert response.status_code == 422


def test_inspect_publishes_the_result_to_mqtt(client, monkeypatch):
    sent = []
    monkeypatch.setattr(api.mqtt_publish, "single", lambda topic, payload, **kw: sent.append((topic, json.loads(payload))))
    monkeypatch.setenv("IDD_MQTT_HOST", "broker")

    result = client.post("/inspect", files={"image": ("part_17.png", png(np.zeros((80, 80, 3), np.uint8)))}).json()

    assert result["mqtt"] == "sent"
    ((topic, message),) = sent
    assert topic == "idd/inspection"
    assert (message["image"], message["score"]) == ("part_17.png", result["score"])


def test_inspect_still_answers_when_the_broker_is_down(client, monkeypatch):
    monkeypatch.setenv("IDD_MQTT_HOST", "127.0.0.1")
    monkeypatch.setenv("IDD_MQTT_PORT", "1")  # nothing listens there: connection refused

    response = client.post("/inspect", files={"image": ("x.png", png(np.zeros((80, 80, 3), np.uint8)))})

    assert response.status_code == 200
    assert response.json()["mqtt"] == "failed"


@pytest.mark.skipif(not os.environ.get("IDD_TEST_MQTT_HOST"), reason="needs a broker (CI starts Mosquitto)")
def test_result_arrives_at_a_real_broker(client, monkeypatch):
    host = os.environ["IDD_TEST_MQTT_HOST"]
    monkeypatch.setenv("IDD_MQTT_HOST", host)
    subscribed, received = threading.Event(), queue.Queue()
    sub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    sub.on_subscribe = lambda *args: subscribed.set()
    sub.on_message = lambda c, u, msg: received.put(json.loads(msg.payload))
    sub.connect(host)
    sub.subscribe("idd/inspection", qos=1)
    sub.loop_start()
    try:
        assert subscribed.wait(10)
        result = client.post("/inspect", files={"image": ("y.png", png(np.zeros((80, 80, 3), np.uint8)))}).json()
        message = received.get(timeout=10)
    finally:
        sub.loop_stop()
        sub.disconnect()
    assert result["mqtt"] == "sent"
    assert (message["image"], message["score"]) == ("y.png", result["score"])
