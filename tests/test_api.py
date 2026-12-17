import io

from fastapi.testclient import TestClient

from recon3d import api

client = TestClient(api.app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_rejects_non_video():
    r = client.post("/reconstruct", files={"video": ("notes.txt", io.BytesIO(b"hello"), "text/plain")})
    assert r.status_code == 415


def test_rejects_bad_fov():
    r = client.post("/reconstruct", files={"video": ("a.mp4", io.BytesIO(b"x"), "video/mp4")}, data={"hfov": "500"})
    assert r.status_code == 422


def test_unknown_job_and_artifact():
    assert client.get("/jobs/nope").status_code == 404
    api.JOBS["abc"] = {"id": "abc", "status": "running"}
    assert client.get("/jobs/abc/secret.txt").status_code == 404
    assert client.get("/jobs/abc/mesh.glb").status_code == 404


def test_serves_viewer():
    r = client.get("/")
    assert r.status_code == 200 and "model-viewer" in r.text
