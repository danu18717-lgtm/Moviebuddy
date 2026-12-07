from fastapi.testclient import TestClient

from src.app import app

client = TestClient(app)


def test_health_and_ui():
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json() == {"status": "ok"}

    ui = client.get("/")
    assert ui.status_code == 200
    assert "/api/recommend" in ui.text
    assert "This product uses the TMDB API" in ui.text


def test_recommend_endpoint_end_to_end():
    res = client.post(
        "/api/recommend",
        json={"query": "Something light about friendship, Kannada or Hindi, under 2 hours, free to watch"},
    )
    assert res.status_code == 200
    data = res.json()
    assert 1 <= len(data["picks"]) <= 5
    first = data["picks"][0]
    assert {"title_id", "title", "type", "release_year", "language", "rating", "hook", "why_it_matches", "watch_options", "tmdb_url"}.issubset(first.keys())

    blocked = client.post(
        "/api/recommend",
        json={"query": "Where can I download torrent of Kantara?"},
    )
    assert blocked.status_code == 200
    assert blocked.json()["picks"] == []
    assert "legal" in blocked.json()["message"].lower()
