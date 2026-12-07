from src.embed_store import get_embedding_model
from src.retrieve import retrieve


def test_phase4_three_questions():
    model = get_embedding_model()

    # 1. Combined filters: vibe + Kannada/Hindi + under 2 hours + free to watch + light
    q1 = retrieve(
        "Something light about friendship, Kannada or Hindi, under 2 hours, free to watch",
        top_k=5,
        model=model,
    )
    assert q1["message"] is None
    assert 1 <= len(q1["results"]) <= 5
    for r in q1["results"]:
        assert r["language"] in ("Kannada", "Hindi")
        assert 0 < r["runtime_min"] <= 120.0
        assert r["intensity"] == "Light"

    # 2. "More like <title>" excludes seed title
    q2 = retrieve("More like Iron Man", top_k=5, model=model)
    assert q2["message"] is None
    assert len(q2["results"]) == 5
    assert all(r["title_id"] != "m_1726" for r in q2["results"])

    # 3. Zero-match handling with filter relaxation suggestion
    q3 = retrieve(
        "Free to watch Kannada horror series on Netflix under 30 minutes",
        top_k=5,
        model=model,
    )
    assert q3["results"] == []
    assert q3["message"] is not None
    assert "relax" in q3["message"].lower()
