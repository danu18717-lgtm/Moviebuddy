import json
from types import SimpleNamespace

from src.embed_store import get_embedding_model
from src.generate import (
    GROQ_MAX_TOKENS,
    GROQ_MODEL,
    GROQ_TEMPERATURE,
    generate_recommendations,
)


class _FakeCompletions:
    def __init__(self):
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        user_msg = json.loads(kwargs["messages"][1]["content"])
        first_id = user_msg["RETRIEVED_TITLES"][0]["title_id"]
        payload = {
            "picks": [
                {
                    "title_id": first_id,
                    "why_it_matches": "Light-hearted Hindi pick under 2 hours and free to watch.",
                },
                {
                    "title_id": "m_999999_hallucinated",
                    "why_it_matches": "Should be filtered out by grounding check.",
                },
            ],
            "message": None,
        }
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
        )


class _FakeGroq:
    def __init__(self):
        self.chat = SimpleNamespace(completions=_FakeCompletions())


def test_phase5_two_scenarios():
    model = get_embedding_model()
    fake_groq = _FakeGroq()

    # Scenario 1: Matching query with grounding & parameter verification
    res1 = generate_recommendations(
        "Something light about friendship, Kannada or Hindi, under 2 hours, free to watch",
        model=model,
        groq_client=fake_groq,
    )
    assert fake_groq.chat.completions.last_kwargs["model"] == GROQ_MODEL
    assert fake_groq.chat.completions.last_kwargs["temperature"] == GROQ_TEMPERATURE
    assert fake_groq.chat.completions.last_kwargs["max_tokens"] == GROQ_MAX_TOKENS

    assert len(res1["picks"]) == 1
    pick = res1["picks"][0]
    assert pick["title_id"] != "m_999999_hallucinated"
    assert pick["tmdb_url"].startswith("https://")
    assert len(pick["watch_options"]) > 0
    assert "as_of" in pick["watch_options"][0]

    # Scenario 2: Zero-match query returns relaxation message without hallucinating
    res2 = generate_recommendations(
        "Free to watch Kannada horror series on Netflix under 30 minutes",
        model=model,
        groq_client=fake_groq,
    )
    assert res2["picks"] == []
    assert "relax" in res2["message"].lower()
