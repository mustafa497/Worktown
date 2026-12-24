"""Decider interface: typed questions, the offline FakeDecider, config wiring, and the
TypeSafe (Jev) adapter against the real SDK types with a stub client (no network)."""
import pytest

from worktown.harness.decider import (
    DecisionError,
    FakeDecider,
    TypeSafeDecider,
    decision_cost_usd,
    get_decider,
)
from worktown.interfaces import Ask, DecisionResult

QUESTIONS = {
    "topic": Ask.choice("What is `message` about?", {"billing": "payments, fees, refunds",
                                                     "classes": "lessons, coaching, schedule"}),
    "level": Ask.score("How urgent is `message`?", ["not urgent", "soon", "right now"]),
    "relevant": Ask.truth("`passages` answer the fee question in `message`"),
}


def test_ask_builders_validate():
    with pytest.raises(ValueError):
        Ask.choice("x", {})
    with pytest.raises(ValueError):
        Ask.score("x", [])
    assert Ask.truth("x").criteria is None
    assert Ask.truth("x", true="covers it").criteria == {"true": "covers it", "false": None}
    assert Ask.score("x", ["lo", "hi"]).criteria == ("lo", "hi")  # frozen: a tuple


def test_fake_decider_answers_every_question_offline():
    r = FakeDecider().decide(state={"message": "I was charged the fee twice, please refund",
                                    "passages": "Monthly fee is Rs 5,000. Refunds within 7 days."},
                             questions=QUESTIONS)
    assert r.model == "fake" and set(r.decisions) == set(QUESTIONS)
    assert r.decisions["topic"].value == "billing"
    assert abs(sum(r.decisions["topic"].probabilities.values()) - 1) < 1e-9
    assert 0 <= r.decisions["level"].value <= 2
    assert 0 < r.decisions["relevant"].value <= 1  # "fee" is in the state
    off = FakeDecider().decide(state={"message": "hello", "passages": "opening hours"},
                               questions={"relevant": QUESTIONS["relevant"]})
    assert off.decisions["relevant"].value < r.decisions["relevant"].value


def test_get_decider_is_off_by_default(workspace):
    from worktown.config import load_client
    assert get_decider(load_client("demo")) is None


def test_get_decider_typesafe_needs_the_key(workspace, monkeypatch):
    from worktown.config import load_client
    cfg = load_client("demo")
    cfg.decider.provider = "typesafe"
    cfg.decider.api_key_env = "WT_TEST_NO_SUCH_KEY"
    monkeypatch.delenv("WT_TEST_NO_SUCH_KEY", raising=False)
    monkeypatch.delenv("WORKTOWN_DECIDER", raising=False)
    with pytest.raises(DecisionError, match="WT_TEST_NO_SUCH_KEY is not set"):
        get_decider(cfg)
    monkeypatch.setenv("WORKTOWN_DECIDER", "fake")
    assert isinstance(get_decider(cfg), FakeDecider)


# --- TypeSafe adapter: real SDK types, stub transport ---------------------------------------

try:
    import typesafe_sdk as sdk
except ImportError:  # optional extra; the offline tests above still run
    sdk = None
needs_sdk = pytest.mark.skipif(sdk is None, reason="optional extra: uv sync --extra jev")


class StubClient:
    def __init__(self, answers=None, error=None):
        self.calls, self.answers, self.error = [], answers or {}, error

    def system_one(self, *, state, questions):
        self.calls.append((state, questions))
        if self.error:
            raise self.error
        return sdk.SystemOneResponse.model_validate(
            {"model": "jev-1.13.0", "usage": {"input_tokens": 2000, "output_tokens": None},
             "answers": self.answers})

    def close(self):
        pass


ANSWERS = {
    "topic": {"type": "choice", "choice": "billing", "confidence": 0.93,
              "probabilities": {"billing": 0.93, "classes": 0.07}},
    "level": {"type": "score", "score": 1.6, "confidence": 0.7,
              "legend": {0: "not urgent", 1: "soon", 2: "right now"},
              "probabilities": {0: 0.1, 1: 0.2, 2: 0.7}},
    "relevant": {"type": "noul", "noul": 0.88},
}


@needs_sdk
def test_typesafe_sends_sdk_question_types_and_maps_answers():
    stub = StubClient(ANSWERS)
    r = TypeSafeDecider(client=stub).decide(state={"message": "charged twice"}, questions=QUESTIONS)

    state, qs = stub.calls[0]
    assert state == {"message": "charged twice"}
    assert isinstance(qs["topic"], sdk.Choice) and set(qs["topic"].criteria) == {"billing", "classes"}
    assert isinstance(qs["level"], sdk.Score) and list(qs["level"].criteria) == ["not urgent", "soon", "right now"]
    assert isinstance(qs["relevant"], sdk.Noul)

    d = r.decisions
    assert (d["topic"].kind, d["topic"].value, d["topic"].confidence) == ("choice", "billing", 0.93)
    assert d["topic"].probabilities == {"billing": 0.93, "classes": 0.07}
    assert (d["level"].kind, d["level"].value) == ("score", 1.6)
    assert (d["relevant"].kind, d["relevant"].value, d["relevant"].confidence) == ("truth", 0.88, None)
    assert (r.model, r.input_tokens, r.output_tokens) == ("jev-1.13.0", 2000, 0)  # None -> 0
    assert decision_cost_usd(r) == pytest.approx(0.000084)


@needs_sdk
def test_typesafe_errors_become_decision_errors():
    with pytest.raises(DecisionError, match="TypeSafeError"):
        TypeSafeDecider(client=StubClient(error=sdk.TypeSafeError("boom"))).decide(
            state={"message": "x"}, questions=QUESTIONS)
    # An answer missing, or of the wrong type, is an error too: never a silent default.
    partial = {k: v for k, v in ANSWERS.items() if k != "relevant"}
    with pytest.raises(DecisionError, match="no truth answer for 'relevant'"):
        TypeSafeDecider(client=StubClient(partial)).decide(state={"message": "x"}, questions=QUESTIONS)
    wrong = {**ANSWERS, "relevant": ANSWERS["topic"]}
    with pytest.raises(DecisionError, match="no truth answer"):
        TypeSafeDecider(client=StubClient(wrong)).decide(state={"message": "x"}, questions=QUESTIONS)


@needs_sdk
def test_typesafe_no_questions_makes_no_call():
    stub = StubClient(ANSWERS)
    r = TypeSafeDecider(client=stub).decide(state={"message": "x"}, questions={})
    assert stub.calls == [] and r == DecisionResult(decisions={}, model="jev-latest")


@needs_sdk
def test_typesafe_client_is_built_from_settings_without_a_network_call():
    d = TypeSafeDecider(model="jev-1.13.0", api_key="ts-test", timeout_s=2.0)
    assert isinstance(d.client, sdk.TypeSafeClient) and d.model == "jev-1.13.0"
    d.close()
