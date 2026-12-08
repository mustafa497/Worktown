"""Starter golden set: cases are checked against the documents before they are kept."""
import re
from types import SimpleNamespace

from worktown.evalgen import _Case, _Cases, generate_cases, write_cases
from worktown.evals import load_cases


class FakeClaude:
    """Answers like Claude would, picking document ids out of the prompt it was sent."""

    def __init__(self):
        self.messages = self
        self.prompt = ""

    def parse(self, **kw):
        self.prompt = kw["messages"][0]["content"]
        pricing = re.search(r'<doc id="(d\d+)" source="[^"]*membership-and-pricing', self.prompt).group(1)
        cases = [
            _Case(question="how much is a hot desk?", expected_source=pricing,
                  key_facts=["Rs 18,000", "a fact that is in no document"], should_refuse=False,
                  language="english"),
            _Case(question="made up page", expected_source="d999", key_facts=["nowhere at all"],
                  should_refuse=False, language="english"),
            _Case(question="who won the cricket match?", expected_source="", key_facts=[],
                  should_refuse=True, language="english"),
        ]
        return SimpleNamespace(parsed_output=_Cases(cases=cases),
                               usage=SimpleNamespace(input_tokens=5000, output_tokens=800))


def test_generated_cases_are_checked_against_the_documents(demo):
    fake = FakeClaude()
    cases, spent = generate_cases(demo, n=10, client=fake)
    assert "Hive Commons" in fake.prompt and spent > 0
    by_q = {c["question"]: c for c in cases}
    hot = by_q["how much is a hot desk?"]
    assert hot["key_facts"] == ["Rs 18,000"]  # the invented fact is dropped
    assert hot["expected_sources"] and "membership-and-pricing" in hot["expected_sources"][0]
    assert "made up page" not in by_q  # unknown page and no real fact: nothing to check, dropped
    assert by_q["who won the cricket match?"]["should_refuse"] is True


def test_write_cases_never_replaces_an_existing_set_unless_asked(demo):
    before = load_cases(demo.evals_path)
    assert before  # the demo company has a hand-written set
    assert not write_cases(demo, [{"question": "x"}])
    assert load_cases(demo.evals_path) == before
    assert write_cases(demo, [{"question": "x"}], overwrite=True)
    assert load_cases(demo.evals_path) == [{"question": "x"}]


def test_eval_stream_reports_each_question_then_the_report(demo, store, embedder):
    from worktown.evals import iter_evals
    from worktown.harness.llm import FakeLLM

    evs = list(iter_evals(demo, store=store, llm=FakeLLM(), embedder=embedder, judge=None))
    n = len(load_cases(demo.evals_path))
    assert evs[0] == {"type": "start", "n": n, "with_generation": True}
    cases = [e for e in evs if e["type"] == "case"]
    assert len(cases) == n and [c["i"] for c in cases] == list(range(1, n + 1))
    assert all("reply" in c and isinstance(c["checks"], dict) for c in cases)
    assert evs[-1]["type"] == "report" and evs[-1]["report"].n == n
