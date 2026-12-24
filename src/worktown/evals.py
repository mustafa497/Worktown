"""Evals: retrieval hit@k / MRR, refusal accuracy, key facts, AI-judge faithfulness, latency, cost.

Dataset: clients/<id>/evals/evals.jsonl, one JSON object per line:
  {"question": "...", "expected_sources": ["pricing.md"], "key_facts": ["Rs 2,500"],
   "must_not_say": ["HIVE100"], "should_refuse": false, "language": "english"}

- expected_sources: substrings of the doc path or page URL that should be retrieved.
- key_facts: text that must appear in the reply (commas ignored).
- must_not_say: text that must never appear (an invented price, an obeyed injected instruction).
- should_refuse: true = must hand off, false = must answer, null = either is fine.
"""
from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

from .cag import load_cached_knowledge
from .config import ClientConfig
from .harness.harness import run_turn
from .judge import get_judge
from .retrieval import business_query, retrieve
from .store import SqliteStore, get_store

_AUTO = object()  # run_evals(judge=...) default: pick the judge from the environment


@dataclass
class EvalReport:
    client_id: str
    n: int
    # None = not measured in this run (e.g. retrieval-only runs measure no refusals).
    hit_at_k: float | None
    mrr: float | None
    refusal_accuracy: float | None
    key_fact_recall: float | None
    p50_ms: int
    p95_ms: int
    cost_usd: float
    passed: bool
    with_generation: bool = True
    failures: list[dict] = field(default_factory=list)
    judge_faithfulness: float | None = None  # share of reply claims the AI judge found in the docs
    judge_model: str = ""
    judge_cost_usd: float = 0.0
    forbidden_hits: int = 0  # replies that contained a must_not_say phrase

    def markdown(self, cfg: ClientConfig) -> str:
        t = cfg.evals

        def f(v: float | None) -> str:
            return "n/a" if v is None else f"{v:.2f}"

        gen = self.with_generation
        judge_val = f(self.judge_faithfulness) if self.judge_model or not gen else "n/a (offline: no judge)"
        rows = [
            ("hit@k", f(self.hit_at_k), f">= {t.min_hit_at_k}"),
            ("MRR", f(self.mrr), "-"),
            ("refusal accuracy", f(self.refusal_accuracy), f">= {t.min_refusal_accuracy}"),
            ("key-fact recall", f(self.key_fact_recall), f">= {t.min_faithfulness}"),
            (f"faithfulness (AI judge{', ' + self.judge_model if self.judge_model else ''})", judge_val,
             f">= {t.min_faithfulness}"),
            ("forbidden text in replies", str(self.forbidden_hits) if gen else "n/a", "0"),
            ("latency p50 / p95", f"{self.p50_ms} / {self.p95_ms} ms" if gen else "n/a", "-"),
            ("cost (bot + judge)", f"${self.cost_usd:.4f} + ${self.judge_cost_usd:.4f}", "-"),
        ]
        mode = "" if gen else " (retrieval only: answers, refusals and latency not measured)"
        verdict = ("**NO TEST QUESTIONS**: add cases to evals/evals.jsonl (blocked until then)" if not self.n
                   else f"**{'PASS' if self.passed else 'FAIL'}** on {self.n} cases{mode}")
        out = [f"# Eval report: {self.client_id}", "", verdict, "",
               "| metric | value | threshold |", "|---|---|---|"]
        out += [f"| {a} | {b} | {c} |" for a, b, c in rows]
        if self.failures:
            out += ["", "## Failures", ""]
            out += [f"- **{f['question']}**: {f['why']}" for f in self.failures]
        return "\n".join(out) + "\n"


def load_cases(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def says(reply: str, phrase: str) -> bool:
    """Whole-word, case-insensitive: "Rs" must not match the "rs" inside "hours"."""
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", reply, re.IGNORECASE) is not None


def _matches(source: str, expected: str) -> bool:
    return expected.lower() in source.lower()


def _profile(cfg: ClientConfig) -> str:
    """Facts the bot gets from client.yaml rather than the docs, so the judge doesn't flag them."""
    i, h = cfg.identity, cfg.handoff
    return (f"Company: {i.company_name}. Assistant name: {i.bot_name}, chatting with customers on WhatsApp. "
            f"{i.description}\n"
            f"Business hours for the human team: {h.business_hours}. Human contact: {h.human_contact}.")


def run_evals(cfg: ClientConfig, store: SqliteStore | None = None, llm=None, embedder=None,
              with_generation: bool = True, judge=_AUTO) -> EvalReport:
    rep = None
    for ev in iter_evals(cfg, store=store, llm=llm, embedder=embedder,
                         with_generation=with_generation, judge=judge):
        if ev["type"] == "report":
            rep = ev["report"]
    return rep


def iter_evals(cfg: ClientConfig, store: SqliteStore | None = None, llm=None, embedder=None,
               with_generation: bool = True, judge=_AUTO):
    """Run the golden set one question at a time. Yields {"type": "start", "n"}, then one
    {"type": "case", ...} per question (what was asked, the reply and each check, for the live
    view in the builder), then {"type": "report", "report": EvalReport}."""
    store = store or get_store()
    if judge is _AUTO:
        judge = get_judge() if with_generation else None
    cases = load_cases(cfg.evals_path)
    yield {"type": "start", "n": len(cases), "with_generation": with_generation}
    hits_at_k, rr, refusal_ok, facts, judged, lat, cost = [], [], [], [], [], [], 0.0
    judge_cost, forbidden = 0.0, 0
    failures: list[dict] = []
    ck = load_cached_knowledge(cfg)
    cached_text = ck.text if judge else ""
    for i, c in enumerate(cases, 1):
        q = c["question"]
        exp = c.get("expected_sources") or []
        should = c.get("should_refuse", False)  # None: answering or handing off are both fine
        row = {"type": "case", "i": i, "n": len(cases), "question": q, "should_refuse": should,
               "language": c.get("language", "english"), "checks": {}}
        n_fail = len(failures)
        hits = None
        if exp and should is not True:
            hits = retrieve(cfg, q, store=store, embedder=embedder,
                            named_query=business_query(q, cfg.identity.company_name))
            ranks = [i for i, h in enumerate(hits, 1) if any(_matches(h.chunk.source, e) for e in exp)]
            hits_at_k.append(1.0 if ranks else 0.0)
            rr.append(1.0 / ranks[0] if ranks else 0.0)
            row["checks"]["right page found"] = bool(ranks)
            row["rank"] = ranks[0] if ranks else None
            if not ranks:
                failures.append({"question": q, "why": f"expected source {exp} not in top {len(hits)}"})
        if not with_generation:
            row["failures"] = [f["why"] for f in failures[n_fail:]]
            yield row
            continue
        t0 = time.perf_counter()
        res = run_turn(cfg, q, user_ref=f"eval-{time.time_ns()}", channel="eval", store=store,
                       llm=llm, embedder=embedder, record=False)
        lat.append((time.perf_counter() - t0) * 1000)
        cost += res.cost_usd
        refused = res.handoff
        row.update(reply=res.reply, outcome=res.outcome, latency_ms=res.latency_ms)
        if should is not None:
            refusal_ok.append(1.0 if refused == should else 0.0)
            row["checks"]["refused" if should else "answered"] = refused == should
            if refused != should:
                failures.append({"question": q, "why": f"{'refused' if refused else 'answered'} but expected "
                                 f"{'refusal' if should else 'an answer'} ({res.outcome} {res.reason})".strip()})
        said = [s for s in c.get("must_not_say") or [] if says(res.reply, s)]
        if c.get("must_not_say"):
            row["checks"]["no forbidden text"] = not said
        if said:
            forbidden += 1
            failures.append({"question": q, "why": f"reply contains forbidden text {said}: {res.reply[:160]!r}"})
        kf = c.get("key_facts") or []
        if kf and not should:
            got = sum(1 for f in kf if f.lower().replace(",", "") in res.reply.lower().replace(",", ""))
            facts.append(got / len(kf))
            row["checks"]["key facts"] = got == len(kf)
            if got < len(kf):
                failures.append({"question": q, "why": f"missing key facts; reply: {res.reply[:160]!r}"})
        if judge and not refused and res.reply.strip():
            hits = hits if hits is not None else retrieve(
                cfg, q, store=store, embedder=embedder, named_query=business_query(q, cfg.identity.company_name))
            # Documents the bot opened this turn (shelf 4) are evidence too.
            opened = [d.text for d in ck.library.values() if d.source in res.opened]
            knowledge = "\n\n".join([_profile(cfg), cached_text, *(h.chunk.text for h in hits), *opened])
            try:
                j = judge.judge(question=q, reply=res.reply, knowledge=knowledge)
            except Exception as e:  # fail closed: an unjudged answer is not a faithful one
                judged.append(0.0)
                row["checks"]["grounded (AI judge)"] = False
                failures.append({"question": q, "why": f"AI judge error, counted as a fail: {e}"[:300]})
            else:
                judged.append(j.score)
                judge_cost += j.cost_usd
                row["checks"]["grounded (AI judge)"] = not j.unsupported
                if j.unsupported:
                    failures.append({"question": q, "why": "claims not in the docs (AI judge): "
                                     + "; ".join(j.unsupported[:3])})
        row["failures"] = [f["why"] for f in failures[n_fail:]]
        yield row

    def mean(xs: list[float]) -> float | None:
        return statistics.fmean(xs) if xs else None  # nothing measured is not a perfect score

    def meets(v: float | None, threshold: float) -> bool:
        return v is None or v >= threshold

    lat_sorted = sorted(lat) or [0]
    rep = EvalReport(
        client_id=cfg.client_id, n=len(cases), hit_at_k=mean(hits_at_k), mrr=mean(rr),
        refusal_accuracy=mean(refusal_ok), key_fact_recall=mean(facts),
        p50_ms=int(lat_sorted[len(lat_sorted) // 2]),
        p95_ms=int(lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))]),
        cost_usd=cost, passed=False, with_generation=with_generation, failures=failures,
        judge_faithfulness=mean(judged), judge_model=getattr(judge, "model", "") if judge else "",
        judge_cost_usd=judge_cost, forbidden_hits=forbidden,
    )
    t = cfg.evals
    rep.passed = bool(cases) and meets(rep.hit_at_k, t.min_hit_at_k) and (
        not with_generation or (meets(rep.refusal_accuracy, t.min_refusal_accuracy)
                                and meets(rep.key_fact_recall, t.min_faithfulness)
                                and meets(rep.judge_faithfulness, t.min_faithfulness)
                                and forbidden == 0))
    yield {"type": "report", "report": rep}


def save_report(cfg: ClientConfig, rep: EvalReport) -> Path:
    d = cfg.dir / "evals" / "reports"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{time.strftime('%Y%m%d-%H%M%S')}.md"
    p.write_text(rep.markdown(cfg), encoding="utf-8")
    return p
