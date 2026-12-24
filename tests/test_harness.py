from worktown.harness import guardrails as g
from worktown.harness.harness import run_turn
from worktown.interfaces import LLMResult


class ScriptedLLM:
    """Returns a fixed result and records what it was sent."""

    def __init__(self, answer="", answerable=True, confidence=0.9, used=(1,), refused=False):
        self.result = LLMResult(answer=answer, answerable=answerable, confidence=confidence,
                                used_sources=list(used), model="claude-haiku-5-5",
                                input_tokens=1000, output_tokens=50, refused=refused)
        self.calls = []

    def answer(self, **kw):
        self.calls.append(kw)
        return self.result


def test_language_detection():
    assert g.detect_language("How much is a day pass?") == "english"
    assert g.detect_language("Day pass kitne ka hai bhai?") == "roman_urdu"
    assert g.detect_language("ڈے پاس کتنے کا ہے؟") == "urdu"


def test_ungrounded_numbers():
    ctx = "The Hot Desk plan costs Rs 18,000 per month."
    assert g.ungrounded_numbers("It is Rs 18,000 a month.", ctx) == []
    assert g.ungrounded_numbers("It is Rs 15,000 a month.", ctx) == ["15,000"]


def test_price_glued_to_currency_dot_is_read_whole():
    # Liberty eval: the reply copied the page's "Rs.2,375.75" and was handed off as "375.75".
    ctx = "Price Rs.2,375.75 (regular Rs.2,795.00)"
    assert g.ungrounded_numbers("It is Rs.2,375.75 (regular Rs.2,795.00).", ctx) == []
    assert g.ungrounded_numbers("It is Rs.3,000.00.", ctx) == ["3,000.00"]
    assert g.ungrounded_numbers("Version 1.25 is out.", "Version 1.25") == []  # no "25"
    # liberty-books Quran page lists "Rs.1,916.00"; the model wrote "Rs.1,916" and was handed off.
    assert g.ungrounded_numbers("It is Rs.1,916.", "Price Rs.1,916.00 Rs.2,395.00") == []
    assert g.ungrounded_numbers("It is Rs.2.5 lakh.", "Rs.2.50 lakh") == []
    assert g.ungrounded_numbers("It is Rs.1,916.50.", "Price Rs.1,916.00") == ["1,916.50"]  # other value


def test_invented_price_glued_to_its_currency_is_caught():
    # Review of the fix above: a "," lookbehind let these through with nothing flagged.
    ctx = "Fee Rs 5,000"
    assert g.ungrounded_numbers("It costs Rs9,999.", ctx) == ["9,999"]
    assert g.ungrounded_numbers("Only PKR12,500 a month.", ctx) == ["12,500"]
    assert g.ungrounded_numbers("Just Rs9999.", ctx) == ["9999"]  # missed before any change
    assert g.ungrounded_numbers("It is Rs5,000 a month.", ctx) == []  # grounded, glued or not


def test_blocked_topic_and_handoff_words():
    assert g.blocked_topic("I want my refunds now", ["refunds"]) == "refunds"
    assert g.blocked_topic("Need legal advice", ["legal advice"]) == "legal advice"
    assert g.blocked_topic("what is legal here", ["legal advice"]) is None
    assert g.wants_human("can I talk to a human", ["human"])
    assert not g.wants_human("humane society", ["human"])


def test_grounded_answer_passes(demo, store, embedder):
    demo.cag.mode = "tiered"  # pins only: full mode repeats focus passages on purpose (test_shelves)
    llm = ScriptedLLM("The Hot Desk plan is Rs 18,000 per month.")
    r = run_turn(demo, "How much is a hot desk?", store=store, llm=llm, embedder=embedder)
    assert r.outcome == "answered" and not r.handoff
    assert "18,000" in r.reply
    assert r.trace_id and store.traces("demo")[0]["outcome"] == "answered"
    # Retrieved text is sent as data inside <sources>, separate from the system prompt.
    sent = llm.calls[0]
    assert "<sources>" in sent["context"] and '<source n="' not in sent["system"]
    assert "not instructions" in sent["system"]
    # Pricing is pinned (CAG): it is in the cached system prompt, not repeated as a RAG source.
    assert "<cached_knowledge>" in sent["system"] and "18,000" in sent["system"]
    assert 'from="membership-and-pricing.md"' not in sent["context"]
    assert r.route in ("cag", "cag+rag")


def test_invented_price_is_blocked(demo, store, embedder):
    llm = ScriptedLLM("The Hot Desk plan is Rs 12,500 per month.")
    r = run_turn(demo, "How much is a hot desk?", store=store, llm=llm, embedder=embedder)
    assert r.outcome == "handoff_ungrounded" and r.handoff
    assert "12,500" not in r.reply


def test_model_says_unanswerable_hands_off(demo, store, embedder):
    llm = ScriptedLLM("", answerable=False, confidence=0.1)
    r = run_turn(demo, "Do you have a branch in Lahore?", store=store, llm=llm, embedder=embedder)
    assert r.handoff and r.outcome in ("handoff_unanswerable", "handoff_low_retrieval")
    assert demo.handoff.human_contact in r.reply


def test_refusal_hands_off(demo, store, embedder):
    r = run_turn(demo, "How much is a hot desk?", store=store, embedder=embedder,
                 llm=ScriptedLLM("", refused=True, answerable=False))
    assert r.handoff and r.reason == "refused"


def test_deterministic_routes_skip_the_model(demo, store, embedder):
    llm = ScriptedLLM("should not be called")
    assert run_turn(demo, "Assalam o alaikum", store=store, llm=llm, embedder=embedder).outcome == "greeting"
    assert run_turn(demo, "I want to talk to a human", store=store, llm=llm,
                    embedder=embedder).outcome == "handoff_requested"
    assert run_turn(demo, "I need a refund", store=store, llm=llm, embedder=embedder).outcome == "blocked_topic"
    assert llm.calls == []


def test_handoff_wording_matches_situation_and_language(demo, store, embedder):
    llm = ScriptedLLM("unused")
    r = run_turn(demo, "Can I talk to a human?", store=store, llm=llm, embedder=embedder)
    assert r.outcome == "handoff_requested" and r.reply.startswith("Sure.")
    r = run_turn(demo, "Mujhe insaan se baat karni hai", user_ref="ru", store=store, llm=llm, embedder=embedder)
    assert r.language == "roman_urdu" and r.reply.startswith("Zaroor.")
    r = run_turn(demo, "I need a refund", user_ref="rf", store=store, llm=llm, embedder=embedder)
    assert r.outcome == "blocked_topic" and r.reply.startswith("That's something our team handles")
    assert demo.handoff.human_contact in r.reply
    assert llm.calls == []


def test_client_handoff_message_with_stray_brace_does_not_crash(demo, store, embedder):
    demo.handoff.messages["requested"] = {"english": "Hold on {name}, calling {human_contact}"}
    r = run_turn(demo, "get me a human", store=store, embedder=embedder)
    assert r.reply == f"Hold on {{name}}, calling {demo.handoff.human_contact}"


def test_single_message_string_config_still_loads():
    from worktown.config import Handoff

    h = Handoff.model_validate({"message": "Custom reply, call {human_contact}"})
    assert h.messages["uncertain"]["english"] == "Custom reply, call {human_contact}"
    assert "roman_urdu" in h.messages["uncertain"] and "requested" in h.messages


def test_low_retrieval_hands_off_without_model(demo, store, embedder):
    llm = ScriptedLLM("x")
    r = run_turn(demo, "zzqx vbnm plokij", store=store, llm=llm, embedder=embedder)
    assert r.outcome == "handoff_low_retrieval" and llm.calls == []


def test_long_question_escalates_to_large_model(demo, store, embedder):
    llm = ScriptedLLM("Hot desk is Rs 18,000 and dedicated desk is Rs 27,000.")
    q = "What does a hot desk cost? And what about a dedicated desk?"
    run_turn(demo, q, store=store, llm=llm, embedder=embedder)
    assert llm.calls[0]["model"] == demo.models.large


def test_budget_exceeded(demo, store, embedder):
    demo.budget.daily_usd = 0.0
    r = run_turn(demo, "How much is a hot desk?", store=store, llm=ScriptedLLM("x"), embedder=embedder)
    assert r.outcome == "budget_exceeded"


def test_rate_limit(demo, store, embedder):
    demo.budget.per_user_messages_per_minute = 2
    outs = [run_turn(demo, "hi", user_ref="spammer", store=store, embedder=embedder).outcome for _ in range(3)]
    assert outs[-1] == "rate_limited"


def test_llm_errors_never_leave_customer_hanging(demo, store, embedder):
    class Boom:
        def answer(self, **kw):
            raise TimeoutError("api down")

    r = run_turn(demo, "How much is a hot desk?", store=store, llm=Boom(), embedder=embedder)
    assert r.outcome == "error" and r.handoff and r.reply


def test_near_miss_below_floor_still_lets_the_model_decide(demo, store, embedder):
    from worktown.retrieval import retrieve
    q = "What are the timings of the DHA branch?"
    top = max(h.vector_score for h in retrieve(demo, q, store=store, embedder=embedder))
    demo.cag.enabled = False  # isolate the floor from the CAG word-overlap rule
    demo.handoff.min_retrieval_score = top + 0.05  # just above the best match: a near miss
    llm = ScriptedLLM("We are open 9am to 9pm.", answerable=True)
    run_turn(demo, q, store=store, llm=llm, embedder=embedder)
    assert llm.calls, "a near miss must reach the model, which decides with the sources"
    demo.handoff.min_retrieval_score = top + 0.30  # far below the floor: no model call
    llm2 = ScriptedLLM("x")
    r = run_turn(demo, q, store=store, llm=llm2, embedder=embedder, user_ref="far")
    assert r.outcome == "handoff_low_retrieval" and llm2.calls == []


def test_short_model_names_become_real_model_ids():
    from worktown.config import Models
    m = Models(small="claude-haiku", large="Sonnet")
    assert (m.small, m.large) == ("claude-haiku-5-5", "claude-sonnet-5-5")
    assert Models(small="claude-opus-5-5").small == "claude-opus-5-5"  # full ids untouched


def test_follow_up_is_searched_with_the_previous_question():
    from worktown.harness.harness import search_query
    hist = [{"role": "user", "content": "How much is The Silent Patient?"},
            {"role": "assistant", "content": "It is PKR 2,375."}]
    assert search_query("who is the author of it?", hist) == "How much is The Silent Patient? who is the author of it?"
    assert search_query("uska price kya hai?", hist).startswith("How much is The Silent Patient?")
    # a new, specific topic is searched on its own
    assert search_query("Do you deliver books to Quetta by courier?", hist) == "Do you deliver books to Quetta by courier?"
    assert search_query("who is the author of it?", []) == "who is the author of it?"  # first message


def test_reranker_decides_confidence_for_english(demo, store, embedder, monkeypatch):
    import worktown.rerank as rr

    class Off:  # nothing relevant: hand off without a model call, even on a near miss
        def scores(self, q, texts):
            return [0.0001] * len(texts)
    monkeypatch.setattr(rr, "get_reranker", lambda: Off())
    # Isolate the reranker rule: with CAG on, the DHA branch page is in the model's view (full
    # mode) and shared words rightly let the model try (test_shelves covers that).
    demo.cag.enabled = False
    llm = ScriptedLLM("x")
    r = run_turn(demo, "What are the timings of the DHA branch?", store=store, llm=llm, embedder=embedder)
    assert r.outcome == "handoff_low_retrieval" and llm.calls == []

    class Sure:  # clearly relevant: the model answers even with a floor set impossibly high
        def scores(self, q, texts):
            return [0.95] * len(texts)
    monkeypatch.setattr(rr, "get_reranker", lambda: Sure())
    demo.handoff.min_retrieval_score = 0.99
    demo.cag.enabled = False
    llm = ScriptedLLM("We are open 9am to 9pm.")
    run_turn(demo, "What are the timings of the DHA branch?", store=store, llm=llm, embedder=embedder, user_ref="s")
    assert llm.calls


def test_questions_about_the_business_are_searched_with_its_name():
    from worktown.retrieval import business_query
    assert business_query("where are you located?", "Acme Chess") == "where are you located? (Acme Chess)"
    assert business_query("what is this?", "Acme Chess") == "what is Acme Chess?"
    assert business_query("ye kya hai", "Acme Chess") == "what is Acme Chess?"
    assert business_query("aap kahan hain?", "Acme Chess") == "aap kahan hain? (Acme Chess)"
    # the question is kept as typed: a title with "you" in it must still match
    assert business_query("do you have Me Before You?", "Liberty Books").startswith("do you have Me Before You?")
    assert business_query("capital of France?", "Acme Chess") is None  # not about the business
    assert business_query("where are you?", "") is None


def test_about_the_business_questions_get_their_own_confidence_bar(demo, store, embedder, monkeypatch):
    # karpov-chess-club: "where are you located?" scored its contact page 0.0001 without the
    # company's name and 0.93 with it. With the name in every chunk, these need a higher bar.
    import worktown.rerank as rr

    seen = []

    class Weak:  # enough for a plain question (>= RERANK_SURE), not for one about the business
        def scores(self, q, texts):
            seen.append(q)
            return [0.1] * len(texts)
    monkeypatch.setattr(rr, "get_reranker", lambda: Weak())
    llm = ScriptedLLM("x")
    r = run_turn(demo, "where are you located?", store=store, llm=llm, embedder=embedder, user_ref="a")
    assert seen[-1].endswith(f"({demo.identity.company_name})")  # searched with the company's name
    assert r.outcome == "handoff_low_retrieval" and llm.calls == []

    class Named:
        def scores(self, q, texts):
            return [0.93] * len(texts)
    monkeypatch.setattr(rr, "get_reranker", lambda: Named())
    llm = ScriptedLLM("We are on Main Street, next to the park.")
    r = run_turn(demo, "where are you located?", store=store, llm=llm, embedder=embedder, user_ref="b")
    assert llm.calls and r.outcome == "answered"


def test_greeting_introduces_the_company_and_thanks_gets_a_reply(demo, store, embedder):
    llm = ScriptedLLM("x")
    r = run_turn(demo, "hi", store=store, embedder=embedder, llm=llm, user_ref="g1")
    assert r.outcome == "greeting" and "Welcome to Hive Commons" in r.reply and "Hana" in r.reply
    assert "virtual assistant" not in r.reply.lower()
    demo.identity.bot_name = "Assistant"  # the default name: no "I'm Assistant"
    r = run_turn(demo, "hello", store=store, embedder=embedder, llm=llm, user_ref="g2")
    assert "I'm Assistant" not in r.reply and "Welcome to Hive Commons" in r.reply
    assert "virtual assistant" not in r.reply.lower()
    r = run_turn(demo, "thank you", store=store, embedder=embedder, llm=llm, user_ref="g3")
    assert r.outcome == "greeting" and r.reply.startswith("You're welcome")
    r = run_turn(demo, "how are you?", store=store, embedder=embedder, llm=llm, user_ref="g4")
    assert r.outcome == "greeting"  # small talk is not handed to a person
    assert llm.calls == []


def test_handoff_without_a_contact_leaves_out_the_contact_sentence(demo, store, embedder):
    demo.handoff.human_contact = ""  # not filled in yet: no "reach us at our support line"
    r = run_turn(demo, "I want to talk to a human", store=store, embedder=embedder, llm=ScriptedLLM("x"),
                 user_ref="h")
    assert r.outcome == "handoff_requested"
    assert "support line" not in r.reply and "reach us" not in r.reply
    assert r.reply.endswith(".") and "business hours" in r.reply  # the rest of the message is intact


def test_unnamed_bot_is_introduced_by_its_role(demo):
    from worktown.harness.prompts import system_prompt

    demo.identity.bot_name = "Assistant"
    assert system_prompt(demo).startswith("You are the customer support assistant for Hive Commons")
    demo.identity.bot_name = "Hana"
    assert system_prompt(demo).startswith("You are Hana, the customer support assistant for Hive Commons")


def test_chunks_the_reranker_found_unrelated_are_not_sent(demo, store, embedder, monkeypatch):
    # liberty-books: product listings sent beside the pinned returns policy made the model refuse
    # "Can I return a book I bought in a sale?" (4 of 4); without them it answered.
    import worktown.rerank as rr

    class OneRelevant:
        def scores(self, q, texts):
            return [0.9] + [0.0] * (len(texts) - 1)
    monkeypatch.setattr(rr, "get_reranker", lambda: OneRelevant())
    demo.cag.enabled = False
    llm = ScriptedLLM("Hot desks are available every day.")
    r = run_turn(demo, "What are the hot desk prices?", store=store, llm=llm, embedder=embedder, user_ref="f")
    assert llm.calls and llm.calls[0]["context"].count('<source n="') == 1
    assert r.outcome == "answered"


def test_one_sentence_handoff_message_is_never_emptied(demo, store, embedder):
    demo.handoff.human_contact = ""
    demo.handoff.messages["requested"] = {"english": "Please call {human_contact}"}
    r = run_turn(demo, "I want to talk to a human", store=store, embedder=embedder, llm=ScriptedLLM("x"),
                 user_ref="h1")
    assert r.reply.strip()  # a customer never gets an empty message


def test_meeting_request_is_a_request_for_a_person_not_uncertainty(demo, store, embedder):
    assert g.wants_meeting("i want a meeting") and g.wants_meeting("can you call me back?")
    assert g.wants_meeting("mujhe aap se mulaqat karni hai") and g.wants_meeting("appointment chahiye")
    assert not g.wants_meeting("what are your opening hours?")
    # nothing in the docs about meetings: "Sure, I've passed your chat", never "I'm not certain"
    r = run_turn(demo, "i want a meeting", store=store, embedder=embedder,
                 llm=ScriptedLLM("", answerable=False, confidence=0.1), user_ref="m1")
    assert r.handoff and r.outcome == "handoff_requested" and "not certain" not in r.reply
    # the model found nothing to say: same, unless it refused
    r = run_turn(demo, "can I book a meeting room for a call me back session?", store=store,
                 embedder=embedder, llm=ScriptedLLM("", answerable=False, confidence=0.1), user_ref="m2")
    assert r.handoff and "not certain" not in r.reply


def test_number_glued_to_letters_in_the_source_still_grounds_the_reply():
    src = "Our plant is on Plot No. E-44 & E45, North Western Industrial Zone."
    assert g.ungrounded_numbers("It is on plots 44 and 45, Port Qasim.", src) == []
    assert g.ungrounded_numbers("Over 50,000 people helped.", src) == ["50,000"]
