"""Onboarding: the questions a business answers before its bot is built.

Three steps in the builder (web/app/new): the organisation (name, industry, size, country), the
industry's questions (prices, hours, delivery...), and the bot (name, tone, languages, volume).

The answers do two jobs:
- They become knowledge. `intake.md` is written into the client's docs and pinned, so prices
  the owner typed are in the cached prompt and pass the grounding check like any document.
- They set defaults. The industry adds its never-answer topics and handoff words, the country
  picks reply languages, and the expected volume sets the daily budget.

Industry presets are generic data (no client names): adding a company stays config + docs.
`intents` per industry are the labels a decision model (harness/decider.py) would sort
messages into; nothing uses them yet.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .config import ClientConfig

# Measured, not quoted: Sonnet 5.5, full mode, warm cache, karpov-chess-club (2026-12-12).
USD_PER_MESSAGE = 0.0047


@dataclass(frozen=True)
class Question:
    id: str
    label: str
    placeholder: str = ""
    long: bool = False  # textarea


@dataclass(frozen=True)
class Industry:
    id: str
    label: str
    questions: tuple[Question, ...]
    never_answer: tuple[str, ...] = ()
    handoff_keywords: tuple[str, ...] = ()
    intents: tuple[str, ...] = ()
    tone: str = "warm, concise, professional"


# Asked of every business; the industry's own questions come first.
COMMON = (
    Question("offer", "What do you offer, in a sentence or two?",
             "What you sell or do, and for whom", long=True),
    Question("hours", "Opening hours", "Mon–Sat 10am–9pm, closed Sunday"),
    Question("location", "Address or service area", "Shop 12, Main Boulevard, Lahore"),
    Question("payment", "How customers pay", "Cash on delivery, bank transfer, JazzCash"),
    Question("refunds", "Refund, return or cancellation policy",
             "Returns within 7 days with the receipt; sale items are final.", long=True),
)

_BASE_INTENTS = ("pricing", "hours_location", "order_or_booking", "complaint", "other")

INDUSTRIES: dict[str, Industry] = {i.id: i for i in (
    Industry("restaurant", "Restaurant or food", (
        Question("prices", "Menu and prices", "Zinger burger Rs 650, family deal Rs 2,400…", long=True),
        Question("delivery", "Delivery areas, charges and minimum order", "DHA and Clifton, Rs 150, minimum Rs 1,000"),
        Question("reservations", "Reservations or catering", "Tables for 6+ need a booking; catering from 30 people"),
    ), intents=_BASE_INTENTS + ("menu", "delivery")),
    Industry("retail", "Retail or e-commerce", (
        Question("prices", "Products and price ranges", "Kurtas Rs 2,500–6,000; shawls from Rs 3,200", long=True),
        Question("delivery", "Delivery time and charges", "3–5 working days, Rs 200, free above Rs 5,000"),
        Question("stock", "How customers check stock or sizes", "Send the product link; we reply with sizes in stock"),
    ), intents=_BASE_INTENTS + ("order_status", "returns")),
    Industry("education", "Education, academy or tutoring", (
        Question("prices", "Courses and fees", "Beginner chess, 8 classes, Rs 12,000/month", long=True),
        Question("schedule", "Batches and timings", "Weekdays 5–7pm, weekends 11am–1pm"),
        Question("admission", "How to enrol, and is there a trial class?", "Free trial class; enrol by filling the form"),
    ), intents=_BASE_INTENTS + ("enrolment", "schedule")),
    Industry("healthcare", "Clinic or healthcare", (
        Question("prices", "Services and consultation fees", "GP consultation Rs 2,000; dental cleaning Rs 5,000", long=True),
        Question("doctors", "Doctors and their timings", "Dr. A: Mon/Wed/Fri 5–9pm"),
        Question("appointments", "How to book an appointment", "Call or WhatsApp; walk-ins until 8pm"),
    ), never_answer=("medical advice", "diagnosis", "prescriptions", "test results"),
       handoff_keywords=("emergency", "urgent", "bleeding"),
       intents=_BASE_INTENTS + ("appointment", "emergency"), tone="calm, clear, professional"),
    Industry("real_estate", "Real estate", (
        Question("prices", "Property types and price ranges", "2-bed flats Rs 1.8–2.4 crore in Bahria", long=True),
        Question("areas", "Areas you cover", "Bahria Town, DHA Phase 6–8"),
        Question("viewing", "How viewings and bookings work", "Viewings by appointment, Rs 50,000 token to book"),
    ), never_answer=("legal advice", "investment advice"),
       intents=_BASE_INTENTS + ("viewing", "listing")),
    Industry("travel", "Travel or tours", (
        Question("prices", "Packages and prices", "Hunza 5 days Rs 85,000 per person", long=True),
        Question("booking", "How booking and payment work", "50% advance, balance 7 days before departure"),
        Question("visa", "Visa or document help", "We assist with Umrah and UAE visit visas"),
    ), never_answer=("legal advice", "visa guarantees"),
       intents=_BASE_INTENTS + ("package", "visa")),
    Industry("beauty", "Salon, spa or beauty", (
        Question("prices", "Services and prices", "Haircut Rs 1,500; bridal makeup from Rs 45,000", long=True),
        Question("booking", "How to book, and walk-ins?", "Book on WhatsApp; walk-ins if a chair is free"),
        Question("staff", "Stylists or specialists", "Senior stylists Tue–Sun"),
    ), intents=_BASE_INTENTS + ("appointment",)),
    Industry("services", "Professional services", (
        Question("prices", "Services and rates", "Logo design from Rs 25,000; monthly SEO Rs 60,000", long=True),
        Question("process", "How an engagement works", "Free 20-minute call, then a written quote"),
        Question("turnaround", "Typical turnaround", "Logos in 5 working days"),
    ), never_answer=("legal advice",), intents=_BASE_INTENTS + ("quote",)),
    Industry("other", "Something else", (
        Question("prices", "Products or services and prices", "", long=True),
    ), intents=_BASE_INTENTS),
)}

COMPANY_SIZES = ("Just me", "2–9", "10–49", "50–249", "250–999", "1,000+", "Not applicable (individual)")

# Country -> reply languages. Anything not listed replies in English.
COUNTRIES: dict[str, tuple[str, ...]] = {
    "Pakistan": ("english", "urdu", "roman_urdu"),
    "United Arab Emirates": ("english", "urdu", "roman_urdu"),
    "Saudi Arabia": ("english", "urdu", "roman_urdu"),
    "United Kingdom": ("english",),
    "United States of America": ("english",),
    "Canada": ("english",),
    "India": ("english",),
    "Bangladesh": ("english",),
    "Other": ("english",),
}

# Expected customer messages per month -> the top of the range, used for the cost estimate.
VOLUMES: dict[str, int] = {
    "Under 1,000": 1_000,
    "1,000–5,000": 5_000,
    "5,000–20,000": 20_000,
    "20,000–100,000": 100_000,
}


def monthly_cost_usd(volume: str) -> float:
    return round(VOLUMES.get(volume, 1_000) * USD_PER_MESSAGE, 2)


def daily_budget_usd(volume: str) -> float:
    """Three times an average day, so a busy day is not cut off; never below $2."""
    per_day = VOLUMES.get(volume, 1_000) * USD_PER_MESSAGE / 30
    return float(max(2, math.ceil(per_day * 3)))


def options() -> dict:
    """Everything the builder's onboarding form needs, from one place."""
    return {
        "company_sizes": list(COMPANY_SIZES),
        "countries": list(COUNTRIES),
        "volumes": [{"label": v, "monthly_usd": monthly_cost_usd(v), "daily_budget_usd": daily_budget_usd(v)}
                    for v in VOLUMES],
        "usd_per_message": USD_PER_MESSAGE,
        "common_questions": [_q(q) for q in COMMON],
        "industries": [{"id": i.id, "label": i.label, "questions": [_q(q) for q in i.questions],
                        "never_answer": list(i.never_answer), "tone": i.tone} for i in INDUSTRIES.values()],
    }


def _q(q: Question) -> dict:
    return {"id": q.id, "label": q.label, "placeholder": q.placeholder, "long": q.long}


@dataclass
class Intake:
    industry: str = "other"
    company_size: str = ""
    country: str = ""
    monthly_messages: str = ""
    answers: dict[str, str] = field(default_factory=dict)


def questions_for(industry: str) -> tuple[Question, ...]:
    ind = INDUSTRIES.get(industry, INDUSTRIES["other"])
    return ind.questions + COMMON


def intake_markdown(company: str, intake: Intake) -> str:
    """The owner's answers as a knowledge document. Unanswered questions are left out, so the
    bot never sees an empty heading it might read as "none"."""
    parts = [f"# {company}: owner's answers", ""]
    for q in questions_for(intake.industry):
        a = (intake.answers.get(q.id) or "").strip()
        if a:
            parts += [f"## {q.label}", a, ""]
    return "\n".join(parts).rstrip() + "\n" if len(parts) > 2 else ""


def apply_intake(cfg: ClientConfig, intake: Intake) -> ClientConfig:
    """Industry, country and volume defaults on a new client's config; writes docs/intake.md."""
    ind = INDUSTRIES.get(intake.industry, INDUSTRIES["other"])
    cfg.profile.industry = ind.id
    cfg.profile.company_size = intake.company_size
    cfg.profile.country = intake.country
    cfg.profile.monthly_messages = intake.monthly_messages
    cfg.profile.intents = list(ind.intents)

    never = [t for t in cfg.topics.never_answer if t not in ind.never_answer]
    if (intake.answers.get("refunds") or "").strip():
        # The owner wrote the policy down: the bot can quote it instead of handing off.
        never = [t for t in never if t != "refunds"]
    cfg.topics.never_answer = never + list(ind.never_answer)
    cfg.handoff.keywords += [k for k in ind.handoff_keywords if k not in cfg.handoff.keywords]
    if cfg.identity.tone == "warm, concise, professional":
        cfg.identity.tone = ind.tone
    if not cfg.identity.description and (intake.answers.get("offer") or "").strip():
        cfg.identity.description = intake.answers["offer"].strip()
    if intake.country in COUNTRIES:
        cfg.languages = list(COUNTRIES[intake.country])
    if intake.monthly_messages in VOLUMES:
        cfg.budget.daily_usd = daily_budget_usd(intake.monthly_messages)

    doc = intake_markdown(cfg.identity.company_name, intake)
    if doc:
        cfg.docs_dir.mkdir(parents=True, exist_ok=True)
        (cfg.docs_dir / "intake.md").write_text(doc, encoding="utf-8")
        if "intake*" not in cfg.cag.pinned:
            cfg.cag.pinned = ["intake*", *cfg.cag.pinned]  # tiered mode: always in the prompt
    return cfg
