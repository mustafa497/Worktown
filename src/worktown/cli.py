"""`wt` CLI: client new / ingest / scrape / chat / eval run / serve."""
from __future__ import annotations

import sys

import typer
from dotenv import load_dotenv

load_dotenv()

from . import config as C  # noqa: E402

app = typer.Typer(no_args_is_help=True, help="Worktown: documents in, WhatsApp support bot out.")
client_app = typer.Typer(help="Manage clients")
eval_app = typer.Typer(help="Evaluate a client bot")
app.add_typer(client_app, name="client")
app.add_typer(eval_app, name="eval")


@client_app.command("new")
def client_new(client_id: str, company: str = typer.Option(..., help="Company name"),
               bot_name: str = "Assistant"):
    cfg = C.new_client(client_id, company, bot_name=bot_name)
    typer.echo(f"created {cfg.dir}\n  1. drop documents into {cfg.docs_dir}\n  2. wt ingest {client_id}")


@client_app.command("list")
def client_list():
    for cid in C.list_clients():
        typer.echo(cid)


@app.command()
def scrape(client_id: str, url: str, max_pages: int = 25, max_depth: int = 2):
    """Crawl a website into clients/<id>/docs/web/."""
    from .ingest.scraper import crawl

    cfg = C.load_client(client_id)
    for ev in crawl(url, cfg.docs_dir / "web", max_pages=max_pages, max_depth=max_depth):
        mark = {"page": "+", "skip": "-", "error": "!", "done": "="}[ev.kind]
        typer.echo(f"{mark} {ev.url} {ev.title or ev.reason}")


@app.command()
def ingest(client_id: str):
    """Parse, chunk, embed and index clients/<id>/docs (incremental)."""
    from .ingest.pipeline import run_ingest

    cfg = C.load_client(client_id)
    for ev in run_ingest(cfg):
        st = ev["stage"]
        if st == "load":
            typer.echo(f"load   {ev['source']} ({ev['kind']}, {ev['chars']} chars)")
        elif st == "chunk":
            typer.echo(f"chunk  {ev['source']} -> {ev['chunks']} chunks")
        elif st == "index":
            typer.echo(f"index  {ev['source']} +{ev['added']}")
        elif st in ("skip", "remove", "error"):
            typer.echo(f"{st:<6} {ev['source']} {ev.get('reason', '')}")
        elif st == "done":
            typer.echo(f"done   {ev['stats']}")
            for w in ev.get("warnings", []):
                typer.secho(f"warn   {w}", fg="yellow")


@app.command()
def chat(client_id: str):
    """Local REPL. Shows retrieved chunks, outcome, latency and cost."""
    from .harness.harness import run_turn

    cfg = C.load_client(client_id)
    typer.echo(f"Chatting with {cfg.identity.bot_name} ({cfg.identity.company_name}). Ctrl+C to quit.")
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not q:
            continue
        r = run_turn(cfg, q, user_ref="cli", channel="cli")
        for s in r.sources[:4]:
            typer.secho(f"  [{s['n']}] {s['similarity']:.2f} {s['source']} > {s['heading']}", fg="bright_black")
        typer.secho(f"bot> {r.reply}", fg="green" if not r.handoff else "yellow")
        typer.secho(f"     {r.outcome} {r.reason} | {r.model} | {r.latency_ms} ms | ${r.cost_usd:.5f}",
                    fg="bright_black")


@eval_app.command("generate")
def eval_generate(client_id: str, n: int = typer.Option(15, help="How many questions"),
                  overwrite: bool = typer.Option(False, help="Replace an existing golden set")):
    """Write a starter golden set from the company's documents (Claude, about $0.02-0.05)."""
    from .evalgen import generate_cases, write_cases

    cfg = C.load_client(client_id)
    cases, spent = generate_cases(cfg, n=n)
    for c in cases:
        tag = "REFUSE" if c["should_refuse"] else ", ".join(c["expected_sources"]) or "-"
        typer.echo(f"  [{tag}] {c['question']}  {c['key_facts'] or ''}")
    if write_cases(cfg, cases, overwrite=overwrite):
        typer.echo(f"wrote {len(cases)} cases to {cfg.evals_path} (${spent:.4f}). Read them once, then: wt eval run {client_id}")
    else:
        typer.echo(f"{cfg.evals_path} already has cases; not replaced (use --overwrite). Cost ${spent:.4f}")


@eval_app.command("run")
def eval_run(client_id: str, retrieval_only: bool = typer.Option(False, help="Skip generation (no API calls)")):
    """Run evals; exit 1 if below the client's thresholds (use as a deploy gate)."""
    from .evals import run_evals, save_report

    cfg = C.load_client(client_id)
    rep = run_evals(cfg, with_generation=not retrieval_only)
    path = save_report(cfg, rep)
    typer.echo(rep.markdown(cfg))
    typer.echo(f"report: {path}")
    sys.exit(0 if rep.passed else 1)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, reload: bool = False):
    """Run the API (builder backend + WhatsApp webhook)."""
    import uvicorn

    uvicorn.run("worktown.api.app:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
