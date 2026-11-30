import asyncio
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule

from agents import plan, research, synthesize, evaluate
from models.schemas import ResearchReport

load_dotenv()

console = Console()
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
# The five parallel researchers use a smaller model: each Groq model has its own
# per-minute token quota, so splitting the work avoids rate-limit stalls.
RESEARCH_MODEL = os.getenv("GROQ_RESEARCH_MODEL", "openai/gpt-oss-20b")


async def run(topic: str) -> ResearchReport:
    client = AsyncOpenAI(
        api_key=os.environ["GROQ_API_KEY"],
        base_url="https://api.groq.com/openai/v1",
        max_retries=4,  # backs off on rate limits (429) instead of failing the run
    )

    console.print(Panel(f"[bold cyan]{topic}[/bold cyan]", title="Research Agent", padding=(1, 4)))
    console.print(f"[dim]Models: {MODEL} (planner, writer, judge), {RESEARCH_MODEL} (researchers)[/dim]\n")

    # --- Plan ---
    console.print("[bold yellow]Step 1/4 — Planning[/bold yellow]")
    t0 = time.perf_counter()
    sub_questions = await plan(client, topic, MODEL)
    console.print(f"[green]✓ {len(sub_questions)} sub-questions ({time.perf_counter()-t0:.1f}s)[/green]")
    for i, sq in enumerate(sub_questions, 1):
        console.print(f"  [dim]{i}.[/dim] {sq.question}")

    # --- Research in parallel ---
    console.print(f"\n[bold yellow]Step 2/4 — Researching in parallel[/bold yellow]")
    t1 = time.perf_counter()
    findings = list(
        await asyncio.gather(*[research(client, sq, RESEARCH_MODEL) for sq in sub_questions])
    )
    elapsed = time.perf_counter() - t1
    console.print(f"[green]✓ {len(findings)} findings ({elapsed:.1f}s)[/green]")
    for f in findings:
        bar = "█" * int(f.confidence * 10) + "░" * (10 - int(f.confidence * 10))
        console.print(f"  [{bar}] {f.confidence:.0%}  {f.sub_question[:70]}")

    # --- Synthesize ---
    console.print(f"\n[bold yellow]Step 3/4 — Synthesizing report[/bold yellow]")
    console.print(Rule(style="dim"))
    t2 = time.perf_counter()
    report_md = await synthesize(client, topic, findings, MODEL)
    console.print(Rule(style="dim"))
    console.print(f"[green]✓ Report complete ({time.perf_counter()-t2:.1f}s)[/green]")

    # --- Evaluate (LLM-as-judge) ---
    console.print(f"\n[bold yellow]Step 4/4 — Evaluating report quality[/bold yellow]")
    t3 = time.perf_counter()
    eval_result = await evaluate(client, topic, report_md, MODEL)
    console.print(f"[green]✓ Evaluation complete ({time.perf_counter()-t3:.1f}s)[/green]\n")

    scores = [
        ("Relevance",         eval_result.relevance),
        ("Depth",             eval_result.depth),
        ("Factual grounding", eval_result.factual_grounding),
        ("Actionability",     eval_result.actionability),
    ]
    for label, score in scores:
        bar = "█" * score + "░" * (10 - score)
        console.print(f"  {label:<20} [{bar}] {score}/10")
    console.print(f"\n  [dim]Overall: {eval_result.overall:.1f}/10 — {eval_result.summary}[/dim]")

    # --- Save ---
    slug = "".join(c if c.isalnum() or c == " " else "" for c in topic).strip()
    slug = slug.replace(" ", "_")[:60]
    out_path = Path(f"{slug}.md")
    eval_block = (
        f"\n\n---\n\n## Report Quality (LLM-as-judge)\n\n"
        f"| Dimension | Score |\n|---|---|\n"
        + "".join(f"| {l} | {s}/10 |\n" for l, s in scores)
        + f"\n**Overall: {eval_result.overall:.1f}/10** — {eval_result.summary}"
    )
    out_path.write_text(f"# {topic}\n\n{report_md}{eval_block}")
    console.print(f"\n[blue]Saved → {out_path.resolve()}[/blue]")

    total = time.perf_counter() - t0
    console.print(f"[dim]Total: {total:.1f}s[/dim]")

    return ResearchReport(
        topic=topic,
        sub_questions=sub_questions,
        findings=findings,
        report_markdown=report_md,
        eval=eval_result,
    )


def main():
    if len(sys.argv) > 1:
        topic = " ".join(sys.argv[1:])
    else:
        topic = console.input("[bold]Research topic:[/bold] ").strip()
        if not topic:
            console.print("[red]No topic provided.[/red]")
            sys.exit(1)

    asyncio.run(run(topic))


if __name__ == "__main__":
    main()
