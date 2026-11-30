from openai import AsyncOpenAI
from rich.console import Console

from models.schemas import ResearchFinding

console = Console()

_SYSTEM = """\
You are an expert analyst and technical writer. Write comprehensive, well-structured
research reports in Markdown. Be precise, insightful, and cite sources inline."""

_USER = """\
Write a comprehensive research report on: {topic}

Research findings (use these as your primary source material):

{findings}

Structure your report as:
1. ## Executive Summary (3-5 sentences)
2. One ## Section per finding, with key insights explained in depth
3. ## Conclusions & Key Takeaways
4. ## Sources (bulleted list of URLs)

Be thorough but avoid padding. Prioritize insights with higher confidence scores.
Do NOT mention confidence levels, confidence scores, or percentages in the report text."""


def _format_findings(findings: list[ResearchFinding]) -> str:
    blocks = []
    for f in findings:
        insights = "\n".join(f"- {i}" for i in f.key_insights)
        sources = ", ".join(f.sources[:3])
        blocks.append(
            f"### {f.sub_question}\n"
            f"Confidence: {f.confidence:.0%}\n"
            f"{insights}\n"
            f"Sources: {sources}"
        )
    return "\n\n".join(blocks)


async def synthesize(
    client: AsyncOpenAI,
    topic: str,
    findings: list[ResearchFinding],
    model: str,
) -> str:
    report = ""
    stream = await client.chat.completions.create(
        model=model,
        reasoning_effort="low",  # reasoning tokens count against Groq's per-minute token limit
        messages=[
            {"role": "system", "content": _SYSTEM},
            {
                "role": "user",
                "content": _USER.format(
                    topic=topic,
                    findings=_format_findings(findings),
                ),
            },
        ],
        stream=True,
        temperature=0.4,
    )

    async for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            report += delta
            console.print(delta, end="", markup=False)

    console.print()
    return report
