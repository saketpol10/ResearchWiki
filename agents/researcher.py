import asyncio
import json

from openai import AsyncOpenAI

from models.schemas import ResearchFinding, SubQuestion
from tools.search import extract_content, search_web

_SYSTEM = """\
You are a research analyst. Given a sub-question and source material, extract key insights.
Be concise, factual, and cite sources. Return only valid JSON."""

_USER = """\
Sub-question: {question}
Angle: {angle}

Sources:
{sources}

Extract 3-5 key insights that directly answer the sub-question.
Rate your confidence (0.0–1.0) based on source quality and coverage.

Return JSON:
{{
  "key_insights": ["...", "..."],
  "sources": ["url1", "url2"],
  "confidence": 0.85
}}"""


async def research(
    client: AsyncOpenAI, sub_q: SubQuestion, model: str
) -> ResearchFinding:
    """Research one sub-question. A failure here never aborts the whole run:
    it comes back as a zero-confidence finding the synthesizer can discount."""
    try:
        return await _research(client, sub_q, model)
    except Exception as exc:
        return ResearchFinding(
            sub_question=sub_q.question,
            key_insights=[f"Research failed for this sub-question ({type(exc).__name__})."],
            sources=[],
            confidence=0.0,
        )


async def _research(
    client: AsyncOpenAI, sub_q: SubQuestion, model: str
) -> ResearchFinding:
    results = await search_web(sub_q.question, max_results=6)
    if not results:
        return ResearchFinding(
            sub_question=sub_q.question,
            key_insights=["No search results found."],
            sources=[],
            confidence=0.0,
        )

    # Extract content from top 3 results in parallel
    urls = [r.get("href", r.get("url", "")) for r in results[:3]]
    contents = await asyncio.gather(*[extract_content(url) for url in urls])

    source_blocks = []
    used_urls = []
    for url, content in zip(urls, contents):
        if content:
            source_blocks.append(f"URL: {url}\n{content[:1500]}")
            used_urls.append(url)

    # Fall back to snippets if extraction failed
    if not source_blocks:
        for r in results[:4]:
            snippet = r.get("body", r.get("snippet", ""))
            url = r.get("href", r.get("url", ""))
            if snippet:
                source_blocks.append(f"URL: {url}\nSnippet: {snippet}")
                used_urls.append(url)

    sources_text = "\n\n---\n\n".join(source_blocks[:4])

    response = await client.chat.completions.create(
        model=model,
        reasoning_effort="low",  # reasoning tokens count against Groq's per-minute token limit
        messages=[
            {"role": "system", "content": _SYSTEM},
            {
                "role": "user",
                "content": _USER.format(
                    question=sub_q.question,
                    angle=sub_q.angle,
                    sources=sources_text,
                ),
            },
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )

    data = json.loads(response.choices[0].message.content)
    return ResearchFinding(
        sub_question=sub_q.question,
        key_insights=data.get("key_insights", []),
        sources=data.get("sources", used_urls),
        confidence=float(data.get("confidence", 0.5)),
    )
