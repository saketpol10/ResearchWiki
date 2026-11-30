import json

from openai import AsyncOpenAI

from models.schemas import ReportEval

_SYSTEM = """\
You are a research quality evaluator. Score reports objectively based on evidence quality,
not writing style. Return only valid JSON."""

_USER = """\
Topic: {topic}

Report:
{report}

Score this report on four dimensions (0-10 each):
- relevance: Does it directly address the topic?
- depth: Does it go beyond surface-level observations?
- factual_grounding: Are claims supported by cited sources?
- actionability: Does it produce useful, specific takeaways?

Return JSON:
{{
  "relevance": 8,
  "depth": 7,
  "factual_grounding": 9,
  "actionability": 6,
  "summary": "One sentence on the report's overall quality and main weakness."
}}"""


async def evaluate(
    client: AsyncOpenAI,
    topic: str,
    report_markdown: str,
    model: str,
) -> "ReportEval":
    response = await client.chat.completions.create(
        model=model,
        reasoning_effort="low",  # reasoning tokens count against Groq's per-minute token limit
        messages=[
            {"role": "system", "content": _SYSTEM},
            {
                "role": "user",
                "content": _USER.format(topic=topic, report=report_markdown[:4000]),
            },
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    data = json.loads(response.choices[0].message.content)
    return ReportEval(**data)
