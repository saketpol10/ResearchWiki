import json

from openai import AsyncOpenAI

from models.schemas import SubQuestion

_SYSTEM = """\
You are a research planner. Break any topic into focused, non-overlapping sub-questions
that together give comprehensive coverage. Return only valid JSON."""

_USER = """\
Topic: {topic}

Break this into 4-5 focused sub-questions. Each should target a distinct angle.

Return JSON:
{{
  "sub_questions": [
    {{"question": "...", "angle": "..."}},
    ...
  ]
}}"""


async def plan(client: AsyncOpenAI, topic: str, model: str) -> list[SubQuestion]:
    response = await client.chat.completions.create(
        model=model,
        reasoning_effort="low",  # reasoning tokens count against Groq's per-minute token limit
        messages=[
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": _USER.format(topic=topic)},
        ],
        response_format={"type": "json_object"},
        temperature=0.3,
    )
    data = json.loads(response.choices[0].message.content)
    return [SubQuestion(**q) for q in data["sub_questions"]]
