# Research Agent

A multi-agent research system that takes any topic, breaks it into focused sub-questions, researches them in parallel via web search, synthesizes a structured Markdown report, and scores the output using an LLM-as-judge evaluation step.

Built with Groq (Llama 3.3 70B), async Python, and Pydantic.

## Architecture

```
User query
    |
    v
 Planner          Breaks topic into 4-5 focused sub-questions (JSON mode)
    |
    v
 Researcher x N   Web search + content extraction + LLM analysis
 (in parallel)    Each finding includes a confidence score (0-1)
    |
    v
 Synthesizer      Streaming LLM call producing a structured Markdown report
    |
    v
 Evaluator        LLM-as-judge scoring: relevance, depth,
                  factual grounding, actionability (0-10 each)
```

Researchers run concurrently via `asyncio.gather` — a 5-question research job completes in roughly the same time as a single sequential lookup.

## Setup

```bash
git clone https://github.com/saketpol10/research-agent
cd research-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your Groq API key to `.env`. A free key is available at [console.groq.com](https://console.groq.com).

## Usage

```bash
python main.py "impact of LLMs on software engineering"
python main.py "agentic AI frameworks in 2025"
python main.py   # interactive prompt
```

Output streams to terminal and is saved as `<topic_slug>.md` with an appended quality scorecard.

## Sample output

```
Model: llama-3.3-70b-versatile

Step 1/4 — Planning
5 sub-questions (1.0s)
  1. What are the primary architectures and designs being used...
  2. How are agentic AI frameworks being applied across industries...
  3. What are the key challenges and limitations...
  4. What are the ethical considerations and potential risks...
  5. What advancements can be expected in the near future...

Step 2/4 — Researching in parallel
5 findings (3.7s)
  [████████░░] 85%  Primary architectures and designs...
  [█████████░] 90%  Applications across industries...
  [████████░░] 85%  Challenges and limitations...
  [█████████░] 90%  Ethical considerations...
  [█████████░] 90%  Future advancements...

Step 3/4 — Synthesizing report
## Executive Summary
...streaming output...

Step 4/4 — Evaluating report quality

  Relevance            [█████████░] 9/10
  Depth                [████████░░] 8/10
  Factual grounding    [█████████░] 9/10
  Actionability        [███████░░░] 7/10

  Overall: 8.2/10 — Strong coverage with well-cited sources; actionability
  limited by lack of concrete implementation recommendations.

Saved → agentic_AI_frameworks_in_2025.md
Total: 8.9s
```

## Design decisions

**Parallel execution** — researchers run via `asyncio.gather` over a `ThreadPoolExecutor`, keeping I/O-bound search and extraction off the event loop without blocking it.

**Typed data flow** — Pydantic models (`SubQuestion`, `ResearchFinding`, `ReportEval`) enforce structure at every agent boundary, making the pipeline easy to extend or swap components in.

**Confidence scoring** — each `ResearchFinding` carries a self-assessed confidence score. The synthesizer receives these scores and weights insights accordingly when writing the report.

**LLM-as-judge** — a dedicated evaluation agent scores the final report on four dimensions independently of the synthesis step. Scores are appended to the saved Markdown file.

**Graceful fallback** — if trafilatura fails to extract content from a URL, the researcher falls back to DuckDuckGo snippets so the pipeline never stalls.

**Streaming synthesis** — the final report streams token-by-token to the terminal as it is generated, giving real-time feedback on a step that can take several seconds.

## Stack

| Component          | Tool                          |
|--------------------|-------------------------------|
| LLM                | Groq API (Llama 3.3 70B)      |
| Web search         | DuckDuckGo (`ddgs`)           |
| Content extraction | trafilatura                   |
| Data validation    | Pydantic v2                   |
| Async runtime      | asyncio + ThreadPoolExecutor  |
| Terminal UI        | Rich                          |
