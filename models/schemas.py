from pydantic import BaseModel, Field


class SubQuestion(BaseModel):
    question: str
    angle: str = Field(description="Specific aspect or angle to investigate")


class ResearchFinding(BaseModel):
    sub_question: str
    key_insights: list[str]
    sources: list[str]
    confidence: float = Field(ge=0.0, le=1.0)


class ReportEval(BaseModel):
    relevance: int = Field(ge=0, le=10)
    depth: int = Field(ge=0, le=10)
    factual_grounding: int = Field(ge=0, le=10)
    actionability: int = Field(ge=0, le=10)
    summary: str

    @property
    def overall(self) -> float:
        return (self.relevance + self.depth + self.factual_grounding + self.actionability) / 4


class ResearchReport(BaseModel):
    topic: str
    sub_questions: list[SubQuestion]
    findings: list[ResearchFinding]
    report_markdown: str
    eval: ReportEval | None = None
