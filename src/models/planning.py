from typing import List, Optional
from pydantic import BaseModel, Field


class ResearchPrompt(BaseModel):
    topic: str = Field(..., description="The research domain/topic name")
    prompt: str = Field(..., description="Detailed research prompt for this domain")
    priority: Optional[str] = Field(None, description="Priority level: high, medium, low")
    estimated_duration: Optional[str] = Field(None, description="Estimated research duration")


class ResearchPlan(BaseModel):
    research_prompts: List[ResearchPrompt] = Field(..., description="List of domain-specific research prompts")
    total_domains: int = Field(..., description="Total number of research domains")
    research_strategy: str = Field(..., description="Overall research strategy and approach")
    success_criteria: List[str] = Field(..., description="Criteria for successful research completion")


class MetaAnalysisOutline(BaseModel):
    cross_domain_themes: List[str] = Field(..., description="Key themes that span multiple domains")
    interconnections: List[str] = Field(..., description="How different domains connect and influence each other")
    strategic_opportunities: List[str] = Field(..., description="Key opportunities identified across domains")
    risk_factors: List[str] = Field(..., description="Major risks and challenges identified")
    actionable_insights: List[str] = Field(..., description="Specific actionable recommendations")
    timeline_considerations: List[str] = Field(..., description="Timing and sequencing considerations")


class ResearchQualityAssessment(BaseModel):
    completeness_score: int = Field(..., ge=1, le=10, description="How complete is the research (1-10)")
    reliability_score: int = Field(..., ge=1, le=10, description="How reliable are the sources (1-10)")
    timeliness_score: int = Field(..., ge=1, le=10, description="How current is the information (1-10)")
    coverage_gaps: List[str] = Field(..., description="Areas where research coverage is insufficient")
    confidence_level: str = Field(..., description="Overall confidence in findings: high, medium, low")
    recommendations_for_improvement: List[str] = Field(..., description="How to improve research quality")