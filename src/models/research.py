from datetime import datetime
from enum import Enum
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field


class AgentStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running" 
    COMPLETED = "completed"
    FAILED = "failed"


class ResearchSession(BaseModel):
    id: str = Field(..., description="Unique session identifier")
    original_prompt: str = Field(..., description="The original user prompt")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    status: AgentStatus = AgentStatus.PENDING
    total_agents: int = Field(default=0, description="Total number of research agents")
    completed_agents: int = Field(default=0, description="Number of completed agents")
    failed_agents: int = Field(default=0, description="Number of failed agents")
    meta_analysis: Optional[str] = Field(None, description="Final cross-topic synthesis")
    total_cost: Optional[float] = Field(None, description="Total API cost for session")


class ResearchAgent(BaseModel):
    id: str = Field(..., description="Unique agent identifier")
    session_id: str = Field(..., description="Parent session ID")
    topic: str = Field(..., description="Research topic/domain")
    research_prompt: str = Field(..., description="Detailed research prompt for this agent")
    openai_response_id: Optional[str] = Field(None, description="OpenAI response ID")
    status: AgentStatus = AgentStatus.PENDING
    created_at: datetime = Field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    progress_notes: List[str] = Field(default_factory=list, description="Progress updates")
    error_message: Optional[str] = None


class ResearchResult(BaseModel):
    agent_id: str = Field(..., description="Agent that produced this result")
    session_id: str = Field(..., description="Parent session ID") 
    topic: str = Field(..., description="Research topic")
    content: str = Field(..., description="Main research content/report")
    citations: List[Dict[str, Any]] = Field(default_factory=list, description="Source citations")
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list, description="Tool calls made")
    reasoning_summary: Optional[str] = Field(None, description="Summary of reasoning process")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    token_usage: Optional[Dict[str, int]] = Field(None, description="Token usage stats")
    cost_estimate: Optional[float] = Field(None, description="Estimated cost for this result")