import asyncio
import json
import time
import random
from datetime import datetime
from typing import Optional, Dict, Any, List
from uuid import uuid4

from openai import OpenAI, RateLimitError
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from models.research import ResearchAgent, ResearchResult, AgentStatus
from utils.storage import DatabaseManager


class DeepResearchAgent:
    """Wrapper for individual deep research agents using OpenAI's o4-mini-deep-research"""
    
    def __init__(self, db_manager: DatabaseManager, openai_client: OpenAI, console: Console):
        self.db = db_manager
        self.client = openai_client
        self.console = console
        
    async def create_agent(self, session_id: str, topic: str, research_prompt: str) -> ResearchAgent:
        """Create a new research agent"""
        agent = ResearchAgent(
            id=str(uuid4()),
            session_id=session_id,
            topic=topic,
            research_prompt=research_prompt,
            status=AgentStatus.PENDING
        )
        
        self.db.save_agent(agent)
        return agent
        
    async def start_research(self, agent: ResearchAgent, max_tool_calls: int = 50) -> str:
        """Start background research using OpenAI API with rate limit handling"""
        max_retries = 3
        base_delay = 1.0
        
        for attempt in range(max_retries):
            try:
                agent.status = AgentStatus.RUNNING
                agent.started_at = datetime.utcnow()
                self.db.save_agent(agent)
                
                self.console.print(Panel(
                    f"Starting research on: [bold blue]{agent.topic}[/bold blue]",
                    title="Agent Started",
                    border_style="green"
                ))
                
                # Create research request with background execution
                response = self.client.responses.create(
                    model="o4-mini-deep-research",
                    input=agent.research_prompt,
                    background=True,
                    tools=[
                        {"type": "web_search_preview"},
                        {
                            "type": "code_interpreter",
                            "container": {"type": "auto"}
                        }
                    ],
                    max_tool_calls=max_tool_calls
                )
                
                # Store OpenAI response ID for tracking
                agent.openai_response_id = response.id
                self.db.save_agent(agent)
                
                return response.id
                
            except RateLimitError as e:
                if attempt < max_retries - 1:
                    # Exponential backoff with jitter
                    delay = base_delay * (2 ** attempt) + random.uniform(0.1, 1.0)
                    self.console.print(Panel(
                        f"[yellow]Rate limit hit for {agent.topic}. Retrying in {delay:.1f}s (attempt {attempt + 1}/{max_retries})[/yellow]",
                        title="Rate Limit",
                        border_style="yellow"
                    ))
                    await asyncio.sleep(delay)
                    continue
                else:
                    # Final attempt failed
                    agent.status = AgentStatus.FAILED
                    agent.error_message = f"Rate limit exceeded after {max_retries} attempts: {str(e)}"
                    self.db.save_agent(agent)
                    
                    self.console.print(Panel(
                        f"[bold red]Rate limit exceeded for {agent.topic} after {max_retries} attempts[/bold red]",
                        title="Agent Failed",
                        border_style="red"
                    ))
                    raise e
                    
            except Exception as e:
                agent.status = AgentStatus.FAILED
                agent.error_message = str(e)
                self.db.save_agent(agent)
                
                self.console.print(Panel(
                    f"[bold red]Failed to start research for {agent.topic}:[/bold red]\n{str(e)}",
                    title="Agent Failed",
                    border_style="red"
                ))
                raise e

    async def check_status(self, agent: ResearchAgent) -> AgentStatus:
        """Check the status of a running research agent"""
        if not agent.openai_response_id:
            return agent.status
            
        try:
            response = self.client.responses.retrieve(agent.openai_response_id)
            
            if response.status == "completed":
                await self._process_completed_research(agent, response)
                return AgentStatus.COMPLETED
            elif response.status == "failed":
                agent.status = AgentStatus.FAILED
                agent.error_message = f"OpenAI response failed: {response.status}"
                self.db.save_agent(agent)
                return AgentStatus.FAILED
            else:
                # Still running
                return AgentStatus.RUNNING
                
        except Exception as e:
            self.console.print(f"Error checking status for {agent.topic}: {e}")
            return agent.status
    
    async def _process_completed_research(self, agent: ResearchAgent, response) -> None:
        """Process completed research and extract results"""
        try:
            agent.status = AgentStatus.COMPLETED
            agent.completed_at = datetime.utcnow()
            
            # Extract main content from response
            content = response.output_text if hasattr(response, 'output_text') else str(response)
            
            # Extract citations from output array if available
            citations = []
            tool_calls = []
            reasoning_summary = None
            
            if hasattr(response, 'output') and response.output:
                for item in response.output:
                    item_type = getattr(item, 'type', None)
                    if item_type == 'message' and hasattr(item, 'content'):
                        for content_item in item.content:
                            content_type = getattr(content_item, 'type', None)
                            if content_type == 'output_text':
                                # Extract annotations (citations)
                                if hasattr(content_item, 'annotations'):
                                    citations.extend(content_item.annotations)
                    elif item_type in ['web_search_call', 'code_interpreter_call']:
                        tool_calls.append({
                            'type': item_type,
                            'id': getattr(item, 'id', None),
                            'action': getattr(item, 'action', {}),
                            'status': getattr(item, 'status', None)
                        })
            
            # Extract reasoning summary if available
            if hasattr(response, 'reasoning') and response.reasoning:
                if hasattr(response.reasoning, 'summary'):
                    reasoning_summary = response.reasoning.summary
                else:
                    reasoning_summary = str(response.reasoning)[:500]
            
            # Create research result
            result = ResearchResult(
                agent_id=agent.id,
                session_id=agent.session_id,
                topic=agent.topic,
                content=content,
                citations=citations,
                tool_calls=tool_calls,
                reasoning_summary=reasoning_summary,
                token_usage=getattr(response, 'usage', {}) if hasattr(response, 'usage') else None,
                cost_estimate=self._estimate_cost(getattr(response, 'usage', {})) if hasattr(response, 'usage') else None
            )
            
            # Save to database
            self.db.save_agent(agent)
            self.db.save_result(result)
            
            self.console.print(Panel(
                f"[bold green]Completed research on: {agent.topic}[/bold green]\n"
                f"Content length: {len(content)} chars\n"
                f"Citations: {len(citations)}\n"
                f"Tool calls: {len(tool_calls)}",
                title="Research Completed",
                border_style="green"
            ))
            
        except Exception as e:
            agent.status = AgentStatus.FAILED
            agent.error_message = f"Failed to process results: {str(e)}"
            self.db.save_agent(agent)
            
            self.console.print(Panel(
                f"[bold red]Failed to process results for {agent.topic}:[/bold red]\n{str(e)}",
                title="Processing Failed",
                border_style="red"
            ))
            
    def _estimate_cost(self, usage: Dict[str, int]) -> float:
        """Estimate cost based on token usage (rough approximation)"""
        if not usage:
            return 0.0
            
        # Rough cost estimates for o4-mini-deep-research (these are approximations)
        input_cost_per_1k = 0.15  # $0.15 per 1K input tokens
        output_cost_per_1k = 0.60  # $0.60 per 1K output tokens
        
        input_tokens = usage.get('prompt_tokens', 0)
        output_tokens = usage.get('completion_tokens', 0)
        
        input_cost = (input_tokens / 1000) * input_cost_per_1k
        output_cost = (output_tokens / 1000) * output_cost_per_1k
        
        return input_cost + output_cost

    async def get_progress_update(self, agent: ResearchAgent) -> Dict[str, Any]:
        """Get a progress update for the agent"""
        if not agent.openai_response_id:
            return {
                "status": agent.status.value,
                "progress": "No OpenAI response ID available"
            }
            
        try:
            response = self.client.responses.retrieve(agent.openai_response_id)
            
            progress_info = {
                "status": response.status,
                "topic": agent.topic,
                "started_at": agent.started_at.isoformat() if agent.started_at else None
            }
            
            # Add any available progress information
            if hasattr(response, 'output') and response.output:
                completed_calls = len([item for item in response.output if item.get('status') == 'completed'])
                progress_info["completed_tool_calls"] = completed_calls
                
            return progress_info
            
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "topic": agent.topic
            }