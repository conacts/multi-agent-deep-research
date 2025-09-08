#!/usr/bin/env python3

import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from typing import Optional

import click
from dotenv import load_dotenv
from openai import OpenAI
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, Confirm
from rich.text import Text

# Load environment variables from .env file
load_dotenv()

# Add src to path so we can import our modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.research import ResearchSession, AgentStatus
from models.planning import ResearchPlan
from utils.storage import DatabaseManager
from utils.prompts import PromptTemplates
from orchestrator.agent import DeepResearchAgent
from orchestrator.monitor import ResearchMonitor
from orchestrator.aggregator import ResultAggregator


class ResearchOrchestrator:
    """Main orchestrator for multi-agent deep research"""
    
    def __init__(self):
        self.console = Console()
        self.openai_client = None
        self.db_manager = None
        self.research_agent = None
        self.monitor = None
        self.aggregator = None
        
    def _initialize_components(self) -> bool:
        """Initialize OpenAI client and other components"""
        # Check for OpenAI API key
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            self.console.print(Panel(
                "[bold red]ERROR: OPENAI_API_KEY environment variable not set[/bold red]\n\n"
                "Please set your OpenAI API key:\n"
                "[cyan]export OPENAI_API_KEY=your_api_key_here[/cyan]",
                title="Configuration Error",
                border_style="red"
            ))
            return False
            
        try:
            # Initialize OpenAI client
            self.openai_client = OpenAI(api_key=api_key, timeout=3600)
            
            # Initialize components
            self.db_manager = DatabaseManager()
            self.research_agent = DeepResearchAgent(self.db_manager, self.openai_client, self.console)
            self.monitor = ResearchMonitor(self.db_manager, self.research_agent, self.console)
            self.aggregator = ResultAggregator(self.db_manager, self.openai_client, self.console)
            
            return True
            
        except Exception as e:
            self.console.print(Panel(
                f"[bold red]Failed to initialize components:[/bold red]\n{str(e)}",
                title="Initialization Error",
                border_style="red"
            ))
            return False
    
    async def start_research_session(self, prompt: str, max_tool_calls: int = 50, max_agents: int = 5) -> Optional[str]:
        """Start a new multi-agent research session"""
        if not self._initialize_components():
            return None
            
        try:
            # Create research session
            session = ResearchSession(
                id=str(uuid4()),
                original_prompt=prompt,
                status=AgentStatus.PENDING
            )
            
            self.console.print(Panel(
                f"[bold blue]Starting Research Session[/bold blue]\n\n"
                f"Session ID: {session.id}\n"
                f"Prompt: {prompt[:200]}...\n"
                f"Max tool calls per agent: {max_tool_calls}",
                title="🚀 Research Session",
                border_style="blue"
            ))
            
            # Break down the prompt into domain-specific research questions
            self.console.print("[yellow]🤖 Generating structured research plan with GPT-5...[/yellow]")
            
            breakdown_prompt = PromptTemplates.create_domain_breakdown_prompt(prompt)
            
            try:
                breakdown_response = self.openai_client.responses.parse(
                    model="gpt-5",
                    input=breakdown_prompt,
                    text_format=ResearchPlan,
                    reasoning={"effort": "low"},  # Fast planning
                    text={"verbosity": "medium"}
                )
                
                research_plan = breakdown_response.output_parsed
                research_prompts = [
                    {
                        "topic": rp.topic,
                        "prompt": rp.prompt
                    }
                    for rp in research_plan.research_prompts[:max_agents]  # Limit to max_agents
                ]
                
                self.console.print(f"[green]✓ Generated {len(research_prompts)} targeted research prompts[/green]")
                self.console.print(f"[cyan]📋 Strategy: {research_plan.research_strategy[:100]}...[/cyan]")
                
            except Exception as e:
                self.console.print(f"[yellow]⚠️ Falling back to default prompts (GPT-5 structured output failed: {e})[/yellow]")
                # Fallback to default prompts
                research_prompts = [
                    {
                        "topic": domain["topic"],
                        "prompt": PromptTemplates.enhance_research_prompt(prompt, domain["topic"])
                    }
                    for domain in PromptTemplates.DEFAULT_RESEARCH_DOMAINS[:max_agents]  # Limit to max_agents
                ]
            
            # Create and start research agents
            session.total_agents = len(research_prompts)
            self.db_manager.save_session(session)
            
            # Create agents and start research
            agents = []
            for research_item in research_prompts:
                agent = await self.research_agent.create_agent(
                    session.id,
                    research_item["topic"],
                    research_item["prompt"]
                )
                agents.append(agent)
            
            # Start agents with staggered timing to avoid rate limits
            self.console.print(f"[yellow]🚀 Starting {len(agents)} research agents with rate limiting...[/yellow]")
            
            started_count = 0
            for i, agent in enumerate(agents):
                try:
                    await self.research_agent.start_research(agent, max_tool_calls)
                    started_count += 1
                    
                    # Add delay between agent starts to avoid rate limits
                    if i < len(agents) - 1:  # Don't delay after last agent
                        await asyncio.sleep(2.0)  # 2 second delay between starts
                        
                except Exception as e:
                    self.console.print(f"[red]Failed to start agent for {agent.topic}: {e}[/red]")
                    continue
            
            self.console.print(f"[green]✓ Started {started_count}/{len(agents)} research agents[/green]")
            
            self.console.print(Panel(
                f"[bold green]✓ All agents started successfully![/bold green]\n\n"
                f"Session ID: {session.id}\n"
                f"Active agents: {len(agents)}\n\n"
                f"[dim]Use 'research monitor {session.id}' to track progress[/dim]",
                title="Agents Launched",
                border_style="green"
            ))
            
            return session.id
            
        except Exception as e:
            self.console.print(Panel(
                f"[bold red]Failed to start research session:[/bold red]\n{str(e)}",
                title="Session Failed",
                border_style="red"
            ))
            return None

    async def monitor_session(self, session_id: str, check_interval: int = 30) -> None:
        """Monitor a research session until completion"""
        if not self._initialize_components():
            return
            
        await self.monitor.monitor_session(session_id, check_interval)
        
        # After completion, automatically generate meta-analysis
        self.console.print("\n[cyan]🧠 Generating cross-domain meta-analysis...[/cyan]")
        await self.aggregator.generate_meta_analysis(session_id)
            
        # Automatically export results as markdown (default)
        self.console.print("\n[cyan]📁 Exporting results as markdown...[/cyan]")
        self.aggregator.export_results(session_id, formats=["markdown"])

    def show_session_status(self, session_id: str) -> None:
        """Show status of a research session"""
        if not self._initialize_components():
            return
            
        self.monitor.display_session_status(session_id)

    def list_sessions(self, limit: int = 10) -> None:
        """List recent research sessions"""
        if not self._initialize_components():
            return
            
        self.monitor.list_recent_sessions(limit)

    def show_results(self, session_id: str) -> None:
        """Display results summary for a session"""
        if not self._initialize_components():
            return
            
        self.aggregator.display_results_summary(session_id)

    async def export_session(self, session_id: str, formats: list = None) -> None:
        """Export session results"""
        if not self._initialize_components():
            return
            
        if formats is None:
            formats = ["markdown"]  # Default to markdown only
            
        self.aggregator.export_results(session_id, formats=formats)


# Click CLI commands
@click.group()
@click.version_option()
def cli():
    """🔬 Multi-Agent Deep Research Orchestrator
    
    Coordinate multiple AI research agents to conduct comprehensive analysis
    across geopolitics, economy, technology, and other global domains.
    """
    pass

@cli.command()
@click.option('--prompt', '-p', help='Research prompt (if not provided, will prompt interactively)')
@click.option('--max-tool-calls', '-m', default=50, help='Maximum tool calls per agent')
@click.option('--max-agents', '-a', default=5, help='Maximum number of research agents to deploy')
@click.option('--no-monitor', is_flag=True, help='Start research without monitoring progress')
def start(prompt: Optional[str], max_tool_calls: int, max_agents: int, no_monitor: bool):
    """🚀 Start a new multi-agent research session"""
    orchestrator = ResearchOrchestrator()
    
    if not prompt:
        orchestrator.console.print(Panel(
            "[bold blue]Multi-Agent Deep Research[/bold blue]\n\n"
            "Enter your research prompt. Be as specific as possible about:\n"
            "• What you want to research\n"
            "• Time frame of interest\n"
            "• Specific metrics or outcomes you care about\n"
            "• How you plan to use the research\n\n"
            "[dim]Example: \"I'm looking for startup opportunities in 2025. "
            "Research current global trends, emerging technologies, regulatory changes, "
            "and market dynamics that could create new business opportunities.\"[/dim]",
            title="Research Prompt",
            border_style="blue"
        ))
        
        prompt = Prompt.ask("\n[bold cyan]Enter your research prompt[/bold cyan]")
        
        if not prompt.strip():
            orchestrator.console.print("[red]No prompt provided. Exiting.[/red]")
            return
    
    # Run the research session
    session_id = asyncio.run(orchestrator.start_research_session(prompt, max_tool_calls, max_agents))
    
    if session_id:
        orchestrator.console.print(f"\n[green]✓ Session started: {session_id}[/green]")
        
        # Auto-monitor unless --no-monitor flag is used
        if not no_monitor:
            orchestrator.console.print(f"\n[cyan]🔍 Auto-monitoring session progress...[/cyan]")
            asyncio.run(orchestrator.monitor_session(session_id))
        else:
            orchestrator.console.print(f"\n[dim]💡 Monitor progress with: uv run python src/orchestrator/main.py monitor {session_id}[/dim]")

@cli.command()
@click.argument('session_id')
@click.option('--interval', '-i', default=30, help='Check interval in seconds')
def monitor(session_id: str, interval: int):
    """📊 Monitor an active research session"""
    orchestrator = ResearchOrchestrator()
    asyncio.run(orchestrator.monitor_session(session_id, interval))

@cli.command()
@click.argument('session_id', required=False)
def status(session_id: Optional[str]):
    """📋 Show status of research session(s)"""
    orchestrator = ResearchOrchestrator()
    
    if session_id:
        orchestrator.show_session_status(session_id)
    else:
        orchestrator.list_sessions()

@cli.command()  
@click.argument('session_id')
def results(session_id: str):
    """📊 Display research results summary"""
    orchestrator = ResearchOrchestrator()
    orchestrator.show_results(session_id)

@cli.command()
@click.argument('session_id')
@click.option('--format', '-f', multiple=True, default=['markdown'], 
              help='Export format (markdown, json, html)')
def export(session_id: str, format: list):
    """📁 Export research results"""
    orchestrator = ResearchOrchestrator()
    asyncio.run(orchestrator.export_session(session_id, list(format)))

@cli.command()
@click.argument('session_id')
def analyze(session_id: str):
    """🧠 Generate cross-domain meta-analysis"""
    orchestrator = ResearchOrchestrator()
    
    if not orchestrator._initialize_components():
        return
        
    meta_analysis = asyncio.run(orchestrator.aggregator.generate_meta_analysis(session_id))
    
    if meta_analysis:
        orchestrator.console.print(Panel(
            meta_analysis[:1000] + "..." if len(meta_analysis) > 1000 else meta_analysis,
            title="🧠 Meta-Analysis Preview",
            border_style="green"
        ))
        
        if Confirm.ask("\n📁 Export full analysis?", default=True):
            asyncio.run(orchestrator.export_session(session_id, ['markdown']))

@cli.command()
@click.option('--limit', '-l', default=10, help='Number of sessions to show')
def list(limit: int):
    """📋 List recent research sessions"""
    orchestrator = ResearchOrchestrator()
    orchestrator.list_sessions(limit)

def main():
    """Main entry point"""
    try:
        cli()
    except KeyboardInterrupt:
        console = Console()
        console.print("\n[yellow]Research session interrupted by user[/yellow]")
        sys.exit(1)
    except Exception as e:
        console = Console()
        console.print(Panel(
            f"[bold red]Unexpected error:[/bold red]\n{str(e)}",
            title="Error",
            border_style="red"
        ))
        sys.exit(1)

if __name__ == "__main__":
    main()