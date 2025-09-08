import asyncio
import time
from datetime import datetime
from typing import List, Dict, Any

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, TaskID, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.live import Live

from models.research import ResearchSession, ResearchAgent, AgentStatus
from utils.storage import DatabaseManager
from orchestrator.agent import DeepResearchAgent


class ResearchMonitor:
    """Monitor and display progress of multiple research agents"""
    
    def __init__(self, db_manager: DatabaseManager, research_agent: DeepResearchAgent, console: Console):
        self.db = db_manager
        self.research_agent = research_agent
        self.console = console
        self.progress_tasks: Dict[str, TaskID] = {}
        
    async def monitor_session(self, session_id: str, check_interval: int = 30) -> None:
        """Monitor all agents in a research session until completion"""
        session = self.db.get_session(session_id)
        if not session:
            self.console.print(f"[red]Session {session_id} not found[/red]")
            return
            
        agents = self.db.get_session_agents(session_id)
        if not agents:
            self.console.print(f"[red]No agents found for session {session_id}[/red]")
            return
            
        self.console.print(Panel(
            f"[bold blue]Monitoring Research Session[/bold blue]\n"
            f"Session: {session_id}\n"
            f"Total Agents: {len(agents)}\n"
            f"Original Prompt: {session.original_prompt[:100]}...",
            title="Research Monitor",
            border_style="blue"
        ))
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=self.console,
            refresh_per_second=1
        ) as progress:
            
            # Create progress tasks for each agent
            for agent in agents:
                if agent.status in [AgentStatus.PENDING, AgentStatus.RUNNING]:
                    task_id = progress.add_task(
                        description=f"[cyan]{agent.topic}[/cyan]",
                        total=100,
                        completed=10 if agent.status == AgentStatus.RUNNING else 0
                    )
                    self.progress_tasks[agent.id] = task_id
            
            # Monitor until all agents complete
            while True:
                session = self.db.get_session(session_id)
                agents = self.db.get_session_agents(session_id)
                
                completed_count = 0
                failed_count = 0
                running_count = 0
                
                for agent in agents:
                    # Check agent status
                    current_status = await self.research_agent.check_status(agent)
                    
                    if current_status == AgentStatus.COMPLETED:
                        completed_count += 1
                        if agent.id in self.progress_tasks:
                            progress.update(self.progress_tasks[agent.id], completed=100)
                            progress.update(self.progress_tasks[agent.id], description=f"[green]✓ {agent.topic}[/green]")
                            
                    elif current_status == AgentStatus.FAILED:
                        failed_count += 1
                        if agent.id in self.progress_tasks:
                            progress.update(self.progress_tasks[agent.id], completed=100)
                            progress.update(self.progress_tasks[agent.id], description=f"[red]✗ {agent.topic}[/red]")
                            
                    elif current_status == AgentStatus.RUNNING:
                        running_count += 1
                        if agent.id in self.progress_tasks:
                            # Update progress based on elapsed time (rough estimate)
                            elapsed = (datetime.utcnow() - agent.started_at).total_seconds() if agent.started_at else 0
                            estimated_progress = min(90, 10 + (elapsed / 1800) * 80)  # 30 min = 90% progress
                            progress.update(self.progress_tasks[agent.id], completed=estimated_progress)
                
                # Update session status
                session.completed_agents = completed_count
                session.failed_agents = failed_count
                
                if completed_count + failed_count == len(agents):
                    session.status = AgentStatus.COMPLETED
                    session.completed_at = datetime.utcnow()
                    self.db.save_session(session)
                    break
                    
                self.db.save_session(session)
                
                # Wait before next check
                await asyncio.sleep(check_interval)
                
        self.console.print(Panel(
            f"[bold green]Research Session Complete![/bold green]\n"
            f"Completed: {completed_count}/{len(agents)}\n"
            f"Failed: {failed_count}/{len(agents)}\n"
            f"Success Rate: {(completed_count/len(agents)*100):.1f}%",
            title="Session Complete",
            border_style="green"
        ))

    def display_session_status(self, session_id: str) -> None:
        """Display current status of a research session"""
        session = self.db.get_session(session_id)
        if not session:
            self.console.print(f"[red]Session {session_id} not found[/red]")
            return
            
        agents = self.db.get_session_agents(session_id)
        
        # Create status table
        table = Table(title=f"Research Session Status: {session_id}")
        table.add_column("Topic", style="cyan", width=25)
        table.add_column("Status", style="bold")
        table.add_column("Started", style="dim")
        table.add_column("Completed", style="dim")
        table.add_column("Progress", style="yellow")
        
        for agent in agents:
            status_style = {
                AgentStatus.PENDING: "[yellow]PENDING[/yellow]",
                AgentStatus.RUNNING: "[blue]RUNNING[/blue]",
                AgentStatus.COMPLETED: "[green]COMPLETED[/green]",
                AgentStatus.FAILED: "[red]FAILED[/red]"
            }.get(agent.status, str(agent.status))
            
            started_str = agent.started_at.strftime("%H:%M:%S") if agent.started_at else "-"
            completed_str = agent.completed_at.strftime("%H:%M:%S") if agent.completed_at else "-"
            
            # Calculate progress
            progress_str = "-"
            if agent.status == AgentStatus.RUNNING and agent.started_at:
                elapsed = (datetime.utcnow() - agent.started_at).total_seconds()
                progress_pct = min(90, (elapsed / 1800) * 100)  # Rough estimate
                progress_str = f"{progress_pct:.1f}%"
            elif agent.status == AgentStatus.COMPLETED:
                progress_str = "100%"
            
            table.add_row(
                agent.topic,
                status_style,
                started_str,
                completed_str,
                progress_str
            )
        
        self.console.print(table)
        
        # Session summary
        summary_panel = Panel(
            f"[bold]Session Summary[/bold]\n"
            f"Status: {session.status.value.upper()}\n"
            f"Total Agents: {session.total_agents}\n"
            f"Completed: {session.completed_agents}\n"
            f"Failed: {session.failed_agents}\n"
            f"Running: {session.total_agents - session.completed_agents - session.failed_agents}\n"
            f"Created: {session.created_at.strftime('%Y-%m-%d %H:%M:%S')}\n"
            + (f"Completed: {session.completed_at.strftime('%Y-%m-%d %H:%M:%S')}\n" if session.completed_at else ""),
            title="Session Info",
            border_style="blue"
        )
        
        self.console.print(summary_panel)

    def list_recent_sessions(self, limit: int = 10) -> None:
        """Display list of recent research sessions"""
        sessions = self.db.list_sessions(limit)
        
        if not sessions:
            self.console.print("[yellow]No research sessions found[/yellow]")
            return
            
        table = Table(title="Recent Research Sessions")
        table.add_column("ID", style="cyan", width=20)
        table.add_column("Status", style="bold", width=12)
        table.add_column("Agents", style="dim", width=8)
        table.add_column("Success", style="green", width=8)
        table.add_column("Created", style="dim", width=16)
        table.add_column("Prompt Preview", style="white", width=40)
        
        for session in sessions:
            status_style = {
                AgentStatus.PENDING: "[yellow]PENDING[/yellow]",
                AgentStatus.RUNNING: "[blue]RUNNING[/blue]", 
                AgentStatus.COMPLETED: "[green]COMPLETED[/green]",
                AgentStatus.FAILED: "[red]FAILED[/red]"
            }.get(session.status, str(session.status))
            
            success_rate = f"{(session.completed_agents/session.total_agents*100):.0f}%" if session.total_agents > 0 else "0%"
            
            table.add_row(
                session.id[:18] + "...",
                status_style,
                str(session.total_agents),
                success_rate,
                session.created_at.strftime("%m-%d %H:%M"),
                session.original_prompt[:37] + "..."
            )
        
        self.console.print(table)