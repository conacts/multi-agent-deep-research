import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

from openai import OpenAI
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

from models.research import ResearchSession, ResearchResult, AgentStatus
from utils.storage import DatabaseManager
from utils.prompts import PromptTemplates


class ResultAggregator:
    """Aggregate and synthesize research results from multiple agents"""
    
    def __init__(self, db_manager: DatabaseManager, openai_client: OpenAI, console: Console):
        self.db = db_manager
        self.client = openai_client
        self.console = console

    async def generate_meta_analysis(self, session_id: str) -> Optional[str]:
        """Generate cross-domain meta-analysis from all research results"""
        session = self.db.get_session(session_id)
        if not session:
            self.console.print(f"[red]Session {session_id} not found[/red]")
            return None
            
        results = self.db.get_session_results(session_id)
        if not results:
            self.console.print(f"[red]No results found for session {session_id}[/red]")
            return None
            
        # Filter out empty or failed results
        valid_results = [r for r in results if r.content and len(r.content.strip()) > 100]
        
        if len(valid_results) < 3:
            self.console.print(f"[yellow]Insufficient valid results ({len(valid_results)}) for meta-analysis[/yellow]")
            return None
            
        self.console.print(Panel(
            f"[bold blue]Generating Meta-Analysis[/bold blue]\n"
            f"Valid results: {len(valid_results)}/{len(results)}\n"
            f"Total content: {sum(len(r.content) for r in valid_results):,} chars",
            title="Meta-Analysis Generation",
            border_style="blue"
        ))
        
        try:
            # Prepare results for synthesis
            results_data = [
                {
                    "topic": result.topic,
                    "content": result.content,
                    "citations_count": len(result.citations),
                    "key_citations": result.citations[:5]  # Top 5 citations
                }
                for result in valid_results
            ]
            
            # Generate meta-analysis using GPT-5
            meta_prompt = PromptTemplates.create_meta_analysis_prompt(
                session.original_prompt,
                results_data
            )
            
            response = self.client.responses.create(
                model="gpt-5",
                input=meta_prompt,
                reasoning={"effort": "medium"},  # Balanced reasoning for synthesis
                text={"verbosity": "high"}      # Comprehensive analysis
            )
            
            meta_analysis = response.output_text
            
            # Update session with meta-analysis
            session.meta_analysis = meta_analysis
            session.total_cost = sum(r.cost_estimate for r in valid_results if r.cost_estimate)
            self.db.save_session(session)
            
            self.console.print(Panel(
                f"[bold green]Meta-Analysis Complete![/bold green]\n"
                f"Length: {len(meta_analysis):,} chars\n"
                f"Estimated total cost: ${session.total_cost:.2f}" if session.total_cost else "Cost: Unknown",
                title="Analysis Complete",
                border_style="green"
            ))
            
            return meta_analysis
            
        except Exception as e:
            self.console.print(Panel(
                f"[bold red]Failed to generate meta-analysis:[/bold red]\n{str(e)}",
                title="Meta-Analysis Failed",
                border_style="red"
            ))
            return None

    def export_results(self, session_id: str, output_dir: str = "data/exports", 
                      formats: List[str] = None) -> Dict[str, str]:
        """Export research results in multiple formats"""
        if formats is None:
            formats = ["markdown", "json", "html"]
            
        session = self.db.get_session(session_id)
        if not session:
            self.console.print(f"[red]Session {session_id} not found[/red]")
            return {}
            
        results = self.db.get_session_results(session_id)
        agents = self.db.get_session_agents(session_id)
        
        # Create output directory
        output_path = Path(output_dir) / session_id
        output_path.mkdir(parents=True, exist_ok=True)
        
        exported_files = {}
        
        try:
            # Export in each requested format
            if "json" in formats:
                exported_files["json"] = self._export_json(session, agents, results, output_path)
                
            if "markdown" in formats:
                exported_files["markdown"] = self._export_markdown(session, agents, results, output_path)
                
            if "html" in formats:
                exported_files["html"] = self._export_html(session, agents, results, output_path)
            
            self.console.print(Panel(
                f"[bold green]Export Complete![/bold green]\n" +
                "\n".join([f"{fmt}: {path}" for fmt, path in exported_files.items()]),
                title="Results Exported",
                border_style="green"
            ))
            
            return exported_files
            
        except Exception as e:
            self.console.print(Panel(
                f"[bold red]Export failed:[/bold red]\n{str(e)}",
                title="Export Failed",
                border_style="red"
            ))
            return {}

    def _export_json(self, session: ResearchSession, agents: List, results: List[ResearchResult], 
                    output_path: Path) -> str:
        """Export results as structured JSON"""
        export_data = {
            "session": {
                "id": session.id,
                "original_prompt": session.original_prompt,
                "created_at": session.created_at.isoformat(),
                "completed_at": session.completed_at.isoformat() if session.completed_at else None,
                "status": session.status.value,
                "total_cost": session.total_cost,
                "meta_analysis": session.meta_analysis
            },
            "agents": [
                {
                    "id": agent.id,
                    "topic": agent.topic,
                    "status": agent.status.value,
                    "research_prompt": agent.research_prompt,
                    "created_at": agent.created_at.isoformat(),
                    "started_at": agent.started_at.isoformat() if agent.started_at else None,
                    "completed_at": agent.completed_at.isoformat() if agent.completed_at else None,
                    "error_message": agent.error_message
                }
                for agent in agents
            ],
            "results": [
                {
                    "agent_id": result.agent_id,
                    "topic": result.topic,
                    "content": result.content,
                    "citations": result.citations,
                    "tool_calls_summary": {
                        "total_calls": len(result.tool_calls),
                        "call_types": list(set(call.get("type") for call in result.tool_calls))
                    },
                    "reasoning_summary": result.reasoning_summary,
                    "created_at": result.created_at.isoformat(),
                    "cost_estimate": result.cost_estimate
                }
                for result in results
            ]
        }
        
        json_file = output_path / "research_results.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
            
        return str(json_file)

    def _export_markdown(self, session: ResearchSession, agents: List, results: List[ResearchResult], 
                        output_path: Path) -> str:
        """Export results as markdown report"""
        md_content = f"""# Research Report: {session.id}

## Overview

**Original Prompt:** {session.original_prompt}

**Session Details:**
- Created: {session.created_at.strftime('%Y-%m-%d %H:%M:%S UTC')}
- Status: {session.status.value.upper()}
- Total Agents: {session.total_agents}
- Completed: {session.completed_agents}
- Failed: {session.failed_agents}
- Estimated Cost: {f"${session.total_cost:.2f}" if session.total_cost else "Unknown"}

---

"""

        # Add meta-analysis if available
        if session.meta_analysis:
            md_content += f"""## Executive Summary & Meta-Analysis

{session.meta_analysis}

---

"""

        # Add individual research results
        md_content += "## Research Results by Domain\n\n"
        
        for result in sorted(results, key=lambda r: r.topic):
            md_content += f"""### {result.topic}

{result.content}

"""
            
            # Add citations if available
            if result.citations:
                md_content += "**Sources:**\n"
                for i, citation in enumerate(result.citations[:10], 1):  # Top 10 citations
                    url = citation.get('url', '#')
                    title = citation.get('title', 'Untitled')
                    md_content += f"{i}. [{title}]({url})\n"
                md_content += "\n"
                
            md_content += "---\n\n"

        # Add appendix with technical details
        md_content += f"""## Appendix

### Research Agents Summary

| Topic | Status | Duration | Tool Calls |
|-------|--------|----------|------------|
"""
        
        for agent in agents:
            result = next((r for r in results if r.agent_id == agent.id), None)
            duration = "N/A"
            tool_calls = "N/A"
            
            if agent.started_at and agent.completed_at:
                duration_seconds = (agent.completed_at - agent.started_at).total_seconds()
                duration = f"{duration_seconds/60:.1f}m"
                
            if result:
                tool_calls = str(len(result.tool_calls))
                
            md_content += f"| {agent.topic} | {agent.status.value} | {duration} | {tool_calls} |\n"

        md_content += f"""
### Session Metadata

- Session ID: `{session.id}`
- Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}
- Total Results: {len(results)}
- Total Content Length: {sum(len(r.content) for r in results):,} characters
"""

        md_file = output_path / "research_report.md"
        with open(md_file, 'w', encoding='utf-8') as f:
            f.write(md_content)
            
        return str(md_file)

    def _export_html(self, session: ResearchSession, agents: List, results: List[ResearchResult], 
                    output_path: Path) -> str:
        """Export results as HTML report"""
        # For now, convert markdown to basic HTML
        # In production, you might want to use a proper markdown->HTML converter
        md_file = self._export_markdown(session, agents, results, output_path)
        
        # Read markdown content
        with open(md_file, 'r', encoding='utf-8') as f:
            md_content = f.read()
            
        # Basic HTML wrapper
        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Research Report - {session.id}</title>
    <style>
        body {{ font-family: Arial, sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; }}
        h1, h2, h3 {{ color: #333; }}
        pre {{ background: #f5f5f5; padding: 10px; border-radius: 5px; overflow-x: auto; }}
        table {{ border-collapse: collapse; width: 100%; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
        .meta-info {{ background: #e8f4f8; padding: 15px; border-radius: 5px; margin: 20px 0; }}
    </style>
</head>
<body>
<pre>{md_content}</pre>
</body>
</html>"""
        
        html_file = output_path / "research_report.html"
        with open(html_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
            
        return str(html_file)

    def display_results_summary(self, session_id: str) -> None:
        """Display a summary of research results in the console"""
        session = self.db.get_session(session_id)
        results = self.db.get_session_results(session_id)
        
        if not session or not results:
            self.console.print(f"[red]No results found for session {session_id}[/red]")
            return
            
        # Display summary stats
        summary_panel = Panel(
            f"[bold blue]Research Results Summary[/bold blue]\n\n"
            f"Session: {session_id}\n"
            f"Status: {session.status.value.upper()}\n"
            f"Results: {len(results)} domains\n"
            f"Total Content: {sum(len(r.content) for r in results):,} chars\n"
            f"Total Citations: {sum(len(r.citations) for r in results):,}\n"
            f"Estimated Cost: ${session.total_cost:.2f}" if session.total_cost else "Cost: Unknown",
            title="Session Summary",
            border_style="blue"
        )
        
        self.console.print(summary_panel)
        
        # Display brief preview of each result
        for result in sorted(results, key=lambda r: r.topic):
            preview = result.content[:300] + "..." if len(result.content) > 300 else result.content
            
            result_panel = Panel(
                f"[cyan]{result.topic}[/cyan]\n\n"
                f"{preview}\n\n"
                f"[dim]Citations: {len(result.citations)} | "
                f"Length: {len(result.content):,} chars | "
                f"Cost: ${result.cost_estimate:.2f}[/dim]" if result.cost_estimate else "Cost: Unknown[/dim]",
                title=f"📊 {result.topic}",
                border_style="cyan"
            )
            
            self.console.print(result_panel)
            
        # Display meta-analysis if available
        if session.meta_analysis:
            meta_preview = session.meta_analysis[:500] + "..." if len(session.meta_analysis) > 500 else session.meta_analysis
            meta_panel = Panel(
                Markdown(meta_preview),
                title="🧠 Meta-Analysis Preview",
                border_style="green"
            )
            self.console.print(meta_panel)