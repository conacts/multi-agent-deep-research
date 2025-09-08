import asyncio
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any

from models.research import ResearchSession, ResearchAgent, ResearchResult, AgentStatus


class DatabaseManager:
    def __init__(self, db_path: str = "data/research.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(exist_ok=True)
        self._init_database()

    def _init_database(self):
        """Initialize SQLite database with required tables"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Research sessions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS research_sessions (
                    id TEXT PRIMARY KEY,
                    original_prompt TEXT NOT NULL,
                    created_at TIMESTAMP NOT NULL,
                    completed_at TIMESTAMP,
                    status TEXT NOT NULL,
                    total_agents INTEGER DEFAULT 0,
                    completed_agents INTEGER DEFAULT 0,
                    failed_agents INTEGER DEFAULT 0,
                    meta_analysis TEXT,
                    total_cost REAL
                )
            """)
            
            # Research agents table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS research_agents (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    research_prompt TEXT NOT NULL,
                    openai_response_id TEXT,
                    status TEXT NOT NULL,
                    created_at TIMESTAMP NOT NULL,
                    started_at TIMESTAMP,
                    completed_at TIMESTAMP,
                    progress_notes TEXT,  -- JSON array
                    error_message TEXT,
                    FOREIGN KEY (session_id) REFERENCES research_sessions (id)
                )
            """)
            
            # Research results table  
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS research_results (
                    agent_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations TEXT,  -- JSON array
                    tool_calls TEXT,  -- JSON array
                    reasoning_summary TEXT,
                    created_at TIMESTAMP NOT NULL,
                    token_usage TEXT,  -- JSON object
                    cost_estimate REAL,
                    FOREIGN KEY (agent_id) REFERENCES research_agents (id),
                    FOREIGN KEY (session_id) REFERENCES research_sessions (id)
                )
            """)
            
            conn.commit()

    def save_session(self, session: ResearchSession) -> None:
        """Save or update a research session"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO research_sessions 
                (id, original_prompt, created_at, completed_at, status, total_agents, 
                 completed_agents, failed_agents, meta_analysis, total_cost)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session.id, session.original_prompt, session.created_at,
                session.completed_at, session.status.value, session.total_agents,
                session.completed_agents, session.failed_agents, 
                session.meta_analysis, session.total_cost
            ))
            conn.commit()

    def get_session(self, session_id: str) -> Optional[ResearchSession]:
        """Retrieve a research session by ID"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM research_sessions WHERE id = ?", (session_id,))
            row = cursor.fetchone()
            
            if not row:
                return None
                
            return ResearchSession(
                id=row["id"],
                original_prompt=row["original_prompt"],
                created_at=datetime.fromisoformat(row["created_at"]),
                completed_at=datetime.fromisoformat(row["completed_at"]) if row["completed_at"] else None,
                status=AgentStatus(row["status"]),
                total_agents=row["total_agents"],
                completed_agents=row["completed_agents"],
                failed_agents=row["failed_agents"],
                meta_analysis=row["meta_analysis"],
                total_cost=row["total_cost"]
            )

    def save_agent(self, agent: ResearchAgent) -> None:
        """Save or update a research agent"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO research_agents 
                (id, session_id, topic, research_prompt, openai_response_id, status,
                 created_at, started_at, completed_at, progress_notes, error_message)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                agent.id, agent.session_id, agent.topic, agent.research_prompt,
                agent.openai_response_id, agent.status.value, agent.created_at,
                agent.started_at, agent.completed_at, 
                json.dumps(agent.progress_notes), agent.error_message
            ))
            conn.commit()

    def get_agent(self, agent_id: str) -> Optional[ResearchAgent]:
        """Retrieve a research agent by ID"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM research_agents WHERE id = ?", (agent_id,))
            row = cursor.fetchone()
            
            if not row:
                return None
                
            return ResearchAgent(
                id=row["id"],
                session_id=row["session_id"],
                topic=row["topic"],
                research_prompt=row["research_prompt"],
                openai_response_id=row["openai_response_id"],
                status=AgentStatus(row["status"]),
                created_at=datetime.fromisoformat(row["created_at"]),
                started_at=datetime.fromisoformat(row["started_at"]) if row["started_at"] else None,
                completed_at=datetime.fromisoformat(row["completed_at"]) if row["completed_at"] else None,
                progress_notes=json.loads(row["progress_notes"]) if row["progress_notes"] else [],
                error_message=row["error_message"]
            )

    def get_session_agents(self, session_id: str) -> List[ResearchAgent]:
        """Get all agents for a session"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM research_agents WHERE session_id = ?", (session_id,))
            rows = cursor.fetchall()
            
            return [
                ResearchAgent(
                    id=row["id"],
                    session_id=row["session_id"],
                    topic=row["topic"],
                    research_prompt=row["research_prompt"],
                    openai_response_id=row["openai_response_id"],
                    status=AgentStatus(row["status"]),
                    created_at=datetime.fromisoformat(row["created_at"]),
                    started_at=datetime.fromisoformat(row["started_at"]) if row["started_at"] else None,
                    completed_at=datetime.fromisoformat(row["completed_at"]) if row["completed_at"] else None,
                    progress_notes=json.loads(row["progress_notes"]) if row["progress_notes"] else [],
                    error_message=row["error_message"]
                ) for row in rows
            ]

    def save_result(self, result: ResearchResult) -> None:
        """Save a research result"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO research_results 
                (agent_id, session_id, topic, content, citations, tool_calls,
                 reasoning_summary, created_at, token_usage, cost_estimate)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                result.agent_id, result.session_id, result.topic, result.content,
                json.dumps(result.citations), json.dumps(result.tool_calls),
                result.reasoning_summary, result.created_at,
                json.dumps(result.token_usage) if result.token_usage else None,
                result.cost_estimate
            ))
            conn.commit()

    def get_result(self, agent_id: str) -> Optional[ResearchResult]:
        """Retrieve research result by agent ID"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM research_results WHERE agent_id = ?", (agent_id,))
            row = cursor.fetchone()
            
            if not row:
                return None
                
            return ResearchResult(
                agent_id=row["agent_id"],
                session_id=row["session_id"],
                topic=row["topic"],
                content=row["content"],
                citations=json.loads(row["citations"]) if row["citations"] else [],
                tool_calls=json.loads(row["tool_calls"]) if row["tool_calls"] else [],
                reasoning_summary=row["reasoning_summary"],
                created_at=datetime.fromisoformat(row["created_at"]),
                token_usage=json.loads(row["token_usage"]) if row["token_usage"] else None,
                cost_estimate=row["cost_estimate"]
            )

    def get_session_results(self, session_id: str) -> List[ResearchResult]:
        """Get all results for a session"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM research_results WHERE session_id = ?", (session_id,))
            rows = cursor.fetchall()
            
            return [
                ResearchResult(
                    agent_id=row["agent_id"],
                    session_id=row["session_id"],
                    topic=row["topic"],
                    content=row["content"],
                    citations=json.loads(row["citations"]) if row["citations"] else [],
                    tool_calls=json.loads(row["tool_calls"]) if row["tool_calls"] else [],
                    reasoning_summary=row["reasoning_summary"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                    token_usage=json.loads(row["token_usage"]) if row["token_usage"] else None,
                    cost_estimate=row["cost_estimate"]
                ) for row in rows
            ]

    def list_sessions(self, limit: int = 50) -> List[ResearchSession]:
        """List recent research sessions"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM research_sessions 
                ORDER BY created_at DESC 
                LIMIT ?
            """, (limit,))
            rows = cursor.fetchall()
            
            return [
                ResearchSession(
                    id=row["id"],
                    original_prompt=row["original_prompt"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                    completed_at=datetime.fromisoformat(row["completed_at"]) if row["completed_at"] else None,
                    status=AgentStatus(row["status"]),
                    total_agents=row["total_agents"],
                    completed_agents=row["completed_agents"],
                    failed_agents=row["failed_agents"],
                    meta_analysis=row["meta_analysis"],
                    total_cost=row["total_cost"]
                ) for row in rows
            ]