from typing import List, Dict


class PromptTemplates:
    """Templates for various research prompts and analysis tasks"""
    
    DEFAULT_RESEARCH_DOMAINS = [
        {
            "topic": "Geopolitics & Security",
            "description": "Global conflicts, military build-ups, alliances (NATO, BRICS, etc.), flashpoints: Ukraine, Taiwan Strait, Middle East, Africa, cyberwarfare, sanctions, and global governance shifts"
        },
        {
            "topic": "Economy & Trade", 
            "description": "GDP growth trends, inflation, interest rates by region, trade flows, supply chain resilience, tariffs, reshoring, currency stability, debt levels, energy & commodity markets"
        },
        {
            "topic": "Technology & Innovation",
            "description": "AI race, semiconductors, biotech, space exploration, patent filings, R&D investments, regulatory landscapes, adoption curves and platform dynamics"
        },
        {
            "topic": "Climate & Environment",
            "description": "Global warming trends, extreme weather frequency, energy transition: renewables vs fossil fuel dynamics, resource scarcity (water, arable land, rare earth metals)"
        },
        {
            "topic": "Society & Demographics",
            "description": "Population growth/decline, aging trends, migration flows, urbanization, megacities, housing pressures, social unrest, inequality, health and education indicators"
        },
        {
            "topic": "Health & Biosecurity", 
            "description": "Pandemic preparedness and lessons from COVID, emerging diseases, antibiotic resistance, healthcare innovation, access, and longevity trends"
        },
        {
            "topic": "Culture & Media",
            "description": "Shifts in public opinion, polarization, trust in institutions, global cultural exports (film, music, sports, gaming), influence of social media platforms and misinformation"
        },
        {
            "topic": "Energy & Infrastructure",
            "description": "Oil, gas, renewables, and nuclear development, global logistics: ports, railways, digital infrastructure, infrastructure investment (e.g., China's Belt & Road)"
        },
        {
            "topic": "Finance & Capital Markets",
            "description": "Stock, bond, crypto market trends, venture capital, private equity, sovereign wealth funds, risk indicators: bubbles, systemic risks, shadow banking"
        },
        {
            "topic": "Law & Regulation",
            "description": "Antitrust battles, data privacy, AI regulation, international law disputes, trade rulings, corporate governance and ESG enforcement"
        }
    ]

    @staticmethod
    def create_domain_breakdown_prompt(original_prompt: str) -> str:
        """Create a prompt to break down user request into research domains"""
        return f"""You are an expert research strategist. Create domain-specific research prompts based on the user's request.

Original Request: {original_prompt}

Available Research Domains:
{chr(10).join([f"- {domain['topic']}: {domain['description']}" for domain in PromptTemplates.DEFAULT_RESEARCH_DOMAINS])}

For each relevant domain, create a targeted research prompt that:
• Focuses specifically on that domain while connecting to the user's goals
• Includes specific questions and quantitative metrics to investigate
• Requests current data and trends (2023-2025 focus)
• Asks for reliable sources and citations
• Specifies structured report format

You can include 5-15 domains based on relevance. Not all domains need to be included if they're not relevant to the user's request.

Provide a comprehensive research strategy and success criteria for the overall investigation."""

    @staticmethod  
    def create_meta_analysis_prompt(session_prompt: str, results: List[Dict[str, str]]) -> str:
        """Create prompt for final cross-domain synthesis"""
        results_summary = "\n\n".join([
            f"**{result['topic']}:**\n{result['content'][:1200]}..."
            for result in results
        ])
        
        return f"""You are a world-class strategic analyst conducting cross-domain synthesis.

**Original Objective:** {session_prompt}

**Research Findings:**
{results_summary}

Synthesize these findings into a comprehensive strategic analysis that identifies:

• **Cross-domain patterns** - How trends connect and reinforce across domains
• **Strategic opportunities** - Emerging opportunities leveraging multiple trends  
• **Risk factors** - Systemic risks and potential disruptions
• **Actionable insights** - Specific recommendations with timing considerations
• **Key uncertainties** - Critical unknowns and potential wildcards

Provide a thorough analysis (3000-5000 words) with clear structure, executive summary, and specific data points from the research."""

    @staticmethod
    def enhance_research_prompt(base_prompt: str, topic: str) -> str:
        """Enhance a basic research prompt with additional instructions"""
        return f"""
Research Focus: {topic}

{base_prompt}

Additional Requirements:
- Focus on developments from 2023-2025 where possible
- Include specific quantitative metrics, statistics, and data points
- Prioritize authoritative sources: government data, peer-reviewed research, major institutions
- Provide inline citations with URLs where possible
- Structure as a comprehensive report with clear sections
- Highlight key trends, risks, and opportunities
- Include regional variations and comparative analysis where relevant
- Note any conflicting information or uncertainties in the data

Format your response as a structured report with:
1. Executive Summary (key findings)
2. Current State Analysis  
3. Key Trends & Developments
4. Regional/Comparative Analysis
5. Risks & Opportunities
6. Future Outlook
7. Sources & Citations

Ensure the analysis is data-driven, objective, and suitable for strategic decision-making.
"""