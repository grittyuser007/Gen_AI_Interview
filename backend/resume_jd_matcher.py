"""
Resume-JD Matching Agent
Analyzes resume against job description and provides section-by-section feedback
"""

from typing import Dict, Any, List
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
import json
import os
from dotenv import load_dotenv

load_dotenv()


class ResumeJDMatcher:
    """
    Gemini-based React agent for resume-JD matching analysis
    Provides:
    - Missing keywords analysis
    - Skills gap identification
    - ATS compatibility score
    - Section-by-section improvement suggestions
    - Feasibility score
    """
    
    def __init__(self):
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found")
        
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=0.2  # Low temperature for analytical tasks
        )
    
    def analyze_resume_vs_jd(
        self,
        resume_data: Dict[str, Any],
        job_description: str
    ) -> Dict[str, Any]:
        """
        Comprehensive resume vs JD analysis
        """
        
        resume_text = self._format_resume(resume_data)
        
        prompt = f"""You are an expert ATS (Applicant Tracking System) analyzer and career coach.

JOB DESCRIPTION:
{job_description}

CANDIDATE'S RESUME:
{resume_text}

Conduct a COMPREHENSIVE analysis comparing the resume against the job description.

Analyze the following:

1. **Missing Keywords** - Critical keywords from JD that are absent in resume
2. **Skills Gap** - Required skills in JD that candidate lacks or hasn't mentioned
3. **ATS Compatibility Score** (0-100) - How well resume matches JD for ATS systems
4. **Feasibility Score** (0-100) - Overall match percentage for this role
5. **Section-by-Section Analysis** - ONLY include sections that TRULY NEED ATTENTION

For each problematic section, provide:
- What's missing or weak
- Why it matters for this role
- Specific actionable improvements

Return ONLY a JSON object:
{{
    "feasibility_score": 75,
    "ats_compatibility_score": 68,
    "overall_assessment": "brief 2-3 sentence summary",
    "missing_keywords": [
        {{"keyword": "Python", "importance": "critical", "reason": "Primary language for role"}},
        {{"keyword": "AWS", "importance": "high", "reason": "Cloud infrastructure requirement"}}
    ],
    "skills_gap": [
        {{"skill": "System Design", "gap_type": "not_mentioned", "suggestion": "Add system design projects"}},
        {{"skill": "Leadership", "gap_type": "weak", "suggestion": "Quantify team leadership impact"}}
    ],
    "problem_sections": [
        {{
            "section": "Experience",
            "issues": ["Lacks quantifiable impact metrics", "No mention of cross-functional work"],
            "importance": "critical",
            "suggestions": [
                "Add metrics: 'Improved performance by X%'",
                "Highlight collaboration with product/design teams"
            ]
        }},
        {{
            "section": "Skills",
            "issues": ["Missing key JD requirements: Kubernetes, Terraform"],
            "importance": "high",
            "suggestions": [
                "Add Kubernetes if you have experience",
                "List Terraform or equivalent IaC tools"
            ]
        }}
    ],
    "strengths": [
        "Strong project portfolio aligns with role",
        "Education matches requirements"
    ],
    "action_items": [
        "Add missing keywords: X, Y, Z",
        "Quantify achievements with metrics",
        "Highlight relevant certifications"
    ],
    "ats_recommendations": [
        "Use exact keyword matches from JD",
        "Add a skills summary section",
        "Format: Use standard section headers"
    ]
}}

IMPORTANT: 
- Only flag sections that TRULY need work
- Be specific and actionable
- Focus on high-impact changes
- Skip sections that are already good
"""
        
        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            content = response.content
            
            # Extract JSON
            if "```json" in content:
                json_start = content.find("```json") + 7
                json_end = content.find("```", json_start)
                content = content[json_start:json_end].strip()
            elif "```" in content:
                json_start = content.find("```") + 3
                json_end = content.find("```", json_start)
                content = content[json_start:json_end].strip()
            
            analysis = json.loads(content)
            return analysis
            
        except Exception as e:
            print(f"Resume-JD matching error: {e}")
            return self._fallback_analysis()
    
    def _format_resume(self, resume_data: Dict[str, Any]) -> str:
        """Format resume data for analysis"""
        sections = []
        
        if resume_data.get('name'):
            sections.append(f"NAME: {resume_data['name']}")
        
        if resume_data.get('email'):
            sections.append(f"EMAIL: {resume_data['email']}")
        
        if resume_data.get('skills'):
            sections.append(f"SKILLS: {', '.join(resume_data['skills'])}")
        
        if resume_data.get('experience'):
            sections.append("\nEXPERIENCE:")
            for exp in resume_data['experience']:
                sections.append(f"- {exp.get('role', 'Role')}: {exp.get('description', '')}")
        
        if resume_data.get('projects'):
            sections.append("\nPROJECTS:")
            for proj in resume_data['projects']:
                sections.append(f"- {proj.get('title', 'Project')}: {proj.get('description', '')}")
        
        if resume_data.get('education'):
            sections.append(f"\nEDUCATION: {', '.join(resume_data['education'])}")
        
        if resume_data.get('certifications'):
            sections.append(f"\nCERTIFICATIONS: {', '.join(resume_data['certifications'])}")
        
        return "\n".join(sections)
    
    def _fallback_analysis(self) -> Dict[str, Any]:
        """Fallback analysis if AI fails"""
        return {
            "feasibility_score": 50,
            "ats_compatibility_score": 50,
            "overall_assessment": "Unable to perform detailed analysis. Please review manually.",
            "missing_keywords": [],
            "skills_gap": [],
            "problem_sections": [],
            "strengths": ["Resume uploaded successfully"],
            "action_items": ["Review job description carefully", "Tailor resume to role"],
            "ats_recommendations": ["Use standard resume format", "Include relevant keywords"]
        }
