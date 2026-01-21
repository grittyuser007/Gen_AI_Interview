"""
Production-Grade Fully Autonomous LangGraph Interview Agent
95% Autonomous - LLM makes all major decisions

Key Features:
- LLM-driven intent detection
- Semantic question validation  
- Adaptive topic selection
- LLM decides interview completion
- Dynamic engagement prompts
- Full error handling with retries
"""

from typing import TypedDict, List, Dict, Any, Annotated, Optional, Tuple
import operator
import logging
import json
import os
import re
import threading
from datetime import datetime
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver

from memory_manager import InterviewMemoryManager

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class InterviewState(TypedDict):
    """Enhanced state for autonomous interview"""
    # Core data
    resume_data: Dict[str, Any]
    job_description: str
    interview_type: str
    
    # Conversation
    messages: Annotated[List, operator.add]
    questions_asked: List[Dict[str, str]]
    answers_received: List[Dict[str, str]]
    
    # Topics
    topics_covered: List[str]
    topics_remaining: List[str]
    current_topic: str
    depth_level: int
    
    # Current state
    current_question: str
    current_answer: str
    current_conversational_response: str
    needs_follow_up: bool
    should_change_topic: bool
    interview_complete: bool
    
    # Evaluation
    partial_evaluations: List[Dict[str, Any]]
    total_questions_target: int
    questions_count: int
    
    # Image questions
    image_questions_asked: int
    user_answer_quality_trend: List[str]
    
    # Validation
    memory_context: str
    validation_attempts: int
    max_validation_attempts: int
    question_is_valid: bool
    validation_reason: str
    validation_details: Dict[str, Any]
    
    # Autonomous features
    candidate_intent: Dict[str, Any]
    llm_completion_decision: Dict[str, Any]
    next_action: str
    
    # Tracking
    correlation_id: str


def extract_json_robust(text: str) -> dict:
    """Robust JSON extraction from LLM responses"""
    text = text.strip()
    
    # Try direct parse
    try:
        return json.loads(text)
    except:
        pass
    
    # Extract from code blocks
    patterns = [
        r'```json\s*(.*?)\s*```',
        r'```\s*(.*?)\s*```',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except:
                continue
    
    # Find JSON object
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except:
            pass
    
    raise ValueError(f"Could not extract JSON from: {text[:200]}...")


class SafeLLMInvoker:
    """Wrapper for safe LLM invocation"""
    
    @staticmethod
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10)
    )
    def invoke_with_retry(llm, messages, fallback_response=None):
        try:
            response = llm.invoke(messages)
            if not response or not response.content:
                raise ValueError("Empty LLM response")
            return response
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            if fallback_response:
                logger.warning("Using fallback response")
                return type('Response', (), {'content': fallback_response})()
            raise


class ThreadLocalSqliteSaver(SqliteSaver):
    """Thread-safe SQLite saver with proper connection management"""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        
        # Initialize schema with a temporary connection
        import sqlite3
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        conn = sqlite3.connect(db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS checkpoints (
                thread_id TEXT,
                checkpoint_ns TEXT,
                checkpoint_id TEXT,
                parent_id TEXT,
                checkpoint BLOB,
                metadata TEXT,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
            )
        """)
        conn.commit()
        
        # Initialize parent with actual connection (not None)
        super().__init__(conn=conn)
    
    @property
    def conn(self):
        """Return thread-local connection"""
        if not hasattr(self, '_local'):
            self._local = threading.local()
        
        if not hasattr(self._local, 'conn') or self._local.conn is None:
            import sqlite3
            self._local.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        
        return self._local.conn
    
    @conn.setter
    def conn(self, value):
        """Allow parent class to set connection"""
        if not hasattr(self, '_local'):
            self._local = threading.local()
        self._local.conn = value


class AutonomousInterviewAgent:
    """95% Autonomous Interview Agent - LLM controls all major decisions"""
    
    # Backward compatibility properties for streaming_app.py
    @property
    def questions_asked_count(self) -> int:
        """Backward compatible property - returns questions_count from state"""
        return self.current_state.get('questions_count', 0)
    
    @property
    def total_questions(self) -> int:
        """Total target questions"""
        return self.current_state.get('total_questions_target', self.target_questions or 8)
    
    @property
    def questions_remaining(self) -> int:
        """Questions remaining"""
        return max(0, self.total_questions - self.questions_asked_count)
    
    def __init__(self):
        groq_key = os.getenv('GROQ_API_KEY')
        gemini_key = os.getenv('GEMINI_API_KEY')
        
        if not groq_key or not gemini_key:
            raise ValueError("GROQ_API_KEY and GEMINI_API_KEY required")
        
        # LLMs
        self.conversational_llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            groq_api_key=groq_key,
            temperature=0.6,
            timeout=30
        )
        
        self.reasoning_llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            groq_api_key=groq_key,
            temperature=0.3,
            timeout=30
        )
        
        self.gemini_llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash-exp",
            google_api_key=gemini_key,
            temperature=0.4
        )
        
        # Memory
        self.memory_manager = InterviewMemoryManager(
            llm=self.reasoning_llm,
            max_history=100
        )
        
        # Checkpointer
        db_path = "data/interview_checkpoints.db"
        self.checkpointer = ThreadLocalSqliteSaver(db_path)
        
        # Time tracking
        self.interview_start_time: Optional[datetime] = None
        self.interview_duration_minutes: int = 20
        self.question_start_time: Optional[datetime] = None
        self.time_warning_given: bool = False
        self.target_questions: int = 8
        
        # Technical terms to strip in managerial mode
        self.TECHNICAL_ENTITIES = [
            'load balancing', 'load balancer', 'microservice', 'microservices', 'api gateway',
            'containerization', 'docker', 'kubernetes', 'k8s', 'service discovery',
            'database', 'sql', 'nosql', 'redis', 'mongodb', 'postgres',
            'algorithm', 'data structure', 'binary tree', 'hash table', 'sorting',
            'rest api', 'graphql', 'websocket', 'http', 'tcp/ip',
            'framework', 'library', 'typescript', 'javascript', 'python', 'java',
            'debugging', 'unit test', 'integration test', 'ci/cd', 'git',
            'network optimization', 'caching', 'cdn', 'compression'
        ]
        
        # Technical interview question categories
        self.TECHNICAL_CATEGORIES = [
            'coding',           # Implement algorithms, data structures
            'system_design',    # Design scalable systems, architecture
            'debugging',        # Find and fix bugs, troubleshoot
            'technical_depth',  # Deep dive into resume technologies
            'behavioral'        # Max 1 question, communication/teamwork
        ]
        
        # Depth limits
        self.MAX_DEPTH_MANAGERIAL = 2
        self.MAX_DEPTH_TECHNICAL = 3
        
        # Config
        self.job_description: str = ""
        self.interview_type: str = "technical"
        
        # State
        self.current_state: Dict[str, Any] = {}
        # CORRECTION 1: Removed questions_asked_count - use state['questions_count'] instead
        self.topics_planned: List[str] = []
        self.asking_final_question: bool = False
        self.received_final_answer: bool = False
        
        # Build graph
        self.graph = self._build_graph()
        
        logger.info("✓ 95% Autonomous Interview Agent initialized")
    
    def _build_graph(self) -> StateGraph:
        """Build autonomous LangGraph workflow"""
        workflow = StateGraph(InterviewState)
        
        # Nodes
        workflow.add_node("route_entry", self._route_entry)
        workflow.add_node("plan_interview", self._plan_interview)
        workflow.add_node("generate_question", self._generate_question)
        workflow.add_node("validate_question_llm", self._validate_question_llm)
        workflow.add_node("detect_user_meta_request", self._detect_user_meta_request)
        workflow.add_node("analyze_answer_and_intent_combined", self._analyze_answer_and_intent_combined)
        workflow.add_node("generate_conversational_response", self._generate_conversational_response)
        workflow.add_node("decide_next_action", self._decide_next_action)
        workflow.add_node("generate_follow_up", self._generate_follow_up)
        workflow.add_node("finalize_question", self._finalize_question)
        workflow.add_node("evaluate_response", self._evaluate_response)
        
        # Entry
        workflow.set_entry_point("route_entry")
        
        # Routing
        workflow.add_conditional_edges(
            "route_entry",
            lambda s: "analyze_answer_and_intent_combined" if s.get('current_answer') else "plan_interview",
            {
                "plan_interview": "plan_interview",
                "analyze_answer_and_intent_combined": "analyze_answer_and_intent_combined"
            }
        )
        
        workflow.add_edge("plan_interview", "generate_question")
        workflow.add_edge("generate_question", "validate_question_llm")
        
        # Validation routing
        workflow.add_conditional_edges(
            "validate_question_llm",
            self._route_validation_safe,
            {
                "valid": "finalize_question",
                "regenerate": "generate_question",
                "force_accept": "finalize_question"
            }
        )
        
        # Voice-optimized: Detect meta-request → Combined analysis → Conversational response → Decision
        workflow.add_edge("analyze_answer_and_intent_combined", "detect_user_meta_request")
        workflow.add_edge("detect_user_meta_request", "generate_conversational_response")
        workflow.add_edge("generate_conversational_response", "decide_next_action")
        
        workflow.add_conditional_edges(
            "decide_next_action",
            self._route_decision,
            {
                "follow_up": "generate_follow_up",
                "next_question": "generate_question",
                "complete": "evaluate_response"
            }
        )
        
        workflow.add_edge("generate_follow_up", "validate_question_llm")
        workflow.add_edge("finalize_question", END)
        workflow.add_edge("evaluate_response", END)
        
        return workflow.compile(checkpointer=self.checkpointer)
    
    def _route_entry(self, state: InterviewState) -> InterviewState:
        return state
    
    def _enforce_mode_filter(self, question: str, interview_type: str) -> Tuple[bool, str]:
        """Hard mode filter - validates question against interview type"""
        if interview_type == "technical":
            return True, "Technical mode allows all questions"
        
        # Managerial mode - check for technical entities
        question_lower = question.lower()
        found_technical = [term for term in self.TECHNICAL_ENTITIES if term in question_lower]
        
        if found_technical:
            return False, f"Managerial mode violation: Found technical terms: {', '.join(found_technical)}"
        
        return True, "Passed managerial filter"
    
    def _strip_technical_nouns(self, question: str, interview_type: str) -> str:
        """Strip technical entities and rephrase for managerial mode"""
        if interview_type != "managerial":
            return question
        
        # Check if question has technical terms
        question_lower = question.lower()
        has_technical = any(term in question_lower for term in self.TECHNICAL_ENTITIES)
        
        if not has_technical:
            return question
        
        # Use LLM to rephrase
        prompt = f"""Rephrase this question to remove ALL technical/implementation details.
Focus ONLY on leadership, decision-making, team management.

Original: {question}

Return ONLY the rephrased question (no explanation)."""
        
        try:
            response = SafeLLMInvoker.invoke_with_retry(
                self.conversational_llm,
                [HumanMessage(content=prompt)],
                fallback_response=question
            )
            return response.content.strip().strip('"')
        except:
            return question
    
    def _detect_confusion_and_reanchor(self, state: InterviewState) -> bool:
        """Detect confusion and ACTUALLY simplify (not just rotate topics)"""
        intent = state.get('candidate_intent', {})
        
        is_confused = (
            intent.get('seems_confused', False) or
            intent.get('needs_clarification', False) or
            intent.get('wants_to_skip', False) or
            intent.get('confidence_level') == 'low' or
            intent.get('end_requested', False)  # ADD: End request = extreme confusion
        )
        
        if not is_confused:
            return False
        
        interview_type = state.get('interview_type', 'technical')
        
        # CRITICAL FIX: Enable rescue mode and SIMPLIFY
        if interview_type == 'technical' and is_confused:
            # DON'T rotate topics - simplify the SAME topic
            state['should_change_topic'] = False
            state['depth_level'] = 0
            state['rescue_mode_active'] = True  # FLAG for question generator
            
            # Keep current topic but force simplification
            current_topic = state.get('current_topic', 'general')
            logger.info(f"🔄 RESCUE MODE: Simplifying {current_topic} (not rotating)")
            return True
        
        if interview_type == 'managerial':
            state['should_change_topic'] = True
            state['depth_level'] = 0
            state['rescue_mode_active'] = True
            
            behavioral_topics = ['leadership experience', 'team management', 'decision making']
            state['current_topic'] = behavioral_topics[0]
            logger.info("🔄 Confusion detected - Re-anchoring to behavioral question")
            return True
        
        return False
    
    def _is_technical_question(self, question: str) -> bool:
        """Check if question contains technical content"""
        technical_keywords = [
            'implement', 'code', 'algorithm', 'function', 'design a system', 'debug',
            'time complexity', 'space complexity', 'data structure', 'optimize',
            'write a', 'build a', 'create a', 'how does', 'how would you implement',
            'explain the architecture', 'api', 'database', 'scale', 'performance',
            'walk me through', 'technical', 'deploy', 'architect', 'test', 'refactor'
        ]
        question_lower = question.lower()
        return any(keyword in question_lower for keyword in technical_keywords)
    
    def _convert_to_technical_question(self, question: str, state: InterviewState) -> str:
        """GUARDRAIL 7: Convert non-technical question to technical format"""
        skills = state.get('resume_data', {}).get('skills', [])
        projects = state.get('resume_data', {}).get('projects', [])
        questions_count = len(state.get('questions_asked', []))
        
        # Fallback technical questions based on resume
        technical_fallbacks = []
        if skills and len(skills) > 0:
            skill = skills[questions_count % len(skills)] if skills else 'Python'
            technical_fallbacks.append(f"Can you implement a function in {skill} to solve a common problem you've encountered?")
        if projects and len(projects) > 0:
            project = projects[0].get('name', 'your project') if isinstance(projects[0], dict) else str(projects[0])
            technical_fallbacks.append(f"Walk me through the technical architecture of {project}. What design decisions did you make?")
        
        technical_fallbacks.extend([
            "Implement a function to reverse a linked list. What's the time complexity?",
            "Design a system to handle 1 million requests per second. What components would you use?",
            "Explain how you would debug a memory leak in a Python application.",
            "What are the trade-offs between SQL and NoSQL databases? When would you use each?"
        ])
        
        # Use LLM to convert, with technical fallback
        prompt = f"""Convert this question into a TECHNICAL interview question:

Original: {question}

REQUIREMENTS:
- Must ask about coding, algorithms, system design, or debugging
- Must be specific and actionable
- Focus on resume skills: {', '.join(skills[:5]) if skills else 'Python, Docker, TensorFlow'}

Return ONLY the technical question."""
        
        try:
            response = SafeLLMInvoker.invoke_with_retry(
                self.conversational_llm,
                [HumanMessage(content=prompt)],
                fallback_response=technical_fallbacks[questions_count % len(technical_fallbacks)]
            )
            return response.content.strip().strip('"')
        except:
            return technical_fallbacks[questions_count % len(technical_fallbacks)]
    
    def _safe_rephrase_duplicate(self, state: InterviewState, original_question: str) -> str:
        """Intelligently rephrase duplicate question instead of generic fallback"""
        topic = state.get('current_topic', 'general')
        recent_questions = state.get('questions_asked', [])[-5:]
        interview_type = state.get('interview_type', 'technical')
        
        recent_text = "\n".join([f"- {q.get('question', q) if isinstance(q, dict) else q}" for q in recent_questions])
        
        mode_instruction = ""
        if interview_type == "managerial":
            mode_instruction = """CRITICAL: MANAGERIAL MODE ONLY
- Focus on leadership, people management, strategic decisions
- NO technical implementations, algorithms, coding
- Ask about team dynamics, stakeholder management, conflict resolution"""
        
        prompt = f"""{mode_instruction}

Rephrase this question to explore the SAME topic from a COMPLETELY DIFFERENT angle.

Topic: {topic}

Original (duplicate): {original_question}

Recent questions to avoid:
{recent_text}

Generate a unique question on {topic} that explores a different aspect.

Return ONLY the new question."""
        
        try:
            response = SafeLLMInvoker.invoke_with_retry(
                self.conversational_llm,
                [HumanMessage(content=prompt)],
                fallback_response=f"Tell me about a different aspect of {topic}."
            )
            return response.content.strip().strip('"')
        except Exception as e:
            logger.error(f"Rephrasing failed: {e}")
            return f"Can you share a different perspective on {topic}?"
    
    def _enforce_depth_limit(self, state: InterviewState) -> bool:
        """GUARDRAIL 5: Enforce depth limits (2 for managerial, 3 for technical)"""
        interview_type = state.get('interview_type', 'technical')
        depth = state.get('depth_level', 0)
        
        max_depth = self.MAX_DEPTH_MANAGERIAL if interview_type == 'managerial' else self.MAX_DEPTH_TECHNICAL
        
        # Force topic rotation after reaching depth limit
        if depth >= max_depth:
            state['should_change_topic'] = True
            state['depth_level'] = 0
            logger.info(f"⚠️ Depth limit reached ({depth}, max={max_depth}), forcing topic rotation")
            return True
        
        return False
    
    def _plan_interview(self, state: InterviewState) -> InterviewState:
        """Enhanced Planner Agent with strict mode enforcement and seniority-aware distribution"""
        correlation_id = state.get('correlation_id', 'unknown')
        resume_data = state['resume_data']
        job_description = state.get('job_description', '')
        interview_type = state.get('interview_type', 'technical')
        
        # Extract seniority level
        seniority_level = resume_data.get('seniority_level', 'Mid')
        
        # Define strict seniority-based distribution
        distribution_map = {
            'Intern':  {'projects': 50, 'skills': 30, 'experience': 20},
            'Junior':  {'experience': 40, 'projects': 35, 'skills': 25},
            'Mid':     {'experience': 60, 'projects': 25, 'skills': 15},
            'Senior':  {'experience': 70, 'projects': 20, 'skills': 10},
            'Lead':    {'experience': 80, 'projects': 15, 'skills': 5}
        }
        
        distribution = distribution_map.get(seniority_level, distribution_map['Mid'])
        
        # Build detailed context
        projects = resume_data.get('projects', [])
        projects_context = "\n".join([
            f"- {p.get('title', 'Project')}: {p.get('description', '')[:150]}"
            for p in projects[:5]
        ]) if projects else "No projects listed"
        
        experience = resume_data.get('experience', [])
        experience_context = "\n".join([
            f"- {e.get('role', 'Role')}: {e.get('description', '')[:150]}"
            for e in experience[:5]
        ]) if experience else "No experience listed"
        
        skills = resume_data.get('skills', [])
        skills_list = ', '.join(skills[:30]) if skills else "No skills listed"
        
        # Define strict mode rules
        if interview_type == "technical":
            mode_rules = """TECHNICAL MODE - STRICT ENFORCEMENT:
✔ ALLOWED: Coding, System design, Architecture, Tools/frameworks, Performance, Scalability, Testing, DevOps
❌ FORBIDDEN: Leadership, Conflict resolution, Team management, Behavioral/HR questions, People management

Question types:
- Design decisions and trade-offs
- Problem-solving approaches
- Implementation details
- Technical challenges overcome
- System architecture and scalability"""
            
            priority_note = f"For {seniority_level} level, prioritize Projects highly for technical depth demonstration."
            
        else:  # managerial
            mode_rules = """MANAGERIAL MODE - STRICT ENFORCEMENT:
✔ ALLOWED: Leadership, Ownership, Decision-making, Conflict handling, Mentorship, Communication, Team building
❌ FORBIDDEN: Coding problems, Low-level technical depth, Tool-specific trivia, Implementation details

Question types:
- Leadership experiences
- Ownership and accountability
- Decision-making in ambiguity
- Conflict resolution
- Mentorship and coaching
- Cross-functional collaboration"""
            
            priority_note = f"For {seniority_level} level, prioritize Experience as the PRIMARY source for managerial questions."
        
        # Define difficulty control by seniority
        difficulty_map = {
            'Intern':  'Fundamentals + reasoning. Ask about learning, basics, and simple applications.',
            'Junior':  'Application + debugging. Focus on practical usage and problem-solving.',
            'Mid':     'Design + trade-offs. Explore architectural decisions and alternatives.',
            'Senior':  'Architecture + impact. Deep dive into complex systems and measurable outcomes.',
            'Lead':    'Strategy + org-level decisions. Focus on strategic choices, team impact, and vision.'
        }
        
        difficulty_guidance = difficulty_map.get(seniority_level, difficulty_map['Mid'])
        
        # JD context
        jd_context = ""
        jd_split_rule = ""
        if job_description:
            jd_context = f"\nJOB DESCRIPTION:\n{job_description[:1000]}\n"
            jd_split_rule = """
JD vs RESUME SPLIT (MANDATORY):
- 60% questions from JD (required skills, competencies, responsibilities)
- 40% questions from Resume (experience, projects, skills)

For JD-based questions:
- Identify skills/competencies in JD
- If present in resume: Ask application-based questions
- If missing from resume: Ask foundational → applied → scenario-based questions"""
        else:
            jd_split_rule = "No JD provided. Use 100% resume-based questions following distribution rules."
        
        # Build comprehensive planning prompt
        prompt = f"""You are an expert interview planner. Generate a structured interview plan.

{mode_rules}

CANDIDATE PROFILE:
Seniority Level: {seniority_level}
Skills: {skills_list}

PROJECTS:
{projects_context}

EXPERIENCE:
{experience_context}

{jd_context}

SENIORITY-BASED DISTRIBUTION (MANDATORY):
- Experience: {distribution['experience']}%
- Projects: {distribution['projects']}%
- Skills: {distribution['skills']}%

{priority_note}

{jd_split_rule}

DIFFICULTY CONTROL:
{difficulty_guidance}

QUESTION CONSTRUCTION RULES (ALL MUST BE SATISFIED):
1. ✔ Mode-compliant ({interview_type} only - zero overlap with other mode)
2. ✔ Seniority-appropriate (match {seniority_level} depth and complexity)
3. ✔ Resume or JD-traceable (every question must reference specific content)
4. ✔ Non-generic (avoid "Tell me about your experience" - be SPECIFIC)
5. ✔ Open-ended (no trivia, enable detailed responses)

EXPERIENCE QUESTION RULES:
- ALWAYS reference specific: Role, Company, Team, Ownership, Impact
- ✔ "In your role at [Company] as [Role], how did you handle [Challenge]?"
- ❌ "Tell me about your experience"

PROJECT QUESTION RULES:
- For Intern/Junior: Detailed implementation questions
- For Mid+: System-level design and trade-off discussions
- ✔ "How did you use [Technology] to solve [Problem] in [Project]?"
- ❌ Standalone project descriptions

SKILLS QUESTION RULES:
- NEVER standalone - must contextualize via Experience or Projects
- ✔ "How did you apply [Skill] in [Project/Role] to achieve [Outcome]?"
- ❌ "Explain [Technology]"

Generate 6-8 distinct topics following ALL rules above. Each topic must be:
- Specific (not generic)
- Traceable to JD or resume
- Mode-appropriate
- Seniority-appropriate

Return ONLY JSON:
{{
    "topics": ["Specific topic 1 from [source]", "Specific topic 2 from [source]", ...],
    "estimated_questions": 8,
    "jd_based_count": X,
    "resume_based_count": Y,
    "source_distribution": {{
        "experience": X%,
        "projects": Y%,
        "skills": Z%
    }}
}}"""
        
        try:
            response = SafeLLMInvoker.invoke_with_retry(
                self.reasoning_llm,
                [HumanMessage(content=prompt)],
                fallback_response=f'{{"topics": ["general {interview_type} discussion"], "estimated_questions": 8, "jd_based_count": 0, "resume_based_count": 8, "source_distribution": {distribution}}}'
            )
            
            plan = extract_json_robust(response.content)
            
            # Validate plan
            topics = plan.get('topics', [])
            if not topics:
                topics = [f'general {interview_type} experience']
            
            state['topics_remaining'] = topics
            state['topics_covered'] = []
            state['current_topic'] = topics[0] if topics else 'general'
            state['total_questions_target'] = plan.get('estimated_questions', 8)
            state['questions_count'] = 0
            state['depth_level'] = 0
            state['validation_attempts'] = 0
            state['max_validation_attempts'] = 3
            
            # Store planner metadata for question generation
            state['planner_metadata'] = {
                'seniority_level': seniority_level,
                'distribution': distribution,
                'interview_type': interview_type,
                'mode_rules': mode_rules,
                'difficulty_guidance': difficulty_guidance,
                'jd_provided': bool(job_description)
            }
            
            logger.info(f"[{correlation_id}] ✓ Planned {len(topics)} topics for {seniority_level} {interview_type} interview")
            logger.info(f"[{correlation_id}] Distribution: {distribution}")
            
        except Exception as e:
            logger.error(f"Planning failed: {e}")
            # Fallback plan
            state['topics_remaining'] = [f'{interview_type} experience']
            state['topics_covered'] = []
            state['current_topic'] = f'{interview_type} experience'
            state['total_questions_target'] = 8
            state['questions_count'] = 0
            state['validation_attempts'] = 0
            state['max_validation_attempts'] = 3
            state['planner_metadata'] = {
                'seniority_level': seniority_level,
                'distribution': distribution,
                'interview_type': interview_type
            }
        
        return state
    
    def _generate_question(self, state: InterviewState) -> InterviewState:
        """LLM generates questions with STRICT seniority-aware difficulty scaling"""
        correlation_id = state.get('correlation_id', 'unknown')
        interview_type = state.get('interview_type', 'technical')
        seniority_level = state.get('resume_data', {}).get('seniority_level', 'Mid')
        
        # Enforce depth limit
        self._enforce_depth_limit(state)
        
        # Decide topic
        if state.get('should_change_topic') or state.get('depth_level', 0) == 0:
            current_topic = self._decide_next_topic_llm(state)
            state['current_topic'] = current_topic
            state['depth_level'] = 1
            state['should_change_topic'] = False
        else:
            current_topic = state.get('current_topic', 'general')
        
        memory_context = self.memory_manager.get_conversation_context(max_exchanges=5)
        avoided_prompt = self.memory_manager.get_avoided_questions_prompt()
        
        # CRITICAL FIX 1: Add seniority-based difficulty rules
        difficulty_rules = self._get_difficulty_rules(seniority_level, interview_type, state)
        
        # Add mode-specific instructions
        mode_instruction = ""
        if interview_type == "managerial":
            mode_instruction = """\nCRITICAL MODE ENFORCEMENT:
- MANAGERIAL ONLY: Leadership, people management, strategic decisions
- FORBIDDEN: Technical implementations, coding, algorithms, specific tools
- Focus on: Team dynamics, stakeholder management, conflict resolution, decision-making"""
        elif interview_type == "technical":
            skills = state.get('resume_data', {}).get('skills', [])
            projects = state.get('resume_data', {}).get('projects', [])
            
            # Extract project names safely
            project_names = []
            if projects:
                for p in projects[:3]:
                    if isinstance(p, dict):
                        project_names.append(p.get('name', p.get('title', 'Project')))
                    else:
                        project_names.append(str(p))
            
            projects_str = ', '.join(project_names) if project_names else 'recent projects'
            skills_str = ', '.join(skills[:10]) if skills else 'Python, TensorFlow'
            
            mode_instruction = f"""\nCRITICAL MODE ENFORCEMENT:
- TECHNICAL ONLY: Ask about technologies, problem-solving, implementation
- Resume Skills: {skills_str}
- Resume Projects: {projects_str}
- Focus on: {difficulty_rules['focus_areas']}
- FORBIDDEN: {difficulty_rules['forbidden']}"""
        
        prompt = f"""Generate a unique interview question about: {current_topic}

{mode_instruction}

{difficulty_rules['instructions']}

{memory_context}

{avoided_prompt}

CRITICAL: Question must be completely different from previous questions.

Return ONLY the question text."""
        
        try:
            response = SafeLLMInvoker.invoke_with_retry(
                self.conversational_llm,
                [HumanMessage(content=prompt)],
                fallback_response=f"Tell me about your experience with {current_topic}."
            )
            
            question = response.content.strip().strip('"')
            
            # CRITICAL FIX 2: Validate question complexity
            if not self._validate_question_complexity(question, seniority_level, state):
                logger.warning(f"⚠️ Question too complex, simplifying...")
                question = self._simplify_question(question, current_topic, seniority_level)
            
            # Mode filter
            is_valid, reason = self._enforce_mode_filter(question, interview_type)
            if not is_valid:
                logger.warning(f"⚠️ Mode filter violation: {reason}")
                question = self._strip_technical_nouns(question, interview_type)
            
            # Technical content check
            if interview_type == "technical" and not self._is_technical_question(question):
                logger.warning(f"⚠️ Non-technical question in technical interview")
                question = self._convert_to_technical_question(question, state)
            
            state['current_question'] = question
            logger.info(f"[{correlation_id}] Generated: {question[:60]}...")
            
        except Exception as e:
            logger.error(f"Question generation failed: {e}")
            state['current_question'] = f"Tell me about {current_topic}."
        
        return state
    
    def _get_difficulty_rules(self, seniority_level: str, interview_type: str, state: dict) -> dict:
        """Generate seniority-appropriate difficulty rules"""
        # Check if in rescue mode
        rescue_mode = state.get('rescue_mode_active', False)
        quality_trend = state.get('user_answer_quality_trend', []) or []
        recent_quality = quality_trend[-2:] if quality_trend else []
        struggling = sum(1 for q in recent_quality if q in ['poor']) >= 1
        
        if seniority_level == 'Intern' or rescue_mode or struggling:
            return {
                'instructions': """INTERN/ENTRY LEVEL QUESTION RULES:
- Ask about WHAT they did, not HOW to implement from scratch
- Focus on their specific contribution to the project
- Allow high-level conceptual answers, don't require code
- Ask about challenges they faced and how they overcame them
- Avoid asking for algorithm implementations or system design
- Keep it conversational and exploratory

GOOD EXAMPLES:
✅ "Walk me through your YOLO project. What was your specific role?"
✅ "Tell me about a challenge you faced with MongoDB and how you solved it"
✅ "What did you learn from working on the CollegeChannel project?"

BAD EXAMPLES:
❌ "Implement a custom NMS function..."
❌ "Design a system with change streams..."
❌ "Explain the trade-offs between X and Y algorithms..."

REMEMBER: They used existing tools/libraries, they didn't build them from scratch!""",
                'focus_areas': 'Project experience, learning process, challenges faced, tools used',
                'forbidden': 'Algorithm implementation, system design from scratch, complex trade-off analysis'
            }
        elif seniority_level in ['Junior', 'Mid']:
            return {
                'instructions': """JUNIOR/MID LEVEL QUESTION RULES:
- Ask about practical application and problem-solving
- Can ask for simple code examples from their actual work
- Focus on debugging, optimization, design decisions
- Avoid asking for complex algorithm implementations

GOOD EXAMPLES:
✅ "How did you optimize the YOLO model's performance? Show me a code snippet"
✅ "Explain your MongoDB schema design and why you chose that approach"
✅ "Walk me through a bug you fixed in the Drone Vision project"

BAD EXAMPLES:
❌ "Implement NMS from scratch"
❌ "Design a distributed system..." """,
                'focus_areas': 'Practical implementation, debugging, optimization, design decisions',
                'forbidden': 'Complex algorithm design, distributed systems architecture'
            }
        else:  # Senior, Lead
            return {
                'instructions': """SENIOR LEVEL QUESTION RULES:
- Can ask for system design and architecture decisions
- Can ask about trade-offs and scalability considerations
- Can ask for algorithm implementations and optimizations

EXAMPLES:
✅ "Design a scalable object detection pipeline for 1M+ images/day"
✅ "Implement a custom NMS function and explain trade-offs"
✅ "How would you architect this system for high availability?" """,
                'focus_areas': 'System design, architecture, scalability, complex algorithms',
                'forbidden': 'Nothing (full technical depth allowed)'
            }
    
    def _validate_question_complexity(self, question: str, seniority_level: str, state: dict) -> bool:
        """Validate question matches seniority level"""
        question_lower = question.lower()
        
        # Red flags for over-complexity
        implementation_phrases = [
            'implement', 'write a function', 'create a class', 'build from scratch',
            'design a system', 'architect', 'implement from scratch'
        ]
        advanced_concepts = [
            'trade-offs', 'optimization strategy', 'computational complexity',
            'time complexity', 'space complexity', 'distributed', 'scalability',
            'change streams', 'aggregation pipeline', 'kalman filter',
            'soft-nms', 'non-maximum suppression', 'optical flow'
        ]
        
        # Count complexity indicators
        impl_count = sum(1 for phrase in implementation_phrases if phrase in question_lower)
        advanced_count = sum(1 for concept in advanced_concepts if concept in question_lower)
        
        # Intern/Junior should NOT get implementation or advanced questions
        if seniority_level in ['Intern', 'Junior']:
            if impl_count >= 1 or advanced_count >= 1:
                logger.warning(f"⚠️ Question too complex for {seniority_level}:")
                logger.warning(f"   Implementation phrases: {impl_count}, Advanced concepts: {advanced_count}")
                return False
        
        # Mid-level can handle some implementation but not advanced algorithms
        elif seniority_level == 'Mid':
            if advanced_count >= 2:
                logger.warning(f"⚠️ Too many advanced concepts for Mid-level: {advanced_count}")
                return False
        
        return True
    
    def _simplify_question(self, question: str, topic: str, seniority_level: str) -> str:
        """Simplify over-complex question to match seniority"""
        simplified_prompts = {
            'Intern': [
                f"Tell me about your experience with {topic}. What was your specific contribution?",
                f"Walk me through the {topic} project. What challenges did you face?",
                f"What did you learn while working on {topic}?",
                f"Describe how you used {topic} in your project."
            ],
            'Junior': [
                f"How did you implement {topic} in your project?",
                f"What problems did you solve using {topic}?",
                f"Explain a technical decision you made regarding {topic}.",
                f"Show me an example of how you used {topic}."
            ]
        }
        
        fallbacks = simplified_prompts.get(seniority_level, simplified_prompts['Intern'])
        
        # Use LLM to simplify if possible
        prompt = f"""This question is too complex for a {seniority_level}:
"{question}"

Simplify it to ask about their EXPERIENCE and LEARNING, not implementation.
Focus on: "Tell me about...", "Walk me through...", "What did you learn..."

Return ONLY the simplified question."""
        
        try:
            response = SafeLLMInvoker.invoke_with_retry(
                self.conversational_llm,
                [HumanMessage(content=prompt)],
                fallback_response=fallbacks[0]
            )
            return response.content.strip().strip('"')
        except:
            return fallbacks[0]
    
    def _validate_question_llm(self, state: InterviewState) -> InterviewState:
        """LLM-based semantic validation with safe rephrasing"""
        current_question = state.get('current_question', '')
        recent_questions = state.get('questions_asked', [])[-5:]
        
        if not recent_questions:
            state['question_is_valid'] = True
            state['validation_reason'] = "First question"
            return state
        
        # CHANGE 4: Skip lexical similarity check for follow-ups on same topic
        is_follow_up = state.get('needs_follow_up', False)
        current_topic = state.get('current_topic', '')
        last_topic = state.get('questions_asked', [{}])[-1].get('topic', '') if state.get('questions_asked') else ''
        
        if is_follow_up and current_topic == last_topic:
            # Trust LLM semantic validation only, skip lexical SequenceMatcher
            logger.debug(f"Follow-up on same topic '{current_topic}' - trusting LLM semantic validation")
            # Proceed to LLM validation without lexical pre-filtering
        
        recent_q_text = "\n".join([
            f"{i+1}. {q.get('question', q) if isinstance(q, dict) else q}"
            for i, q in enumerate(recent_questions)
        ])
        
        prompt = f"""Validate if new question is semantically duplicate.

RECENT QUESTIONS:
{recent_q_text}

NEW QUESTION:
{current_question}

Different wording but same core question → DUPLICATE
Related but different angle → UNIQUE
Follow-up that digs deeper → UNIQUE

Return ONLY JSON:
{{
    "is_duplicate": true/false,
    "reasoning": "explanation"
}}"""
        
        try:
            response = SafeLLMInvoker.invoke_with_retry(
                self.reasoning_llm,
                [HumanMessage(content=prompt)],
                fallback_response='{"is_duplicate": false, "reasoning": "fallback validation"}'
            )
            
            validation = extract_json_robust(response.content)
            is_duplicate = validation.get('is_duplicate', False)
            
            if is_duplicate:
                logger.warning(f"⚠️ Duplicate detected: {validation.get('reasoning')}")
                # GUARDRAIL 4: Safe rephrasing instead of regeneration
                rephrased = self._safe_rephrase_duplicate(state, current_question)
                state['current_question'] = rephrased
                state['question_is_valid'] = True  # Accept the rephrased version
                state['validation_reason'] = f"Duplicate rephrased: {validation.get('reasoning', '')}"
            else:
                state['question_is_valid'] = True
                state['validation_reason'] = validation.get('reasoning', '')
            
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            state['question_is_valid'] = True
        
        return state
    
    def _route_validation_safe(self, state: InterviewState) -> str:
        """Safe validation routing"""
        if state.get('question_is_valid', False):
            state['validation_attempts'] = 0
            return "valid"
        
        attempts = state.get('validation_attempts', 0)
        state['validation_attempts'] = attempts + 1
        
        if state['validation_attempts'] > state.get('max_validation_attempts', 3):
            logger.warning("⚠️ Max attempts reached, forcing acceptance")
            state['validation_attempts'] = 0
            return "force_accept"
        
        return "regenerate"
    
    def _analyze_answer_and_intent_combined(self, state: InterviewState) -> InterviewState:
        """⚡ VOICE-OPTIMIZED: Combined analysis in single LLM call (saves ~800ms)
        
        Analyzes answer quality + candidate intent + next action suggestion in ONE call.
        This is the critical optimization for sub-2 second latency.
        """
        answer = state.get('current_answer', '')
        question = state.get('current_question', '')
        topic = state.get('current_topic', 'general')
        
        if not answer:
            state['needs_follow_up'] = False
            state['candidate_intent'] = {'confidence_level': 'medium'}
            return state
        
        # Record answer in state (single append point)
        if 'answers_received' not in state:
            state['answers_received'] = []
        state['answers_received'].append(answer)
        
        # Add to memory (for context retrieval only, not tracking)
        if question:
            self.memory_manager.add_exchange(question, answer, topic)
        
        # Get recent context for analysis
        memory_context = self.memory_manager.get_conversation_context(max_exchanges=3)
        
        # Combined prompt analyzes everything at once
        prompt = f"""Analyze this interview exchange comprehensively:

{memory_context}

QUESTION: {question}
ANSWER: {answer}

Analyze ALL of the following in ONE response:

1. ANSWER QUALITY: Rate the answer
2. CANDIDATE INTENT: What is their mental state?
3. NEXT ACTION: What should interviewer do?

Return ONLY JSON:
{{
    "answer_quality": "excellent|good|adequate|poor",
    "quality_reasoning": "Why this rating?",
    
    "candidate_intent": {{
        "seems_confused": true/false,
        "needs_clarification": true/false,
        "confidence_level": "high|medium|low",
        "low_engagement": true/false,
        "wants_to_skip": false
    }},
    
    "needs_follow_up": true/false,
    "should_change_topic": true/false,
    "next_action_suggestion": "follow_up|next_question|complete"
}}"""
        
        try:
            response = SafeLLMInvoker.invoke_with_retry(
                self.reasoning_llm,
                [HumanMessage(content=prompt)],
                fallback_response='{"answer_quality": "adequate", "candidate_intent": {"confidence_level": "medium"}, "needs_follow_up": false, "should_change_topic": false, "next_action_suggestion": "next_question"}'
            )
            
            analysis = extract_json_robust(response.content)
            
            # Extract all components
            quality = analysis.get('answer_quality', 'adequate')
            intent = analysis.get('candidate_intent', {'confidence_level': 'medium'})
            
            # Update state with all analysis results
            state['candidate_intent'] = intent
            state['needs_follow_up'] = analysis.get('needs_follow_up', False)
            state['should_change_topic'] = analysis.get('should_change_topic', False)
            
            # Track quality trend
            if 'user_answer_quality_trend' not in state or state['user_answer_quality_trend'] is None:
                state['user_answer_quality_trend'] = []
            state['user_answer_quality_trend'].append(quality)
            
            # Store evaluation
            if 'partial_evaluations' not in state or state['partial_evaluations'] is None:
                state['partial_evaluations'] = []
            
            state['partial_evaluations'].append({
                'question': question,
                'answer': answer,
                'quality': quality,
                'evaluation': analysis.get('quality_reasoning', '')
            })
            
            logger.info(f"⚡ Combined Analysis: quality={quality}, intent={intent.get('confidence_level')}, action={analysis.get('next_action_suggestion')}")
            
        except Exception as e:
            logger.error(f"Combined analysis failed: {e}")
            state['needs_follow_up'] = False
            state['candidate_intent'] = {'confidence_level': 'medium'}
        
        return state
    
    def _detect_user_meta_request(self, state: InterviewState) -> InterviewState:
        """🤖 TRUE AUTONOMY: LLM sees the user's answer and decides what to do
        
        NO PATTERN MATCHING. NO RIGID RULES. Just LLM intelligence.
        """
        current_answer = state.get('current_answer', '').strip()
        current_question = state.get('current_question', '')
        
        if not current_answer:
            state['user_meta_request'] = {'is_meta_request': False, 'request_type': 'none'}
            return state
        
        # Let LLM see the FULL CONTEXT and decide
        prompt = f"""You are interviewing a candidate. They just responded to your question.

YOUR QUESTION:
"{current_question}"

THEIR RESPONSE:
"{current_answer}"

Based on their response, what should you do next? Choose ONE:

A) SKIP - They want to skip this question (e.g., "I don't know", "skip this", "pass")
B) REPHRASE - They're confused by the question (e.g., "I don't understand", "can you rephrase", "unclear")
C) CLARIFY - They need help understanding what you're asking (e.g., "what do you mean", "explain")
D) FOLLOW_UP - Their answer was good but needs deeper exploration (dig into details they mentioned)
E) NEXT_QUESTION - Their answer was complete, move to new topic
F) END - They want to end the interview (e.g., "let's stop", "I'm done")
G) NORMAL - It's a normal answer, continue as usual

Return ONLY JSON:
{{
    "action": "A/B/C/D/E/F/G",
    "reason": "one sentence why",
    "conversational_response": "what you'll say to them (15-30 words, natural, encouraging)"
}}

Examples:
- Answer "I don't know" → {{"action": "A", "reason": "explicitly says don't know", "conversational_response": "No problem! Let's move on."}}
- Answer "Can you rephrase that?" → {{"action": "B", "reason": "asking for rephrasing", "conversational_response": "Sure! Let me simplify that."}}
- Answer gives vague details → {{"action": "D", "reason": "needs deeper exploration", "conversational_response": "Interesting! Tell me more about..."}}
"""
        
        try:
            response = SafeLLMInvoker.invoke_with_retry(
                self.conversational_llm,
                [HumanMessage(content=prompt)],
                fallback_response='{"action": "G", "reason": "normal answer", "conversational_response": "I understand. Let\'s continue."}'
            )
            
            decision = extract_json_robust(response.content)
            action_map = {
                'A': 'skip',
                'B': 'rephrase', 
                'C': 'clarify',
                'D': 'follow_up',
                'E': 'next_question',
                'F': 'end',
                'G': 'normal'
            }
            
            action_code = decision.get('action', 'G')
            action_type = action_map.get(action_code, 'normal')
            
            state['user_meta_request'] = {
                'is_meta_request': action_type != 'normal',
                'request_type': action_type,
                'reason': decision.get('reason', ''),
                'llm_response': decision.get('conversational_response', 'Let\'s continue.')
            }
            
            logger.info(f"🤖 LLM Decision: {action_type} - {decision.get('reason', '')}")
            
        except Exception as e:
            logger.error(f"LLM decision failed: {e}")
            state['user_meta_request'] = {'is_meta_request': False, 'request_type': 'normal'}
        
        return state
    
    def _generate_conversational_response(self, state: InterviewState) -> InterviewState:
        """⚡ TRUE AUTONOMY: Use LLM's own conversational response
        
        The LLM already decided what to say in _detect_user_meta_request.
        No more rigid templates - just use the LLM's natural response!
        """
        # Use LLM's response from the autonomous decision
        meta_request = state.get('user_meta_request', {})
        
        # LLM already generated the perfect response!
        if meta_request.get('is_meta_request', False):
            response = meta_request.get('llm_response', 'Let me help with that.')
            request_type = meta_request.get('request_type', 'normal')
            
            # Set signals for what to do next
            if request_type == 'skip':
                state['needs_skip'] = True
            elif request_type == 'rephrase':
                state['needs_rephrasing'] = True
            elif request_type == 'clarify':
                state['needs_clarification'] = True
            elif request_type == 'end':
                state['user_wants_to_end'] = True
            elif request_type == 'follow_up':
                state['needs_follow_up'] = True
            elif request_type == 'next_question':
                state['needs_next_question'] = True
            
            state['current_conversational_response'] = response
            logger.info(f"🤖 LLM Response: {response}")
            return state
        
        # Normal flow: generate conversational response based on answer quality
        quality = state.get('user_answer_quality_trend', ['adequate'])[-1]
        intent = state.get('candidate_intent', {})
        current_answer = state.get('current_answer', '')
        current_question = state.get('current_question', '')
        
        # Short context for speed
        recent_topic = state.get('current_topic', 'general')
        
        # Template-based responses for common cases (instant, no LLM call needed)
        seems_confused = intent.get('seems_confused', False)
        confidence = intent.get('confidence_level', 'medium')
        needs_clarification = intent.get('needs_clarification', False)
        
        # Fast template responses (no LLM call - saves 600ms in common cases)
        if quality == 'excellent' and confidence == 'high':
            response = f"Excellent! That shows strong {recent_topic} experience. Let me explore this further."
        elif quality == 'good' and confidence == 'high':
            response = f"Good answer. I can see you have solid understanding here."
        elif seems_confused or needs_clarification:
            response = f"I see you're working through this. Let me help clarify that."
        elif quality == 'poor' or confidence == 'low':
            response = f"Let's approach this differently. Here's a simpler angle."
        elif quality == 'adequate':
            response = "I understand. Let's dig a bit deeper."
        else:
            # Fallback: quick LLM call for edge cases
            prompt = f"""Generate a SHORT natural interviewer response (15-30 words MAX).

QUESTION: {current_question[:100]}
ANSWER: {current_answer[:200]}
QUALITY: {quality}
CONFIDENCE: {confidence}

Be conversational, encouraging, human. Examples:
- "Great insight! Let's explore that further."
- "I see what you mean. Let me ask about..."
- "Interesting approach. Now tell me..."

Return ONLY the response (no JSON, no explanation)."""
            
            try:
                llm_response = SafeLLMInvoker.invoke_with_retry(
                    self.conversational_llm,
                    [HumanMessage(content=prompt)],
                    fallback_response="I understand. Let's continue."
                )
                response = llm_response.content.strip().strip('"')
                # Enforce length limit
                words = response.split()
                if len(words) > 30:
                    response = ' '.join(words[:30]) + '.'
            except:
                response = "I see. Let's move forward."
        
        # Store response in state
        state['current_conversational_response'] = response
        
        logger.info(f"💬 Response: {response}")
        
        return state
    
    def _analyze_answer(self, state: InterviewState) -> InterviewState:
        """LLM analyzes answer quality [DEPRECATED - use _analyze_answer_and_intent_combined for voice mode]"""
        answer = state.get('current_answer', '')
        question = state.get('current_question', '')
        topic = state.get('current_topic', 'general')
        
        if not answer:
            state['needs_follow_up'] = False
            return state
        
        # Record answer in state
        if 'answers_received' not in state:
            state['answers_received'] = []
        state['answers_received'].append(answer)
        
        # Add to memory
        if question:
            self.memory_manager.add_exchange(question, answer, topic)
        
        memory_context = self.memory_manager.get_conversation_context(max_exchanges=3)
        
        prompt = f"""Analyze this answer:

{memory_context}

QUESTION: {question}
ANSWER: {answer}

Decide:
1. Answer quality?
2. Need follow-up?
3. Should change topic?

Return ONLY JSON:
{{
    "answer_quality": "excellent|good|adequate|poor",
    "needs_follow_up": true/false,
    "should_change_topic": true/false,
    "quick_evaluation": "brief assessment"
}}"""
        
        try:
            response = SafeLLMInvoker.invoke_with_retry(
                self.reasoning_llm,
                [HumanMessage(content=prompt)],
                fallback_response='{"answer_quality": "adequate", "needs_follow_up": false, "should_change_topic": false}'
            )
            
            analysis = extract_json_robust(response.content)
            
            state['needs_follow_up'] = analysis.get('needs_follow_up', False)
            state['should_change_topic'] = analysis.get('should_change_topic', False)
            
            quality = analysis.get('answer_quality', 'adequate')
            
            # FIX: Initialize list if None or doesn't exist
            if 'user_answer_quality_trend' not in state or state['user_answer_quality_trend'] is None:
                state['user_answer_quality_trend'] = []
            state['user_answer_quality_trend'].append(quality)
            
            # FIX: Initialize partial_evaluations if None or doesn't exist
            if 'partial_evaluations' not in state or state['partial_evaluations'] is None:
                state['partial_evaluations'] = []
            
            state['partial_evaluations'].append({
                'question': question,
                'answer': answer,
                'quality': quality,
                'evaluation': analysis.get('quick_evaluation', '')
            })
            
        except Exception as e:
            logger.error(f"Answer analysis failed: {e}")
            state['needs_follow_up'] = False
        
        return state
    
    def _analyze_intent_llm(self, state: InterviewState) -> InterviewState:
        """LLM analyzes candidate intent"""
        answer = state.get('current_answer', '')
        question = state.get('current_question', '')
        
        prompt = f"""Analyze candidate's intent:

QUESTION: {question}
ANSWER: {answer}

Does the candidate:
- Want to skip this question?
- Need clarification?
- Seem confused?
- Want to end interview?
- Show low engagement?

Return ONLY JSON:
{{
    "wants_to_skip": true/false,
    "needs_clarification": true/false,
    "seems_confused": true/false,
    "end_requested": true/false,
    "low_engagement": true/false,
    "confidence_level": "high|medium|low"
}}"""
        
        try:
            response = SafeLLMInvoker.invoke_with_retry(
                self.reasoning_llm,
                [HumanMessage(content=prompt)],
                fallback_response='{"wants_to_skip": false, "needs_clarification": false, "end_requested": false, "low_engagement": false, "confidence_level": "medium"}'
            )
            
            intent = extract_json_robust(response.content)
            state['candidate_intent'] = intent
            
            logger.info(f"🧠 Intent: {intent}")
            
        except Exception as e:
            logger.error(f"Intent analysis failed: {e}")
            state['candidate_intent'] = {'confidence_level': 'medium'}
        
        return state
    
    def _decide_next_action(self, state: InterviewState) -> InterviewState:
        """🎯 DYNAMIC DECISION: Truly listen to user and adapt"""
        questions_count = state.get('questions_count', 0)
        
        # NO MORE FIXED TARGETS - questions are dynamic based on answer quality
        # We keep asking until we have enough high-quality answers or user wants to end
        
        # 🤖 PRIORITY 1: Respect LLM's autonomous decision
        meta_request = state.get('user_meta_request', {})
        if meta_request.get('is_meta_request', False):
            request_type = meta_request.get('request_type', 'normal')
            reason = meta_request.get('reason', '')
            
            logger.info(f"🤖 LLM decided: {request_type} - {reason}")
            
            # Map LLM's decision to action
            if request_type == 'skip':
                state['next_action'] = 'next_question'
                state['needs_follow_up'] = False
                return state
            
            elif request_type == 'rephrase':
                state['next_action'] = 'follow_up'
                state['follow_up_type'] = 'rephrase'
                return state
            
            elif request_type == 'clarify':
                state['next_action'] = 'follow_up'
                state['follow_up_type'] = 'clarify'
                return state
            
            elif request_type == 'follow_up':
                state['next_action'] = 'follow_up'
                state['follow_up_type'] = 'normal'
                return state
            
            elif request_type == 'next_question':
                state['next_action'] = 'next_question'
                state['needs_follow_up'] = False
                return state
            
            elif request_type == 'end':
                state['next_action'] = 'complete'
                state['interview_complete'] = True
                state['end_reason'] = 'user_requested'
                return state
        
        # 🎯 PRIORITY 2: Dynamic quality-based decision (no hard limits)
        quality_trend = state.get('user_answer_quality_trend', [])
        recent_quality = quality_trend[-3:] if len(quality_trend) >= 3 else quality_trend
        
        # Count high-quality answers
        excellent_count = sum(1 for q in quality_trend if q == 'excellent')
        good_count = sum(1 for q in quality_trend if q == 'good')
        poor_count = sum(1 for q in quality_trend if q == 'poor')
        
        # DYNAMIC COMPLETION LOGIC:
        # - If user has given 5+ excellent/good answers → can complete
        # - If user keeps giving poor answers after 8 questions → gracefully complete
        # - Otherwise, keep asking (no hard limit)
        
        if questions_count >= 5 and (excellent_count + good_count) >= 5:
            logger.info(f"✅ Strong performance detected ({excellent_count} excellent, {good_count} good) - interview can complete")
            if not self._should_continue_interview_llm(state):
                state['next_action'] = 'complete'
                state['interview_complete'] = True
                state['end_reason'] = 'strong_performance'
                return state
        
        # Struggling candidate - graceful end after 8 questions
        if questions_count >= 8 and poor_count >= 6:
            logger.info(f"⚠️ Candidate struggling ({poor_count} poor answers) - ending gracefully")
            state['next_action'] = 'complete'
            state['interview_complete'] = True
            state['end_reason'] = 'struggling_graceful_end'
            return state
        
        # GUARDRAIL: Confusion re-anchoring
        if self._detect_confusion_and_reanchor(state):
            state['next_action'] = 'next_question'
            state['needs_follow_up'] = False
            return state
        
        # Get context
        intent = state.get('candidate_intent', {})
        current_answer = state.get('current_answer', '')
        
        # Build recent conversation
        recent_qa = []
        questions_asked = state.get('questions_asked', [])
        answers_received = state.get('answers_received', [])
        for i in range(max(0, len(questions_asked) - 3), len(questions_asked)):
            if i < len(questions_asked):
                q = questions_asked[i]
                a = answers_received[i] if i < len(answers_received) else "No answer"
                recent_qa.append(f"Q: {q}\nA: {str(a)[:150]}")
        
        context = "\n\n".join(recent_qa) if recent_qa else "First exchange"
        
        prompt = f"""Decide next interview action.

INTERVIEW STATUS:
- Questions: {questions_count}/{target}
- Topic: {state.get('current_topic')}

RECENT CONVERSATION:
{context}

LATEST ANSWER: {current_answer}

CANDIDATE INTENT: {intent}

AVAILABLE ACTIONS:
1. follow_up - Dig deeper into answer
2. next_question - Move to new question
3. complete - End interview

Choose action and explain reasoning.

Return ONLY JSON:
{{
    "action": "follow_up|next_question|complete",
    "reasoning": "why"
}}"""
        
        try:
            response = SafeLLMInvoker.invoke_with_retry(
                self.reasoning_llm,
                [HumanMessage(content=prompt)],
                fallback_response='{"action": "next_question", "reasoning": "continue"}'
            )
            
            decision = extract_json_robust(response.content)
            action = decision.get('action', 'next_question')
            
            state['next_action'] = action
            state['interview_complete'] = (action == 'complete')
            
            logger.info(f"🤖 Action: {action} - {decision.get('reasoning', '')}")
            
        except Exception as e:
            logger.error(f"Decision failed: {e}")
            state['next_action'] = 'next_question'
            state['interview_complete'] = False
        
        return state
    
    def _route_decision(self, state: InterviewState) -> str:
        """Route based on LLM decision"""
        if state.get('interview_complete', False):
            return "complete"
        
        action = state.get('next_action', 'next_question')
        
        if action == 'follow_up' and state.get('needs_follow_up', False):
            return "follow_up"
        else:
            return "next_question"
    
    def _generate_follow_up(self, state: InterviewState) -> InterviewState:
        """🎯 RESPONSIVE FOLLOW-UP: Handles rephrase/clarify requests or genuine follow-up"""
        answer = state.get('current_answer', '')
        question = state.get('current_question', '')
        interview_type = state.get('interview_type', 'technical')
        follow_up_type = state.get('follow_up_type', 'normal')
        
        # 🎯 HANDLE REPHRASE REQUEST
        if follow_up_type == 'rephrase':
            prompt = f"""The candidate didn't understand this question. Rephrase it in MUCH SIMPLER terms.

ORIGINAL QUESTION: {question}

Make it:
- Shorter (max 20 words)
- Simpler vocabulary
- More concrete
- Focused on ONE thing

Return ONLY the rephrased question."""
            
            try:
                response = SafeLLMInvoker.invoke_with_retry(
                    self.conversational_llm,
                    [HumanMessage(content=prompt)],
                    fallback_response="What did you work on in your most recent project?"
                )
                
                rephrased = response.content.strip().strip('"')
                state['current_question'] = rephrased
                state['follow_up_type'] = 'normal'  # Reset
                logger.info(f"🎯 Rephrased: {rephrased}")
                return state
                
            except Exception as e:
                logger.error(f"Rephrase failed: {e}")
                state['current_question'] = "Tell me about one thing you worked on recently."
                return state
        
        # 🎯 HANDLE CLARIFICATION REQUEST
        if follow_up_type == 'clarify':
            prompt = f"""The candidate needs clarification. Break down the question into simpler parts.

ORIGINAL QUESTION: {question}

Break it into:
1. What I'm asking about (the main topic)
2. What I want to know (the specific aspect)

Make it conversational and helpful. Return as a clear explanation.

Example: "I'm asking about your experience with X. Specifically, I want to know how you handled Y situation."

Return ONLY the clarification."""
            
            try:
                response = SafeLLMInvoker.invoke_with_retry(
                    self.conversational_llm,
                    [HumanMessage(content=prompt)],
                    fallback_response="Let me clarify: I'm asking about your project experience and what you specifically contributed."
                )
                
                clarification = response.content.strip().strip('"')
                state['current_question'] = clarification
                state['follow_up_type'] = 'normal'  # Reset
                logger.info(f"🎯 Clarified: {clarification}")
                return state
                
            except Exception as e:
                logger.error(f"Clarification failed: {e}")
                state['current_question'] = "Let me break this down: What role did you play in your recent project?"
                return state
        
        # 🎯 NORMAL FOLLOW-UP (genuine deep-dive)
        # GUARDRAIL 5 & 6: Check depth limit before generating follow-up
        if self._enforce_depth_limit(state):
            # Depth limit hit, generate new question instead
            return self._generate_question(state)
        
        mode_instruction = ""
        if interview_type == "managerial":
            mode_instruction = """\nCRITICAL MODE ENFORCEMENT:
- MANAGERIAL ONLY: Focus on leadership behaviors, team management, strategic decisions
- FORBIDDEN: Technical implementations, coding details, algorithms
- Dig into: Decision-making process, stakeholder handling, team dynamics"""
        
        prompt = f"""Generate follow-up question.

{mode_instruction}

PREVIOUS QUESTION: {question}
ANSWER: {answer}

Dig deeper into their answer, explore interesting points mentioned.

Return ONLY the follow-up question."""
        
        try:
            response = SafeLLMInvoker.invoke_with_retry(
                self.conversational_llm,
                [HumanMessage(content=prompt)],
                fallback_response="Can you elaborate on that?"
            )
            
            follow_up = response.content.strip().strip('"')
            
            # Apply mode filter to follow-up
            is_valid, reason = self._enforce_mode_filter(follow_up, interview_type)
            if not is_valid:
                logger.warning(f"⚠️ Follow-up mode violation: {reason}")
                follow_up = self._strip_technical_nouns(follow_up, interview_type)
            
            state['current_question'] = follow_up
            state['depth_level'] = state.get('depth_level', 1) + 1
            
        except Exception as e:
            logger.error(f"Follow-up failed: {e}")
            state['current_question'] = "Can you tell me more about that?"
        
        return state
    
    def _finalize_question(self, state: InterviewState) -> InterviewState:
        """Finalize question"""
        question = state.get('current_question', '')
        
        if question:
            state['questions_asked'].append({
                'question': question,
                'topic': state.get('current_topic', 'general')
            })
            state['questions_count'] = state.get('questions_count', 0) + 1
            
            # CORRECTION 5: Add current_topic to topics_covered if not present
            current_topic = state.get('current_topic', 'general')
            if current_topic not in state.get('topics_covered', []):
                if 'topics_covered' not in state:
                    state['topics_covered'] = []
                state['topics_covered'].append(current_topic)
            
            logger.info(f"✅ Question finalized: {question[:80]}...")
        
        return state
    
    def _evaluate_response(self, state: InterviewState) -> InterviewState:
        """Final evaluation"""
        state['interview_complete'] = True
        return state
    
    def _should_continue_interview_llm(self, state: InterviewState) -> bool:
        """LLM decides if interview should continue"""
        questions_asked = state.get('questions_count', 0)
        target = state.get('total_questions_target', 8)
        
        if questions_asked < 3:
            return True
        
        topics_covered = state.get('topics_covered', [])
        topics_remaining = state.get('topics_remaining', [])
        evaluations = state.get('partial_evaluations', [])
        
        eval_summary = "\n".join([
            f"Q: {e['question'][:80]}... → {e.get('quality', 'unknown')}"
            for e in evaluations[-5:]
        ])
        
        prompt = f"""Should the interview continue?

STATUS:
- Questions: {questions_asked}/{target}
- Topics covered: {', '.join(topics_covered)}
- Topics remaining: {', '.join(topics_remaining) if topics_remaining else 'None'}

EVALUATIONS:
{eval_summary}

Have we gathered sufficient information to evaluate this candidate?

Return ONLY JSON:
{{
    "should_continue": true/false,
    "reasoning": "why"
}}"""
        
        try:
            response = SafeLLMInvoker.invoke_with_retry(
                self.reasoning_llm,
                [HumanMessage(content=prompt)],
                fallback_response='{"should_continue": true, "reasoning": "continue"}'
            )
            
            decision = extract_json_robust(response.content)
            should_continue = decision.get('should_continue', True)
            
            logger.info(f"🤖 Continue: {should_continue} - {decision.get('reasoning', '')}")
            
            # Check time override
            time_remaining = self.get_time_remaining()
            if time_remaining <= 0:
                elapsed = (datetime.now() - self.interview_start_time).total_seconds()
                overtime = elapsed - (self.interview_duration_minutes * 60)
                
                if overtime > 300:
                    logger.info("⏰ Hard time limit, ending")
                    return False
            
            return should_continue
            
        except Exception as e:
            logger.error(f"Completion decision failed: {e}")
            return questions_asked < target
    
    def _decide_next_topic_llm(self, state: InterviewState) -> str:
        """LLM chooses next topic adaptively"""
        topics_covered = state.get('topics_covered', [])
        topics_remaining = state.get('topics_remaining', [])
        
        if not topics_remaining:
            return 'general'
        
        if len(topics_remaining) == 1:
            topic = topics_remaining[0]
            topics_remaining.remove(topic)
            topics_covered.append(topic)
            state['topics_remaining'] = topics_remaining
            state['topics_covered'] = topics_covered
            return topic
        
        evaluations = state.get('partial_evaluations', [])
        
        # FIX: Add None check and ensure it's a list
        if evaluations is None:
            evaluations = []
        
        strong = [e for e in evaluations if e.get('quality') in ['excellent', 'good']]
        weak = [e for e in evaluations if e.get('quality') in ['poor', 'adequate']]
        
        prompt = f"""Choose next topic to explore.

COVERED: {', '.join(topics_covered)}
REMAINING: {', '.join(topics_remaining)}

PERFORMANCE:
- Strong areas: {len(strong)} questions
- Weak areas: {len(weak)} questions

Which topic from REMAINING should we explore next?

Return ONLY JSON:
{{
    "chosen_topic": "topic from remaining list",
    "reasoning": "why"
}}"""
        
        try:
            response = SafeLLMInvoker.invoke_with_retry(
                self.reasoning_llm,
                [HumanMessage(content=prompt)],
                fallback_response=f'{{"chosen_topic": "{topics_remaining[0]}", "reasoning": "default"}}'
            )
            
            decision = extract_json_robust(response.content)
            chosen = decision.get('chosen_topic', topics_remaining[0])
            
            if chosen in topics_remaining:
                logger.info(f"🎯 Next topic: {chosen} - {decision.get('reasoning', '')}")
                topics_remaining.remove(chosen)
                topics_covered.append(chosen)
                state['topics_remaining'] = topics_remaining
                state['topics_covered'] = topics_covered
                return chosen
            
        except Exception as e:
            logger.error(f"Topic selection failed: {e}")
        
        # Fallback
        topic = topics_remaining[0]
        topics_remaining.remove(topic)
        topics_covered.append(topic)
        state['topics_remaining'] = topics_remaining
        state['topics_covered'] = topics_covered
        return topic
    
    def generate_contextual_engagement(self, state: InterviewState) -> str:
        """LLM generates contextual engagement prompt"""
        question = state.get('current_question', '')
        silence_duration = self.get_question_elapsed_time()
        
        prompt = f"""Candidate has been silent for {silence_duration} seconds after:
"{question}"

Generate a gentle, encouraging prompt to check if they're okay.

Be warm, friendly, and supportive. Give them permission to take time or ask for clarification.

Return ONLY the prompt text."""
        
        try:
            response = SafeLLMInvoker.invoke_with_retry(
                self.conversational_llm,
                [HumanMessage(content=prompt)],
                fallback_response="Take your time! Let me know when you're ready."
            )
            return response.content.strip().strip('"')
        except:
            return "Take your time thinking. Let me know when you're ready!"
    
    # ========== PUBLIC API (Backward Compatible) ==========
    
    def initialize_interview(
        self,
        resume_data: Dict[str, Any],
        target_questions: int = 8,
        duration_minutes: int = 20,
        job_description: str = "",
        interview_type: str = "technical"
    ) -> Dict[str, Any]:
        """Initialize interview"""
        self.job_description = job_description
        self.interview_type = interview_type
        
        self.memory_manager.clear()
        if job_description:
            self.memory_manager.set_jd_context(job_description)
        
        self.interview_start_time = datetime.now()
        self.interview_duration_minutes = duration_minutes
        self.target_questions = target_questions
        self.time_warning_given = False
        
        # CORRECTION 1: Removed questions_asked_count - use state['questions_count'] instead
        self.asking_final_question = False
        self.received_final_answer = False
        
        correlation_id = f"interview_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.current_state = {
            'resume_data': resume_data,
            'job_description': job_description,
            'interview_type': interview_type,
            'questions_asked': [],
            'answers_received': [],
            'current_topic': 'introduction',
            'interview_start_time': self.interview_start_time.isoformat(),
            'duration_minutes': duration_minutes,
            'target_questions': target_questions,
            'status': 'initialized',
            'correlation_id': correlation_id
        }
        
        initial_state = {
            'resume_data': resume_data,
            'job_description': job_description,
            'interview_type': interview_type,
            'messages': [],
            'questions_asked': [],
            'answers_received': [],
            'topics_covered': [],
            'topics_remaining': [],
            'current_question': '',
            'current_answer': '',
            'current_conversational_response': '',
            'current_topic': '',
            'depth_level': 0,
            'needs_follow_up': False,
            'should_change_topic': False,
            'interview_complete': False,
            'partial_evaluations': [],
            'total_questions_target': target_questions,
            'questions_count': 0,
            'image_questions_asked': 0,
            'user_answer_quality_trend': [],
            'memory_context': '',
            'validation_attempts': 0,
            'max_validation_attempts': 3,
            'question_is_valid': True,
            'validation_reason': '',
            'validation_details': {},
            'candidate_intent': {},
            'llm_completion_decision': {},
            'next_action': '',
            'correlation_id': correlation_id
        }
        
        logger.info(f"[{correlation_id}] Interview initialized: {target_questions} questions, {duration_minutes} min, type: {interview_type}")
        
        return initial_state
    
    def generate_first_question(self) -> str:
        """Generate first question through LangGraph workflow - ensures _finalize_question runs"""
        try:
            # CORRECTION 3: First question MUST go through graph.stream() to ensure _finalize_question runs
            # Initialize state for first question generation
            initial_state = {
                'resume_data': self.current_state['resume_data'],
                'job_description': self.current_state.get('job_description', ''),
                'interview_type': self.current_state.get('interview_type', 'technical'),
                'questions_asked': [],
                'answers_received': [],
                'depth_level': 0,
                'should_change_topic': True,  # Force planning for first question
                'current_topic': '',
                'current_question': '',
                'current_answer': '',
                'current_conversational_response': '',
                'questions_count': 0,
                'correlation_id': self.current_state.get('correlation_id', 'unknown'),
                'topics_covered': [],
                'topics_remaining': [],
                'planner_rescue_used': False,
                'needs_follow_up': False,
                'interview_complete': False,
                'next_action': 'next_question',
                'total_questions_target': self.target_questions
            }
            
            # Run graph.stream() to generate first question through proper workflow
            config = {"configurable": {"thread_id": f"interview_session_{id(self)}"}}
            
            for step_output in self.graph.stream(initial_state, config=config):
                for node_name, node_state in step_output.items():
                    initial_state.update(node_state)
                    # Stop after first question is finalized
                    if node_state.get('current_question') and node_state.get('questions_count', 0) > 0:
                        break
            
            question = initial_state.get('current_question', '')
            
            if not question:
                # Fallback only if workflow fails
                name = self.current_state['resume_data'].get('name', 'there')
                first_name = name.split()[0] if name != 'there' else name
                question = f"Hi {first_name}! Walk me through your background and what brings you here today."
            
            # Update current_state with initial workflow state
            self.current_state.update(initial_state)
            self.question_start_time = datetime.now()
            
            return question
        except Exception as e:
            logger.error(f"First question generation failed: {e}")
            import traceback
            traceback.print_exc()
            name = self.current_state['resume_data'].get('name', 'there')
            return f"Hello {name}, let's start by discussing your experience!"
    
    def process_answer_langgraph(self, answer: str) -> dict:
        """Process answer using LangGraph"""
        if not hasattr(self, '_langgraph_initialized'):
            self._initialize_langgraph_state()
            self._langgraph_initialized = True
        
        self.current_state['current_answer'] = answer
        # CORRECTION 2: Answers recorded in _analyze_answer only, not here
        
        # CORRECTION 4 & 6: Do NOT manually reassign current_question or write to memory here
        # LangGraph tracks current_question in state
        # Memory is written in _analyze_answer only
        current_topic = self.current_state.get('current_topic', 'general')
        
        # Check for end request
        if any(phrase in answer.lower() for phrase in ['end interview', 'stop interview', 'finish interview']):
            ending = f"I understand. Thank you for your time, {self.current_state['resume_data'].get('name', 'there')}!"
            return {
                'interview_complete': True,
                'ending_message': ending,
                'completion_reason': 'candidate_request',
                'next_action': 'end_by_request'
            }
        
        # Check time/question limits
        should_end, reason = self.should_end_interview()
        if should_end and reason in ['time_limit_reached', 'overtime_limit_reached']:
            ending = self._generate_time_ending()
            return {
                'interview_complete': True,
                'ending_message': ending,
                'completion_reason': reason,
                'next_action': 'end_time'
            }
        
        # Run LangGraph workflow
        try:
            config = {"configurable": {"thread_id": f"interview_session_{id(self)}"}}
            
            for step_output in self.graph.stream(self.current_state, config=config):
                for node_name, node_state in step_output.items():
                    self.current_state.update(node_state)
            
            next_action = self.current_state.get('next_action', 'next_question')
            
            # CORRECTION 1: Use state['questions_count'] instead of self.questions_asked_count
            questions_count = self.current_state.get('questions_count', 0)
            if next_action == 'complete' or questions_count >= self.target_questions:
                ending = self._generate_completion_ending()
                return {
                    'interview_complete': True,
                    'ending_message': ending,
                    'completion_reason': 'all_questions_asked',
                    'next_action': 'end_complete'
                }
            
            question = self.current_state.get('current_question', '')
            
            # CORRECTION 1: Questions are added via _finalize_question in LangGraph only
            # Do NOT manually append or increment counters here
            
            return {
                'interview_complete': False,
                'next_question': question,
                'question_type': 'follow_up' if next_action == 'follow_up' else 'normal',
                'next_action': next_action,
                'stats': self.get_memory_statistics()
            }
            
        except Exception as e:
            logger.error(f"LangGraph workflow failed: {e}")
            import traceback
            traceback.print_exc()
            
            question = self._generate_fallback_question()
            return {
                'interview_complete': False,
                'next_question': question,
                'question_type': 'normal',
                'next_action': 'next_question'
            }
    
    def _initialize_langgraph_state(self):
        """Initialize state"""
        defaults = {
            'questions_asked': [],
            'answers_received': [],
            'topics_covered': [],
            'topics_remaining': [],
            'follow_up_questions': [],
            'image_questions_asked': 0,
            'user_answer_quality_trend': [],
            'validation_attempts': 0,
            'depth_level': 0,
            'should_change_topic': False,
            'needs_follow_up': False,
            'partial_evaluations': [],
            'messages': [],
            'questions_count': 0,
            'total_questions_target': self.target_questions or 8,
            'max_validation_attempts': 3,
            'candidate_intent': {},
            'next_action': ''
        }
        
        for key, value in defaults.items():
            if key not in self.current_state:
                self.current_state[key] = value
    
    def _generate_fallback_question(self) -> str:
        return "Can you tell me more about your problem-solving approach?"
    
    def _generate_time_ending(self) -> str:
        name = self.current_state['resume_data'].get('name', 'there')
        return f"Thank you so much for your time today, {name}. We've reached our time limit. We'll be in touch soon!"
    
    def _generate_completion_ending(self) -> str:
        name = self.current_state['resume_data'].get('name', 'there')
        return f"Thank you, {name}! That wraps up all my questions. We'll review everything and get back to you soon!"
    
    def get_time_remaining(self) -> int:
        if not self.interview_start_time:
            return self.interview_duration_minutes * 60
        
        elapsed = (datetime.now() - self.interview_start_time).total_seconds()
        total_time = self.interview_duration_minutes * 60
        return max(0, int(total_time - elapsed))
    
    def get_question_elapsed_time(self) -> int:
        if not self.question_start_time:
            return 0
        return int((datetime.now() - self.question_start_time).total_seconds())
    
    def should_end_interview(self) -> Tuple[bool, str]:
        """Check if should end"""
        remaining = self.get_time_remaining()
        
        # CORRECTION 1: Use state['questions_count'] instead of self.questions_asked_count
        questions_count = self.current_state.get('questions_count', 0)
        
        if remaining == 0:
            elapsed = (datetime.now() - self.interview_start_time).total_seconds()
            overtime = elapsed - (self.interview_duration_minutes * 60)
            
            if overtime > 300:
                return True, "overtime_limit_reached"
            
            if questions_count < self.target_questions:
                return False, "overtime_mode"
        
        if remaining <= 300 and not self.time_warning_given:
            self.time_warning_given = True
            return False, "time_warning"
        
        if remaining <= 30:
            if questions_count < self.target_questions:
                return False, "entering_overtime"
            return True, "time_limit_reached"
        
        if questions_count >= self.target_questions:
            if not self.asking_final_question:
                return False, "ask_final_question"
            elif self.received_final_answer:
                return True, "all_questions_asked"
            return False, "waiting_final_answer"
        
        return False, ""
    
    def get_memory_statistics(self) -> Dict[str, Any]:
        # CORRECTION 4: Removed topic_depths to avoid exposing memory depth as interview depth
        return {
            'total_questions_asked': len(self.memory_manager.questions_asked),
            'topics_discussed': list(self.memory_manager.topics_discussed.keys()),
            'conversation_length': len(self.memory_manager.conversation_memory.chat_memory.messages),
            'time_remaining': self.get_time_remaining(),
            'interview_duration': self.interview_duration_minutes
        }
    
    def get_conversation_statistics(self) -> Dict[str, Any]:
        stats = self.get_memory_statistics()
        # CORRECTION 1: Use state['questions_count'] instead of self.questions_asked_count
        stats.update({
            'time_elapsed': int((datetime.now() - self.interview_start_time).total_seconds()) if self.interview_start_time else 0,
            'questions_count': self.current_state.get('questions_count', 0),
            'answers_count': len(self.current_state.get('answers_received', []))
        })
        return stats
    
    def handle_interruption(self, interruption_text: str) -> str:
        """LLM handles interruption"""
        # CORRECTION 6: Trust state['current_question'], never infer from history
        current_question = self.current_state.get('current_question', '')
        
        prompt = f"""Candidate interrupted with: "{interruption_text}"

Current question: {current_question}

Generate natural, empathetic response that acknowledges their interruption and addresses their need.

Return ONLY your response (1-2 sentences)."""
        
        try:
            response = SafeLLMInvoker.invoke_with_retry(
                self.conversational_llm,
                [HumanMessage(content=prompt)],
                fallback_response="I understand. How can I help you?"
            )
            return response.content.strip().strip('"')
        except:
            return "I understand. Let me adjust my approach."
    
    def start_question_timer(self):
        self.question_start_time = datetime.now()
    
    def should_prompt_engagement(self) -> bool:
        if not self.question_start_time:
            return False
        return self.get_question_elapsed_time() > 20
    
    def generate_engagement_prompt(self) -> str:
        """Backward compatibility wrapper for generate_contextual_engagement"""
        return self.generate_contextual_engagement(self.current_state)


