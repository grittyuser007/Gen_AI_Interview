"""
Production-Grade LangGraph Interview Agent

Features:
- SQLite-based state persistence
- Advanced memory management with duplicate prevention
- Semantic similarity checking
- Topic exhaustion detection
- Comprehensive logging and error handling
- Optimized for production deployment
"""

from typing import TypedDict, List, Dict, Any, Annotated, Optional, Tuple
import operator
import logging
import json
import os
from datetime import datetime
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver

# Import custom components
from memory_manager import InterviewMemoryManager, QuestionValidator

load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
class InterviewState(TypedDict):
    """State maintained throughout the interview"""
    resume_data: Dict[str, Any]
    job_description: str  # JD text for context
    interview_type: str  # 'technical' or 'managerial'
    messages: Annotated[List, operator.add]
    questions_asked: List[Dict[str, str]]
    answers_received: List[Dict[str, str]]
    topics_covered: List[str]
    topics_remaining: List[str]
    current_question: str
    current_answer: str
    current_topic: str
    depth_level: int
    needs_follow_up: bool
    should_change_topic: bool
    interview_complete: bool
    partial_evaluations: List[Dict[str, Any]]
    total_questions_target: int
    questions_count: int
    image_questions_asked: int  # Track image-based questions
    user_answer_quality_trend: List[str]  # Track answer quality for dynamic image decision
    
    # New memory-related fields
    memory_context: str  # Formatted memory context for prompts
    question_validation_attempts: int  # Track regeneration attempts


class AutonomousInterviewAgent:
    """
    Enhanced autonomous agent with robust memory management
    Prevents duplicate questions and maintains conversation awareness
    """
    
    def __init__(self):
        """Initialize the agent with dual LLMs and memory management"""
        groq_key = os.getenv('GROQ_API_KEY')
        gemini_key = os.getenv('GEMINI_API_KEY')
        if not groq_key:
            raise ValueError("GROQ_API_KEY not found in environment variables")
        if not gemini_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")

        # Conversational LLM (Groq) — natural phrasing for questions/follow-ups
        self.conversational_llm = ChatGroq(
            model="openai/gpt-oss-20b",
            groq_api_key=groq_key,
            temperature=0.6
        )

        # Reasoning LLM (groq) — planning, analysis, and decisions
        self.reasoning_llm = ChatGroq(
            model="openai/gpt-oss-20b",
            groq_api_key=groq_key,
            temperature=0.3
        )
        
        # Initialize advanced memory manager with larger history
        self.memory_manager = InterviewMemoryManager(
            llm=self.reasoning_llm,
            max_history=100  # Keep more history for better context
        )
        self.question_validator = QuestionValidator(self.memory_manager)
        
        # Time tracking
        self.interview_start_time: Optional[datetime] = None
        self.interview_duration_minutes: int = 20
        self.question_start_time: Optional[datetime] = None
        self.time_warning_given: bool = False
        self.time_per_question_target: float = 0
        self.target_questions: int = 8
        
        # Interview configuration
        self.job_description: str = ""
        self.interview_type: str = "technical"  # 'technical' or 'managerial'
        
        # State tracking for backward compatibility
        self.current_state: Dict[str, Any] = {}
        self.questions_asked_count: int = 0
        self.topics_planned: List[str] = []
        self.asking_final_question: bool = False
        self.received_final_answer: bool = False
        
        # Gemini for image generation (technical interviews)
        self.gemini_llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=gemini_key,
            temperature=0.4
        )
        
        # SQLite checkpointer for persistent state management
        # Using LangGraph's built-in SqliteSaver for better integration
        db_path = "data/interview_checkpoints.db"
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        # Create connection for SqliteSaver
        import sqlite3
        self.db_conn = sqlite3.connect(db_path, check_same_thread=False)
        self.checkpointer = SqliteSaver(self.db_conn)
        
        logger.info(f"✓ Production LangGraph agent initialized with SQLite: {db_path}")
        
        # Build the agent graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state machine for the interview"""
        workflow = StateGraph(InterviewState)
        
        # Add nodes
        workflow.add_node("route_entry", self._route_entry)  # Router to decide entry point
        workflow.add_node("plan_interview", self._plan_interview)
        workflow.add_node("generate_question", self._generate_question)
        workflow.add_node("validate_question", self._validate_question)
        workflow.add_node("analyze_answer", self._analyze_answer)
        workflow.add_node("decide_next_action", self._decide_next_action)
        workflow.add_node("generate_follow_up", self._generate_follow_up)
        workflow.add_node("generate_image_question", self._generate_image_question)
        workflow.add_node("generate_clarification", self._generate_clarification_node)
        workflow.add_node("generate_encouragement", self._generate_encouragement_node)
        workflow.add_node("finalize_question", self._finalize_question_node)
        workflow.add_node("evaluate_response", self._evaluate_response)
        
        # Set entry point to router
        workflow.set_entry_point("route_entry")
        
        # Router decides: plan_interview (fresh start) or analyze_answer (mid-interview)
        workflow.add_conditional_edges(
            "route_entry",
            lambda state: "analyze_answer" if state.get('current_answer') else "plan_interview",
            {
                "plan_interview": "plan_interview",
                "analyze_answer": "analyze_answer"
            }
        )
        
        workflow.add_edge("plan_interview", "generate_question")
        workflow.add_edge("generate_question", "validate_question")
        
        # Validation can loop back to regenerate or finalize
        workflow.add_conditional_edges(
            "validate_question",
            self._route_validation,
            {
                "valid": "finalize_question",
                "regenerate": "generate_question",
                "force_accept": "finalize_question"
            }
        )
        
        # After answer is analyzed, decide what to do
        workflow.add_edge("analyze_answer", "decide_next_action")
        
        # Route based on LLM's autonomous decision
        workflow.add_conditional_edges(
            "decide_next_action",
            self._route_decision,
            {
                "follow_up": "generate_follow_up",
                "next_question": "generate_question",
                "change_topic": "generate_question",
                "skip_acknowledged": "generate_question",
                "image_question": "generate_image_question",
                "clarification": "generate_clarification",
                "encouragement": "generate_encouragement",
                "complete": "evaluate_response"
            }
        )
        
        # All generation paths lead to validation
        workflow.add_edge("generate_follow_up", "validate_question")
        workflow.add_edge("generate_image_question", "validate_question")
        workflow.add_edge("generate_clarification", "finalize_question")  # No validation needed for clarification
        workflow.add_edge("generate_encouragement", "finalize_question")  # No validation needed for encouragement
        
        # Finalize ends the turn, returns question to user
        workflow.add_edge("finalize_question", END)
        workflow.add_edge("evaluate_response", END)
        
        # Compile with SQLite checkpointer for persistence
        return workflow.compile(checkpointer=self.checkpointer)
    
    def _route_entry(self, state: InterviewState) -> InterviewState:
        """Router node - just passes through state unchanged"""
        return state
    
    def _plan_interview(self, state: InterviewState) -> InterviewState:
        """Initial planning node - analyze resume, JD, and plan topics with 70/30 split"""
        resume_data = state['resume_data']
        job_description = state.get('job_description', '')
        interview_type = state.get('interview_type', 'technical')
        
        # Prepare projects summary
        projects = resume_data.get('projects', [])
        projects_summary = "\n".join([f"- {p.get('title', 'Project')}: {p.get('description', '')[:100]}..." for p in projects[:3]]) if projects else "No projects listed"
        
        # Prepare experience summary
        experience = resume_data.get('experience', [])
        experience_summary = "\n".join([f"- {e.get('role', 'Role')}: {e.get('description', '')[:100]}..." for e in experience[:3]]) if experience else "No work experience"
        
        # Build interview type specific guidance
        if interview_type == "technical":
            type_guidance = """⚠️ INTERVIEW TYPE: TECHNICAL (CODE/SYSTEMS FOCUSED)
Focus areas:
- Coding problems, algorithms, data structures
- System design and architecture patterns
- Debugging, optimization, performance tuning
- Technical implementation details (APIs, databases, frameworks)
- Testing strategies and code quality
- AVOID: Management, team dynamics, soft skills
- ASK: "Implement X", "Design a system for Y", "Debug this scenario"
"""
        else:  # managerial
            type_guidance = """⚠️ INTERVIEW TYPE: MANAGERIAL (LEADERSHIP/PEOPLE FOCUSED)
Focus areas:
- Leadership style and team management approaches
- Conflict resolution and difficult conversations
- Strategic planning and prioritization
- Stakeholder communication and influence
- Project management and resource allocation
- Performance management and mentoring
- AVOID: Coding problems, technical implementations
- ASK: "How did you handle...", "Tell me about a time...", "How would you resolve..."
"""
        
        # Build JD context if provided
        jd_context = ""
        jd_split_instruction = ""
        if job_description:
            jd_context = f"""
JOB DESCRIPTION:
{job_description[:800]}

"""
            jd_split_instruction = """
CRITICAL QUESTION DISTRIBUTION (70/30 Rule):
- 70% of questions MUST directly assess JD requirements
- 30% from candidate's resume (projects/experience that PROVE JD skills)
- Resume questions must MAP to JD requirements
- Focus on proof-based skills, impact metrics, certifications
- JD requirements control pass/fail evaluation
"""
        
        system_prompt = f"""You are an expert interviewer conducting a live interview.

{type_guidance}

{jd_context}

CANDIDATE PROFILE:
- Skills: {', '.join(resume_data.get('skills', [])[:20])}

PROJECTS:
{projects_summary}

EXPERIENCE:
{experience_summary}

- Education: {', '.join(resume_data.get('education', []))}
- Extra-curricular: {', '.join(resume_data.get('extra_curricular', [])[:3])}

{jd_split_instruction}

Your task: Plan the interview by identifying 5-8 DISTINCT topics.

{'If JD is provided: 5-6 topics from JD requirements, 2-3 from resume that prove JD skills.' if job_description else 'Focus on their projects, experience, and skills.'}

IMPORTANT: 
- Create smooth topic transitions (like a real interviewer)
- Topics should flow naturally from one to another
- Balance depth vs breadth
- Include specific project names or JD requirements

Return ONLY a JSON object:
{{
    "topics": ["topic1", "topic2", "topic3", ...],
    "priority_areas": ["area1", "area2"],
    "estimated_questions": 8,
    "jd_focused_topics": ["topic1", "topic2"] // if JD provided
}}
"""
        
        try:
            response = self.reasoning_llm.invoke([HumanMessage(content=system_prompt)])
            content = response.content
            
            if "```json" in content:
                json_start = content.find("```json") + 7
                json_end = content.find("```", json_start)
                content = content[json_start:json_end].strip()
            elif "```" in content:
                json_start = content.find("```") + 3
                json_end = content.find("```", json_start)
                content = content[json_start:json_end].strip()
            
            plan = json.loads(content)
            
            # Update state
            state['topics_remaining'] = plan['topics']
            state['topics_covered'] = []
            state['total_questions_target'] = plan.get('estimated_questions', 8)
            state['questions_count'] = 0
            state['depth_level'] = 0
            state['current_topic'] = plan['topics'][0] if plan.get('topics') else 'general'
            state['question_validation_attempts'] = 0
            
            state['messages'] = [
                AIMessage(content=f"Interview planning completed. Planning to cover {len(plan['topics'])} topics.")
            ]
            
        except Exception as e:
            print(f"Planning error: {e}")
            state['topics_remaining'] = resume_data.get('skills', ['general experience'])[:5]
            state['topics_covered'] = []
            state['total_questions_target'] = 8
            state['questions_count'] = 0
            state['current_topic'] = state['topics_remaining'][0] if state['topics_remaining'] else 'general'
            state['question_validation_attempts'] = 0
            state['messages'] = [AIMessage(content="Fallback planning activated.")]
        
        return state
    
    def _generate_question(self, state: InterviewState) -> InterviewState:
        """Generate next question with memory awareness"""
        resume_data = state['resume_data']
        topics_covered = state.get('topics_covered', [])
        topics_remaining = state.get('topics_remaining', [])
        
        # Update memory context from memory manager
        state['memory_context'] = self.memory_manager.get_conversation_context(
            max_exchanges=5,
            include_all_topics=True
        )
        
        # Get avoided questions prompt
        avoided_prompt = self.memory_manager.get_avoided_questions_prompt()
        
        # Decide whether to switch topics
        current_topic = state.get('current_topic') or (topics_remaining[0] if topics_remaining else 'general')
        if state.get('should_change_topic') or state.get('depth_level', 0) == 0:
            if topics_remaining:
                next_topic = topics_remaining.pop(0)
                if current_topic and current_topic not in topics_covered:
                    topics_covered.append(current_topic)
                current_topic = next_topic
                state['topics_remaining'] = topics_remaining
                state['topics_covered'] = topics_covered
            else:
                current_topic = 'general'
            state['current_topic'] = current_topic
            state['depth_level'] = 1
            state['should_change_topic'] = False
        
        # Check topic exhaustion
        topic_depth = self.memory_manager.get_topic_depth(current_topic)
        topic_exhausted_note = ""
        if topic_depth >= 3:
            topic_exhausted_note = f"\nNOTE: Topic '{current_topic}' has {topic_depth} questions already. Consider moving on."
        
        # Add time awareness to prompt
        time_remaining = self.get_time_remaining()
        time_context = f"\nTIME REMAINING: {time_remaining // 60} minutes"
        
        if time_remaining <= 300:  # 5 minutes or less
            time_context += "\n⚠️ LIMITED TIME - Keep questions focused and efficient"
        elif time_remaining == 0:  # Overtime
            elapsed = (datetime.now() - self.interview_start_time).total_seconds()
            total_time = self.interview_duration_minutes * 60
            overtime = int((elapsed - total_time) / 60)
            time_context += f"\n⏰ OVERTIME MODE (+{overtime} min) - Wrap up efficiently while covering remaining questions"
        
        # Prepare relevant projects and experience for context
        projects = resume_data.get('projects', [])
        project_titles = [p.get('title', '') for p in projects[:3]] if projects else []
        
        experience = resume_data.get('experience', [])
        experience_roles = [e.get('role', '') for e in experience[:2]] if experience else []
        
        prompt = f"""You are conducting a live technical interview. Generate the NEXT question.

CANDIDATE BACKGROUND:
- Skills: {', '.join(resume_data.get('skills', [])[:10])}
- Projects: {', '.join(project_titles) if project_titles else 'None listed'}
- Experience: {', '.join(experience_roles) if experience_roles else 'None listed'}

INTERVIEW CONTEXT:
- Current topic: {current_topic}
- Topics already covered: {', '.join(topics_covered)}
- Questions asked so far: {state.get('questions_count', 0)}
{topic_exhausted_note}
{time_context}

{state.get('memory_context', '')}

{avoided_prompt}

CRITICAL INSTRUCTIONS:
1. Your question MUST be completely different from all previous questions
2. Do NOT rephrase or slightly modify previous questions
3. Explore NEW angles, scenarios, or aspects of {current_topic}
4. Be SPECIFIC to their actual projects and experience (reference project names, technologies, roles)
5. Sound natural and conversational
6. If topic relates to their projects, ask about specific challenges, decisions, or implementations

Generate a UNIQUE question about {current_topic} that relates to their actual background.

Return ONLY the question text, nothing else."""
        
        try:
            response = self.conversational_llm.invoke([HumanMessage(content=prompt)])
            question = response.content.strip()
            
            if question.startswith('"') and question.endswith('"'):
                question = question[1:-1]
            
            state['current_question'] = question
            state['questions_count'] = state.get('questions_count', 0) + 1
            
            if state.get('depth_level', 0) <= 1:
                state['depth_level'] = 1
            
        except Exception as e:
            print(f"Question generation error: {e}")
            state['current_question'] = f"Tell me about your experience with {current_topic}."
        
        return state
    
    def _validate_question(self, state: InterviewState) -> InterviewState:
        """Validate generated question against memory"""
        current_question = state.get('current_question', '')
        current_topic = state.get('current_topic', 'general')
        
        # Validate using memory manager (returns 3 values: is_valid, reason, details)
        is_valid, reason, validation_details = self.question_validator.validate_question(
            current_question,
            current_topic,
            allow_follow_ups=True
        )
        
        # Track validation status
        state['question_is_valid'] = is_valid
        state['validation_reason'] = reason
        state['validation_details'] = validation_details
        
        if not is_valid:
            print(f"⚠️  Question rejected: {reason}")
            state['question_validation_attempts'] = state.get('question_validation_attempts', 0) + 1
        else:
            # Valid question - add to memory and tracking
            print(f"✓ Question validated: {current_question[:50]}...")
            
            # Add to memory manager (but wait for answer before recording exchange)
            state['questions_asked'].append({
                'topic': current_topic,
                'question': current_question,
                'depth': state.get('depth_level', 1)
            })
            
            state['messages'].append(AIMessage(content=current_question))
            state['question_validation_attempts'] = 0
        
        return state
    
    def _route_validation(self, state: InterviewState) -> str:
        """Route based on validation result"""
        if state.get('question_is_valid', False):
            return "valid"
        
        # If too many attempts, force accept to avoid infinite loop
        if state.get('question_validation_attempts', 0) >= 3:
            print("⚠️  Max validation attempts reached, forcing acceptance")
            return "force_accept"
        
        return "regenerate"
    
    def _analyze_answer(self, state: InterviewState) -> InterviewState:
        """Analyze the candidate's answer with full memory context"""
        current_question = state.get('current_question', '')
        current_answer = state.get('current_answer', '')
        resume_data = state['resume_data']
        current_topic = state.get('current_topic', 'general')
        
        if not current_answer:
            state['needs_follow_up'] = False
            state['should_change_topic'] = True
            return state
        
        # Add to memory manager NOW that we have the answer
        # Only add if we have a valid question (not None or empty)
        if current_question:
            self.memory_manager.add_exchange(
                current_question,
                current_answer,
                current_topic
            )
        else:
            print("⚠️  Warning: No current_question found in state, skipping memory add_exchange")
        
        # Get updated memory context
        memory_context = self.memory_manager.get_conversation_context(max_exchanges=3)
        
        # Get topic exhaustion status
        topic_depth = self.memory_manager.get_topic_depth(current_topic)
        topic_exhausted = self.memory_manager.is_topic_exhausted(current_topic, max_depth=3)
        current_depth = state.get('depth_level', 0)
        
        prompt = f"""You are analyzing a candidate's interview response in real-time.

{memory_context}

QUESTION ASKED: {current_question}

CANDIDATE'S ANSWER: {current_answer}

CANDIDATE BACKGROUND:
- Skills: {', '.join(resume_data.get('skills', [])[:5])}

TOPIC STATUS:
- Current topic: {current_topic}
- Depth on this topic: {current_depth}/3 (0=just started, 3=exhausted)
- Questions asked on topic: {topic_depth}
- Topic exhausted: {topic_exhausted}

Analyze this answer and autonomously decide:
1. Did they answer the question adequately?
2. Are there interesting points that need follow-up?
3. Should we dive deeper or move to a new topic?
4. Consider depth limits - if depth >= 3 or topic exhausted, should change topics

BE SMART: Don't force follow-ups if the topic is exhausted or depth is too high.

Return ONLY a JSON object:
{{
    "answer_quality": "excellent|good|adequate|poor",
    "needs_follow_up": true/false,
    "follow_up_reason": "why we need follow up (or why not)",
    "interesting_points": ["point1", "point2"],
    "should_change_topic": true/false,
    "quick_evaluation": "brief assessment"
}}
"""
        
        try:
            response = self.reasoning_llm.invoke([HumanMessage(content=prompt)])
            content = response.content
            
            if "```json" in content:
                json_start = content.find("```json") + 7
                json_end = content.find("```", json_start)
                content = content[json_start:json_end].strip()
            elif "```" in content:
                json_start = content.find("```") + 3
                json_end = content.find("```", json_start)
                content = content[json_start:json_end].strip()
            
            analysis = json.loads(content)
            
            # Trust the LLM's autonomous decision (it has context about depth and exhaustion)
            state['needs_follow_up'] = analysis.get('needs_follow_up', False)
            state['should_change_topic'] = analysis.get('should_change_topic', False)
            
            # Track answer quality for image generation decision
            quality = analysis.get('answer_quality', 'adequate')
            state['user_answer_quality_trend'].append(quality)
            
            state['partial_evaluations'].append({
                'question': current_question,
                'answer': current_answer,
                'quality': analysis.get('answer_quality', 'adequate'),
                'evaluation': analysis.get('quick_evaluation', '')
            })
            
            state['answers_received'].append({
                'question': current_question,
                'answer': current_answer,
                'analysis': analysis
            })
            
            state['messages'].append(HumanMessage(content=current_answer))
            
        except Exception as e:
            print(f"Answer analysis error: {e}")
            state['needs_follow_up'] = len(current_answer) > 100 and state['depth_level'] < 2
            state['should_change_topic'] = state['depth_level'] >= 2
        
        return state
    
    def _decide_next_action(self, state: InterviewState) -> InterviewState:
        """LLM-driven autonomous decision making for next interview action"""
        questions_count = state.get('questions_count', 0)
        target = state.get('total_questions_target') or self.target_questions or 8
        current_answer = state.get('current_answer', '')
        current_question = state.get('current_question', '')
        current_topic = state.get('current_topic', 'general')
        depth_level = state.get('depth_level', 0)
        intent = state.get('candidate_intent', {})
        
        # Hard stop: Check completion first
        if questions_count >= target:
            state['interview_complete'] = True
            state['next_action'] = 'end_interview'
            return state
        
        # Get conversation context
        recent_qa = []
        questions_asked = state.get('questions_asked', [])
        answers_received = state.get('answers_received', [])
        for i in range(max(0, len(questions_asked) - 3), len(questions_asked)):
            if i < len(questions_asked):
                q = questions_asked[i]
                a = answers_received[i] if i < len(answers_received) else "No answer yet"
                a_str = str(a) if a else "No answer yet"
                recent_qa.append(f"Q: {q}\nA: {a_str[:200]}")
        
        context = "\n\n".join(recent_qa) if recent_qa else "No previous exchanges"
        
        # Ask LLM to autonomously decide next action
        prompt = f"""You are conducting an interview. Based on the current situation, decide what to do next.

INTERVIEW STATUS:
- Questions asked: {questions_count}/{target}
- Current topic: {current_topic}
- Topic depth: {depth_level} (0=new topic, 3=exhausted)

RECENT CONVERSATION:
{context}

LATEST EXCHANGE:
Interviewer: {current_question}
Candidate: {current_answer}

CANDIDATE INTENT ANALYSIS:
- Wants to skip: {intent.get('wants_to_skip', False)}
- Needs clarification: {intent.get('needs_clarification', False)}
- Low engagement: {intent.get('low_engagement', False)}
- Seems confused: {intent.get('seems_confused', False)}
- Off topic: {intent.get('off_topic', False)}

AVAILABLE ACTIONS:
1. clarification - Rephrase the same question in simpler terms (when candidate is confused/requests it)
2. encouragement - Gently prompt for more detail (when answer is too brief/vague)
3. follow_up - Dig deeper into their answer (when answer is good but needs exploration)
4. next_question - Move to new question on same topic (when topic not exhausted, depth < 3)
5. change_topic - Switch to completely new topic (when depth >= 3 or topic exhausted)
6. skip_acknowledged - Honor skip request and move on (when candidate explicitly wants to skip)

DECISION CRITERIA:
- If candidate explicitly requests clarification/rephrasing → clarification
- If candidate says "skip", "next question", "I don't know" → skip_acknowledged
- If answer is <30 chars or just "yes/no/thank you" → encouragement
- If answer is substantial (>100 chars) and interesting → follow_up (if depth < 3)
- If depth >= 3 on this topic → change_topic
- If answer is adequate but not deep → next_question

Think like a real interviewer: be adaptive, respectful, and flow naturally.

Return ONLY a JSON object:
{{
    "action": "clarification|encouragement|follow_up|next_question|change_topic|skip_acknowledged",
    "reasoning": "brief explanation of why",
    "should_change_topic": true/false
}}"""
        
        try:
            response = self.reasoning_llm.invoke([HumanMessage(content=prompt)])
            content = response.content.strip()
            
            # Parse JSON
            if "```json" in content:
                json_start = content.find("```json") + 7
                json_end = content.find("```", json_start)
                content = content[json_start:json_end].strip()
            elif "```" in content:
                json_start = content.find("```") + 3
                json_end = content.find("```", json_start)
                content = content[json_start:json_end].strip()
            
            decision = json.loads(content)
            action = decision.get('action', 'next_question')
            reasoning = decision.get('reasoning', '')
            
            logger.info(f"🤖 LLM Decision: {action} - {reasoning}")
            
            # Map LLM decision to internal action
            if action == 'skip_acknowledged':
                state['next_action'] = 'next_question'
                state['should_change_topic'] = True
            elif action == 'change_topic':
                state['next_action'] = 'next_question'
                state['should_change_topic'] = True
            else:
                state['next_action'] = action
                state['should_change_topic'] = decision.get('should_change_topic', False)
            
            state['interview_complete'] = False
            state['decision_reasoning'] = reasoning
            
        except Exception as e:
            logger.error(f"LLM decision failed: {e}, using fallback logic")
            # Fallback to simple heuristic
            if questions_count >= target:
                state['next_action'] = 'end_interview'
                state['interview_complete'] = True
            elif len(current_answer) < 30:
                state['next_action'] = 'encouragement'
            elif depth_level >= 3:
                state['next_action'] = 'next_question'
                state['should_change_topic'] = True
            else:
                state['next_action'] = 'next_question'
            
            state['interview_complete'] = False
        
        return state
    
    def _route_decision(self, state: InterviewState) -> str:
        """Route to next node based on decision"""
        next_action = state.get('next_action', 'next_question')
        
        if state.get('interview_complete', False):
            return "complete"
        elif next_action == 'clarification':
            # Clarification doesn't increment depth or change topic
            return "clarification"
        elif next_action == 'encouragement':
            # Encouragement re-asks or prompts without changing state
            return "encouragement"
        elif state.get('needs_follow_up', False) and next_action == 'follow_up':
            return "follow_up"
        elif state.get('should_ask_image_question', False):
            return "image_question"
        else:
            if state.get('should_change_topic', False):
                topics_remaining = state.get('topics_remaining', [])
                topics_covered = state.get('topics_covered', [])
                
                if topics_remaining:
                    current_topic = topics_remaining.pop(0)
                    topics_covered.append(current_topic)
                    state['topics_remaining'] = topics_remaining
                    state['topics_covered'] = topics_covered
                    state['depth_level'] = 0
            
            return "new_question"
    
    def _generate_follow_up(self, state: InterviewState) -> InterviewState:
        """Generate a follow-up question with memory awareness"""
        current_answer = state.get('current_answer', '')
        current_question = state.get('current_question', '')
        current_topic = state.get('current_topic', 'general')
        interview_type = state.get('interview_type', 'technical')
        resume_data = state['resume_data']
        
        # Get questions already asked on this topic
        topic_questions = self.memory_manager.get_topic_questions(current_topic)
        avoided_prompt = self.memory_manager.get_avoided_questions_prompt()
        
        # Get relevant projects
        projects = resume_data.get('projects', [])
        project_context = "\n".join([f"- {p.get('title', '')}: {p.get('description', '')[:80]}..." for p in projects[:2]]) if projects else "No projects"
        
        # Build interview type focus
        type_focus = "technical implementation and coding details" if interview_type == 'technical' else "leadership, management, and people skills"
        
        prompt = f"""You are conducting a {'TECHNICAL' if interview_type == 'technical' else 'MANAGERIAL'} interview. Generate a FOLLOW-UP question.
⚠️ Focus on: {type_focus}

CANDIDATE BACKGROUND:
- Skills: {', '.join(resume_data.get('skills', [])[:8])}
- Key Projects:
{project_context}

PREVIOUS QUESTION: {current_question}

CANDIDATE'S ANSWER: {current_answer}

QUESTIONS ALREADY ASKED ON THIS TOPIC:
{chr(10).join([f"- {q}" for q in topic_questions[-3:]])}

{avoided_prompt}

Generate a natural follow-up question that:
1. Digs deeper into their answer
2. Clarifies interesting points they mentioned
3. Is COMPLETELY DIFFERENT from previous questions
4. Explores technical depth or real-world application
5. Relates to their actual projects/experience if relevant
6. Sounds conversational and natural

CRITICAL: Do NOT simply rephrase the original question or previous questions.
Ask about something NEW they mentioned in their answer.

Return ONLY the follow-up question text, nothing else."""
        
        try:
            response = self.conversational_llm.invoke([HumanMessage(content=prompt)])
            follow_up = response.content.strip()
            
            if follow_up.startswith('"') and follow_up.endswith('"'):
                follow_up = follow_up[1:-1]
            
            state['current_question'] = follow_up
            state['depth_level'] = state.get('depth_level', 1) + 1
            
        except Exception as e:
            print(f"Follow-up generation error: {e}")
            state['current_question'] = "Can you elaborate on that with a specific example?"
        
        return state
    
    def _finalize_question_node(self, state: InterviewState) -> InterviewState:
        """Finalize question and prepare for sending to candidate"""
        question = state.get('current_question', '')
        
        # Store question in history
        if question and question not in state.get('questions_asked', []):
            state['questions_asked'].append(question)
            
            # Increment count
            state['questions_count'] = state.get('questions_count', 0) + 1
            self.questions_asked_count = state['questions_count']
            self.question_start_time = datetime.now()
        
        logger.info(f"✅ Question finalized: {question[:80]}...")
        
        return state
    
    def _generate_clarification_node(self, state: InterviewState) -> InterviewState:
        """Generate a clarified version of the last question"""
        current_question = state.get('current_question', '')
        resume_data = state['resume_data']
        
        prompt = f"""The candidate requested clarification on this question:
"{current_question}"

CANDIDATE BACKGROUND:
- Skills: {', '.join(resume_data.get('skills', [])[:10])}

Rephrase the question in a SIMPLER, CLEARER way:
1. Break down complex terms
2. Provide context or examples
3. Make it easier to understand
4. Keep it conversational and friendly
5. Maintain the same core intent

Return ONLY the rephrased question, nothing else."""
        
        try:
            response = self.conversational_llm.invoke([HumanMessage(content=prompt)])
            clarified = response.content.strip()
            
            if clarified.startswith('"') and clarified.endswith('"'):
                clarified = clarified[1:-1]
            
            state['current_question'] = clarified
            # Don't increment depth for clarification
            
            logger.info(f"🔄 Clarified question generated")
            
        except Exception as e:
            print(f"Clarification generation error: {e}")
            state['current_question'] = "Let me rephrase that - " + current_question
        
        return state
    
    def _generate_encouragement_node(self, state: InterviewState) -> InterviewState:
        """Generate encouragement for low engagement or very short answers"""
        current_question = state.get('current_question', '')
        current_answer = state.get('current_answer', '')
        
        prompt = f"""The candidate gave a very brief answer to this question:
QUESTION: {current_question}
ANSWER: {current_answer}

Generate a friendly, encouraging follow-up that:
1. Acknowledges their answer
2. Gently encourages them to elaborate
3. Provides specific prompts (e.g., "Could you walk me through...", "What was your approach to...")
4. Is warm and supportive, not pushy
5. Makes them feel comfortable sharing more

Return ONLY the encouragement message, nothing else."""
        
        try:
            response = self.conversational_llm.invoke([HumanMessage(content=prompt)])
            encouragement = response.content.strip()
            
            if encouragement.startswith('"') and encouragement.endswith('"'):
                encouragement = encouragement[1:-1]
            
            # Don't change the question, just add encouragement message
            state['encouragement_message'] = encouragement
            # Keep same question for retry
            # Don't increment depth
            
            logger.info(f"💬 Encouragement generated")
            
        except Exception as e:
            print(f"Encouragement generation error: {e}")
            state['encouragement_message'] = "That's a good start! Could you tell me a bit more about that? I'd love to hear more details."
        
        return state
    
    def _should_ask_image_question(self, state: InterviewState) -> bool:
        """
        Decide whether to ask an image-based question.
        Only for technical interviews, max 1-2 per interview.
        Based on answer quality trend (dynamic decision).
        """
        # Only for technical interviews
        if state.get('interview_type', 'technical') != 'technical':
            return False
        
        # Max 2 image questions per interview
        if state.get('image_questions_asked', 0) >= 2:
            return False
        
        # Need at least 3 answers to establish trend
        quality_trend = state.get('user_answer_quality_trend', [])
        if len(quality_trend) < 3:
            return False
        
        # Check if candidate is performing well (excellent/good majority)
        recent_quality = quality_trend[-3:]
        good_answers = sum(1 for q in recent_quality if q in ['excellent', 'good'])
        
        # Ask image question if candidate is doing well (2+ good answers in last 3)
        return good_answers >= 2
    
    def _generate_image_question(self, state: InterviewState) -> InterviewState:
        """
        Generate an ASCII diagram or text-based visualization question.
        POC implementation - uses structured text instead of actual images.
        """
        current_topic = state.get('current_topic', 'system design')
        resume_data = state['resume_data']
        
        # Select a diagram type based on topic
        diagram_prompts = {
            'system design': 'database schema or system architecture',
            'architecture': 'component interaction or data flow',
            'algorithms': 'algorithm flowchart or data structure',
            'networking': 'network topology or protocol flow',
            'cloud': 'cloud infrastructure or service architecture'
        }
        
        diagram_type = diagram_prompts.get(current_topic.lower(), 'technical diagram')
        
        prompt = f"""Generate a technical question that asks the candidate to describe or design a {diagram_type}.

CANDIDATE SKILLS: {', '.join(resume_data.get('skills', [])[:10])}
CURRENT TOPIC: {current_topic}

Create a question that:
1. Asks them to DESCRIBE or DRAW a technical diagram/architecture
2. Is specific to their background
3. Tests deeper technical understanding
4. Can be answered verbally (describe the diagram)

Return ONLY the question text. Example format:
"Can you describe the architecture of your [project name]? Walk me through the components and how they interact."
OR
"How would you design a database schema for [specific scenario]? Describe the tables and relationships."

Return ONLY the question, nothing else."""
        
        try:
            response = self.conversational_llm.invoke([HumanMessage(content=prompt)])
            image_question = response.content.strip()
            
            if image_question.startswith('"') and image_question.endswith('"'):
                image_question = image_question[1:-1]
            
            state['current_question'] = image_question
            state['image_questions_asked'] = state.get('image_questions_asked', 0) + 1
            state['questions_count'] = state.get('questions_count', 0) + 1
            
            print(f"🖼️  Generated image-based question (#{state['image_questions_asked']})")
            
        except Exception as e:
            print(f"Image question generation error: {e}")
            # Fallback to regular question
            state['current_question'] = f"Can you describe the architecture or design of your key project related to {current_topic}?"
        
        return state
    
    def _evaluate_response(self, state: InterviewState) -> InterviewState:
        """Final evaluation of entire interview"""
        state['interview_complete'] = True
        return state
    
    def _format_conversation(self, messages: List) -> str:
        """Format conversation history for context"""
        formatted = []
        for msg in messages:
            if isinstance(msg, AIMessage):
                formatted.append(f"Interviewer: {msg.content}")
            elif isinstance(msg, HumanMessage):
                formatted.append(f"Candidate: {msg.content}")
        return "\n".join(formatted[-6:])
    
    def initialize_interview(
        self, 
        resume_data: Dict[str, Any], 
        target_questions: int = 8, 
        duration_minutes: int = 20,
        job_description: str = "",
        interview_type: str = "technical"
    ) -> Dict[str, Any]:
        """Initialize a new interview session with JD and interview type support"""
        # Store JD and interview type
        self.job_description = job_description
        self.interview_type = interview_type
        
        # Clear memory for new interview and add JD context
        self.memory_manager.clear()
        if job_description:
            self.memory_manager.set_jd_context(job_description)
        
        # Initialize time tracking
        self.interview_start_time = datetime.now()
        self.interview_duration_minutes = duration_minutes
        self.target_questions = target_questions
        self.time_warning_given = False
        
        # Calculate time budget per question (reserve 3 min for wrap-up)
        available_time = (duration_minutes - 3) * 60  # in seconds
        self.time_per_question_target = available_time / target_questions
        
        logger.info(f"⏱️  Interview initialized: {duration_minutes} min, {target_questions} questions")
        logger.info(f"📋 Interview type: {interview_type}")
        logger.info(f"📄 JD provided: {'Yes' if job_description else 'No'}")
        logger.info(f"⏱️  Target time per question: {self.time_per_question_target:.1f} seconds")
        
        # Reset counters
        self.questions_asked_count = 0
        self.asking_final_question = False
        self.received_final_answer = False
        
        # Initialize current_state for backward compatibility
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
            'status': 'initialized'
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
            'question_validation_attempts': 0,
            'question_is_valid': True,
            'validation_reason': ''
        }
        
        return initial_state
    
    def get_next_question(self, state: InterviewState) -> tuple[str, InterviewState]:
        """Get the next question with validation loop"""
        # Ensure planning done once
        if not state.get('topics_remaining'):
            state = self._plan_interview(state)

        # If we have an answer from candidate, analyze and decide next
        if state.get('current_answer'):
            state = self._analyze_answer(state)
            state = self._decide_next_action(state)

            if state.get('interview_complete'):
                return '', state

            if state.get('needs_follow_up'):
                # Generate and validate follow-up
                max_attempts = 3
                for attempt in range(max_attempts):
                    state = self._generate_follow_up(state)
                    state = self._validate_question(state)
                    
                    if state.get('question_is_valid', False):
                        break
                    
                    if attempt == max_attempts - 1:
                        print(f"⚠️ Follow-up validation failed after {max_attempts} attempts, using last generated")
            else:
                # Generate and validate new question
                max_attempts = 3
                for attempt in range(max_attempts):
                    state = self._generate_question(state)
                    state = self._validate_question(state)
                    
                    if state.get('question_is_valid', False):
                        break
                    
                    if attempt == max_attempts - 1:
                        print(f"⚠️ Question validation failed after {max_attempts} attempts, using last generated")

            # Clear current answer for next turn
            state['current_answer'] = ''
            
            # Start timer for new question
            self.start_question_timer()
            
            return state.get('current_question', ''), state

        # No answer yet -> first question with validation
        max_attempts = 3
        for attempt in range(max_attempts):
            state = self._generate_question(state)
            state = self._validate_question(state)
            
            if state.get('question_is_valid', False):
                break
            
            if attempt == max_attempts - 1:
                print(f"⚠️ First question validation failed after {max_attempts} attempts, using last generated")
        
        # Start timer for first question
        self.start_question_timer()
        
        return state.get('current_question', ''), state
    
    def process_answer(self, state: InterviewState, answer: str) -> InterviewState:
        """Process candidate's answer and update state"""
        state['current_answer'] = answer
        return state
    
    def start_question_timer(self):
        """Start timer for current question"""
        self.question_start_time = datetime.now()
    
    def get_time_remaining(self) -> int:
        """Get remaining interview time in seconds"""
        if not self.interview_start_time:
            return self.interview_duration_minutes * 60
        
        elapsed = (datetime.now() - self.interview_start_time).total_seconds()
        total_time = self.interview_duration_minutes * 60
        remaining = max(0, total_time - elapsed)
        
        return int(remaining)
    
    def get_question_elapsed_time(self) -> int:
        """Get time since current question was asked"""
        if not self.question_start_time:
            return 0
        
        elapsed = (datetime.now() - self.question_start_time).total_seconds()
        return int(elapsed)
    
    def generate_first_question(self) -> str:
        """Generate the first question - backward compatibility method"""
        topic = self.current_state.get('current_topic', 'introduction')
        candidate_name = self.current_state['resume_data'].get('name', 'there')
        
        prompt = f"""You are an intelligent AI interviewer having a natural conversation with {candidate_name}.

This is the FIRST question of the interview. Make it warm, welcoming, and natural.

Topic: {topic}
Resume highlights: {self.current_state['resume_data'].get('skills', [])}

Generate a natural opening question that:
1. Welcomes the candidate warmly
2. Is conversational and friendly
3. Relates to their background
4. Encourages them to speak freely

Question:"""
        
        try:
            response = self.conversational_llm.invoke([HumanMessage(content=prompt)])
            question = response.content.strip()
            
            self.questions_asked_count += 1
            self.question_start_time = datetime.now()
            
            # Store in current_state
            self.current_state['questions_asked'].append(question)
            
            # Also add to memory manager
            self.memory_manager.questions_asked.append(question)
            
            return question
        except Exception as e:
            logger.error(f"Error generating first question: {e}")
            return f"Hello {candidate_name}, it's great to meet you! Let's start by talking about your experience with {topic}."
    
    def _generate_time_ending(self) -> str:
        """Politely end interview due to time"""
        candidate_name = self.current_state['resume_data'].get('name', 'there')
        
        return f"Thank you so much for your time today, {candidate_name}. We've reached the end of our scheduled interview time. I really enjoyed our conversation and learning about your experience. We'll be in touch soon with next steps. Have a great day!"
    
    def _generate_final_question(self) -> str:
        """Generate final question asking if candidate has questions"""
        candidate_name = self.current_state['resume_data'].get('name', 'there')
        
        return f"That wraps up all my questions, {candidate_name}. Thank you for sharing your experiences and insights with me today. I've learned a lot about your background and skills. Is there anything you'd like to ask me or add before we finish?"
    
    def _generate_completion_ending(self) -> str:
        """End interview after final question answered"""
        candidate_name = self.current_state['resume_data'].get('name', 'there')
        
        return f"Thank you so much, {candidate_name}! It was wonderful talking with you today. We'll review everything and get back to you soon with next steps. Have a great day!"
    
    def _generate_end_by_request(self) -> str:
        """End interview when candidate explicitly requests it"""
        candidate_name = self.current_state['resume_data'].get('name', 'there')
        
        return f"I understand, {candidate_name}. No problem at all. Thank you for your time today. We'll be in touch regarding next steps. Take care!"
    
    def process_answer_langgraph(self, answer: str) -> dict:
        """Process answer using LangGraph state machine workflow"""
        print("\n" + "="*80)
        print("🧪 LANGGRAPH WORKFLOW EXECUTION")
        print("="*80)
        
        # Initialize state if this is the first answer
        if not hasattr(self, '_langgraph_initialized'):
            print("🎯 Initializing LangGraph state...")
            self._initialize_langgraph_state()
            self._langgraph_initialized = True
        
        # Update state with current answer
        self.current_state['current_answer'] = answer
        self.current_state['answers_received'].append(answer)
        
        # Get current question and set it in state
        current_question = self.current_state['questions_asked'][-1] if self.current_state['questions_asked'] else ""
        self.current_state['current_question'] = current_question  # Set in state for graph nodes
        current_topic = self.current_state.get('current_topic', 'general')
        
        # Store in memory
        if current_question:  # Only add if we have a question
            self.memory_manager.add_exchange(
                question=current_question,
                answer=answer,
                topic=current_topic
            )
        
        # Analyze intent
        intent = self.memory_manager.analyze_candidate_intent(answer)
        self.current_state['candidate_intent'] = intent
        
        print(f"🧠 Detected intent: {intent}")
        
        # Check for interview end request
        if intent.get('end_requested', False):
            print("🛑 User requested interview end")
            ending = self._generate_end_by_request()
            return {
                'interview_complete': True,
                'ending_message': ending,
                'completion_reason': 'candidate_request',
                'next_action': 'end_by_request'
            }
        
        # Check time limit and question count
        should_end, reason = self.should_end_interview()
        if should_end and reason in ['time_limit_reached', 'overtime_limit_reached']:
            print(f"⏰ Time limit reached: {reason}")
            ending = self._generate_time_ending()
            return {
                'interview_complete': True,
                'ending_message': ending,
                'completion_reason': reason,
                'next_action': 'end_time'
            }
        
        # Run through LangGraph workflow - PROPER LANGGRAPH EXECUTION
        try:
            print("\n🔗 Executing LangGraph state machine workflow...")
            
            # Create config with thread_id for checkpointing/persistence
            config = {
                "configurable": {
                    "thread_id": f"interview_session_{id(self)}"
                }
            }
            
            # Use LangGraph's stream() for step-by-step execution with logging
            print("\n📊 LangGraph Execution Trace:")
            for step_output in self.graph.stream(self.current_state, config=config):
                # step_output is a dict with node_name: result_state
                for node_name, node_state in step_output.items():
                    print(f"   ✓ Node '{node_name}' executed")
                    if node_name == 'decide_next_action':
                        action = node_state.get('next_action', 'unknown')
                        reasoning = node_state.get('decision_reasoning', '')
                        print(f"      Action: {action}")
                        print(f"      Reasoning: {reasoning}")
                    
                    # Update our state continuously
                    self.current_state.update(node_state)
            
            next_action = self.current_state.get('next_action', 'next_question')
            print(f"\n✅ LangGraph workflow completed successfully")
            print(f"   Final action: {next_action}")
            
            # Check if interview is complete
            if next_action == 'end_interview' or self.questions_asked_count >= self.target_questions:
                print("✅ Interview complete - all questions asked")
                ending = self._generate_completion_ending()
                return {
                    'interview_complete': True,
                    'ending_message': ending,
                    'completion_reason': 'all_questions_asked',
                    'next_action': 'end_complete'
                }
            
            # Step 3: Generate appropriate response based on action
            print(f"\n✏️ Step 3: Generating {next_action}...")
            question = None
            question_type = 'normal'
            
            if next_action == 'clarification':
                print("   Generating clarification...")
                state_after_clarification = self._generate_clarification_node(self.current_state)
                self.current_state.update(state_after_clarification)
                question = self.current_state.get('current_question', '')
                question_type = 'clarification'
                # Don't increment question count for clarification
                
            elif next_action == 'encouragement':
                print("   Generating encouragement...")
                state_after_encouragement = self._generate_encouragement_node(self.current_state)
                self.current_state.update(state_after_encouragement)
                # Return encouragement message, keep same question
                encouragement = self.current_state.get('encouragement_message', '')
                question = self.current_state.get('current_question', '')
                return {
                    'interview_complete': False,
                    'question': question,
                    'question_type': 'encouragement',
                    'is_follow_up': False,
                    'is_clarification': False,
                    'encouragement_message': encouragement,
                    'topic': self.current_state.get('current_topic', 'general'),
                    'stats': self.get_memory_statistics()
                }
                
            elif next_action == 'follow_up':
                print("   Generating follow-up question...")
                state_after_followup = self._generate_follow_up(self.current_state)
                self.current_state.update(state_after_followup)
                question = self.current_state.get('current_question', '')
                question_type = 'follow_up'
                
            elif next_action == 'image_question':
                print("   Generating image-based question...")
                state_after_image = self._generate_image_question(self.current_state)
                self.current_state.update(state_after_image)
                question = self.current_state.get('current_question', '')
                question_type = 'image'
                self.current_state['image_questions_asked'] += 1
                
            else:  # next_question
                print("   Generating new question...")
                # Step 3a: Generate question
                state_after_gen = self._generate_question(self.current_state)
                self.current_state.update(state_after_gen)
                
                # Step 3b: Validate question (check for duplicates)
                print(f"\n✅ Step 4: Validating question...")
                state_after_validation = self._validate_question(self.current_state)
                self.current_state.update(state_after_validation)
                
                question = self.current_state.get('current_question', '')
                question_type = 'normal'
            
            # Update tracking
            if question:
                self.questions_asked_count += 1
                self.current_state['last_question'] = question
                self.current_state['questions_asked'].append(question)
                print(f"\n✅ Question {self.questions_asked_count}/{self.target_questions} generated successfully")
                print(f"   Type: {question_type}")
                print(f"   Preview: {question[:100]}...")
            
            print("="*80 + "\n")
            
            return {
                'interview_complete': False,
                'next_question': question,
                'question_type': question_type,
                'is_clarification': (question_type == 'clarification'),
                'next_action': next_action
            }
            
        except Exception as e:
            print(f"❌ Error in LangGraph workflow: {str(e)}")
            import traceback
            traceback.print_exc()
            
            # Fallback to simple question generation
            question = self._generate_fallback_question()
            return {
                'interview_complete': False,
                'next_question': question,
                'question_type': 'normal',
                'next_action': 'next_question'
            }
    
    def _initialize_langgraph_state(self):
        """Initialize state for LangGraph workflow"""
        if 'questions_asked' not in self.current_state:
            self.current_state['questions_asked'] = []
        if 'answers_received' not in self.current_state:
            self.current_state['answers_received'] = []
        if 'topics_covered' not in self.current_state:
            self.current_state['topics_covered'] = []
        if 'follow_up_questions' not in self.current_state:
            self.current_state['follow_up_questions'] = []
        if 'image_questions_asked' not in self.current_state:
            self.current_state['image_questions_asked'] = 0
        if 'user_answer_quality_trend' not in self.current_state:
            self.current_state['user_answer_quality_trend'] = []
        if 'validation_attempts' not in self.current_state:
            self.current_state['validation_attempts'] = 0
        if 'depth_level' not in self.current_state:
            self.current_state['depth_level'] = 0
        if 'should_change_topic' not in self.current_state:
            self.current_state['should_change_topic'] = False
        if 'needs_follow_up' not in self.current_state:
            self.current_state['needs_follow_up'] = False
        if 'partial_evaluations' not in self.current_state:
            self.current_state['partial_evaluations'] = []
        if 'messages' not in self.current_state:
            self.current_state['messages'] = []
        if 'topics_remaining' not in self.current_state:
            self.current_state['topics_remaining'] = []
        if 'questions_count' not in self.current_state:
            self.current_state['questions_count'] = 0
    
    def _generate_fallback_question(self) -> str:
        """Generate a simple fallback question if workflow fails"""
        return "Can you tell me more about your experience and approach to problem-solving?"
    
    def generate_engagement_prompt(self) -> str:
        """Generate 'are you there?' style prompt"""
        import random
        prompts = [
            "Are you still there? Take your time - just let me know when you're ready to continue.",
            "I'm here whenever you're ready to answer. No rush!",
            "Just checking in - are you thinking about your answer? That's perfectly fine!",
            "Take all the time you need. I'm listening whenever you're ready to share."
        ]
        
        return random.choice(prompts)
    
    def should_prompt_engagement(self) -> bool:
        """Check if candidate has been silent too long"""
        if not self.question_start_time:
            return False
        
        elapsed = self.get_question_elapsed_time()
        return elapsed > 20  # 20 seconds threshold
    
    def handle_interruption(self, interruption_text: str) -> str:
        """LLM-driven handling of candidate interruptions"""
        # Analyze interruption intent
        intent = self.memory_manager.analyze_candidate_intent(interruption_text)
        
        # Get current context
        current_question = self.current_state.get('questions_asked', [''])[-1] if self.current_state.get('questions_asked') else ''
        
        # Ask LLM how to respond naturally to the interruption
        prompt = f"""You are conducting an interview and the candidate just interrupted with:
"{interruption_text}"

CONTEXT:
- Current question: {current_question}
- Intent detected: {intent}

Generate a natural, empathetic response that:
1. Acknowledges their interruption respectfully
2. Addresses their need (clarification, skip, confusion, etc.)
3. Keeps the conversation flowing smoothly
4. Sounds like a real human interviewer, not robotic

Examples:
- If they want clarification: "Of course! Let me break that down differently..."
- If they want to skip: "No problem at all! Let's move on to something else..."
- If confused: "I understand. Let me approach this from another angle..."

Generate ONLY your response (1-2 sentences), nothing else:"""
        
        try:
            response = self.conversational_llm.invoke([HumanMessage(content=prompt)])
            return response.content.strip().strip('"')
        except Exception as e:
            logger.error(f"LLM interruption handling failed: {e}")
            # Simple fallback
            return "I understand. Let me adjust my approach to better address your needs."
    
    def get_conversation_statistics(self) -> Dict[str, Any]:
        """Get current conversation statistics - backward compatibility"""
        stats = self.get_memory_statistics()
        
        # Add additional stats for backward compatibility
        stats.update({
            'time_elapsed': int((datetime.now() - self.interview_start_time).total_seconds()) if self.interview_start_time else 0,
            'questions_count': self.questions_asked_count,
            'answers_count': len(self.current_state.get('answers_received', []))
        })
        
        return stats
    
    def should_end_interview(self) -> Tuple[bool, str]:
        """Check if interview should end - supports overtime mode"""
        remaining = self.get_time_remaining()
        
        # Overtime mode: Allow interview to continue if questions remain
        # Only enforce hard stop after 5 minutes overtime
        if remaining == 0:
            elapsed = (datetime.now() - self.interview_start_time).total_seconds()
            total_time = self.interview_duration_minutes * 60
            overtime = elapsed - total_time
            
            # Hard stop after 5 minutes overtime
            if overtime > 300:
                logger.info(f"⏱️  Hard stop - 5 minutes overtime exceeded")
                return True, "overtime_limit_reached"
            
            # In overtime but questions remain
            questions_asked = len(self.memory_manager.questions_asked)
            if questions_asked < self.target_questions:
                logger.info(f"⏱️  Overtime mode - {self.target_questions - questions_asked} questions remaining")
                return False, "overtime_mode"
        
        # Regular time warning (5 minutes remaining)
        if remaining <= 300 and remaining > 30 and not self.time_warning_given:
            self.time_warning_given = True
            logger.info(f"⏱️  Time warning - {remaining // 60} minutes remaining")
            return False, "time_warning"
        
        # Time limit reached (30 second buffer)
        if remaining <= 30:
            questions_asked = len(self.memory_manager.questions_asked)
            if questions_asked < self.target_questions:
                logger.info(f"⏱️  Entering overtime mode to complete interview")
                return False, "entering_overtime"
            return True, "time_limit_reached"
        
        # All questions asked - ask final question first
        if len(self.memory_manager.questions_asked) >= self.target_questions:
            if not self.asking_final_question:
                # Signal to ask the final question
                return False, "ask_final_question"
            elif self.received_final_answer:
                # Final answer received, now end
                return True, "all_questions_asked"
            else:
                # Still waiting for final answer
                return False, "waiting_final_answer"
        
        return False, ""
    
    def get_memory_statistics(self) -> Dict[str, Any]:
        """Get statistics about current memory state"""
        return {
            'total_questions_asked': len(self.memory_manager.questions_asked),
            'topics_discussed': list(self.memory_manager.topics_discussed.keys()),
            'topic_depths': self.memory_manager.topic_depth.copy(),
            'conversation_length': len(self.memory_manager.conversation_memory.chat_memory.messages),
            'time_remaining': self.get_time_remaining(),
            'interview_duration': self.interview_duration_minutes,
            'time_per_question_target': self.time_per_question_target
        }


