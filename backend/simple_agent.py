"""
Simple Autonomous Interview Agent
~150 lines, does everything you need, LLM makes all decisions
"""

import os
import json
import time
from typing import List, Dict, Optional
from langchain_groq import ChatGroq
from langchain.schema import HumanMessage

# Import Gemini-based evaluator for comprehensive evaluation
try:
    from evaluator import ComprehensiveEvaluator
    GEMINI_EVALUATOR_AVAILABLE = True
except ImportError:
    GEMINI_EVALUATOR_AVAILABLE = False

# Import analytics module for visualization and metrics
try:
    from interview_analytics import InterviewAnalytics
    ANALYTICS_AVAILABLE = True
except ImportError:
    ANALYTICS_AVAILABLE = False

class SimpleInterviewAgent:
    """Dead simple interview agent - LLM does everything"""
    
    # Seniority-based distribution: Where to source questions from
    SENIORITY_DISTRIBUTION = {
        "intern":    {"experience": 20, "projects": 50, "skills": 30},
        "junior":    {"experience": 40, "projects": 35, "skills": 25},
        "mid":       {"experience": 60, "projects": 25, "skills": 15},
        "senior":    {"experience": 70, "projects": 20, "skills": 10},
        "lead":      {"experience": 80, "projects": 15, "skills": 5},
        "architect": {"experience": 80, "projects": 15, "skills": 5}
    }
    
    # Difficulty guidance by seniority
    DIFFICULTY_MAP = {
        "intern":    "Fundamentals + reasoning. Ask about learning, basics, simple applications. Be encouraging.",
        "junior":    "Application + debugging. Focus on practical usage and problem-solving.",
        "mid":       "Design + trade-offs. Explore architectural decisions and alternatives.",
        "senior":    "Architecture + impact. Deep dive into complex systems and measurable outcomes.",
        "lead":      "Strategy + org-level decisions. Focus on strategic choices, team impact, and vision.",
        "architect": "System design mastery + technology strategy. Highest technical bar."
    }
    
    def __init__(
        self, 
        groq_api_key: str,
        interview_mode: str = "technical",  # technical or managerial
        seniority_level: str = "mid"  # intern, junior, mid, senior, lead, architect
    ):
        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",  # Faster, uses fewer tokens
            groq_api_key=groq_api_key,
            temperature=0.3
        )
        self.interview_mode = interview_mode
        self.seniority_level = seniority_level.lower()
        self.conversation: List[Dict] = []
        self.full_conversation_history: List[Dict] = []  # NEW: Keep complete history for evaluation
        self.topics_covered: List[str] = []
        self.conversation_summary: str = ""  # Memory-efficient rolling summary
        self.question_sources: List[str] = []  # Track where questions came from (jd/resume)
        self.consecutive_followups: int = 0
        self.current_topic: Optional[str] = None  # Track current topic
        self.questions_on_current_topic: int = 0  # Track depth on current topic
        self.max_questions_per_topic: int = 3  # Max questions per topic before moving on
        
        # NEW: Response time and analytics tracking
        self.question_asked_timestamp: Optional[float] = None  # When question was asked
        self.analytics = InterviewAnalytics() if ANALYTICS_AVAILABLE else None
        self.question_difficulties: List[str] = []  # Track difficulty of each question
        self.answer_qualities: List[str] = []  # Track quality of each answer
        self.response_times: List[float] = []  # Response time per answer (seconds)
    
    def _add_to_conversation(self, entry: Dict):
        """Helper to add entry to both conversation and full history"""
        self.conversation.append(entry)
        self.full_conversation_history.append(entry)
    
    def mark_question_asked(self, question: str, topic: str, difficulty: str = "medium"):
        """Mark that a question was asked - starts response time clock"""
        self.question_asked_timestamp = time.time()
        
        # Add to analytics if available
        if self.analytics and ANALYTICS_AVAILABLE:
            self.analytics.add_question(question, topic, difficulty)
    
    def record_answer(self, answer: str, quality: str = "adequate"):
        """Record answer with response time and quality"""
        response_time = 0
        if self.question_asked_timestamp:
            response_time = time.time() - self.question_asked_timestamp
            self.response_times.append(response_time)
        
        self.answer_qualities.append(quality)
        
        # Add to analytics if available
        if self.analytics and ANALYTICS_AVAILABLE:
            self.analytics.add_answer(answer, quality, response_time)
        
        return response_time
        
    def start_interview(self, resume_data: Dict, job_description: str = "") -> Dict:
        """Start interview with STRICT mode enforcement and seniority-aware question sourcing"""
        
        # Initialize counters
        self.consecutive_followups = 0
        self.question_sources = []
        
        # Get distribution for this seniority level
        distribution = self.SENIORITY_DISTRIBUTION.get(self.seniority_level, self.SENIORITY_DISTRIBUTION["mid"])
        difficulty = self.DIFFICULTY_MAP.get(self.seniority_level, self.DIFFICULTY_MAP["mid"])
        
        # Build resume context
        resume_context = self._build_resume_context(resume_data)
        
        # JD vs Resume split logic
        if job_description:
            jd_split = """
JD vs RESUME SPLIT (MANDATORY):
- 60% questions from JD (required skills, competencies, responsibilities)
- 40% questions from Resume (experience, projects, skills)

For JD-based questions:
- If skill is in resume: Ask application-based questions ("How did you use X?")
- If skill is missing from resume: Ask foundational questions ("What's your experience with X?")"""
        else:
            jd_split = "No JD provided. Use 100% resume-based questions following distribution rules."
        
        # Mode-specific guidance - STRICT
        if self.interview_mode == "technical":
            mode_guidance = f"""TECHNICAL INTERVIEW - STRICT RULES:
✅ ALLOWED: Coding, algorithms, system design, debugging, architecture, tools, performance, scalability
❌ FORBIDDEN: Leadership style, team management, conflict resolution, behavioral questions

QUESTION SOURCING FOR {self.seniority_level.upper()} LEVEL:
- Experience-based: {distribution['experience']}% (ask about roles, companies, technical ownership)
- Project-based: {distribution['projects']}% (ask about implementations, architecture, challenges)
- Skills-based: {distribution['skills']}% (contextualize via projects/experience, never standalone)

DIFFICULTY: {difficulty}

GOOD TECHNICAL QUESTIONS:
- "Walk me through the architecture of [specific project from resume]"
- "In your role at [company], how did you implement [technology]?"
- "What technical challenges did you face with [skill] in [project]?"

BAD QUESTIONS (NEVER ASK):
- "Tell me about your leadership experience"
- "How do you handle team conflicts?"
- Generic "Tell me about yourself" """
        else:  # managerial
            # Special handling for intern/junior - they don't have leadership experience
            if self.seniority_level in ["intern", "junior"]:
                mode_guidance = f"""BEHAVIORAL INTERVIEW FOR {self.seniority_level.upper()} - ADJUSTED RULES:
✅ ALLOWED: Teamwork, collaboration, communication, learning attitude, problem-solving approach, initiative
❌ FORBIDDEN: Leadership of teams (they haven't led), stakeholder management, strategic decisions, coding questions

IMPORTANT: This is an INTERN/JUNIOR - they have LIMITED professional experience!
- Ask about GROUP PROJECTS, HACKATHONS, COLLEGE ACTIVITIES
- Ask about COLLABORATION, not leadership
- Ask about LEARNING and GROWTH, not managing others
- Ask about INITIATIVE and ENTHUSIASM

QUESTION SOURCING:
- Project-based: {distribution['projects']}% (ask about teamwork in projects, collaboration)
- Experience-based: {distribution['experience']}% (internships, part-time work, college activities)
- Skills-based: {distribution['skills']}% (communication, time management, learning)

DIFFICULTY: {difficulty}

GOOD QUESTIONS FOR INTERN/JUNIOR:
- "Tell me about a group project where you had to collaborate with others"
- "How do you handle disagreements with teammates?"
- "What did you learn from working on [project] with your team?"
- "How do you manage your time when working on multiple assignments?"
- "Tell me about a challenge you faced in [project] and how you overcame it"

BAD QUESTIONS (NEVER ASK INTERNS):
- "How do you manage a team?" (they haven't managed teams)
- "Tell me about stakeholder management" (they don't have stakeholders)
- "Describe your leadership style" (they're not leaders yet)
- "How do you handle performance reviews?" (they don't give reviews)
- Any coding or algorithm questions"""
            else:
                mode_guidance = f"""MANAGERIAL INTERVIEW - STRICT RULES:
✅ ALLOWED: Leadership, team management, conflict resolution, stakeholder communication, decision-making
❌ FORBIDDEN: Coding problems, algorithm implementation, system design details, technical debugging

QUESTION SOURCING FOR {self.seniority_level.upper()} LEVEL:
- Experience-based: {distribution['experience']}% (PRIMARY - ask about roles, team size, ownership, impact)
- Project-based: {distribution['projects']}% (ask about leadership in projects, team dynamics)
- Skills-based: {distribution['skills']}% (soft skills only - communication, mentoring)

DIFFICULTY: {difficulty}

GOOD MANAGERIAL QUESTIONS:
- "In your role at [company], tell me about a time you led a challenging initiative"
- "How did you handle team dynamics during [project]?"
- "Describe a difficult decision you made as [role] and its impact"

BAD QUESTIONS (NEVER ASK):
- "Implement a function..."
- "Design a system..."
- "What's the time complexity?" """
        
        prompt = f"""You are conducting a {self.interview_mode.upper()} interview for a {self.seniority_level.upper()} level position.

{mode_guidance}

{jd_split}

CANDIDATE RESUME:
{resume_context}

JOB DESCRIPTION:
{job_description if job_description else "No specific JD provided"}

Generate your FIRST question. It MUST:
1. Be a {self.interview_mode.upper()} question - no exceptions
2. Reference SPECIFIC content from resume (name the project, company, or skill)
3. Match {self.seniority_level.upper()} difficulty level
4. Start with a friendly greeting

Return ONLY JSON:
{{
    "question": "Hi! [greeting] + [your specific {self.interview_mode} question referencing resume]",
    "topic": "specific topic (e.g., 'YOLO project', 'Python at TechCorp')",
    "source": "experience|project|skill|jd",
    "reasoning": "why you're asking this"
}}"""

        response = self.llm.invoke([HumanMessage(content=prompt)])
        result = self._parse_json(response.content)
        
        question = result.get('question', f'Tell me about your most recent {"technical project" if self.interview_mode == "technical" else "leadership experience"}.')
        topic = result.get('topic', 'general')
        source = result.get('source', 'resume')
        difficulty = self._estimate_difficulty()  # Estimate difficulty for first question
        
        self.topics_covered.append(topic)
        self.question_sources.append(source)
        self.question_difficulties.append(difficulty)
        
        # Mark question asked for response time tracking
        self.mark_question_asked(question, topic, difficulty)
        
        entry = {
            'type': 'question',
            'content': question,
            'topic': topic,
            'source': source,
            'difficulty': difficulty,
            'timestamp': time.time()
        }
        self._add_to_conversation(entry)
        
        return {
            'question': question,
            'topic': topic,
            'source': source,
            'reasoning': result.get('reasoning', ''),
            'difficulty': difficulty
        }
    
    def _build_resume_context(self, resume_data: Dict) -> str:
        """Build structured resume context for LLM"""
        parts = []
        
        # Name
        if resume_data.get('name'):
            parts.append(f"Candidate: {resume_data['name']}")
        
        # Skills
        skills = resume_data.get('skills', [])
        if skills:
            parts.append(f"Skills: {', '.join(skills[:20])}")
        
        # Experience
        experience = resume_data.get('experience', [])
        if experience:
            exp_lines = []
            for exp in experience[:5]:
                if isinstance(exp, dict):
                    role = exp.get('role', 'Role')
                    company = exp.get('company', '')
                    desc = exp.get('description', '')[:150]
                    exp_lines.append(f"  - {role} at {company}: {desc}")
                else:
                    exp_lines.append(f"  - {exp}")
            parts.append("Experience:\n" + "\n".join(exp_lines))
        
        # Projects
        projects = resume_data.get('projects', [])
        if projects:
            proj_lines = []
            for proj in projects[:5]:
                if isinstance(proj, dict):
                    title = proj.get('title', proj.get('name', 'Project'))
                    desc = proj.get('description', '')[:150]
                    proj_lines.append(f"  - {title}: {desc}")
                else:
                    proj_lines.append(f"  - {proj}")
            parts.append("Projects:\n" + "\n".join(proj_lines))
        
        return "\n\n".join(parts)
    
    def handle_answer(self, answer: str, resume_data: Dict, job_description: str = "", time_limit_reached: bool = False) -> Dict:
        """Handle user's answer - LLM decides what to do next"""
        
        # Check if time limit reached after their answer
        if time_limit_reached:
            self._add_to_conversation({
                'type': 'answer',
                'content': answer
            })
            thank_you = self.generate_time_limit_message()
            self._add_to_conversation({
                'type': 'agent_response',
                'content': thank_you
            })
            return {
                'action': 'end',
                'response': thank_you,
                'topic': 'end',
                'should_end': True,
                'reasoning': 'Time limit reached',
                'questions_asked': len([c for c in self.conversation if c['type'] == 'question'])
            }
        
        # Check if user wants to end interview
        if self.check_end_interview_request(answer):
            # Check if this is a confirmation (yes/no)
            if 'yes' in answer.lower() and ('end' in answer.lower() or 'finish' in answer.lower()):
                # User confirmed - end interview
                thank_you = self.generate_thank_you_message()
                self._add_to_conversation({
                    'type': 'answer',
                    'content': answer
                })
                self._add_to_conversation({
                    'type': 'agent_response',
                    'content': thank_you
                })
                return {
                    'action': 'end',
                    'response': thank_you,
                    'topic': 'end',
                    'should_end': True,
                    'reasoning': 'User requested to end',
                    'questions_asked': len([c for c in self.conversation if c['type'] == 'question'])
                }
            else:
                # Ask for confirmation
                confirmation = self.generate_end_confirmation()
                self._add_to_conversation({
                    'type': 'answer',
                    'content': answer
                })
                self._add_to_conversation({
                    'type': 'agent_response',
                    'content': confirmation
                })
                return {
                    'action': 'confirm_end',
                    'response': confirmation,
                    'topic': 'confirmation',
                    'should_end': False,
                    'reasoning': 'Asking for end confirmation',
                    'questions_asked': len([c for c in self.conversation if c['type'] == 'question'])
                }
        
        # CRITICAL: Detect skip/move-on requests BEFORE LLM call
        skip_detected = self._detect_skip_request(answer)
        
        # Estimate answer quality based on length and keywords (before detailed analysis)
        answer_quality = self._estimate_answer_quality(answer)
        
        # Record answer with response time tracking
        response_time = self.record_answer(answer, answer_quality)
        
        # Add answer to conversation
        self._add_to_conversation({
            'type': 'answer',
            'content': answer,
            'quality': answer_quality,
            'response_time': response_time,
            'timestamp': time.time()
        })
        
        # Track consecutive follow-ups to prevent loops
        if not hasattr(self, 'consecutive_followups'):
            self.consecutive_followups = 0
        
        # Memory optimization: After 4 Q&A pairs, summarize and keep only recent context
        if len(self.conversation) > 8:
            self._optimize_memory()
        
        # Build conversation history (uses summary + recent context)
        conversation_text = self._format_conversation()
        
        # Get distribution and difficulty for this seniority
        distribution = self.SENIORITY_DISTRIBUTION.get(self.seniority_level, self.SENIORITY_DISTRIBUTION["mid"])
        difficulty = self.DIFFICULTY_MAP.get(self.seniority_level, self.DIFFICULTY_MAP["mid"])
        
        # Build resume context
        resume_context = self._build_resume_context(resume_data)
        
        # Calculate what sources we've used
        source_counts = {"experience": 0, "project": 0, "skill": 0, "jd": 0}
        for src in self.question_sources:
            if src in source_counts:
                source_counts[src] += 1
        
        # Determine what source to prioritize next
        total_q = len(self.question_sources) or 1
        exp_pct = (source_counts["experience"] / total_q) * 100
        proj_pct = (source_counts["project"] / total_q) * 100
        
        source_guidance = ""
        if exp_pct < distribution["experience"]:
            source_guidance = f"⚠️ PRIORITIZE EXPERIENCE-BASED QUESTION (currently {exp_pct:.0f}%, target {distribution['experience']}%)"
        elif proj_pct < distribution["projects"]:
            source_guidance = f"⚠️ PRIORITIZE PROJECT-BASED QUESTION (currently {proj_pct:.0f}%, target {distribution['projects']}%)"
        
        # Mode-specific question guidance - STRICT ENFORCEMENT
        if self.interview_mode == "technical":
            mode_guidance = f"""TECHNICAL MODE - STRICT RULES:
✅ ALLOWED: Coding, algorithms, system design, debugging, architecture, tools, performance, scalability
❌ FORBIDDEN: Leadership style, team management, conflict resolution, people skills, behavioral questions

QUESTION SOURCING FOR {self.seniority_level.upper()}:
- Experience: {distribution['experience']}% - Ask about technical work at specific companies/roles
- Projects: {distribution['projects']}% - Ask about implementations, architecture, challenges
- Skills: {distribution['skills']}% - Contextualize via projects, never standalone trivia

{source_guidance}

DIFFICULTY: {difficulty}"""
            mode_examples = """
GOOD TECHNICAL QUESTIONS (reference resume specifics):
- "In your [project], how did you handle [technical challenge]?"
- "At [company], what was your approach to [technical problem]?"
- "Walk me through the architecture of [specific project]"

BAD (DO NOT ASK):
- "Tell me about a time you led a team"
- "How do you handle conflicts?"
- Generic questions without resume reference"""
        else:  # managerial
            # Special handling for intern/junior - they don't have leadership experience
            if self.seniority_level in ["intern", "junior"]:
                mode_guidance = f"""BEHAVIORAL INTERVIEW FOR {self.seniority_level.upper()} - ADJUSTED RULES:
✅ ALLOWED: Teamwork, collaboration, communication, learning attitude, problem-solving, initiative
❌ FORBIDDEN: Leadership of teams, stakeholder management, strategic decisions, coding questions

CRITICAL: This is an {self.seniority_level.upper()} - they have LIMITED professional experience!
- Ask about GROUP PROJECTS, HACKATHONS, COLLEGE ACTIVITIES
- Ask about COLLABORATION and TEAMWORK, not leadership
- Ask about LEARNING and GROWTH, not managing others

{source_guidance}

DIFFICULTY: {difficulty}"""
                mode_examples = """
GOOD QUESTIONS FOR INTERN/JUNIOR:
- "Tell me about working with your team on [project]"
- "How did you handle a disagreement with a teammate?"
- "What did you learn from [project/experience]?"
- "How do you manage your time with multiple tasks?"

BAD (NEVER ASK INTERNS):
- "How do you manage a team?" (they don't manage)
- "Tell me about stakeholder management" (no stakeholders)
- "Describe your leadership style" (not leaders yet)
- Any coding or algorithm questions"""
            else:
                mode_guidance = f"""MANAGERIAL MODE - STRICT RULES:
✅ ALLOWED: Leadership, team management, conflict resolution, stakeholder communication, decision-making
❌ FORBIDDEN: Coding questions, algorithm implementation, system design details, technical debugging

QUESTION SOURCING FOR {self.seniority_level.upper()}:
- Experience: {distribution['experience']}% - PRIMARY source for leadership questions
- Projects: {distribution['projects']}% - Ask about team dynamics, ownership
- Skills: {distribution['skills']}% - Soft skills only (communication, mentoring)

{source_guidance}

DIFFICULTY: {difficulty}"""
                mode_examples = """
GOOD MANAGERIAL QUESTIONS (reference resume specifics):
- "In your role at [company], how did you handle team conflicts?"
- "During [project], how did you manage stakeholder expectations?"
- "As [role], describe a difficult decision you made"

BAD (DO NOT ASK):
- "Implement a function..."
- "Design a system..."
- Any coding or algorithm questions"""
        
        # Seniority-specific question depth
        seniority_depth = {
            "intern": "INTERN - Be very encouraging. Ask about learning, basics. Accept simple answers.",
            "junior": "JUNIOR - Be encouraging. Ask about fundamentals, willingness to learn. Accept basic answers.",
            "mid": "MID - Push for details. Ask about real experience, problem-solving process.",
            "senior": "SENIOR - Challenge deeply. Ask about architectural decisions, trade-offs, mentoring.",
            "lead": "LEAD - Probe leadership impact. Ask about team building, cross-team collaboration.",
            "architect": "ARCHITECT - Probe strategic thinking. System design at scale, technology strategy."
        }
        
        # Force new_question if skip detected or too many follow-ups
        force_new_question = skip_detected or self.consecutive_followups >= 2
        
        prompt = f"""You are conducting a {self.interview_mode.upper()} interview for a {self.seniority_level.upper()} level position.

{mode_guidance}
{mode_examples}

SENIORITY: {seniority_depth.get(self.seniority_level, seniority_depth["mid"])}

CANDIDATE RESUME:
{resume_context}

JOB DESCRIPTION:
{job_description if job_description else "No specific JD provided"}

CONVERSATION SO FAR:
{conversation_text}

TOPICS ALREADY COVERED: {', '.join(self.topics_covered)}

THEIR LATEST ANSWER: "{answer}"

{"⚠️ USER WANTS TO SKIP/MOVE ON - YOU MUST ask a NEW question on a DIFFERENT topic!" if force_new_question else ""}
{"⚠️ MAX FOLLOW-UPS REACHED - Move to a NEW topic now!" if self.consecutive_followups >= 2 else ""}

DECISION RULES (IN ORDER):
1. If user said "skip", "next", "move on", "I don't know", "pass", "no" → action: "new_question" (MANDATORY)
2. If you've done 2+ follow-ups on same topic → action: "new_question" (MANDATORY)
3. If user asked for clarification/rephrase → action: "rephrase" (STAY ON SAME TOPIC)
4. If answer was vague AND this is first follow-up → action: "follow_up" (DIG DEEPER ON SAME TOPIC)
5. If answer was good but could go deeper → action: "follow_up" (EXPLORE SAME TOPIC MORE)
6. If answer was complete AND you've asked 2-3 questions on this topic → action: "new_question" (MOVE TO NEW TOPIC)
7. If 5-8 questions asked with good coverage → action: "end"

IMPORTANT: Don't jump topics too quickly! Ask 2-3 questions per topic to get depth.

RESPONSE RULES:
- ALWAYS acknowledge their answer first ("Thanks for sharing that", "Good point", "I see")
- Be conversational and encouraging
- If they're struggling, offer a hint or simplify
- Questions MUST match {self.interview_mode.upper()} mode - NO EXCEPTIONS
- Questions MUST reference SPECIFIC items from resume (project names, company names, skills)
- NO generic questions like "Tell me about your experience"

Return ONLY JSON:
{{
    "action": "new_question|follow_up|rephrase|end",
    "response": "acknowledgment + your next question (referencing specific resume content)",
    "topic": "specific topic (e.g., 'YOLO project', 'MongoDB at TechCorp')",
    "source": "experience|project|skill|jd",
    "should_end": true/false,
    "reasoning": "why this action"
}}"""

        response = self.llm.invoke([HumanMessage(content=prompt)])
        result = self._parse_json(response.content)
        
        action = result.get('action', 'new_question')
        response_text = result.get('response', 'Thank you for sharing that.')
        should_end = result.get('should_end', False)
        topic = result.get('topic', 'general')
        source = result.get('source', 'resume')
        
        # OVERRIDE: Force new_question if skip detected or too many follow-ups
        if force_new_question and action == 'follow_up':
            action = 'new_question'
            # Generate a new topic question if LLM didn't
            if not topic or topic in self.topics_covered:
                topic, source = self._get_next_topic_with_source(resume_data)
            response_text = f"No problem, let's move on. {self._generate_topic_question(topic, resume_data)}"
        
        # Track follow-up count and topic depth
        if action == 'follow_up' or action == 'rephrase':
            self.consecutive_followups += 1
            self.questions_on_current_topic += 1
        elif action == 'new_question':
            # Check if this is a new topic or same topic
            if topic != self.current_topic:
                # New topic - reset counters
                self.current_topic = topic
                self.questions_on_current_topic = 1
                self.consecutive_followups = 0
            else:
                # Same topic - increment
                self.questions_on_current_topic += 1
        
        # ENFORCE: If we've asked max questions on this topic, force topic change
        if self.questions_on_current_topic >= self.max_questions_per_topic and action != 'end':
            if action == 'follow_up' or action == 'rephrase':
                # Override to new_question on different topic
                action = 'new_question'
                topic, source = self._get_next_topic_with_source(resume_data)
                response_text = f"Great! Let's explore something else. {self._generate_topic_question(topic, resume_data)}"
                self.current_topic = topic
                self.questions_on_current_topic = 1
                self.consecutive_followups = 0
        
        # Add response to conversation
        self._add_to_conversation({
            'type': 'agent_response',
            'content': response_text
        })
        
        # Track topic and source if new question
        if action == 'new_question':
            if topic and topic not in self.topics_covered:
                self.topics_covered.append(topic)
            self.question_sources.append(source)
        
        return {
            'action': action,
            'response': response_text,
            'topic': topic,
            'source': source,
            'should_end': should_end,
            'reasoning': result.get('reasoning', ''),
            'questions_asked': len([c for c in self.conversation if c['type'] == 'question'])
        }
    
    def _detect_skip_request(self, answer: str) -> bool:
        """Detect if user wants to skip/move on"""
        answer_lower = answer.lower().strip()
        skip_phrases = [
            "next question", "move on", "skip", "pass", "i don't know", "i dont know",
            "no idea", "not sure", "can't answer", "cant answer", "next topic",
            "different question", "another question", "move to", "let's move",
            "next please", "next pls", "idk", "dunno", "no clue",
            "rephrase", "clarify", "what do you mean", "don't understand",
            "nope", "nah"
        ]
        # Check for short negative answers
        if answer_lower in ["no", "nope", "nah", "no.", "nope.", "nah."]:
            return True
        return any(phrase in answer_lower for phrase in skip_phrases)
    
    def _get_next_topic(self, resume_data: Dict) -> str:
        """Get next topic from resume that hasn't been covered"""
        topic, _ = self._get_next_topic_with_source(resume_data)
        return topic
    
    def _get_next_topic_with_source(self, resume_data: Dict) -> tuple:
        """Get next topic from resume based on seniority distribution, returns (topic, source)"""
        distribution = self.SENIORITY_DISTRIBUTION.get(self.seniority_level, self.SENIORITY_DISTRIBUTION["mid"])
        
        # Calculate current source distribution
        source_counts = {"experience": 0, "project": 0, "skill": 0}
        for src in self.question_sources:
            if src in source_counts:
                source_counts[src] += 1
        
        total_q = len(self.question_sources) or 1
        
        # Determine which source needs more questions
        sources_to_try = []
        if (source_counts["experience"] / total_q) * 100 < distribution["experience"]:
            sources_to_try.append("experience")
        if (source_counts["project"] / total_q) * 100 < distribution["projects"]:
            sources_to_try.append("project")
        if (source_counts["skill"] / total_q) * 100 < distribution["skills"]:
            sources_to_try.append("skill")
        
        # Default order if all balanced
        if not sources_to_try:
            sources_to_try = ["experience", "project", "skill"]
        
        # Try each source in priority order
        for source in sources_to_try:
            if source == "experience":
                experience = resume_data.get('experience', [])
                for exp in experience:
                    if isinstance(exp, dict):
                        role = exp.get('role', '')
                        company = exp.get('company', '')
                        topic = f"{role} at {company}" if company else role
                    else:
                        topic = str(exp)
                    if topic and topic.lower() not in [t.lower() for t in self.topics_covered]:
                        return topic, "experience"
            
            elif source == "project":
                projects = resume_data.get('projects', [])
                for proj in projects:
                    if isinstance(proj, dict):
                        topic = proj.get('title', proj.get('name', ''))
                    else:
                        topic = str(proj)
                    if topic and topic.lower() not in [t.lower() for t in self.topics_covered]:
                        return topic, "project"
            
            elif source == "skill":
                skills = resume_data.get('skills', [])
                for skill in skills[:15]:
                    if skill.lower() not in [t.lower() for t in self.topics_covered]:
                        return skill, "skill"
        
        return "general experience", "experience"
    
    def _generate_topic_question(self, topic: str, resume_data: Dict) -> str:
        """Generate a simple question for a topic based on interview mode"""
        if self.interview_mode == "technical":
            return f"Can you tell me about your experience with {topic}? What technical challenges did you face?"
        else:  # managerial
            return f"Tell me about a time when you demonstrated leadership while working on {topic}. How did you handle the team dynamics?"
    
    def evaluate_interview(self, resume_data: Dict, job_description: str = "") -> Dict:
        """Final evaluation using Gemini-based comprehensive evaluator"""
        
        # Generate analytics report and visualizations
        analytics_report = {}
        visualizations = {}
        
        if self.analytics and ANALYTICS_AVAILABLE:
            try:
                analytics_report = self.analytics.generate_comprehensive_report()
                visualizations = analytics_report.get('visualizations', {})
            except Exception as e:
                print(f"Analytics generation error: {e}")
        
        # Try to use Gemini evaluator for better evaluation
        if GEMINI_EVALUATOR_AVAILABLE:
            try:
                evaluator = ComprehensiveEvaluator()
                
                # Extract questions and answers from FULL conversation history
                questions_asked = []
                answers_received = []
                
                # Use full_conversation_history instead of conversation
                for entry in self.full_conversation_history:
                    if entry['type'] == 'question':
                        questions_asked.append({
                            'question': entry['content'],
                            'topic': entry.get('topic', 'general'),
                            'depth': 1,
                            'difficulty': entry.get('difficulty', 'medium')
                        })
                    elif entry['type'] == 'answer':
                        answers_received.append({
                            'answer': entry['content']
                        })
                
                # Call comprehensive evaluator
                evaluation = evaluator.evaluate_full_interview(
                    resume_data=resume_data,
                    questions_asked=questions_asked,
                    answers_received=answers_received,
                    partial_evaluations=[],  # We don't have partial evals in simple agent
                    job_description=job_description,
                    interview_type=self.interview_mode
                )
                
                # Add seniority context to evaluation
                evaluation['seniority_level'] = self.seniority_level
                evaluation['interview_mode'] = self.interview_mode
                
                # Add analytics and visualizations
                evaluation['analytics'] = {
                    'pacing_metrics': analytics_report.get('pacing_metrics', {}),
                    'quality_trend': analytics_report.get('quality_trend', {}),
                    'topic_analysis': analytics_report.get('topic_analysis', {}),
                    'difficulty_curve': analytics_report.get('difficulty_curve', {}),
                    'depth_vs_breadth': analytics_report.get('depth_vs_breadth', {}),
                    'time_per_question': analytics_report.get('time_per_question', [])
                }
                
                evaluation['visualizations'] = {
                    'quality_trend_chart': visualizations.get('quality_trend'),
                    'topic_heatmap': visualizations.get('topic_heatmap'),
                    'difficulty_curve_chart': visualizations.get('difficulty_curve'),
                    'pacing_analysis_chart': visualizations.get('pacing_analysis')
                }
                
                return evaluation
                
            except Exception as e:
                print(f"Gemini evaluator failed, falling back to Groq: {e}")
        
        # Fallback to Groq-based evaluation
        evaluation = self._evaluate_with_groq(resume_data, job_description)
        
        # Add analytics to fallback evaluation
        evaluation['analytics'] = {
            'pacing_metrics': analytics_report.get('pacing_metrics', {}),
            'quality_trend': analytics_report.get('quality_trend', {}),
            'topic_analysis': analytics_report.get('topic_analysis', {}),
            'difficulty_curve': analytics_report.get('difficulty_curve', {}),
            'depth_vs_breadth': analytics_report.get('depth_vs_breadth', {}),
            'time_per_question': analytics_report.get('time_per_question', [])
        }
        
        evaluation['visualizations'] = {
            'quality_trend_chart': visualizations.get('quality_trend'),
            'topic_heatmap': visualizations.get('topic_heatmap'),
            'difficulty_curve_chart': visualizations.get('difficulty_curve'),
            'pacing_analysis_chart': visualizations.get('pacing_analysis')
        }
        
        return evaluation
    
    def _evaluate_with_groq(self, resume_data: Dict, job_description: str = "") -> Dict:
        """Fallback evaluation using Groq LLM"""
        conversation_text = self._format_conversation()
        
        # Mode-specific evaluation criteria
        evaluation_criteria = {
            "technical": {
                "primary": "Technical Competency",
                "focus": "Evaluate their technical depth, problem-solving approach, code quality thinking, and architectural understanding."
            },
            "managerial": {
                "primary": "Leadership Competency", 
                "focus": "Evaluate their leadership style, people management skills, strategic thinking, and organizational impact."
            }
        }
        
        # Seniority-specific expectations
        seniority_expectations = {
            "intern": "Evaluate learning potential, enthusiasm, basic understanding, and cultural fit. Be very encouraging - this is entry level.",
            "junior": "Evaluate foundational knowledge, learning potential, and cultural fit. Be encouraging about growth areas.",
            "mid": "Evaluate practical experience, independent problem-solving, and collaboration skills. Expect solid fundamentals.",
            "senior": "Evaluate deep expertise, mentoring capability, architectural thinking, and technical leadership. High bar for depth.",
            "lead": "Evaluate team leadership, cross-functional collaboration, strategic planning, and delivery track record. Expect proven leadership.",
            "architect": "Evaluate system design mastery, technology strategy, organizational influence, and long-term vision. Highest technical bar."
        }
        
        criteria = evaluation_criteria[self.interview_mode]
        seniority_exp = seniority_expectations.get(self.seniority_level, seniority_expectations["mid"])
        
        prompt = f"""You are evaluating a {self.interview_mode.upper()} interview for a {self.seniority_level.upper()} level position.

RESUME DATA:
{json.dumps(resume_data, indent=2)}

JOB DESCRIPTION:
{job_description if job_description else "No specific JD provided"}

FULL INTERVIEW CONVERSATION:
{conversation_text}

INTERVIEW MODE: {self.interview_mode}
SENIORITY LEVEL: {self.seniority_level}

EVALUATION FOCUS: {criteria['focus']}
EXPECTATIONS: {seniority_exp}

EVALUATE THE CANDIDATE:

1. {criteria['primary']} (0-100): Core competency for this role type
2. Communication Skills (0-100): How clearly do they explain things?
3. Experience Alignment (0-100): How well does their experience match the role?
4. Critical Thinking (0-100): Do they show problem-solving ability?

5. Overall Score (0-100): Weighted average based on role importance

6. Summary: 2-3 sentences about their performance relative to {self.seniority_level} level expectations

7. Key Strengths: List 2-3 specific strengths demonstrated in the interview

8. Areas for Improvement: List 2-3 areas they could develop for {self.seniority_level} level

9. Recommendation: "Highly Recommended" / "Recommended" / "Not Recommended"

10. Recommendation Reasoning: Why this recommendation for a {self.seniority_level} {self.interview_mode} role?

Return ONLY JSON:
{{
    "scores": {{
        "technical_competency": 0-100,
        "communication_skills": 0-100,
        "experience_alignment": 0-100,
        "critical_thinking": 0-100,
        "overall_score": 0-100
    }},
    "grade": "A+|A|A-|B+|B|B-|C+|C|C-|D|F",
    "summary": "text",
    "strengths": ["strength1", "strength2", "strength3"],
    "improvements": ["area1", "area2", "area3"],
    "recommendation": "Highly Recommended|Recommended|Not Recommended",
    "recommendation_reasoning": "text"
}}"""

        response = self.llm.invoke([HumanMessage(content=prompt)])
        result = self._parse_json(response.content)
        
        return result
    
    def _optimize_memory(self):
        """Compress old conversation into summary to save tokens"""
        if len(self.conversation) <= 8:
            return
        
        # Keep only last 4 exchanges (8 items: 4 Q&A pairs)
        old_conversation = self.conversation[:-8]
        recent_conversation = self.conversation[-8:]
        
        # Summarize old conversation if not already done
        if old_conversation and not self.conversation_summary:
            old_text = []
            for entry in old_conversation:
                if entry['type'] == 'question':
                    old_text.append(f"Q: {entry['content']}")
                elif entry['type'] == 'answer':
                    old_text.append(f"A: {entry['content'][:100]}...")  # Truncate long answers
            
            self.conversation_summary = "EARLIER IN INTERVIEW:\n" + "\n".join(old_text[-6:])  # Keep last 3 Q&A from old
        
        # Replace conversation with recent only
        self.conversation = recent_conversation
    
    def _format_conversation(self) -> str:
        """Format conversation for LLM context (uses summary + recent)"""
        formatted = []
        
        # Add summary of old conversation if exists
        if self.conversation_summary:
            formatted.append(self.conversation_summary)
            formatted.append("\n--- RECENT CONVERSATION ---\n")
        
        # Add recent conversation
        for entry in self.conversation:
            if entry['type'] == 'question':
                formatted.append(f"INTERVIEWER: {entry['content']}")
            elif entry['type'] == 'answer':
                formatted.append(f"CANDIDATE: {entry['content']}")
            elif entry['type'] == 'agent_response':
                formatted.append(f"INTERVIEWER: {entry['content']}")
        
        return "\n\n".join(formatted)
    
    def _parse_json(self, content: str) -> Dict:
        """Parse JSON from LLM response"""
        try:
            # Try to find JSON in the response
            start = content.find('{')
            end = content.rfind('}') + 1
            if start >= 0 and end > start:
                json_str = content[start:end]
                return json.loads(json_str)
            return json.loads(content)
        except:
            # Fallback
            return {}
    
    def _estimate_difficulty(self) -> str:
        """Estimate difficulty level based on question number and seniority"""
        question_num = len(self.question_difficulties) + 1
        
        # Difficulty progression: start easy/medium, increase over time
        difficulty_progression = {
            "intern": ["easy", "easy", "medium", "medium", "medium"],
            "junior": ["medium", "medium", "medium", "hard", "hard"],
            "mid": ["medium", "hard", "hard", "hard", "expert"],
            "senior": ["hard", "hard", "expert", "expert", "expert"],
            "lead": ["hard", "expert", "expert", "expert", "expert"],
            "architect": ["expert", "expert", "expert", "expert", "expert"]
        }
        
        progression = difficulty_progression.get(self.seniority_level, ["medium", "medium", "hard", "hard", "expert"])
        
        if question_num <= len(progression):
            return progression[question_num - 1]
        return progression[-1]  # Use last difficulty for subsequent questions
    
    def _estimate_answer_quality(self, answer: str) -> str:
        """Estimate answer quality based on length, detail, and keywords"""
        if not answer or len(answer.strip()) == 0:
            return "poor"
        
        words = len(answer.split())
        sentences = len(answer.split('.'))
        
        # Quick heuristic: longer, detailed answers tend to be better
        # Poor: < 10 words or just "skip/next"
        # Adequate: 10-50 words
        # Good: 50-150 words  
        # Excellent: 150+ words with technical depth
        
        skip_keywords = ['skip', 'next', 'pass', 'move on', 'i don\'t know']
        if any(kw in answer.lower() for kw in skip_keywords):
            return "poor"
        
        if words < 10:
            return "adequate"
        elif words < 50:
            return "adequate"
        elif words < 150:
            return "good"
        else:
            # Check for technical depth indicators
            depth_keywords = ['because', 'approach', 'implement', 'design', 'architecture', 'challenge', 'solved', 'learned', 'improvement', 'optimization']
            if any(kw in answer.lower() for kw in depth_keywords):
                return "excellent"
            return "good"
    
    def get_conversation_history(self, full: bool = False) -> List[Dict]:
        """Get conversation history
        
        Args:
            full: If True, return full history including optimized content.
                 If False, return recent conversation only (used for context).
        """
        return self.full_conversation_history if full else self.conversation
    
    def get_topics_covered(self) -> List[str]:
        """Get all topics discussed"""
        return self.topics_covered
    
    def get_memory_stats(self) -> Dict:
        """Get memory optimization stats"""
        return {
            'recent_exchanges': len(self.conversation),
            'total_exchanges': len(self.full_conversation_history),
            'has_summary': bool(self.conversation_summary),
            'topics_covered': len(self.topics_covered),
            'mode': self.interview_mode,
            'seniority': self.seniority_level
        }
    
    def generate_inactivity_prompt(self, seconds_inactive: int) -> str:
        """Generate a prompt when user is inactive"""
        prompts = [
            "Are you still there? Take your time!",
            "Need any help with the question?",
            "Would you like me to rephrase the question?",
            "Should I clarify anything about this question?",
            "Are you thinking through your answer? No rush!",
            "Need a hint or would you like to move to another topic?"
        ]
        
        if seconds_inactive > 60:  # More than 1 minute
            return prompts[5]  # Offer to skip
        elif seconds_inactive > 40:
            return prompts[3]  # Offer clarification
        else:
            return prompts[0]  # Simple check-in
    
    def check_end_interview_request(self, answer: str) -> bool:
        """Check if user wants to end interview"""
        end_keywords = [
            "end interview", "end the interview", "stop interview",
            "finish interview", "quit", "exit", "i'm done", "im done",
            "that's all", "thats all", "no more questions",
            "end this interview", "please end", "stop this",
            "i want to end", "let's end", "lets end", "wrap up",
            "end now", "finish now", "done with interview"
        ]
        answer_lower = answer.lower().strip()
        return any(keyword in answer_lower for keyword in end_keywords)
    
    def generate_end_confirmation(self) -> str:
        """Ask user to confirm ending interview"""
        return "Are you sure you want to end the interview? We can continue if you'd like, or wrap up now. Just say 'yes, end it' to finish, or 'no, continue' to keep going."
    
    def generate_thank_you_message(self) -> str:
        """Generate thank you message at end"""
        return f"Thank you so much for your time today! It was great learning about your experience. We'll review your responses and get back to you soon. Have a wonderful day!"
    
    def generate_time_limit_message(self) -> str:
        """Generate message when time limit is reached"""
        return "Thank you for your detailed answer! We've reached our time limit for today. I appreciate you taking the time to speak with me. We'll be in touch soon with next steps. Have a great day!"


# Example usage
if __name__ == "__main__":
    # Initialize - SENIOR TECHNICAL interview
    agent = SimpleInterviewAgent(
        groq_api_key=os.getenv('GROQ_API_KEY'),
        interview_mode="technical",  # or "managerial"
        seniority_level="senior"  # junior, mid, senior, lead, architect
    )
    
    # Mock resume data
    resume_data = {
        "name": "John Doe",
        "email": "john@example.com",
        "skills": ["Python", "AWS", "Docker", "Machine Learning"],
        "experience": [
            {
                "role": "Software Engineer",
                "company": "Tech Corp",
                "description": "Built scalable APIs using Python and AWS"
            }
        ],
        "projects": [
            {
                "title": "ML Pipeline",
                "description": "Created automated ML pipeline using Docker and Kubernetes"
            }
        ]
    }
    
    job_description = "Looking for a Python developer with AWS experience"
    
    # Start interview
    print("=" * 60)
    print(f"INTERVIEW MODE: {agent.interview_mode.upper()}")
    print(f"SENIORITY LEVEL: {agent.seniority_level.upper()}")
    print("=" * 60)
    first_q = agent.start_interview(resume_data, job_description)
    print(f"INTERVIEWER: {first_q['question']}\n")
    
    # Simulate answers
    answers = [
        "I worked with Python for 3 years, building REST APIs and microservices.",
        "We used AWS Lambda and EC2 for our deployment infrastructure.",
        "The biggest challenge was handling scale - we had to optimize our database queries."
    ]
    
    for answer in answers:
        print(f"CANDIDATE: {answer}\n")
        
        result = agent.handle_answer(answer, resume_data, job_description)
        print(f"INTERVIEWER: {result['response']}\n")
        print(f"[Action: {result['action']}, Questions asked: {result['questions_asked']}]\n")
        
        if result['should_end']:
            break
        
        print("-" * 60 + "\n")
    
    # Evaluate
    print("=" * 60)
    print("INTERVIEW COMPLETE - GENERATING EVALUATION...\n")
    evaluation = agent.evaluate_interview(resume_data, job_description)
    
    print(f"Overall Score: {evaluation['scores']['overall_score']}/100 ({evaluation['grade']})")
    print(f"\nSummary: {evaluation['summary']}")
    print(f"\nStrengths:")
    for s in evaluation['strengths']:
        print(f"  - {s}")
    print(f"\nAreas for Improvement:")
    for i in evaluation['improvements']:
        print(f"  - {i}")
    print(f"\nRecommendation: {evaluation['recommendation']}")
    print(f"Reasoning: {evaluation['recommendation_reasoning']}")
