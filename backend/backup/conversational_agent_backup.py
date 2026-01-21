"""
Enhanced Conversational Interview Agent
Real-time context awareness, time monitoring, and intelligent interaction
"""

from typing import Dict, Any, Optional, Tuple, List
from datetime import datetime, timedelta
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import HumanMessage, AIMessage, SystemMessage
import os
import time
import random
from dotenv import load_dotenv
from conversational_memory import ConversationalMemoryManager

load_dotenv()


class ConversationalInterviewAgent:
    """
    Intelligent conversational agent with:
    - Real-time context awareness with memory summarization
    - Time monitoring per question and overall interview
    - Intent detection (clarification, skip, confusion)
    - Interrupt handling for natural conversation flow
    - Adaptive questioning based on time remaining
    """
    
    def __init__(self):
        # Dual LLM setup - Gemini for reasoning, Groq for conversation
        self.reasoning_llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash-exp",
            temperature=0.4,
            google_api_key=os.getenv('GEMINI_API_KEY')
        )
        
        self.conversational_llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.7,
            groq_api_key=os.getenv('GROQ_API_KEY')
        )
        
        # Memory manager with summarization
        self.memory = ConversationalMemoryManager(
            window_size=5,
            summarize_threshold=10
        )
        
        # Time tracking
        self.interview_start_time: Optional[datetime] = None
        self.interview_duration_minutes: int = 20
        self.question_start_time: Optional[datetime] = None
        self.silence_threshold_seconds: int = 20  # Ask "are you there?" after this
        self.time_warning_given: bool = False
        
        # State tracking
        self.current_state: Dict[str, Any] = {}
        self.topics_planned: List[str] = []
        self.current_topic_index: int = 0
        self.questions_asked_count: int = 0
        self.target_questions: int = 8
        
        # Adaptive timing
        self.time_per_question_target: float = 0  # Calculated dynamically
        self.questions_remaining: int = 0
    
    
    def initialize_interview(self, resume_data: Dict[str, Any], 
                           duration_minutes: int, 
                           target_questions: int) -> Dict[str, Any]:
        """
        Initialize the interview with time-aware planning
        """
        self.interview_start_time = datetime.now()
        self.interview_duration_minutes = duration_minutes
        self.target_questions = target_questions
        self.questions_remaining = target_questions
        
        # Calculate time budget per question (reserve 3 min for wrap-up)
        available_time = (duration_minutes - 3) * 60  # in seconds
        self.time_per_question_target = available_time / target_questions
        
        print(f"⏱️  Interview initialized: {duration_minutes} min, {target_questions} questions")
        print(f"⏱️  Target time per question: {self.time_per_question_target:.1f} seconds")
        
        # Plan topics based on resume
        self.topics_planned = self._plan_topics(resume_data)
        
        # Initialize state
        self.current_state = {
            'resume_data': resume_data,
            'topics_planned': self.topics_planned,
            'current_topic': self.topics_planned[0] if self.topics_planned else 'general',
            'interview_start_time': self.interview_start_time.isoformat(),
            'duration_minutes': duration_minutes,
            'target_questions': target_questions,
            'questions_asked': [],
            'answers_received': [],
            'status': 'initialized'
        }
        
        return self.current_state
    
    
    def _plan_topics(self, resume_data: Dict[str, Any]) -> List[str]:
        """Plan interview topics based on resume"""
        skills = resume_data.get('skills', [])
        experience = resume_data.get('experience', [])
        
        topics = ['introduction']
        
        # Add skill-based topics
        if skills:
            topics.extend(skills[:3])  # Top 3 skills
        
        # Add experience-based topics
        if experience:
            topics.append('professional_experience')
        
        # Add standard topics
        topics.extend(['problem_solving', 'teamwork', 'career_goals'])
        
        return topics[:self.target_questions]
    
    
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
    
    
    def should_prompt_engagement(self) -> bool:
        """Check if candidate has been silent too long"""
        if not self.question_start_time:
            return False
        
        elapsed = self.get_question_elapsed_time()
        return elapsed > self.silence_threshold_seconds
    
    
    def should_end_interview(self) -> Tuple[bool, str]:
        """
        Check if interview should end
        Returns (should_end, reason)
        """
        remaining = self.get_time_remaining()
        
        # Hard time limit reached (30 second buffer)
        if remaining <= 30:
            return True, "time_limit_reached"
        
        # Soft time warning (5 minutes remaining)
        if remaining <= 300 and not self.time_warning_given:
            self.time_warning_given = True
            return False, "time_warning"
        
        # All questions asked
        if self.questions_asked_count >= self.target_questions:
            return True, "all_questions_asked"
        
        return False, ""
    
    
    def generate_first_question(self) -> str:
        """Generate the first question"""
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
        
        response = self.conversational_llm.invoke([HumanMessage(content=prompt)])
        question = response.content.strip()
        
        self.questions_asked_count += 1
        self.questions_remaining -= 1
        self.question_start_time = datetime.now()
        
        # Store in state
        self.current_state['questions_asked'].append(question)
        
        return question
    
    
    def process_answer_with_intent(self, answer: str) -> Dict[str, Any]:
        """
        Process answer and detect candidate intent
        Returns analysis with recommended next action
        """
        # Calculate question response time
        question_time = self.get_question_elapsed_time()
        self.question_start_time = None
        
        # Analyze intent
        intent = self.memory.analyze_candidate_intent(answer)
        
        # Get current question
        current_question = self.current_state['questions_asked'][-1] if self.current_state['questions_asked'] else ""
        current_topic = self.current_state.get('current_topic', 'general')
        
        # Add to memory
        self.memory.add_exchange(
            question=current_question,
            answer=answer,
            topic=current_topic,
            metadata={
                'intent': intent,
                'time_taken': question_time,
                'timestamp': datetime.now().isoformat()
            }
        )
        
        # Store answer
        self.current_state['answers_received'].append(answer)
        
        # Determine next action based on intent
        next_action = self._determine_next_action(intent, answer)
        
        return {
            'intent': intent,
            'next_action': next_action,
            'question_time': question_time,
            'analysis': self._analyze_answer_quality(answer)
        }
    
    
    def _determine_next_action(self, intent: Dict[str, Any], answer: str) -> str:
        """
        Decide next action based on candidate intent:
        - clarify: Rephrase the question
        - skip: Move to next topic
        - follow_up: Ask deeper question
        - next_question: Move to next planned question
        - end: Politely end interview
        """
        # Check time first
        should_end, reason = self.should_end_interview()
        if should_end and reason == "time_limit_reached":
            return "end_time"
        
        if should_end and reason == "all_questions_asked":
            return "end_complete"
        
        if reason == "time_warning":
            return "time_warning"
        
        # Handle clarification request
        if intent['needs_clarification']:
            return "clarify"
        
        # Handle skip request
        if intent['wants_to_skip']:
            return "skip"
        
        # Handle low engagement or confusion
        if intent['low_engagement'] or intent['seems_confused']:
            return "encourage"
        
        # Check if follow-up is needed
        if intent['confidence_level'] == 'high' and len(answer.split()) > 20:
            return "follow_up"
        
        # Default: move to next question
        return "next_question"
    
    
    def _analyze_answer_quality(self, answer: str) -> Dict[str, Any]:
        """Quick analysis of answer quality"""
        word_count = len(answer.split())
        
        return {
            'word_count': word_count,
            'quality': 'detailed' if word_count > 30 else 'brief' if word_count > 10 else 'minimal',
            'engagement': 'high' if word_count > 30 else 'medium' if word_count > 10 else 'low'
        }
    
    
    def generate_next_response(self, action: str, previous_answer: str) -> str:
        """
        Generate next response based on action type
        Uses conversational context and memory
        """
        time_remaining = self.get_time_remaining()
        context = self.memory.get_contextual_memory()
        
        if action == "end_time":
            return self._generate_time_ending()
        
        if action == "end_complete":
            return self._generate_completion_ending()
        
        if action == "time_warning":
            return self._generate_time_warning()
        
        if action == "clarify":
            return self._generate_clarification()
        
        if action == "skip":
            return self._generate_skip_acknowledgment()
        
        if action == "encourage":
            return self._generate_encouragement()
        
        if action == "follow_up":
            return self._generate_follow_up(previous_answer, context)
        
        # Default: next question
        return self._generate_next_question(context, time_remaining)
    
    
    def _generate_clarification(self) -> str:
        """Rephrase the last question"""
        last_question = self.current_state['questions_asked'][-1]
        
        prompt = f"""The candidate requested clarification on this question:
"{last_question}"

Rephrase it in a simpler, clearer way that's easier to understand. Keep it conversational and friendly.

Rephrased question:"""
        
        response = self.conversational_llm.invoke([HumanMessage(content=prompt)])
        clarified = response.content.strip()
        
        # Update last question
        self.current_state['questions_asked'][-1] = clarified
        self.question_start_time = datetime.now()
        
        return clarified
    
    
    def _generate_skip_acknowledgment(self) -> str:
        """Acknowledge skip and move to next topic"""
        self.current_topic_index += 1
        
        if self.current_topic_index < len(self.topics_planned):
            next_topic = self.topics_planned[self.current_topic_index]
            self.current_state['current_topic'] = next_topic
            
            # Generate question on new topic
            return self._generate_next_question(
                self.memory.get_contextual_memory(),
                self.get_time_remaining()
            )
        else:
            # No more topics, end gracefully
            return self._generate_completion_ending()
    
    
    def _generate_encouragement(self) -> str:
        """Encourage candidate to elaborate"""
        prompts = [
            "I'd love to hear more about that. Could you elaborate a bit?",
            "That's interesting! Can you tell me more?",
            "Could you expand on that? I'm curious to learn more.",
            "That sounds great! What else can you share about this?",
            "Please feel free to provide more details if you'd like."
        ]
        
        encouragement = random.choice(prompts)
        
        self.question_start_time = datetime.now()
        return encouragement
    
    
    def _generate_follow_up(self, previous_answer: str, context: str) -> str:
        """Generate intelligent follow-up question"""
        current_topic = self.current_state.get('current_topic', 'general')
        
        prompt = f"""You are conducting a natural interview conversation.

CONVERSATION CONTEXT:
{context}

CANDIDATE'S LAST ANSWER:
"{previous_answer}"

CURRENT TOPIC: {current_topic}

Generate ONE intelligent follow-up question that:
1. Builds naturally on their last answer
2. Digs deeper into an interesting point they made
3. Feels conversational, not interrogative
4. Helps assess their expertise

Follow-up question:"""
        
        response = self.conversational_llm.invoke([HumanMessage(content=prompt)])
        follow_up = response.content.strip()
        
        self.questions_asked_count += 1
        self.questions_remaining -= 1
        self.question_start_time = datetime.now()
        self.current_state['questions_asked'].append(follow_up)
        
        return follow_up
    
    
    def _generate_next_question(self, context: str, time_remaining: int) -> str:
        """Generate next planned question with time awareness"""
        # Move to next topic if needed
        if self.current_topic_index < len(self.topics_planned) - 1:
            self.current_topic_index += 1
            current_topic = self.topics_planned[self.current_topic_index]
            self.current_state['current_topic'] = current_topic
        else:
            current_topic = self.current_state.get('current_topic', 'general')
        
        prompt = f"""You are conducting a natural interview conversation.

CONVERSATION CONTEXT:
{context}

CURRENT TOPIC: {current_topic}
QUESTIONS REMAINING: {self.questions_remaining}
TIME REMAINING: {time_remaining // 60} minutes

Generate ONE natural question about {current_topic} that:
1. Flows naturally from the previous conversation
2. Assesses the candidate's skills in this area
3. Is conversational and engaging
4. Can be answered in ~{int(self.time_per_question_target // 60)} minutes

Question:"""
        
        response = self.conversational_llm.invoke([HumanMessage(content=prompt)])
        question = response.content.strip()
        
        self.questions_asked_count += 1
        self.questions_remaining -= 1
        self.question_start_time = datetime.now()
        self.current_state['questions_asked'].append(question)
        
        return question
    
    
    def _generate_time_warning(self) -> str:
        """Generate time warning message"""
        remaining_minutes = self.get_time_remaining() // 60
        
        message = f"Just a quick note - we have about {remaining_minutes} minutes left in our interview. Let's continue with our next topic."
        
        # Generate next question immediately after warning
        next_q = self._generate_next_question(
            self.memory.get_contextual_memory(),
            self.get_time_remaining()
        )
        
        return f"{message} {next_q}"
    
    
    def _generate_time_ending(self) -> str:
        """Politely end interview due to time"""
        candidate_name = self.current_state['resume_data'].get('name', 'there')
        
        return f"Thank you so much for your time today, {candidate_name}. We've reached the end of our scheduled interview time. I really enjoyed our conversation and learning about your experience. We'll be in touch soon with next steps. Have a great day!"
    
    
    def _generate_completion_ending(self) -> str:
        """End interview after all questions"""
        candidate_name = self.current_state['resume_data'].get('name', 'there')
        
        return f"That wraps up all my questions, {candidate_name}. Thank you for sharing your experiences and insights with me today. I've learned a lot about your background and skills. Is there anything you'd like to ask me or add before we finish?"
    
    
    def generate_engagement_prompt(self) -> str:
        """Generate "are you there?" style prompt"""
        prompts = [
            "Are you still there? Take your time - just let me know when you're ready to continue.",
            "I'm here whenever you're ready to answer. No rush!",
            "Just checking in - are you thinking about your answer? That's perfectly fine!",
            "Take all the time you need. I'm listening whenever you're ready to share."
        ]
        
        return random.choice(prompts)
    
    
    def handle_interruption(self, interruption_text: str) -> str:
        """
        Handle when candidate interrupts the agent while speaking
        Analyze their interruption and respond appropriately
        """
        self.memory.record_interruption(interruption_text)
        
        # Analyze interruption intent
        intent = self.memory.analyze_candidate_intent(interruption_text)
        
        if intent['needs_clarification']:
            return "Oh, you'd like me to clarify? Of course! Let me rephrase that..."
        
        if intent['wants_to_skip']:
            return "No problem, we can move on to something else. Let me ask you about..."
        
        # Generic acknowledgment
        return "Yes, I'm listening. Please go ahead."
    
    
    def get_conversation_statistics(self) -> Dict[str, Any]:
        """Get current conversation statistics"""
        return {
            **self.memory.get_conversation_summary(),
            'time_elapsed': int((datetime.now() - self.interview_start_time).total_seconds()) if self.interview_start_time else 0,
            'time_remaining': self.get_time_remaining(),
            'questions_asked': self.questions_asked_count,
            'questions_remaining': self.questions_remaining,
            'current_topic': self.current_state.get('current_topic', 'N/A')
        }
