"""
Production-Grade Memory Management System for Interview Agent
- Advanced duplicate detection with semantic similarity
- Context-aware conversation tracking
- Topic exhaustion prevention
- Intelligent question validation
"""

from typing import List, Dict, Any, Optional, Tuple
from langchain.memory import ConversationBufferMemory, ConversationSummaryMemory
from langchain_core.messages import HumanMessage, AIMessage
import re
import logging
from difflib import SequenceMatcher
from collections import defaultdict
from datetime import datetime

logger = logging.getLogger(__name__)


class InterviewMemoryManager:
    """
    Production-grade interview memory manager with:
    - Semantic duplicate detection
    - Topic clustering and exhaustion tracking
    - Context-aware question generation support
    - Performance optimization for long conversations
    """
    
    def __init__(self, llm=None, max_history: int = 100):
        """
        Initialize memory manager
        
        Args:
            llm: Optional LLM for conversation summarization
            max_history: Maximum conversation history to keep (prevents memory bloat)
        """
        # Full conversation buffer with size limit
        self.conversation_memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="output"
        )
        
        self.max_history = max_history
        
        # Job description context (for JD-aware questioning)
        self.jd_context = ""
        self.jd_requirements = []
        
        # Question tracking with metadata
        self.questions_asked = []
        self.questions_normalized = []  # Normalized versions for comparison
        self.question_metadata = []  # Timestamps, topics, etc.
        
        # Topic tracking with depth
        self.topics_discussed = defaultdict(list)  # topic -> [questions]
        self.topic_depth = defaultdict(int)  # topic -> depth count
        self.topic_last_asked = {}  # topic -> timestamp
        
        # Answer quality tracking
        self.answer_lengths = []
        self.answer_timestamps = []
        
        # Summary memory (optional, for very long conversations)
        self.summary_memory = None
        if llm:
            self.summary_memory = ConversationSummaryMemory(
                llm=llm,
                memory_key="summary",
                return_messages=True
            )
        
        logger.info("✓ Interview memory manager initialized")
    
    def add_exchange(
        self, 
        question: str, 
        answer: str, 
        topic: str = "general",
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Add a Q&A exchange to memory with metadata
        
        Args:
            question: The question asked
            answer: The candidate's answer
            topic: Current topic being discussed
            metadata: Optional metadata (depth, follow_up, etc.)
        """
        timestamp = datetime.now()
        
        # Add to conversation memory
        self.conversation_memory.chat_memory.add_message(
            AIMessage(content=question)
        )
        self.conversation_memory.chat_memory.add_message(
            HumanMessage(content=answer)
        )
        
        # Trim memory if too long (keep recent context)
        messages = self.conversation_memory.chat_memory.messages
        if len(messages) > self.max_history * 2:  # 2 messages per exchange
            self.conversation_memory.chat_memory.messages = messages[-(self.max_history * 2):]
            logger.debug(f"Trimmed memory to last {self.max_history} exchanges")
        
        # Track question with metadata
        normalized_q = self._normalize_question(question)
        self.questions_asked.append(question)
        self.questions_normalized.append(normalized_q)
        self.question_metadata.append({
            'timestamp': timestamp,
            'topic': topic,
            'depth': metadata.get('depth', 1) if metadata else 1,
            'is_follow_up': metadata.get('is_follow_up', False) if metadata else False
        })
        
        # Track by topic (read-only tracking, planner controls depth)
        self.topics_discussed[topic].append(question)
        self.topic_last_asked[topic] = timestamp
        # NOTE: topic_depth is populated from planner state, not incremented here
        
        # Track answer quality
        self.answer_lengths.append(len(answer.split()))
        self.answer_timestamps.append(timestamp)
        
        # Add to summary memory if available
        if self.summary_memory:
            try:
                self.summary_memory.save_context(
                    {"input": question},
                    {"output": answer}
                )
            except Exception as e:
                logger.warning(f"Failed to save to summary memory: {e}")
        
        logger.debug(f"✓ Added exchange: topic={topic}, question_length={len(question)}")
    
    def is_duplicate_question(
        self,
        new_question: str,
        similarity_threshold: float = 0.70,
        check_last_n: int = 20
    ) -> Tuple[bool, Optional[str], float]:
        """
        Check if a question is too similar to previously asked questions
        Uses optimized comparison (only checks recent questions)
        
        Args:
            new_question: Question to check
            similarity_threshold: Similarity score threshold (0-1)
            check_last_n: Only check last N questions for performance
        
        Returns:
            (is_duplicate, similar_question, max_similarity)
        """
        if not self.questions_normalized:
            return False, None, 0.0
        
        normalized_new = self._normalize_question(new_question)
        max_similarity = 0.0
        most_similar_q = None
        
        # Only check recent questions for performance
        start_idx = max(0, len(self.questions_normalized) - check_last_n)
        
        for i in range(start_idx, len(self.questions_normalized)):
            existing_normalized = self.questions_normalized[i]
            similarity = self._calculate_similarity(normalized_new, existing_normalized)
            
            if similarity > max_similarity:
                max_similarity = similarity
                most_similar_q = self.questions_asked[i]
            
            if similarity >= similarity_threshold:
                logger.debug(f"Duplicate detected: {similarity:.2f} similarity")
                return True, self.questions_asked[i], similarity
        
        return False, most_similar_q, max_similarity
    
    def get_conversation_context(
        self,
        max_exchanges: int = 5,
        include_all_topics: bool = True,
        include_stats: bool = True
    ) -> str:
        """
        Get formatted conversation context for prompts
        
        Args:
            max_exchanges: Maximum number of recent exchanges to include
            include_all_topics: Whether to include topic summary
            include_stats: Whether to include conversation statistics
        
        Returns:
            Formatted context string optimized for LLM consumption
        """
        messages = self.conversation_memory.chat_memory.messages
        
        # Get recent exchanges
        recent_messages = messages[-(max_exchanges * 2):] if len(messages) > 0 else []
        
        context_parts = []
        
        # Add statistics
        if include_stats and self.questions_asked:
            avg_answer_len = sum(self.answer_lengths) / len(self.answer_lengths) if self.answer_lengths else 0
            context_parts.append("=== INTERVIEW STATISTICS ===")
            context_parts.append(f"Total Questions Asked: {len(self.questions_asked)}")
            context_parts.append(f"Topics Covered: {len(self.topics_discussed)}")
            context_parts.append(f"Average Answer Length: {avg_answer_len:.0f} words")
            context_parts.append("")
        
        # Add topic overview with depth info
        if include_all_topics and self.topics_discussed:
            context_parts.append("=== TOPICS COVERED (with depth) ===")
            for topic in sorted(self.topics_discussed.keys()):
                depth = self.topic_depth[topic]
                questions = self.topics_discussed[topic]
                # Show exhaustion indicator
                exhaustion = "⚠️ EXHAUSTED" if depth >= 3 else ""
                context_parts.append(
                    f"- {topic}: {len(questions)} question(s), depth={depth} {exhaustion}"
                )
            context_parts.append("")
        
        # Add recent conversation
        if recent_messages:
            context_parts.append("=== RECENT CONVERSATION ===")
            for i, msg in enumerate(recent_messages):
                if isinstance(msg, AIMessage):
                    context_parts.append(f"Interviewer: {msg.content}")
                elif isinstance(msg, HumanMessage):
                    # Truncate long answers for context
                    answer_preview = msg.content[:400] + "..." if len(msg.content) > 400 else msg.content
                    context_parts.append(f"Candidate: {answer_preview}")
            context_parts.append("")
        
        return "\n".join(context_parts)
    
    def get_topic_questions(self, topic: str) -> List[str]:
        """Get all questions asked about a specific topic"""
        return self.topics_discussed.get(topic, [])
    
    def get_topic_depth(self, topic: str) -> int:
        """Get how many questions have been asked about a topic (read-only, planner is authority)"""
        return self.topic_depth.get(topic, 0)
    
    def is_topic_exhausted(self, topic: str, max_depth: int = 3) -> bool:
        """Deprecated: Planner controls topic depth. This is for backward compatibility only."""
        # NOTE: This should not be used for decision making. Planner state is authority.
        return False  # Always return False, planner decides exhaustion
    
    def get_avoided_questions_prompt(self, max_recent: int = 10) -> str:
        """
        Generate a prompt section listing questions to avoid
        
        Args:
            max_recent: Number of recent questions to include
        
        Returns:
            Formatted prompt string
        """
        if not self.questions_asked:
            return ""
        
        # Get the actual number of questions to show (min of max_recent and available)
        num_to_show = min(max_recent, len(self.questions_asked))
        recent_questions = self.questions_asked[-num_to_show:]
        recent_metadata = self.question_metadata[-num_to_show:] if self.question_metadata else []
        
        prompt = "\n" + "=" * 60 + "\n"
        prompt += "⚠️ CRITICAL: ALREADY ASKED - DO NOT REPEAT\n"
        prompt += "=" * 60 + "\n"
        prompt += "The following questions (or very similar ones) have ALREADY been asked:\n\n"
        
        for i, q in enumerate(recent_questions, 1):
            # Get topic from metadata if available
            topic = recent_metadata[i-1]['topic'] if i <= len(recent_metadata) else 'unknown'
            prompt += f"{i}. [{topic}] {q}\n"
        
        prompt += "\n🎯 REQUIREMENT: Ask something COMPLETELY DIFFERENT\n"
        prompt += "- Explore NEW angles, NEW topics, or NEW depths\n"
        prompt += "- Do NOT rephrase previous questions\n"
        prompt += "- Be creative and insightful\n"
        prompt += "=" * 60 + "\n\n"
        
        return prompt
    
    def get_topic_coverage_analysis(self) -> Dict[str, Any]:
        """
        Analyze topic coverage for intelligent question generation
        
        Returns:
            Dictionary with topic analysis
        """
        if not self.topics_discussed:
            return {"status": "no_topics", "recommendations": ["Start with technical skills"]}
        
        analysis = {
            "total_topics": len(self.topics_discussed),
            "total_questions": len(self.questions_asked),
            "topic_breakdown": {},
            "exhausted_topics": [],
            "underexplored_topics": [],
            "recommended_next_topics": []
        }
        
        for topic, questions in self.topics_discussed.items():
            depth = self.topic_depth[topic]
            analysis["topic_breakdown"][topic] = {
                "questions_asked": len(questions),
                "depth": depth,
                "is_exhausted": depth >= 3
            }
            
            if depth >= 3:
                analysis["exhausted_topics"].append(topic)
            elif depth == 1:
                analysis["underexplored_topics"].append(topic)
        
        # Recommend unexplored or underexplored areas
        common_topics = ["technical_skills", "project_experience", "problem_solving", 
                        "teamwork", "leadership", "learning", "challenges"]
        
        for topic in common_topics:
            if topic not in self.topics_discussed:
                analysis["recommended_next_topics"].append(topic)
        
        return analysis
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive memory statistics"""
        if not self.questions_asked:
            return {"status": "empty"}
        
        avg_answer_len = sum(self.answer_lengths) / len(self.answer_lengths) if self.answer_lengths else 0
        
        return {
            "total_questions": len(self.questions_asked),
            "total_topics": len(self.topics_discussed),
            "average_answer_length": round(avg_answer_len, 1),
            "topic_depths": dict(self.topic_depth),
            "memory_size": len(self.conversation_memory.chat_memory.messages),
            "has_summary": self.summary_memory is not None
        }
    
    def _normalize_question(self, question: str) -> str:
        """
        Normalize question for comparison
        Removes common variations that don't change meaning
        
        Args:
            question: Question to normalize
        
        Returns:
            Normalized question string
        """
        # Convert to lowercase
        q = question.lower()
        
        # Remove punctuation
        q = re.sub(r'[^\w\s]', '', q)
        
        # Remove common filler words that don't affect semantic meaning
        filler_words = {
            'can', 'you', 'please', 'tell', 'me', 'about', 'describe', 
            'explain', 'what', 'how', 'could', 'would', 'walk', 'through',
            'share', 'discuss', 'talk', 'give', 'provide', 'us', 'your'
        }
        words = q.split()
        words = [w for w in words if w not in filler_words]
        
        # Remove extra whitespace
        return ' '.join(words).strip()
    
    def _calculate_similarity(self, str1: str, str2: str) -> float:
        """
        Calculate similarity between two strings using SequenceMatcher
        
        Args:
            str1: First string
            str2: Second string
        
        Returns:
            Similarity score between 0 and 1
        """
        if not str1 or not str2:
            return 0.0
        
        # Use SequenceMatcher for fuzzy string matching
        return SequenceMatcher(None, str1, str2).ratio()
    
    def set_jd_context(self, job_description: str):
        """Set job description context for JD-aware questioning"""
        self.jd_context = job_description
        # Extract key requirements (simple keyword extraction)
        self.jd_requirements = self._extract_jd_requirements(job_description)
        logger.info(f"✓ JD context set with {len(self.jd_requirements)} key requirements")
    
    def _extract_jd_requirements(self, jd: str) -> List[str]:
        """Extract key requirements from JD"""
        requirements = []
        # Look for common patterns: "Required:", "Must have:", bullet points, etc.
        lines = jd.lower().split('\n')
        for line in lines:
            if any(keyword in line for keyword in ['required', 'must', 'should', 'experience in', 'knowledge of', 'proficient']):
                requirements.append(line.strip())
        return requirements[:10]  # Top 10 requirements
    
    def clear(self):
        """Clear all memory except JD context"""
        self.conversation_memory.clear()
        self.questions_asked.clear()
        self.questions_normalized.clear()
        self.topics_discussed.clear()
        self.topic_depth.clear()
        # Keep JD context across clears
        if self.summary_memory:
            self.summary_memory.clear()
    
    def analyze_candidate_intent(self, answer: str) -> Dict[str, Any]:
        """
        Analyze candidate's answer to detect intent signals:
        - Clarification requests
        - Skip requests
        - Confusion indicators
        - Off-topic responses
        """
        answer_lower = answer.lower().strip()
        
        # Clarification signals
        clarification_phrases = [
            "could you clarify", "what do you mean", "can you explain",
            "i don't understand", "not clear", "confusing", "rephrase",
            "could you repeat", "didn't get that", "can you elaborate",
            "what does that mean", "i'm confused", "clarification",
            "can you repeat", "repeat that", "say that again", "repeat the question",
            "repeat this", "come again", "pardon"
        ]
        
        # Skip signals
        skip_phrases = [
            "skip this", "move on", "next question", "pass", "skip",
            "don't know", "not sure about this", "can we move",
            "i'd rather not", "prefer not to answer", "let's move on"
        ]
        
        # End interview signals (CRITICAL)
        end_interview_phrases = [
            "end this interview", "end the interview", "stop the interview",
            "finish the interview", "i want to end", "please end",
            "terminate interview", "stop this", "i'm done", "let's stop",
            "i'd like to end", "want to stop", "can we end", "quit the interview"
        ]
        
        # Engagement signals
        disengaged_phrases = [
            "yes", "no", "okay", "sure", "maybe", "i guess", "hmm"
        ]
        
        intent = {
            'needs_clarification': False,
            'wants_to_skip': False,
            'seems_confused': False,
            'low_engagement': False,
            'off_topic': False,
            'end_requested': False,  # CRITICAL: Detect explicit end requests
            'confidence_level': 'medium'
        }
        
        # Check for clarification
        if any(phrase in answer_lower for phrase in clarification_phrases):
            intent['needs_clarification'] = True
        
        # Additional check: if answer starts with "repeat"
        if answer_lower.startswith("repeat") or answer_lower.startswith("can you repeat"):
            intent['needs_clarification'] = True
        
        # Check for explicit end request (HIGHEST PRIORITY)
        if any(phrase in answer_lower for phrase in end_interview_phrases):
            intent['end_requested'] = True
            return intent  # Return immediately, don't continue processing
        
        # Check for skip
        if any(phrase in answer_lower for phrase in skip_phrases):
            intent['wants_to_skip'] = True
        
        # Check for low engagement (very short answers)
        word_count = len(answer.split())
        if word_count < 5 or answer_lower in disengaged_phrases:
            intent['low_engagement'] = True
            intent['confidence_level'] = 'low'
        
        # Check for confusion
        confusion_words = ['confused', 'unclear', 'not sure', 'uncertain', 'don\'t understand']
        if any(word in answer_lower for word in confusion_words):
            intent['seems_confused'] = True
        
        # Estimate confidence level based on answer length and detail
        if word_count > 50:
            intent['confidence_level'] = 'high'
        elif word_count > 20:
            intent['confidence_level'] = 'medium'
        else:
            intent['confidence_level'] = 'low'
        
        return intent


class QuestionValidator:
    """
    Production-grade question validator with comprehensive checks
    """
    
    def __init__(self, memory_manager: InterviewMemoryManager):
        self.memory = memory_manager
        logger.info("✓ Question validator initialized")
    
    def validate_question(
        self,
        question: str,
        topic: str,
        allow_follow_ups: bool = True,
        max_topic_depth: int = 4
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Comprehensive question validation
        
        Args:
            question: The question to validate
            topic: Current topic
            allow_follow_ups: Whether follow-ups on same topic are allowed
            max_topic_depth: Maximum questions per topic
        
        Returns:
            (is_valid, reason, validation_details)
        """
        validation_details = {
            "duplicate_check": None,
            "topic_depth": self.memory.get_topic_depth(topic),
            "similarity_score": 0.0
        }
        
        # 1. Check for empty or too short questions
        if not question or len(question.strip()) < 10:
            return False, "Question too short or empty", validation_details
        
        # 2. Check for duplicates with detailed info
        is_dup, similar_q, similarity = self.memory.is_duplicate_question(
            question,
            similarity_threshold=0.70
        )
        
        validation_details["duplicate_check"] = {
            "is_duplicate": is_dup,
            "similar_question": similar_q,
            "similarity_score": similarity
        }
        validation_details["similarity_score"] = similarity
        
        if is_dup:
            return False, f"Too similar ({similarity:.0%}) to: '{similar_q[:60]}...'", validation_details
        
        # Warn if moderately similar (but don't reject)
        if similarity > 0.60:
            logger.warning(f"Question has {similarity:.0%} similarity to previous question")
        
        # 3. Check topic exhaustion
        topic_depth = self.memory.get_topic_depth(topic)
        validation_details["topic_depth"] = topic_depth
        
        if topic_depth >= max_topic_depth:
            if not allow_follow_ups:
                return False, f"Topic '{topic}' exhausted ({topic_depth}/{max_topic_depth} questions)", validation_details
            else:
                logger.warning(f"Topic '{topic}' nearing exhaustion: {topic_depth}/{max_topic_depth}")
        
        # 4. Check if it's a reasonable follow-up
        topic_questions = self.memory.get_topic_questions(topic)
        if len(topic_questions) > 0:
            last_q = topic_questions[-1]
            if self._is_too_similar_follow_up(question, last_q):
                return False, "Follow-up is just a rephrasing of previous question", validation_details
        
        return True, "Valid question", validation_details
    
    def _is_too_similar_follow_up(self, follow_up: str, previous: str) -> bool:
        """
        Check if follow-up is just a rephrasing
        Uses stricter threshold than general duplicate check
        """
        norm_follow = self.memory._normalize_question(follow_up)
        norm_prev = self.memory._normalize_question(previous)
        
        # Very high threshold for consecutive questions
        similarity = self.memory._calculate_similarity(norm_follow, norm_prev)
        return similarity > 0.85


