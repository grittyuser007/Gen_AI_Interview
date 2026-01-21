"""
Enhanced Conversational Memory Manager with Summarization
Provides context-aware memory for long conversations with automatic summarization
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import HumanMessage
import os
from dotenv import load_dotenv

load_dotenv()


class ConversationalMemoryManager:
    """
    Manages conversation memory with automatic summarization for long chats
    Maintains context awareness and relevance for intelligent interactions
    """
    
    def __init__(self, window_size: int = 5, summarize_threshold: int = 10):
        """
        Initialize memory manager with dual-layer memory system
        
        Args:
            window_size: Number of recent exchanges to keep in full detail
            summarize_threshold: Number of exchanges before triggering summarization
        """
        self.window_size = window_size
        self.summarize_threshold = summarize_threshold
        
        # Initialize LLM for summarization
        self.summarizer_llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash-exp",
            temperature=0.3,
            google_api_key=os.getenv('GEMINI_API_KEY')
        )
        
        # Recent conversation window (full detail)
        self.recent_window: List[Dict[str, Any]] = []
        
        # Summarized history (older conversations)
        self.summary_history: List[Dict[str, Any]] = []
        
        # Conversation metadata
        self.total_exchanges = 0
        self.topics_discussed: List[str] = []
        self.clarifications_requested = 0
        self.questions_skipped = 0
        self.interruptions_count = 0
        
        # Context flags
        self.last_question_unclear = False
        self.candidate_needs_clarification = False
        self.candidate_wants_to_skip = False
    
    
    def add_exchange(self, question: str, answer: str, topic: str, 
                    metadata: Optional[Dict[str, Any]] = None):
        """
        Add a new Q&A exchange to memory
        Automatically triggers summarization if threshold is reached
        """
        exchange = {
            'timestamp': datetime.now().isoformat(),
            'question': question,
            'answer': answer,
            'topic': topic,
            'metadata': metadata or {}
        }
        
        self.recent_window.append(exchange)
        self.total_exchanges += 1
        
        if topic not in self.topics_discussed:
            self.topics_discussed.append(topic)
        
        # Check if summarization is needed
        if len(self.recent_window) > self.summarize_threshold:
            self._summarize_older_context()
    
    
    def _summarize_older_context(self):
        """
        Summarize older exchanges and move them to summary history
        Keeps recent window at optimal size
        """
        # Calculate how many to summarize
        to_summarize_count = len(self.recent_window) - self.window_size
        
        if to_summarize_count <= 0:
            return
        
        # Extract exchanges to summarize
        exchanges_to_summarize = self.recent_window[:to_summarize_count]
        
        # Create summarization prompt
        exchanges_text = "\n\n".join([
            f"Q: {ex['question']}\nA: {ex['answer']}\nTopic: {ex['topic']}"
            for ex in exchanges_to_summarize
        ])
        
        prompt = f"""Summarize the following interview exchanges concisely, preserving key information:

{exchanges_text}

Provide a concise summary that captures:
1. Main topics discussed
2. Key candidate responses and competencies demonstrated
3. Any clarifications or concerns raised
4. Overall conversation flow

Summary:"""
        
        try:
            response = self.summarizer_llm.invoke([HumanMessage(content=prompt)])
            summary = response.content.strip()
            
            # Add to summary history
            self.summary_history.append({
                'timestamp_range': f"{exchanges_to_summarize[0]['timestamp']} to {exchanges_to_summarize[-1]['timestamp']}",
                'exchanges_count': to_summarize_count,
                'summary': summary
            })
            
            # Remove summarized exchanges from recent window
            self.recent_window = self.recent_window[to_summarize_count:]
            
            print(f"✅ Summarized {to_summarize_count} exchanges into summary history")
            
        except Exception as e:
            print(f"⚠️  Summarization failed: {e}")
            # Keep exchanges in window if summarization fails
    
    
    def get_contextual_memory(self, include_summary: bool = True) -> str:
        """
        Get formatted memory context for the agent
        Includes both summaries and recent detailed exchanges
        """
        context_parts = []
        
        # Add summarized history if available
        if include_summary and self.summary_history:
            context_parts.append("=== Previous Conversation Summary ===")
            for summary in self.summary_history:
                context_parts.append(f"Period: {summary['timestamp_range']}")
                context_parts.append(f"Exchanges: {summary['exchanges_count']}")
                context_parts.append(f"Summary: {summary['summary']}")
                context_parts.append("")
        
        # Add recent detailed exchanges
        if self.recent_window:
            context_parts.append("=== Recent Detailed Conversation ===")
            for ex in self.recent_window:
                context_parts.append(f"Topic: {ex['topic']}")
                context_parts.append(f"Q: {ex['question']}")
                context_parts.append(f"A: {ex['answer']}")
                
                # Add metadata if present
                if ex['metadata'].get('clarification_requested'):
                    context_parts.append("  [Candidate requested clarification]")
                if ex['metadata'].get('skipped'):
                    context_parts.append("  [Question skipped by candidate]")
                if ex['metadata'].get('interrupted'):
                    context_parts.append("  [Candidate interrupted to clarify]")
                
                context_parts.append("")
        
        # Add conversation statistics
        context_parts.append("=== Conversation Statistics ===")
        context_parts.append(f"Total exchanges: {self.total_exchanges}")
        context_parts.append(f"Topics covered: {', '.join(self.topics_discussed) if self.topics_discussed else 'none yet'}")
        context_parts.append(f"Clarifications: {self.clarifications_requested}")
        context_parts.append(f"Skipped questions: {self.questions_skipped}")
        context_parts.append(f"Interruptions: {self.interruptions_count}")
        
        return "\n".join(context_parts)
    
    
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
            'confidence_level': 'medium'
        }
        
        # Check for clarification
        if any(phrase in answer_lower for phrase in clarification_phrases):
            intent['needs_clarification'] = True
            self.clarifications_requested += 1
            self.candidate_needs_clarification = True
        
        # Additional check: if answer starts with "repeat"
        if answer_lower.startswith("repeat") or answer_lower.startswith("can you repeat"):
            intent['needs_clarification'] = True
            self.clarifications_requested += 1
            self.candidate_needs_clarification = True
        
        # Check for skip
        if any(phrase in answer_lower for phrase in skip_phrases):
            intent['wants_to_skip'] = True
            self.questions_skipped += 1
            self.candidate_wants_to_skip = True
        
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
    
    
    def record_interruption(self, context: str):
        """Record when candidate interrupts the agent"""
        self.interruptions_count += 1
        
        if self.recent_window:
            self.recent_window[-1]['metadata']['interrupted'] = True
            self.recent_window[-1]['metadata']['interruption_context'] = context
    
    
    def get_conversation_summary(self) -> Dict[str, Any]:
        """Get a comprehensive summary of the conversation"""
        return {
            'total_exchanges': self.total_exchanges,
            'topics_discussed': self.topics_discussed,
            'clarifications_requested': self.clarifications_requested,
            'questions_skipped': self.questions_skipped,
            'interruptions': self.interruptions_count,
            'recent_window_size': len(self.recent_window),
            'summaries_count': len(self.summary_history)
        }
    
    
    def clear(self):
        """Clear all memory"""
        self.recent_window.clear()
        self.summary_history.clear()
        self.topics_discussed.clear()
        self.total_exchanges = 0
        self.clarifications_requested = 0
        self.questions_skipped = 0
        self.interruptions_count = 0
        self.last_question_unclear = False
        self.candidate_needs_clarification = False
        self.candidate_wants_to_skip = False
