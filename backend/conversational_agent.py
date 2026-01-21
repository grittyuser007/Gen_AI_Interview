"""
Production Conversational Interview Agent
Wraps the LangGraph agent to provide backward compatibility
"""

from langgraph_agent import AutonomousInterviewAgent
from typing import Dict, Any, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

# Create alias for backward compatibility
class ConversationalInterviewAgent(AutonomousInterviewAgent):
    """
    Production-grade conversational interview agent
    Uses LangGraph for state management and SQLite for persistence
    
    This is a compatibility wrapper around AutonomousInterviewAgent
    """
    
    def __init__(self):
        """Initialize with LangGraph backend"""
        super().__init__()
        logger.info("✓ Conversational Interview Agent initialized (LangGraph backend)")
    
    def initialize_interview(
        self, 
        resume_data: Dict[str, Any], 
        target_questions: int = 8,
        duration_minutes: Optional[int] = None, 
        job_description: str = "",
        interview_type: str = "technical"
    ) -> Dict[str, Any]:
        """
        Initialize interview - supports JD and interview type
        
        Args:
            resume_data: Parsed resume data
            target_questions: Number of questions to ask
            duration_minutes: Interview duration in minutes
            job_description: Optional job description for context
            interview_type: 'technical' or 'managerial'
        """
        # Use default if not provided
        if duration_minutes is None:
            duration_minutes = 20
        
        # Call parent method with all parameters
        return super().initialize_interview(
            resume_data, 
            target_questions, 
            duration_minutes,
            job_description,
            interview_type
        )
    
    def get_conversation_statistics(self) -> Dict[str, Any]:
        """Get conversation statistics - compatibility wrapper"""
        return self.get_memory_statistics()


# Direct alias for imports
InterviewAgent = ConversationalInterviewAgent

__all__ = ['ConversationalInterviewAgent', 'InterviewAgent']
