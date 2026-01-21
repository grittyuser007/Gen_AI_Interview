"""
Enhanced evaluation agent for comprehensive interview assessment
Analyzes entire conversation history holistically
"""

from typing import Dict, Any, List
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
import json
import os
from dotenv import load_dotenv

load_dotenv()


class ComprehensiveEvaluator:
    """
    Evaluates the entire interview holistically, considering:
    - All questions and answers
    - Follow-up quality
    - Technical depth
    - Communication skills
    - Problem-solving approach
    """
    
    def __init__(self):
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found")
        
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",  # Use available model
            google_api_key=api_key,
            temperature=0.3,  # Lower temperature for evaluation
            timeout=60  # Increase timeout for long evaluations
        )
    
    def _format_education(self, education_list: List) -> str:
        """Format education list handling both string and dict formats"""
        if not education_list:
            return "Not specified"
        
        formatted = []
        for edu in education_list:
            if isinstance(edu, str):
                formatted.append(edu)
            elif isinstance(edu, dict):
                # Handle dict format
                degree = edu.get('degree', '')
                institution = edu.get('institution', '')
                year = edu.get('year', '')
                if degree or institution:
                    formatted.append(f"{degree} from {institution} ({year})" if year else f"{degree} from {institution}")
            else:
                formatted.append(str(edu))
        
        return ', '.join(formatted) if formatted else "Not specified"
    
    def evaluate_full_interview(
        self,
        resume_data: Dict[str, Any],
        questions_asked: List[Dict[str, str]],
        answers_received: List[Dict[str, str]],
        partial_evaluations: List[Dict[str, Any]],
        job_description: str = "",
        interview_type: str = "technical"
    ) -> Dict[str, Any]:
        """
        Perform comprehensive evaluation with JD comparison
        """
        
        # Format conversation for analysis
        conversation = self._format_full_conversation(questions_asked, answers_received)
        
        # Build JD context if provided
        jd_eval_context = ""
        jd_pass_fail_note = ""
        if job_description:
            jd_eval_context = f"""
JOB DESCRIPTION (CRITICAL EVALUATION CRITERIA):
{job_description[:1000]}

"""
            jd_pass_fail_note = """
⚠️ CRITICAL: JD Requirements Control Pass/Fail
- Candidate MUST demonstrate competency in JD-required skills
- JD alignment is weighted MORE than resume achievements
- Grade based on JD fit, not just general competence
"""
        
        # Build interview type context
        type_context = ""
        if interview_type == "technical":
            type_context = "TECHNICAL INTERVIEW - Focus on code, algorithms, system design, debugging capabilities"
        else:
            type_context = "MANAGERIAL INTERVIEW - Focus on leadership, team management, strategic thinking, conflict resolution"
        
        prompt = f"""{type_context}

You are an expert interview evaluator. Analyze this COMPLETE interview holistically.

{jd_eval_context}

CANDIDATE PROFILE:
Name: {resume_data.get('name', 'Candidate')}
Skills: {', '.join(resume_data.get('skills', []))}
Experience: {json.dumps(resume_data.get('experience', [])[:2], indent=2)}
Education: {self._format_education(resume_data.get('education', []))}

FULL INTERVIEW CONVERSATION:
{conversation}

PRELIMINARY ASSESSMENTS:
{json.dumps(partial_evaluations, indent=2)}

{jd_pass_fail_note}

Conduct a COMPREHENSIVE evaluation considering:

1. **Technical/Domain Competency** (0-100):
   {'- JD requirements demonstration' if job_description else '- Technical depth'}
   - Accuracy of explanations
   - Problem-solving approach
   - Real-world application understanding

2. **Communication Skills** (0-100):
   - Clarity of expression
   - Structure of answers
   - Ability to explain complex concepts
   - Active listening (response to follow-ups)

3. **{f'JD Alignment' if job_description else 'Experience Alignment'}** (0-100):
   {'- Match with JD requirements' if job_description else '- Match with resume claims'}
   - Practical experience demonstrated
   - Specific examples provided
   - Depth of domain knowledge

4. **Critical Thinking** (0-100):
   - Analytical approach
   - Consideration of trade-offs
   - Problem decomposition
   - Strategic thinking

5. **Overall Interview Performance**:
   - Consistency across topics
   - Growth through follow-ups
   - Handling of challenging questions
   - Professional demeanor

GRADING SCALE (Strict):
- A (90-100): Exceptional fit, exceeds expectations, strong hire
- B (80-89): Good fit, meets expectations, hire
- C (70-79): Acceptable fit, some gaps, conditional hire
- D (60-69): Weak fit, significant gaps, likely reject
- F (0-59): Poor fit, major gaps, reject

Return a JSON object with this EXACT structure:
{{
    "overall_score": 85.5,
    "grade": "B",
    "scores": {{
        "technical_competency": 88,
        "communication_skills": 85,
        "experience_alignment": 90,
        "critical_thinking": 80
    }},
    "summary": "2-3 sentence overall assessment",
    "strengths": [
        "Specific strength 1",
        "Specific strength 2",
        "Specific strength 3"
    ],
    "areas_for_improvement": [
        "Specific area 1",
        "Specific area 2",
        "Specific area 3"
    ],
    "standout_moments": [
        "Moment when candidate excelled",
        "Another impressive response"
    ],
    "concerns": [
        "Any red flags or concerns"
    ],
    "recommendation": "Highly Recommended|Recommended|Consider with Reservations|Not Recommended",
    "recommendation_reasoning": "Detailed explanation of recommendation",
    "next_steps": [
        "Suggested next step 1",
        "Suggested next step 2"
    ],
    "detailed_topic_performance": [
        {{
            "topic": "topic name",
            "score": 85,
            "comment": "performance on this topic"
        }}
    ],
    "question_quality_responses": [
        {{
            "question": "the question",
            "answer_summary": "brief answer summary",
            "score": 8.5,
            "comment": "what was good/bad"
        }}
    ]{"," if job_description else ""}
    {"jd_alignment_score: 85," if job_description else ""}
    {"jd_gaps: ['Gap 1', 'Gap 2']," if job_description else ""}
    {"jd_strengths: ['Strength 1', 'Strength 2']" if job_description else ""}
}}

Be thorough, fair, and specific. Reference actual responses from the interview.
{f'CRITICAL: Evaluate JD alignment strictly. This determines pass/fail.' if job_description else ''}"""
        
        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            content = response.content
            
            if not content or not content.strip():
                print("Empty response from Gemini, using fallback")
                return self._fallback_evaluation(len(questions_asked), partial_evaluations)
            
            # Extract JSON
            if "```json" in content:
                json_start = content.find("```json") + 7
                json_end = content.find("```", json_start)
                content = content[json_start:json_end].strip()
            elif "```" in content:
                json_start = content.find("```") + 3
                json_end = content.find("```", json_start)
                content = content[json_start:json_end].strip()
            
            # Try to find JSON object if not in code blocks
            if not content.startswith('{'):
                json_start = content.find('{')
                json_end = content.rfind('}') + 1
                if json_start >= 0 and json_end > json_start:
                    content = content[json_start:json_end]
            
            if not content:
                print("Could not extract JSON from response, using fallback")
                return self._fallback_evaluation(len(questions_asked), partial_evaluations)
            
            evaluation = json.loads(content)
            
            # Validate required fields
            if 'scores' not in evaluation or 'overall_score' not in evaluation:
                print("Invalid evaluation structure, using fallback")
                return self._fallback_evaluation(len(questions_asked), partial_evaluations)
            
            # Add metadata
            evaluation['total_questions'] = len(questions_asked)
            evaluation['total_answers'] = len(answers_received)
            evaluation['candidate_name'] = resume_data.get('name', 'Candidate')
            evaluation['interview_type'] = interview_type
            evaluation['jd_provided'] = bool(job_description)
            
            # Ensure grade is properly calculated based on overall_score
            if 'overall_score' in evaluation:
                evaluation['grade'] = self._score_to_grade(evaluation['overall_score'])
            
            return evaluation
            
        except json.JSONDecodeError as e:
            print(f"JSON decode error: {e}")
            print(f"Content was: {content[:200] if content else 'empty'}")
            return self._fallback_evaluation(len(questions_asked), partial_evaluations)
        except Exception as e:
            print(f"Evaluation error: {e}")
            import traceback
            traceback.print_exc()
            return self._fallback_evaluation(len(questions_asked), partial_evaluations)
    
    def _format_full_conversation(
        self,
        questions: List[Dict[str, str]],
        answers: List[Dict[str, str]]
    ) -> str:
        """Format the complete interview conversation"""
        conversation_parts = []
        
        # Match questions with answers
        for i, q in enumerate(questions):
            # Handle both dict and string formats
            if isinstance(q, dict):
                question_text = q.get('question', '')
                depth = q.get('depth', 1)
                topic = q.get('topic', 'general')
            else:
                # If it's a string, use it directly
                question_text = str(q)
                depth = 1
                topic = 'general'
            
            prefix = "  FOLLOW-UP:" if depth > 1 else f"Q{i+1} [{topic}]:"
            conversation_parts.append(f"{prefix} {question_text}")
            
            # Find corresponding answer
            if i < len(answers):
                answer_data = answers[i]
                # Handle both dict and string formats
                if isinstance(answer_data, dict):
                    answer_text = answer_data.get('answer', '')
                else:
                    answer_text = str(answer_data)
                # Truncate very long answers to avoid token limits, but keep more context
                max_length = 2000
                if len(answer_text) > max_length:
                    answer_text = answer_text[:max_length] + "... [truncated]"
                conversation_parts.append(f"  ANSWER: {answer_text}")
                conversation_parts.append("")  # Blank line
        
        return "\n".join(conversation_parts)
    
    def _fallback_evaluation(
        self,
        num_questions: int,
        partial_evals: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Fallback evaluation if AI fails"""
        
        # Calculate average from partial evaluations
        quality_map = {'excellent': 10, 'good': 7, 'adequate': 5, 'poor': 3}
        avg_score = sum(
            quality_map.get(e.get('quality', 'adequate'), 5)
            for e in partial_evals
        ) / max(len(partial_evals), 1) * 10
        
        return {
            "overall_score": round(avg_score, 1),
            "grade": self._score_to_grade(avg_score),
            "scores": {
                "technical_competency": round(avg_score, 0),
                "communication_skills": round(avg_score, 0),
                "experience_alignment": round(avg_score, 0),
                "critical_thinking": round(avg_score, 0)
            },
            "summary": "Interview completed successfully.",
            "strengths": ["Completed all questions", "Provided responses"],
            "areas_for_improvement": ["Continue practicing technical skills"],
            "standout_moments": [],
            "concerns": [],
            "recommendation": "Consider",
            "recommendation_reasoning": "Further evaluation recommended",
            "next_steps": ["Technical deep-dive", "Code review"],
            "detailed_topic_performance": [],
            "question_quality_responses": [],
            "total_questions": num_questions,
            "total_answers": len(partial_evals)
        }
    
    def _score_to_grade(self, score: float) -> str:
        """Convert numeric score to letter grade"""
        if score >= 90:
            return "A"
        elif score >= 80:
            return "B"
        elif score >= 70:
            return "C"
        elif score >= 60:
            return "D"
        else:
            return "F"
