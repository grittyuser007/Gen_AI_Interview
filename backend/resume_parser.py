import PyPDF2
import pdfplumber
import docx
import re
import json
import os
from typing import Dict, List, Any, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()

class ResumeParser:
    """
    Comprehensive resume parser that extracts information from PDF and DOCX files.
    Uses Gemini LLM for intelligent skills extraction across all domains.
    """
    
    def __init__(self):
        # Initialize Gemini LLM for intelligent extraction
        gemini_key = os.getenv('GEMINI_API_KEY')
        self.llm = None
        if gemini_key:
            try:
                self.llm = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    google_api_key=gemini_key,
                    temperature=0.1
                )
            except Exception as e:
                print(f"Warning: Could not initialize Gemini for intelligent parsing: {e}")
                print("Falling back to regex-based parsing")
    
    def parse_resume(self, file_path: str) -> Dict[str, Any]:
        """
        Main method to parse resume from file.
        
        Args:
            file_path: Path to the resume file (PDF or DOCX)
            
        Returns:
            Dictionary containing parsed resume information
        """
        file_extension = file_path.lower().split('.')[-1]
        
        if file_extension == 'pdf':
            text = self._extract_text_from_pdf(file_path)
        elif file_extension in ['docx', 'doc']:
            text = self._extract_text_from_docx(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")
        
        # Parse the extracted text
        parsed_data = self._parse_text(text)
        parsed_data['raw_text'] = text
        
        return parsed_data
    
    def _extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF using pdfplumber for better accuracy."""
        text = ""
        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception as e:
            # Fallback to PyPDF2
            print(f"pdfplumber failed, trying PyPDF2: {e}")
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        
        return text
    
    def _extract_text_from_docx(self, file_path: str) -> str:
        """Extract text from DOCX file."""
        doc = docx.Document(file_path)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text
    
    def _parse_text(self, text: str) -> Dict[str, Any]:
        """
        Parse the extracted text to identify key sections and information.
        
        Args:
            text: Raw text from resume
            
        Returns:
            Dictionary with structured information
        """
        # Try LLM-based full parsing first
        if self.llm:
            try:
                parsed_info = self._parse_with_llm(text)
                if parsed_info:
                    return parsed_info
            except Exception as e:
                print(f"LLM parsing failed, using regex fallback: {e}")
        
        # Fallback to regex-based parsing
        parsed_info = {
            'name': self._extract_name(text),
            'email': self._extract_email(text),
            'phone': self._extract_phone(text),
            'seniority_level': self._infer_seniority_fallback(text),
            'skills': self._extract_skills(text),
            'projects': self._extract_projects(text),
            'experience': self._extract_experience(text),
            'education': self._extract_education(text),
            'extra_curricular': self._extract_extra_curricular(text),
            'summary': self._extract_summary(text)
        }
        
        return parsed_info
    
    def _parse_with_llm(self, text: str) -> Optional[Dict[str, Any]]:
        """Use Gemini to parse entire resume in one shot."""
        prompt = f"""You are an expert resume parser. Extract ALL information from this resume into a structured JSON format.

RESUME TEXT:
{text[:8000]}

Extract and return a JSON object with this EXACT structure:
{{
    "name": "Full name of candidate",
    "email": "email@example.com",
    "phone": "phone number",
    "seniority_level": "Intern|Junior|Mid|Senior|Lead",
    "skills": ["skill1", "skill2", "skill3", ...],
    "projects": [
        {{"title": "Project Name", "description": "Brief description combining all bullet points"}},
        ...
    ],
    "experience": [
        {{"role": "Job Title - Company Year", "description": "Combined description of responsibilities"}},
        ...
    ],
    "education": ["Degree - Institution - Year - CGPA", ...],
    "extra_curricular": ["Activity or achievement description", ...],
    "summary": "Professional summary or profile text"
}}

CRITICAL: SENIORITY LEVEL INFERENCE
Analyze the resume and determine seniority level based on:
- Years of experience (explicitly stated or inferred from dates)
- Job titles (Intern, Junior, Senior, Lead, Manager, etc.)
- Scope of responsibilities
- Leadership indicators
- Technical depth and breadth

Seniority Guidelines:
- "Intern": 0-1 years, internships, student projects
- "Junior": 1-3 years, individual contributor, learning phase
- "Mid": 3-5 years, independent work, mentoring juniors
- "Senior": 5-8 years, complex systems, technical leadership
- "Lead": 8+ years, architecture, team leadership, strategic impact

IMPORTANT INSTRUCTIONS:
- Extract ALL skills mentioned (programming languages, frameworks, tools, technologies, coursework)
- For projects: Include project title and combine all bullet points into description
- For experience: Include role/title/year and combine all responsibilities
- For education: Include degree, institution, year, and grades/CGPA
- Extra-curricular: Achievements, competitions, leadership roles, volunteering
- Summary: Extract the profile/summary/objective section
- MUST include "seniority_level" field with one of: Intern, Junior, Mid, Senior, Lead
- Return ONLY valid JSON, no markdown formatting, no explanations

Return the JSON now:"""
        
        response = self.llm.invoke([HumanMessage(content=prompt)])
        content = response.content.strip()
        
        # Clean up markdown formatting if present
        if '```json' in content:
            json_start = content.find('{')
            json_end = content.rfind('}') + 1
            content = content[json_start:json_end]
        elif '```' in content:
            json_start = content.find('{')
            json_end = content.rfind('}') + 1
            content = content[json_start:json_end]
        
        # Parse JSON
        parsed_data = json.loads(content)
        
        # Validate structure
        required_keys = ['name', 'email', 'phone', 'skills', 'projects', 'experience', 'education', 'extra_curricular', 'summary']
        if all(key in parsed_data for key in required_keys):
            # Ensure seniority_level exists, default to "Mid" if not parsed
            if 'seniority_level' not in parsed_data or parsed_data['seniority_level'] not in ['Intern', 'Junior', 'Mid', 'Senior', 'Lead']:
                parsed_data['seniority_level'] = 'Mid'
            return parsed_data
        else:
            print("LLM response missing required keys, using fallback")
            return None
    
    def _infer_seniority_fallback(self, text: str) -> str:
        """Infer seniority level from resume text (regex fallback)."""
        text_lower = text.lower()
        
        # Check for explicit seniority indicators
        if any(word in text_lower for word in ['intern', 'internship', 'student', 'trainee']):
            return 'Intern'
        
        if any(word in text_lower for word in ['lead', 'principal', 'staff', 'architect', 'director', 'head of', 'vp', 'cto']):
            return 'Lead'
        
        if any(word in text_lower for word in ['senior', 'sr.', 'sr ']):
            return 'Senior'
        
        if any(word in text_lower for word in ['junior', 'jr.', 'jr ', 'associate', 'entry']):
            return 'Junior'
        
        # Try to extract years of experience
        years_pattern = r'(\d+)\+?\s*years?\s*(of)?\s*experience'
        years_matches = re.findall(years_pattern, text_lower)
        
        if years_matches:
            years = int(years_matches[0][0])
            if years < 2:
                return 'Junior'
            elif years < 5:
                return 'Mid'
            elif years < 8:
                return 'Senior'
            else:
                return 'Lead'
        
        # Default to Mid if unable to determine
        return 'Mid'
    
    def _extract_name(self, text: str) -> str:
        """Extract candidate name (typically in first few lines)."""
        lines = text.strip().split('\n')
        # Name is usually in the first 3 lines
        for line in lines[:3]:
            line = line.strip()
            # Look for a line with 2-4 words that looks like a name
            words = line.split()
            if 2 <= len(words) <= 4 and not any(char.isdigit() for char in line):
                if not any(keyword in line.lower() for keyword in ['email', 'phone', 'address', 'linkedin']):
                    return line
        return "Unknown"
    
    def _extract_email(self, text: str) -> str:
        """Extract email address using regex."""
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, text)
        return emails[0] if emails else "Not found"
    
    def _extract_phone(self, text: str) -> str:
        """Extract phone number using regex."""
        phone_patterns = [
            r'\+?\d{1,3}[-.\s]?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}',
            r'\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
        ]
        for pattern in phone_patterns:
            phones = re.findall(pattern, text)
            if phones:
                return phones[0]
        return "Not found"
    
    def _extract_skills(self, text: str) -> List[str]:
        """Extract technical skills from the resume using LLM for intelligent parsing."""
        # First try to find skills section
        skills_section = ""
        skills_headers = ['skills', 'technical skills', 'technologies', 'competencies', 'coursework', 'programming', 'tools']
        
        for header in skills_headers:
            # Match until next major section (Education, Experience, Projects, etc.)
            pattern = rf'{header}[:\s]*\n(.*?)(?=\n(?:Experience|Projects|Education|Achievements|Positions of Responsibility|Certifications)\b)'
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                section_text = match.group(1).strip()
                if section_text and len(section_text) > 10:
                    skills_section = section_text
                    break
        
        # If LLM available, use intelligent extraction
        if self.llm and skills_section:
            try:
                prompt = f"""Extract ALL technical skills, tools, technologies, frameworks, and programming languages from this skills section.

Text:
{skills_section[:2500]}

Return ONLY a JSON array of individual skills. Extract everything listed, including items after colons and commas.
Example: ["Python", "TensorFlow", "Docker", "MERN Stack", "AWS"]
"""
                response = self.llm.invoke([HumanMessage(content=prompt)])
                skills_text = response.content.strip()
                
                # Parse JSON response
                if skills_text.startswith('[') and skills_text.endswith(']'):
                    skills = json.loads(skills_text)
                    return skills if skills else self._extract_skills_fallback(skills_section)
                elif '```json' in skills_text:
                    json_start = skills_text.find('[')  
                    json_end = skills_text.rfind(']') + 1
                    if json_start >= 0 and json_end > json_start:
                        skills = json.loads(skills_text[json_start:json_end])
                        return skills if skills else self._extract_skills_fallback(skills_section)
            except Exception as e:
                print(f"LLM skills extraction failed, using fallback: {e}")
        
        # Fallback: regex-based extraction
        return self._extract_skills_fallback(skills_section if skills_section else text)
    
    def _extract_skills_fallback(self, skills_text: str) -> List[str]:
        """Fallback regex-based skills extraction for categorized skills."""
        skills = []
        
        # Split by lines and extract everything after colons and commas
        lines = skills_text.split('\n')
        for line in lines:
            line = line.strip()
            if not line or len(line) < 3:
                continue
            
            # Remove bullet points and category labels
            line = re.sub(r'^[◦•\-*]\s*', '', line)
            
            # Check if line has a colon (category: items)
            if ':' in line:
                # Extract everything after the colon
                parts = line.split(':', 1)
                if len(parts) > 1:
                    items_text = parts[1]
                    # Split by commas
                    items = re.split(r',\s*', items_text)
                    for item in items:
                        item = item.strip()
                        if item and len(item) > 1 and len(item) < 100:
                            skills.append(item)
            else:
                # Single skill per line
                items = re.split(r'[,;]\s*', line)
                for item in items:
                    item = item.strip()
                    if item and len(item) > 2 and len(item) < 100:
                        skills.append(item)
        
        return skills if skills else ["Technical skills from resume"]
    
    def _extract_projects(self, text: str) -> List[Dict[str, str]]:
        """Extract projects information using LLM for better parsing."""
        projects_list = []
        
        # Look for projects section
        proj_headers = ['projects', 'project', 'academic projects', 'technical projects']
        proj_section = ""
        
        for header in proj_headers:
            pattern = rf'{header}[:\s]*\n(.*?)(?=\n(?:Positions of Responsibility|Experience|Education|Skills|Achievements|Certifications)\b)'
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                proj_section = match.group(1)
                break
        
        if not proj_section:
            return projects_list
        
        # Try LLM-based extraction first
        if self.llm:
            try:
                prompt = f"""Extract all projects from this text. Each project has a title and bullet points describing it.

Text:
{proj_section[:3000]}

Return ONLY a JSON array of projects with this structure:
[{{"title": "Project Name", "description": "Brief description combining key points"}}]
"""
                response = self.llm.invoke([HumanMessage(content=prompt)])
                projects_text = response.content.strip()
                
                # Parse JSON response
                if projects_text.startswith('['):
                    json_start = projects_text.find('[')
                    json_end = projects_text.rfind(']') + 1
                    if json_start >= 0 and json_end > json_start:
                        projects = json.loads(projects_text[json_start:json_end])
                        return projects if projects else self._extract_projects_fallback(proj_section)
            except Exception as e:
                print(f"LLM project extraction failed: {e}")
        
        # Fallback to regex
        return self._extract_projects_fallback(proj_section)
    
    def _extract_projects_fallback(self, proj_section: str) -> List[Dict[str, str]]:
        """Fallback regex-based project extraction."""
        projects_list = []
        lines = proj_section.split('\n')
        current_project = None
        
        for line in lines:
            line_stripped = line.strip()
            if not line_stripped:
                continue
            
            # Check if this is a project title (not bullet, not starting with ◦)
            is_bullet = line_stripped.startswith('◦') or line_stripped.startswith('•') or line_stripped.startswith('-') or line_stripped.startswith('*')
            
            # Project title: substantial line, not a bullet, may contain URLs/symbols
            if not is_bullet and len(line_stripped) > 20:
                # Check if it looks like a title (contains project name, links, dates)
                if '§' in line_stripped or '(' in line_stripped or len(line_stripped.split()) > 2:
                    # Save previous project
                    if current_project and current_project.get('description'):
                        projects_list.append(current_project)
                    # Start new project
                    current_project = {'title': line_stripped, 'description': ''}
            elif current_project and is_bullet:
                # Add bullet point to description
                clean_line = re.sub(r'^[◦•\-*]\s*', '', line_stripped)
                if clean_line:
                    current_project['description'] += clean_line + ' '
        
        if current_project and current_project.get('description'):
            projects_list.append(current_project)
        
        return projects_list
    
    def _extract_experience(self, text: str) -> List[Dict[str, str]]:
        """Extract work experience information."""
        experience_list = []
        
        # Look for experience section
        exp_headers = ['work experience', 'professional experience', 'employment history', 'experience']
        exp_section = ""
        
        for header in exp_headers:
            pattern = rf'{header}[:\s]*\n(.*?)(?=\n(?:Projects|Education|Skills|Certifications|Positions of Responsibility)\b)'
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                exp_section = match.group(1)
                break
        
        if exp_section:
            # Split by job entries
            lines = exp_section.split('\n')
            current_job = None
            
            for line in lines:
                line_stripped = line.strip()
                if not line_stripped:
                    continue
                
                # Check if this is a bullet point
                is_bullet = line_stripped.startswith('◦') or line_stripped.startswith('•') or line_stripped.startswith('-') or line_stripped.startswith('*')
                
                # Job title/role: contains dates and not a bullet
                date_pattern = r'\d{4}|\b(?:20\d{2}|Intern|Engineer|Developer|Manager|Analyst)'
                if not is_bullet and re.search(date_pattern, line_stripped) and len(line_stripped) > 15:
                    # Save previous job
                    if current_job:
                        experience_list.append(current_job)
                    # Start new job
                    current_job = {'role': line_stripped, 'description': ''}
                elif current_job and is_bullet:
                    # Add bullet to description
                    clean_line = re.sub(r'^[◦•\-*]\s*', '', line_stripped)
                    if clean_line:
                        current_job['description'] += clean_line + ' '
            
            if current_job:
                experience_list.append(current_job)
        
        return experience_list
    
    def _extract_extra_curricular(self, text: str) -> List[str]:
        """Extract extra-curricular activities."""
        activities = []
        
        # Look for extra-curricular section
        headers = ['extra-curricular', 'extracurricular', 'activities', 'achievements', 'honors']
        section = ""
        
        for header in headers:
            pattern = rf'{header}[:\s]*\n(.*?)(?=\n(?:SKILLS|CERTIFICATIONS|REFERENCES)|$)'
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                section = match.group(1)
                break
        
        if section:
            lines = section.split('\n')
            for line in lines:
                line = line.strip()
                if line and (line.startswith('•') or len(line) > 20):
                    # Clean up bullet points
                    line = re.sub(r'^[•\-*]\s*', '', line)
                    if line:
                        activities.append(line)
        
        return activities
    
    def _extract_education(self, text: str) -> List[str]:
        """Extract education information."""
        education_list = []
        
        # Look for education section
        edu_headers = ['education', 'academic background', 'qualifications']
        edu_section = ""
        
        for header in edu_headers:
            pattern = rf'{header}[:\s]*\n(.*?)(?=\n(?:experience|skills|projects|certifications)|$)'
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                edu_section = match.group(1)
                break
        
        if edu_section:
            lines = edu_section.split('\n')
            for line in lines:
                line = line.strip()
                if line and len(line) > 10:  # Meaningful line
                    education_list.append(line)
        
        return education_list if education_list else ["Education details from resume"]
    
    def _extract_summary(self, text: str) -> str:
        """Extract professional summary or objective."""
        summary_headers = ['summary', 'professional summary', 'objective', 'profile', 'about']
        
        for header in summary_headers:
            pattern = rf'{header}[:\s]*\n(.*?)(?=\n[A-Z][a-z]+:|$)'
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                summary = match.group(1).strip()
                # Limit to first 500 characters
                return summary[:500] if len(summary) > 500 else summary
        
        # If no explicit summary, return first paragraph
        lines = text.strip().split('\n')
        for i, line in enumerate(lines[3:], start=3):  # Skip first 3 lines (likely header)
            if len(line.strip()) > 50:
                return line.strip()[:500]
        
        return "Summary not found in resume"


