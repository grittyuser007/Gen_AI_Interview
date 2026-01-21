"""
WebSocket-based streaming interview server with enhanced conversational features
Real-time context awareness, time monitoring, and intelligent interaction
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from flask_socketio import SocketIO, emit, join_room, leave_room
from werkzeug.utils import secure_filename
import os
import json
import uuid
from datetime import datetime
from typing import Dict, Any
from threading import Lock, Timer
from conversational_agent import ConversationalInterviewAgent
from resume_parser import ResumeParser
from evaluator import ComprehensiveEvaluator
from resume_jd_matcher import ResumeJDMatcher
from groq_whisper_stt import GroqWhisperSTT

app = Flask(__name__, static_folder='../frontend', static_url_path='')
app.config['SECRET_KEY'] = 'your-secret-key-change-in-production'
CORS(app, resources={r"/*": {"origins": "*"}})

# Initialize SocketIO with async mode
socketio = SocketIO(
    app,
    cors_allowed_origins="*",
    async_mode='threading',
    logger=True,
    engineio_logger=True
)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'pdf', 'docx', 'doc'}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB

# DUMMY/TEST MODE - Disabled to always use actual resume parsing
# Set DUMMY_MODE environment variable to 'true' only if you need to test without Gemini API
DUMMY_MODE = False  # Force disabled

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Dummy resume data (only used if DUMMY_MODE explicitly enabled via environment)
DUMMY_RESUME_DATA = {
    'name': 'Alex Johnson',
    'email': 'alex.johnson@email.com',
    'phone': '+1-555-0123',
    'location': 'San Francisco, CA',
    'summary': 'Senior Full-Stack Engineer with 7+ years of experience building scalable web applications. Expertise in Python, React, AWS, and microservices architecture. Passionate about AI/ML integration and cloud-native solutions.',
    'skills': [
        'Python', 'JavaScript', 'TypeScript', 'React', 'Node.js',
        'AWS', 'Docker', 'Kubernetes', 'PostgreSQL', 'MongoDB',
        'FastAPI', 'Flask', 'Django', 'GraphQL', 'REST APIs',
        'TensorFlow', 'PyTorch', 'Machine Learning', 'CI/CD',
        'Git', 'Agile', 'System Design', 'Microservices'
    ],
    'experience': [
        {
            'company': 'TechCorp Inc',
            'role': 'Senior Software Engineer',
            'duration': 'Jan 2021 - Present',
            'description': 'Lead development of microservices architecture serving 10M+ users. Built ML-powered recommendation engine using Python and TensorFlow. Reduced API response time by 60% through caching optimization. Mentored 5 junior engineers.'
        },
        {
            'company': 'StartupXYZ',
            'role': 'Full-Stack Developer',
            'duration': 'Jun 2018 - Dec 2020',
            'description': 'Developed customer-facing web applications using React and Node.js. Implemented real-time features with WebSockets. Migrated monolith to microservices architecture on AWS. Achieved 99.9% uptime SLA.'
        },
        {
            'company': 'Digital Solutions Ltd',
            'role': 'Software Developer',
            'duration': 'Aug 2016 - May 2018',
            'description': 'Built RESTful APIs using Python Flask. Designed and optimized PostgreSQL databases. Implemented automated testing pipelines. Collaborated with product team on feature planning.'
        }
    ],
    'education': [
        {
            'degree': 'Bachelor of Science in Computer Science',
            'institution': 'University of California, Berkeley',
            'graduation_year': '2016',
            'gpa': '3.8/4.0'
        }
    ],
    'projects': [
        {
            'title': 'AI-Powered Interview Platform',
            'description': 'Built an automated interview system using LangChain, LangGraph, and Groq LLMs. Features include real-time voice transcription with Whisper, dynamic question generation, and comprehensive evaluation. Deployed on AWS ECS with 95% cost reduction.',
            'technologies': ['Python', 'LangChain', 'LangGraph', 'React', 'WebSockets', 'AWS', 'Docker']
        },
        {
            'title': 'Real-Time Analytics Dashboard',
            'description': 'Created a real-time data visualization platform processing 100K+ events per second. Used Apache Kafka for streaming, Redis for caching, and D3.js for interactive charts.',
            'technologies': ['Python', 'Kafka', 'Redis', 'React', 'D3.js', 'PostgreSQL']
        },
        {
            'title': 'E-commerce Recommendation Engine',
            'description': 'Developed collaborative filtering recommendation system increasing conversion by 35%. Implemented using PyTorch and deployed as a FastAPI microservice.',
            'technologies': ['Python', 'PyTorch', 'FastAPI', 'Docker', 'Kubernetes']
        }
    ],
    'certifications': [
        'AWS Certified Solutions Architect - Associate',
        'Google Cloud Professional Data Engineer'
    ],
    'languages': ['English (Native)', 'Spanish (Intermediate)'],
    'github': 'github.com/alexjohnson',
    'linkedin': 'linkedin.com/in/alexjohnson'
}

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Global storage for interview sessions
interview_sessions: Dict[str, Dict[str, Any]] = {}
session_lock = Lock()
engagement_timers: Dict[str, Timer] = {}

# Initialize components
resume_parser = ResumeParser()
resume_jd_matcher = ResumeJDMatcher()
whisper_stt = GroqWhisperSTT()


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    """Serve the main HTML page."""
    return send_from_directory(app.static_folder, 'index.html')


@app.route('/index_new.html')
def index_new():
    """Serve the new enhanced HTML page."""
    return send_from_directory(app.static_folder, 'index_new.html')


@app.route('/test')
def test_page():
    """Serve the test interview page (no resume upload needed)."""
    return send_from_directory(app.static_folder, 'test_interview.html')


@app.route('/api/test-interview', methods=['POST'])
def test_interview():
    """
    Create a test interview session with dummy resume data (no file upload needed).
    Perfect for frontend testing without Gemini API costs.
    """
    try:
        # Get interview parameters (or use defaults)
        data = request.get_json() if request.is_json else {}
        duration = data.get('duration', 10)  # Shorter default for testing
        job_description = data.get('job_description', '').strip()
        interview_type = data.get('interview_type', 'technical').lower()
        
        try:
            duration = int(duration)
            if duration < 5 or duration > 60:
                duration = 10
        except:
            duration = 10
        
        # Validate interview type
        if interview_type not in ['technical', 'managerial']:
            interview_type = 'technical'
        
        # Calculate target questions
        target_questions = max(5, min(12, duration // 3))
        
        # Create session with real resume data (test endpoint should not be used)
        # TODO: Remove this test endpoint or require actual resume upload
        print("⚠️ WARNING: Test endpoint used - this should require actual resume upload")
        session_id = str(uuid.uuid4())
        
        with session_lock:
            interview_sessions[session_id] = {
                'session_id': session_id,
                'resume_data': DUMMY_RESUME_DATA.copy(),  # Still using dummy for test endpoint
                'job_description': job_description,
                'interview_type': interview_type,
                'agent': None,
                'agent_state': None,
                'duration_minutes': duration,
                'target_questions': target_questions,
                'start_time': datetime.now().isoformat(),
                'status': 'ready',
                'file_path': None,  # No file in test mode
                'test_mode': True
            }
        
        print(f"⚠️ TEST ENDPOINT: Created session {session_id} with dummy resume (deprecated)")
        
        return jsonify({
            'session_id': session_id,
            'candidate_name': DUMMY_RESUME_DATA.get('name', 'Test Candidate'),
            'skills_found': len(DUMMY_RESUME_DATA.get('skills', [])),
            'target_questions': target_questions,
            'duration_minutes': duration,
            'interview_type': interview_type,
            'jd_provided': bool(job_description),
            'test_mode': True,
            'message': 'Test session created with dummy resume. No Gemini API costs!'
        }), 200
        
    except Exception as e:
        print(f"Error creating test session: {e}")
        return jsonify({'error': f'Failed to create test session: {str(e)}'}), 500


@app.route('/api/upload-resume', methods=['POST'])
def upload_resume():
    """
    Handle resume upload and parsing.
    Returns session_id for WebSocket connection
    """
    try:
        if 'resume' not in request.files:
            return jsonify({'error': 'No resume file provided'}), 400
        
        file = request.files['resume']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Only PDF and DOCX allowed'}), 400
        
        # Get interview parameters
        duration = request.form.get('duration', 20)
        job_description = request.form.get('job_description', '').strip()
        interview_type = request.form.get('interview_type', 'technical').lower()
        
        try:
            duration = int(duration)
            if duration < 5 or duration > 60:
                duration = 20
        except:
            duration = 20
        
        # Validate interview type
        if interview_type not in ['technical', 'managerial']:
            interview_type = 'technical'
        
        # Calculate target questions (more for longer interviews)
        target_questions = max(5, min(12, duration // 3))
        
        # Save file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        unique_filename = f"{timestamp}_{filename}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(file_path)
        
        # Parse resume using Gemini API
        print(f"📄 Parsing resume: {filename}")
        parsed_resume = resume_parser.parse_resume(file_path)
        
        # Log parsed resume details
        print(f"✅ Resume parsed successfully!")
        print(f"   Name: {parsed_resume.get('name', 'Not found')}")
        print(f"   Email: {parsed_resume.get('email', 'Not found')}")
        print(f"   Skills: {len(parsed_resume.get('skills', []))} found")
        print(f"   Experience: {len(parsed_resume.get('experience', []))} roles")
        print(f"   Projects: {len(parsed_resume.get('projects', []))} projects")
        print(f"   Education: {len(parsed_resume.get('education', []))} entries")
        print(f"   Seniority: {parsed_resume.get('seniority_level', 'Not detected')}")
        
        # Create session
        session_id = str(uuid.uuid4())
        
        with session_lock:
            interview_sessions[session_id] = {
                'session_id': session_id,
                'resume_data': parsed_resume,
                'job_description': job_description,
                'interview_type': interview_type,
                'agent': None,  # Will be initialized on socket connection
                'agent_state': None,
                'duration_minutes': duration,
                'target_questions': target_questions,
                'start_time': datetime.now().isoformat(),
                'status': 'ready',
                'file_path': file_path
            }
        
        return jsonify({
            'session_id': session_id,
            'candidate_name': parsed_resume.get('name', 'Candidate'),
            'skills_found': len(parsed_resume.get('skills', [])),
            'target_questions': target_questions,
            'duration_minutes': duration,
            'interview_type': interview_type,
            'jd_provided': bool(job_description),
            'message': 'Resume processed successfully. Connect via WebSocket to start interview.'
        }), 200
        
    except Exception as e:
        print(f"Error processing resume: {e}")
        return jsonify({'error': f'Failed to process resume: {str(e)}'}), 500


@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    print(f"Client connected: {request.sid}")
    emit('connection_response', {'status': 'connected', 'sid': request.sid})


@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print(f"Client disconnected: {request.sid}")


@socketio.on('join_interview')
def handle_join_interview(data):
    """
    Client joins interview session
    Initializes the LangGraph agent with memory management
    """
    session_id = data.get('session_id')
    
    if not session_id:
        emit('error', {'message': 'No session ID provided. Please upload your resume first.'})
        return
    
    if session_id not in interview_sessions:
        active_count = len(interview_sessions)
        emit('error', {
            'message': 'Session expired or invalid. Please upload your resume again to start a new interview.',
            'code': 'SESSION_NOT_FOUND',
            'active_sessions': active_count
        })
        return
    
    try:
        join_room(session_id)
        
        with session_lock:
            session = interview_sessions[session_id]
            
            # Initialize enhanced conversational agent with JD and interview type
            if session['agent'] is None:
                session['agent'] = ConversationalInterviewAgent()
                session['agent'].initialize_interview(
                    session['resume_data'],
                    session['target_questions'],
                    session['duration_minutes'],
                    session.get('job_description', ''),
                    session.get('interview_type', 'technical')
                )
                session['start_time'] = datetime.now()
                
                jd_status = "with JD" if session.get('job_description') else "without JD"
                print(f"🧠 {session.get('interview_type', 'technical').upper()} interview agent initialized for {session_id} {jd_status}")
            
            session['status'] = 'in_progress'
            session['last_activity'] = datetime.now()
        
        emit('joined_interview', {
            'session_id': session_id,
            'message': 'Interview started with real-time conversation monitoring'
        })
        
        # Start the interview
        socketio.start_background_task(start_interview, session_id)
        
    except Exception as e:
        print(f"❌ Error joining interview: {e}")
        emit('error', {'message': str(e)})


def start_interview(session_id):
    """Start interview and send first question"""
    try:
        with session_lock:
            session = interview_sessions[session_id]
            agent = session['agent']
        
        print(f"🎯 Generating first question for {session_id}")
        
        # Generate first question
        first_question = agent.generate_first_question()
        
        # Send to client
        socketio.emit('new_question', {
            'question': first_question,
            'question_number': 1,
            'total_questions': agent.target_questions,
            'time_remaining': agent.get_time_remaining(),
            'topic': agent.current_state.get('current_topic', 'introduction'),
            'audio': None
        }, room=session_id)
        
        # Start engagement timer
        start_engagement_timer(session_id)
        
        print(f"✅ First question sent to {session_id}")
        
    except Exception as e:
        print(f"❌ Error starting interview: {e}")
        socketio.emit('error', {'message': str(e)}, room=session_id)


def start_engagement_timer(session_id):
    """Start timer to check if candidate is still engaged"""
    def check_engagement():
        try:
            with session_lock:
                if session_id not in interview_sessions:
                    return
                
                session = interview_sessions[session_id]
                agent = session['agent']
            
            # Check if we should prompt engagement
            if agent.should_prompt_engagement():
                prompt = agent.generate_engagement_prompt()
                
                socketio.emit('engagement_check', {
                    'message': prompt,
                    'time_elapsed': agent.get_question_elapsed_time()
                }, room=session_id)
                
                print(f"⏰ Engagement check sent to {session_id}")
        
        except Exception as e:
            print(f"❌ Error in engagement check: {e}")
    
    # Schedule check after silence threshold
    timer = Timer(20, check_engagement)
    timer.start()
    engagement_timers[session_id] = timer



@socketio.on('end_interview')
def handle_end_interview(data):
    """
    Handle early interview termination with memory cleanup
    """
    session_id = data.get('session_id')
    
    if not session_id or session_id not in interview_sessions:
        emit('error', {'message': 'Invalid session ID'})
        return
    
    try:
        with session_lock:
            session = interview_sessions[session_id]
            agent = session.get('agent')
            
            # Log final memory stats before cleanup
            if agent:
                final_stats = agent.get_memory_statistics()
                print(f"📊 Final memory stats for {session_id}: {final_stats}")
                
                # Clear memory
                agent.memory_manager.clear()
                print(f"🧹 Memory cleared for {session_id}")
            
            session['status'] = 'ended'
        
        emit('interview_ended', {
            'message': 'Interview ended successfully',
            'session_id': session_id
        })
        
    except Exception as e:
        print(f"Error ending interview: {e}")
        emit('error', {'message': str(e)})



def process_answer(session_id, answer):
    """Process answer using LangGraph state machine"""
    try:
        with session_lock:
            session = interview_sessions[session_id]
            agent = session['agent']
            session['last_activity'] = datetime.now()
        
        print(f"💬 Processing answer for {session_id}: {answer[:50]}...")
        
        # Use LangGraph workflow to process answer
        result = agent.process_answer_langgraph(answer)
        
        print(f"🧠 Next action: {result.get('next_action', 'continue')}")
        print(f"🎯 Question type: {result.get('question_type', 'normal')}")
        
        # Check if interview is complete
        if result.get('interview_complete', False):
            ending = result.get('ending_message', 'Thank you for your time!')
            reason = result.get('completion_reason', 'complete')
            
            socketio.emit('interview_complete', {
                'message': ending,
                'reason': reason
            }, room=session_id)
            
            # Start evaluation
            socketio.start_background_task(generate_evaluation, session_id)
            return
        
        # Get the next question from result
        next_question = result.get('next_question', result.get('question', ''))
        question_type = result.get('question_type', 'normal')
        
        if not next_question:
            print(f"❌ No question generated for {session_id}")
            return
        
        # Get statistics
        stats = agent.get_conversation_statistics()
        
        # ⚡ VOICE-OPTIMIZED: Get conversational response for natural interaction
        conversational_response = agent.current_state.get('current_conversational_response', '')
        
        # Prepare question payload
        question_payload = {
            'question': next_question,
            'conversational_response': conversational_response,  # Natural acknowledgment
            'question_number': agent.questions_asked_count,
            'total_questions': agent.target_questions,
            'time_remaining': agent.get_time_remaining(),
            'topic': agent.current_state.get('current_topic', 'general'),
            'is_follow_up': question_type == 'follow_up',
            'is_clarification': question_type == 'clarification',
            'is_image_question': question_type == 'image',
            'audio': None,
            'stats': stats
        }
        
        # Add encouragement message if present
        if question_type == 'encouragement':
            question_payload['encouragement_message'] = result.get('encouragement_message', '')
        
        # Send next question
        socketio.emit('new_question', question_payload, room=session_id)
        
        # Restart engagement timer
        start_engagement_timer(session_id)
        
    except Exception as e:
        print(f"❌ Error processing answer: {e}")
        import traceback
        traceback.print_exc()
        socketio.emit('error', {'message': str(e)}, room=session_id)


def generate_evaluation(session_id):
    """Generate final evaluation"""
    try:
        with session_lock:
            session = interview_sessions[session_id]
            agent = session['agent']
            resume_data = session['resume_data']
        
        evaluator = ComprehensiveEvaluator()
        
        # Get conversation data from agent
        questions = agent.current_state.get('questions_asked', [])
        answers = agent.current_state.get('answers_received', [])
        
        print(f"📊 Evaluating {len(questions)} questions and {len(answers)} answers")
        
        # Get JD and interview type from session
        job_description = session.get('job_description', '')
        interview_type = session.get('interview_type', 'technical')
        
        # Evaluate with JD context
        evaluation = evaluator.evaluate_full_interview(
            resume_data,
            questions,
            answers,
            [],  # No partial evaluations in new system
            job_description,
            interview_type
        )
        
        # Add conversation statistics
        evaluation['conversation_stats'] = agent.get_conversation_statistics()
        
        with session_lock:
            session['final_evaluation'] = evaluation
            session['status'] = 'completed'
        
        socketio.emit('evaluation_ready', {
            'evaluation': evaluation
        }, room=session_id)
        
        print(f"✅ Evaluation complete for {session_id}")
        
    except Exception as e:
        print(f"❌ Error generating evaluation: {e}")
        import traceback
        traceback.print_exc()
        socketio.emit('error', {'message': str(e)}, room=session_id)


@socketio.on('submit_answer')
def handle_submit_answer(data):
    """Process answer with intent detection and intelligent response"""
    session_id = data.get('session_id')
    answer = data.get('answer', '').strip()
    
    if not session_id or session_id not in interview_sessions:
        emit('error', {'message': 'Invalid session'})
        return
    
    if not answer:
        emit('error', {'message': 'Answer cannot be empty'})
        return
    
    # Cancel engagement timer
    if session_id in engagement_timers:
        engagement_timers[session_id].cancel()
        del engagement_timers[session_id]
    
    # Process in background
    socketio.start_background_task(process_answer, session_id, answer)


@socketio.on('interrupt_agent')
def handle_interrupt(data):
    """Handle when candidate interrupts the agent while speaking"""
    session_id = data.get('session_id')
    interruption_text = data.get('text', '')
    
    if not session_id or session_id not in interview_sessions:
        return
    
    try:
        with session_lock:
            session = interview_sessions[session_id]
            agent = session['agent']
        
        # Handle interruption
        response = agent.handle_interruption(interruption_text)
        
        # Send immediate response
        socketio.emit('interruption_response', {
            'response': response,
            'acknowledged': True
        }, room=session_id)
        
        print(f"🚨 Interruption handled for {session_id}")
        
    except Exception as e:
        print(f"❌ Error handling interruption: {e}")


@socketio.on('candidate_still_here')
def handle_still_here(data):
    """Acknowledge candidate is still present after engagement check"""
    session_id = data.get('session_id')
    
    if session_id in interview_sessions:
        with session_lock:
            interview_sessions[session_id]['last_activity'] = datetime.now()
        
        emit('acknowledgment', {'message': 'Great! Take your time.'})


@socketio.on('end_interview')
def handle_end_interview(data):
    """Handle early interview termination"""
    session_id = data.get('session_id')
    
    if not session_id or session_id not in interview_sessions:
        emit('error', {'message': 'Invalid session ID'})
        return
    
    try:
        # Cancel engagement timer
        if session_id in engagement_timers:
            engagement_timers[session_id].cancel()
            del engagement_timers[session_id]
        
        with session_lock:
            session = interview_sessions[session_id]
            session['status'] = 'ended'
        
        emit('interview_ended', {
            'message': 'Interview ended successfully',
            'session_id': session_id
        })
        
    except Exception as e:
        print(f"❌ Error ending interview: {e}")
        emit('error', {'message': str(e)})




@socketio.on('submit_answer')
def handle_submit_answer(data):
    """
    Handle user answer submission and continue interview
    """
    session_id = data.get('session_id')
    answer = data.get('answer', '').strip()
    
    if not session_id or session_id not in interview_sessions:
        emit('error', {'message': 'Invalid session ID'})
        return
    
    if not answer:
        emit('error', {'message': 'Answer cannot be empty'})
        return
    
    # Cancel engagement timer
    if session_id in engagement_timers:
        engagement_timers[session_id].cancel()
        del engagement_timers[session_id]
    
    # Process in background
    socketio.start_background_task(process_answer, session_id, answer)


@socketio.on('request_evaluation')
def handle_request_evaluation(data):
    """Client requests the final evaluation results"""
    session_id = data.get('session_id')
    
    if not session_id or session_id not in interview_sessions:
        emit('error', {'message': 'Invalid session ID'})
        return
    
    session = interview_sessions[session_id]
    
    if 'final_evaluation' in session:
        emit('evaluation_ready', {
            'evaluation': session['final_evaluation']
        })
    else:
        emit('error', {'message': 'Evaluation not ready yet'})


@app.route('/api/session/<session_id>/stats', methods=['GET'])
def get_session_stats(session_id):
    """Get conversation statistics for a session"""
    if session_id not in interview_sessions:
        return jsonify({'error': 'Session not found'}), 404
    
    try:
        with session_lock:
            session = interview_sessions[session_id]
            agent = session.get('agent')
        
        if not agent:
            return jsonify({'error': 'Interview not started'}), 400
        
        stats = agent.get_conversation_statistics()
        
        return jsonify(stats), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/transcribe-audio', methods=['POST'])
def transcribe_audio():
    """
    Transcribe audio using Groq Whisper
    Expects: audio file in request.files['audio']
    Returns: transcribed text
    """
    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        
        audio_file = request.files['audio']
        
        if audio_file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Read audio bytes
        audio_bytes = audio_file.read()
        
        # Transcribe using Groq Whisper
        result = whisper_stt.transcribe_from_bytes(
            audio_bytes,
            filename=audio_file.filename or 'audio.webm',
            language='en'
        )
        
        if 'error' in result:
            return jsonify({'error': result['error']}), 500
        
        return jsonify({
            'text': result['text'],
            'language': result.get('language', 'en'),
            'duration': result.get('duration', 0)
        }), 200
        
    except Exception as e:
        print(f"Transcription error: {e}")
        return jsonify({'error': f'Transcription failed: {str(e)}'}), 500


@app.route('/api/analyze-resume-jd', methods=['POST'])
def analyze_resume_jd():
    """
    Analyze resume against job description
    Expects: session_id and job_description in JSON body
    Returns: comprehensive matching analysis
    """
    try:
        data = request.get_json()
        session_id = data.get('session_id')
        job_description = data.get('job_description', '').strip()
        
        if not session_id:
            return jsonify({'error': 'session_id required'}), 400
        
        if not job_description:
            return jsonify({'error': 'job_description required'}), 400
        
        if session_id not in interview_sessions:
            return jsonify({'error': 'Invalid session'}), 404
        
        with session_lock:
            session = interview_sessions[session_id]
            resume_data = session['resume_data']
        
        # Perform analysis
        analysis = resume_jd_matcher.analyze_resume_vs_jd(
            resume_data,
            job_description
        )
        
        return jsonify(analysis), 200
        
    except Exception as e:
        print(f"Resume-JD analysis error: {e}")
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500


@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'message': 'Enhanced Conversational Interview Agent',
        'features': [
            'Real-time context awareness',
            'Job description integration',
            'Technical/Managerial interview modes',
            'Groq Whisper STT',
            'Resume-JD matching',
            'Memory with summarization',
            'Intent detection',
            'Time monitoring',
            'Interrupt handling',
            'Adaptive questioning'
        ],
        'active_sessions': len(interview_sessions)
    }), 200


@app.route('/api/debug/sessions', methods=['GET'])
def debug_sessions():
    """Debug endpoint to view active session IDs"""
    session_info = []
    for sid, session in interview_sessions.items():
        agent = session.get('agent')
        session_info.append({
            'session_id': sid,
            'status': session.get('status', 'unknown'),
            'candidate_name': session.get('resume_data', {}).get('name', 'Unknown'),
            'questions_asked': agent.questions_asked_count if agent else 0,
            'start_time': session.get('start_time', datetime.now()).isoformat() if session.get('start_time') else 'unknown',
            'time_remaining': agent.get_time_remaining() if agent else 0
        })
    
    return jsonify({
        'total_sessions': len(interview_sessions),
        'sessions': session_info
    }), 200



if __name__ == '__main__':
    print("=" * 70)
    print("🎤 Enhanced Conversational Interview Agent")
    print("=" * 70)
    print("Features:")
    print("  ✓ Real-time context awareness with memory summarization")
    print("  ✓ Intent detection (clarification, skip, confusion)")
    print("  ✓ Time monitoring per question and overall")
    print("  ✓ Intelligent interrupt handling")
    print("  ✓ Adaptive questioning based on time remaining")
    print("  ✓ Engagement checks for silent periods")
    print()
    print("Environment:")
    print("  - GROQ_API_KEY: Conversational responses (Groq Llama)")
    print("  - GEMINI_API_KEY: Reasoning & evaluation (Gemini)")
    print("=" * 70)
    
    socketio.run(
        app,
        debug=False,
        host='0.0.0.0',
        port=5000,
        allow_unsafe_werkzeug=True,
        use_reloader=False
    )