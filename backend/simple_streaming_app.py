"""
Simple Streaming App - Uses the simple autonomous agent
Works with existing frontend without changes
"""

import os

# Suppress gRPC/Abseil warnings (harmless logging from Groq client)
os.environ['GRPC_VERBOSITY'] = 'ERROR'
os.environ['GLOG_minloglevel'] = '2'

import uuid
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory
from flask_socketio import SocketIO, emit, join_room
from flask_cors import CORS
from werkzeug.utils import secure_filename
import logging

from simple_agent import SimpleInterviewAgent
from resume_parser import ResumeParser
from groq_whisper_stt import GroqWhisperSTT

# Setup
app = Flask(__name__, static_folder='../frontend', static_url_path='')
app.config['SECRET_KEY'] = 'dev-secret-key'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Storage
sessions = {}  # session_id -> {agent, resume_data, jd, start_time, duration}

# Resume parser
resume_parser = ResumeParser()

# STT handler
try:
    stt_handler = GroqWhisperSTT()
except Exception as e:
    logger.warning(f"⚠️ STT handler initialization failed: {e}")
    stt_handler = None

# Allowed files
ALLOWED_EXTENSIONS = {'pdf', 'docx', 'doc'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Routes
@app.route('/')
def index():
    return send_from_directory('../frontend', 'index.html')

@app.route('/index_new.html')
def index_new():
    return send_from_directory('../frontend', 'index_new.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('../frontend', path)

@app.route('/api/transcribe-audio', methods=['POST'])
def transcribe_audio_endpoint():
    """Transcribe audio using Groq Whisper"""
    try:
        if not stt_handler:
            return jsonify({'error': 'STT service not available'}), 503
        
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file'}), 400
        
        audio_file = request.files['audio']
        if audio_file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Read audio bytes
        audio_bytes = audio_file.read()
        
        # Transcribe using Groq Whisper
        result = stt_handler.transcribe_from_bytes(
            audio_bytes=audio_bytes,
            filename=audio_file.filename or 'audio.webm',
            language='en'
        )
        
        if result.get('text'):
            return jsonify({'transcription': result['text']})
        else:
            error_msg = result.get('error', 'Transcription failed')
            return jsonify({'error': error_msg}), 500
            
    except Exception as e:
        logger.error(f"Transcription error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/upload-resume', methods=['POST'])
def upload_resume():
    """Upload and parse resume"""
    try:
        if 'resume' not in request.files:
            return jsonify({'error': 'No resume file'}), 400
        
        file = request.files['resume']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Use PDF or DOCX'}), 400
        
        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        file.save(filepath)
        
        # Get interview config (support both naming conventions)
        interview_type = request.form.get('interviewType') or request.form.get('interview_type', 'technical')
        seniority_level = request.form.get('seniorityLevel') or request.form.get('seniority_level', 'mid')
        duration = int(request.form.get('interviewDuration') or request.form.get('duration', 20))
        job_description = request.form.get('jobDescription') or request.form.get('job_description', '')
        
        logger.info(f"🎯 Interview config: type={interview_type}, seniority={seniority_level}, duration={duration}min")
        
        # Parse resume
        logger.info(f"📄 Parsing resume: {filename}")
        resume_data = resume_parser.parse_resume(filepath)
        logger.info(f"✅ Resume parsed successfully!")
        logger.info(f"   Name: {resume_data.get('name', 'Unknown')}")
        logger.info(f"   Skills: {len(resume_data.get('skills', []))} found")
        logger.info(f"   Experience: {len(resume_data.get('experience', []))} roles")
        logger.info(f"   Projects: {len(resume_data.get('projects', []))} projects")
        
        # Create session
        session_id = str(uuid.uuid4())
        sessions[session_id] = {
            'agent': None,  # Will be created when interview starts
            'resume_data': resume_data,
            'job_description': job_description,
            'interview_type': interview_type,
            'seniority_level': seniority_level,
            'duration_minutes': duration,
            'start_time': None,
            'last_activity': None,  # Track user activity
            'pending_confirmation': False  # Track if waiting for end confirmation
        }
        
        return jsonify({
            'session_id': session_id,
            'message': 'Resume uploaded successfully',
            'candidate_name': resume_data.get('name', 'Unknown'),
            'skills_count': len(resume_data.get('skills', [])),
            'experience_count': len(resume_data.get('experience', [])),
            'projects_count': len(resume_data.get('projects', []))
        })
        
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        return jsonify({'error': str(e)}), 500

# SocketIO Events
@socketio.on('connect')
def handle_connect():
    logger.info(f"Client connected: {request.sid}")
    emit('connection_response', {'status': 'connected', 'sid': request.sid})

@socketio.on('disconnect')
def handle_disconnect():
    logger.info(f"Client disconnected: {request.sid}")

@socketio.on('join_interview')
def handle_join_interview(data):
    """Start interview session"""
    session_id = data.get('session_id')
    
    if not session_id or session_id not in sessions:
        emit('error', {'message': 'Invalid session'})
        return
    
    join_room(session_id)
    
    session = sessions[session_id]
    
    # Create agent with interview mode and seniority
    groq_key = os.getenv('GROQ_API_KEY')
    if not groq_key:
        logger.error("❌ GROQ_API_KEY not found in environment variables")
        emit('error', {'message': 'Server configuration error: GROQ_API_KEY not set'})
        return
    
    # Get seniority from resume_data (parsed by resume_parser), fallback to session config
    seniority_from_resume = session['resume_data'].get('seniority_level', 'Mid')
    # Normalize to lowercase for agent
    seniority_level = seniority_from_resume.lower() if seniority_from_resume else 'mid'
    
    session['agent'] = SimpleInterviewAgent(
        groq_api_key=groq_key,
        interview_mode=session['interview_type'],
        seniority_level=seniority_level
    )
    session['start_time'] = datetime.now()
    session['last_activity'] = datetime.now()
    
    logger.info(f"🧠 {session['interview_type'].upper()} interview agent initialized for {seniority_level.upper()} level (from resume) ({session_id})")
    
    emit('joined_interview', {
        'session_id': session_id,
        'message': 'Interview started - truly autonomous agent!'
    })
    
    # Generate first question
    logger.info(f"🎯 Generating first question for {session_id}")
    
    try:
        result = session['agent'].start_interview(
            resume_data=session['resume_data'],
            job_description=session['job_description']
        )
        
        # Send to frontend
        emit('new_question', {
            'question': result['question'],
            'question_number': 1,
            'total_questions': 8,  # Estimate, will be dynamic
            'time_remaining': session['duration_minutes'] * 60,
            'topic': result['topic'],
            'audio': None
        }, room=session_id)
        
        logger.info(f"✅ First question sent to {session_id}")
        
    except Exception as e:
        logger.error(f"First question generation failed: {e}")
        emit('error', {'message': 'Failed to generate first question'})

@socketio.on('submit_answer')
def handle_submit_answer(data):
    """Handle user's answer"""
    session_id = data.get('session_id')
    answer = data.get('answer', '')
    
    if not session_id or session_id not in sessions:
        emit('error', {'message': 'Invalid session'})
        return
    
    session = sessions[session_id]
    agent = session['agent']
    
    if not agent:
        emit('error', {'message': 'Agent not initialized'})
        return
    
    logger.info(f"💬 Processing answer for {session_id}: {answer[:50]}...")
    
    # Reset last activity time
    session['last_activity'] = datetime.now()
    
    try:
        # Calculate time remaining
        elapsed = (datetime.now() - session['start_time']).total_seconds()
        time_remaining = max(0, session['duration_minutes'] * 60 - elapsed)
        time_limit_reached = time_remaining <= 0
        
        # LLM processes answer and decides next action
        result = agent.handle_answer(
            answer=answer,
            resume_data=session['resume_data'],
            job_description=session['job_description'],
            time_limit_reached=time_limit_reached
        )
        
        # Check if interview should end
        if result['should_end'] or time_remaining <= 0:
            logger.info(f"🎯 Interview complete for {session_id}")
            
            emit('interview_complete', {
                'message': 'Thank you! That completes the interview.',
                'reason': 'agent_decision' if result['should_end'] else 'time_limit'
            }, room=session_id)
            
            # Start evaluation (uses Gemini evaluator if available)
            evaluation = agent.evaluate_interview(
                resume_data=session['resume_data'],
                job_description=session['job_description']
            )
            
            # Format for frontend - handle both Gemini and Groq evaluator outputs
            scores = evaluation.get('scores', {})
            eval_data = {
                'overall_score': evaluation.get('overall_score', scores.get('overall_score', 0)),
                'grade': evaluation.get('grade', 'N/A'),
                'scores': {
                    'technical_competency': scores.get('technical_competency', 0),
                    'communication_skills': scores.get('communication_skills', 0),
                    'experience_alignment': scores.get('experience_alignment', 0),
                    'critical_thinking': scores.get('critical_thinking', 0)
                },
                'summary': evaluation.get('summary', ''),
                'strengths': evaluation.get('strengths', []),
                'areas_for_improvement': evaluation.get('areas_for_improvement', evaluation.get('improvements', [])),
                'recommendation': evaluation.get('recommendation', ''),
                'recommendation_reasoning': evaluation.get('recommendation_reasoning', ''),
                'candidate_name': session['resume_data'].get('name', 'Unknown'),
                'interview_type': session['interview_type'],
                'seniority_level': evaluation.get('seniority_level', 'unknown'),
                'total_questions': evaluation.get('total_questions', result['questions_asked']),
                'total_answers': evaluation.get('total_answers', result['questions_asked']),
                # Additional fields from Gemini evaluator
                'standout_moments': evaluation.get('standout_moments', []),
                'concerns': evaluation.get('concerns', []),
                'next_steps': evaluation.get('next_steps', []),
                'detailed_topic_performance': evaluation.get('detailed_topic_performance', []),
                'jd_provided': evaluation.get('jd_provided', bool(session['job_description'])),
                'jd_alignment_score': evaluation.get('jd_alignment_score'),
                'jd_gaps': evaluation.get('jd_gaps', []),
                'jd_strengths': evaluation.get('jd_strengths', []),
                # Analytics and visualizations
                'analytics': evaluation.get('analytics', {}),
                'visualizations': evaluation.get('visualizations', {})
            }
            
            emit('evaluation_ready', {'evaluation': eval_data}, room=session_id)
            
            logger.info(f"✅ Evaluation complete for {session_id} (Grade: {eval_data['grade']})")
            return
        
        # Send next question with conversational response
        emit('new_question', {
            'question': result['response'],
            'conversational_response': None,  # Already included in response
            'question_number': result['questions_asked'] + 1,
            'total_questions': 8,
            'time_remaining': int(time_remaining),
            'topic': result.get('topic', 'general'),
            'is_follow_up': result['action'] == 'follow_up',
            'audio': None,
            'stats': {
                'total_questions_asked': result['questions_asked'],
                'topics_discussed': agent.get_topics_covered(),
                'time_remaining': int(time_remaining)
            }
        }, room=session_id)
        
        logger.info(f"🧠 Next action: {result['action']}")
        
    except Exception as e:
        logger.error(f"Answer processing failed: {e}", exc_info=True)
        emit('error', {'message': 'Failed to process answer'})

@socketio.on('end_interview')
def handle_end_interview(data):
    """End interview early"""
    session_id = data.get('session_id')
    
    if not session_id or session_id not in sessions:
        return
    
    logger.info(f"🛑 Ending interview early: {session_id}")
    
    session = sessions[session_id]
    agent = session['agent']
    
    if agent:
        # Generate evaluation (uses Gemini evaluator if available)
        evaluation = agent.evaluate_interview(
            resume_data=session['resume_data'],
            job_description=session['job_description']
        )
        
        # Format for frontend - handle both Gemini and Groq evaluator outputs
        scores = evaluation.get('scores', {})
        eval_data = {
            'overall_score': evaluation.get('overall_score', scores.get('overall_score', 0)),
            'grade': evaluation.get('grade', 'N/A'),
            'scores': {
                'technical_competency': scores.get('technical_competency', 0),
                'communication_skills': scores.get('communication_skills', 0),
                'experience_alignment': scores.get('experience_alignment', 0),
                'critical_thinking': scores.get('critical_thinking', 0)
            },
            'summary': evaluation.get('summary', ''),
            'strengths': evaluation.get('strengths', []),
            'areas_for_improvement': evaluation.get('areas_for_improvement', evaluation.get('improvements', [])),
            'recommendation': evaluation.get('recommendation', ''),
            'recommendation_reasoning': evaluation.get('recommendation_reasoning', ''),
            'candidate_name': session['resume_data'].get('name', 'Unknown'),
            'interview_type': session['interview_type'],
            'seniority_level': evaluation.get('seniority_level', 'unknown'),
            'standout_moments': evaluation.get('standout_moments', []),
            'concerns': evaluation.get('concerns', []),
            'next_steps': evaluation.get('next_steps', []),
            'jd_provided': evaluation.get('jd_provided', bool(session['job_description'])),
            'jd_alignment_score': evaluation.get('jd_alignment_score'),
            'jd_gaps': evaluation.get('jd_gaps', []),
            'jd_strengths': evaluation.get('jd_strengths', []),
            # Analytics and visualizations
            'analytics': evaluation.get('analytics', {}),
            'visualizations': evaluation.get('visualizations', {})
        }
        
        emit('evaluation_ready', {'evaluation': eval_data}, room=session_id)
        logger.info(f"✅ Early end evaluation complete for {session_id} (Grade: {eval_data['grade']})")

@socketio.on('user_interrupted')
def handle_user_interrupted(data):
    """Handle user interruption (spacebar press)"""
    # Simple agent doesn't need special handling - just acknowledge
    logger.info("User interrupted (spacebar)")

@socketio.on('check_inactivity')
def handle_check_inactivity(data):
    """Check if user has been inactive and send prompt"""
    session_id = data.get('session_id')
    
    if not session_id or session_id not in sessions:
        return
    
    session = sessions[session_id]
    agent = session.get('agent')
    
    if not agent or not session.get('last_activity'):
        return
    
    # Calculate inactivity time
    inactive_seconds = (datetime.now() - session['last_activity']).total_seconds()
    
    # Only prompt if inactive for more than 30 seconds
    if inactive_seconds > 30:
        prompt = agent.generate_inactivity_prompt(int(inactive_seconds))
        
        logger.info(f"⏰ User inactive for {int(inactive_seconds)}s - sending prompt")
        
        emit('inactivity_prompt', {
            'message': prompt,
            'inactive_seconds': int(inactive_seconds)
        }, room=session_id)



if __name__ == '__main__':
    # Ensure upload folder exists
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    
    logger.info("🚀 Starting Simple Streaming Interview Server...")
    logger.info("📍 Open http://localhost:5000 in your browser")
    
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)
