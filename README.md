# 🎤 AI Interview Agent v2.0

> **⚠️ IMPORTANT: This is version 2.0 with major enhancements. See [MIGRATION_GUIDE.md](MIGRATION_GUIDE.md) if upgrading from v1.0**

A comprehensive AI-powered interview system with advanced features including Job Description-based interviews, Groq Whisper STT, Resume-JD matching, and dynamic image-based questions.

## 🚀 Quick Start

**New to this project?** See [QUICKSTART.md](QUICKSTART.md) for 5-minute setup.

**Upgrading from v1.0?** See [MIGRATION_GUIDE.md](MIGRATION_GUIDE.md) for migration steps.

**Full Documentation:** [PRODUCTION_README.md](PRODUCTION_README.md) (comprehensive guide)

---

## ✨ New Features (v2.0)

### 🎯 Major Enhancements

1. **📋 Optional Job Description Based Interviews**

   - 70% of questions assess JD requirements
   - 30% from resume (proof-based skills)
   - JD alignment scoring in evaluation

2. **🎙️ Groq Whisper STT with Voice Activity Detection**

   - Automatic voice detection and auto-submit (1.5s silence)
   - Groq Whisper API (`whisper-large-v3`)
   - Auto-cut when user speaks

3. **🤝 Resume-JD Matching (Standalone Feature)**

   - ATS Score & Feasibility Score
   - Missing keywords detection
   - Skills gap analysis with suggestions
   - Accessible at `/resume_matcher.html`

4. **💼 Technical/Managerial Interview Modes**

   - Toggle switch for interview type selection
   - Type-specific question strategies
   - Customized evaluation criteria

5. **🖼️ Dynamic Image-Based Questions (POC)**

   - Only for technical interviews
   - Max 1-2 questions per interview
   - Based on answer quality trend
   - Asks for architecture/diagram descriptions

6. **📊 Enhanced Evaluator**

   - Proper A-F grading (A:90-100, B:80-89, C:70-79, D:60-69, F:0-59)
   - JD alignment score (if JD provided)
   - JD gaps and strengths analysis

7. **🎨 Neon Green Theme**
   - Black background with neon green accents
   - No emojis (professional appearance)
   - Conversation-style display ([AGENT]/[YOU])
   - No question numbers

---

## 📖 Documentation

| Document                   | Purpose                                  | Link                                                   |
| -------------------------- | ---------------------------------------- | ------------------------------------------------------ |
| **Quick Start**            | 5-minute setup guide                     | [QUICKSTART.md](QUICKSTART.md)                         |
| **Production Guide**       | Comprehensive documentation (500+ lines) | [PRODUCTION_README.md](PRODUCTION_README.md)           |
| **Implementation Summary** | Detailed implementation breakdown        | [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md) |
| **Migration Guide**        | v1.0 → v2.0 upgrade steps                | [MIGRATION_GUIDE.md](MIGRATION_GUIDE.md)               |
| **Project Status**         | Complete feature status                  | [PROJECT_STATUS.md](PROJECT_STATUS.md)                 |

---

## 🏆 Core Features (v1.0 + v2.0)

- ✅ **Resume Parsing**: PDF/DOCX extraction
- ✅ **AI Question Generation**: LangGraph state machine
- ✅ **Voice Interaction**: Groq Whisper STT + TTS
- ✅ **Real-time Evaluation**: A-F grading system
- ✅ **JD-Based Interviews**: 70/30 split logic
- ✅ **Resume-JD Matching**: Standalone analysis
- ✅ **Dual Interview Modes**: Technical/Managerial
- ✅ **Image Questions**: Dynamic technical depth
- ✅ **Neon Theme**: Professional black/green UI
- ✅ **State Persistence**: SQLite checkpointing
- ✅ **Memory Management**: Semantic duplicate detection

## 🏗️ Architecture

```
Frontend (Neon Green Theme)
├── index_new.html (Main upload + JD + toggle)
├── resume_matcher.html (JD matching analysis)
├── streaming_script_new.js (VAD + Whisper STT)
└── neon_theme.css (Black/green styling)
           │
           │ Socket.IO + REST
           ▼
Backend (Flask + LangGraph)
├── streaming_app.py (API + WebSocket)
├── langgraph_agent.py (Interview state machine)
├── memory_manager.py (Duplicate detection)
├── evaluator.py (A-F grading + JD alignment)
├── resume_jd_matcher.py (Gemini JD analysis)
└── groq_whisper_stt.py (Whisper transcription)
           │
           │ API Calls
           ▼
External Services
├── Groq API (Whisper STT + Conversational LLM)
├── Google Gemini (Reasoning + Image Gen POC)
└── SQLite (State persistence)
```

**Detailed Architecture:** See [PRODUCTION_README.md](PRODUCTION_README.md#system-architecture)

---

## 📋 Prerequisites

- **Python 3.10+** (required for latest features)
- **Groq API Key** ([Get it here](https://console.groq.com/keys))
- **Google Gemini API Key** ([Get it here](https://aistudio.google.com/app/apikey))
- **Modern Browser** (Chrome/Edge for voice features)

---

## 🚀 Installation (5 Minutes)

### 1. Clone Repository

```bash
git clone <repository-url>
cd interviewer
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API Keys

Create `.env` file:

```env
GROQ_API_KEY=your_groq_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
```

### 4. Start Server

```bash
python backend/streaming_app.py
```

Server runs at: `http://localhost:5000`

### 5. Open Browser

- **Main Interview**: http://localhost:5000/index_new.html
- **Resume-JD Matcher**: http://localhost:5000/resume_matcher.html

**Detailed Setup:** See [QUICKSTART.md](QUICKSTART.md)

---

## 📖 Usage Guide

### Interview Flow

#### 1. Upload & Configure

- Select resume file (PDF/DOCX)
- **Optional:** Paste job description
- Toggle Technical/Managerial mode
- Set duration (default: 20 min)
- Click **[START INTERVIEW]**

#### 2. During Interview

- Listen to agent's question
- Click **[START RECORDING]**
- Speak your answer
- **Auto-submit after 1.5s silence**
- Conversation displays with [AGENT]/[YOU] labels

#### 3. View Results

- Overall score + A-F grade
- Category scores (animated bars)
- Strengths, improvements, recommendations
- **JD alignment score** (if JD provided)
- Next steps

### Resume-JD Matching

1. Open `/resume_matcher.html`
2. Upload resume + paste JD
3. Click **[ANALYZE MATCH]**
4. View scores, keywords, gaps, suggestions

**Detailed Usage:** See [PRODUCTION_README.md](PRODUCTION_README.md#usage-guide)

---

## 🔧 Configuration

### Key Settings

```python
# Interview settings
DEFAULT_DURATION = 20  # minutes
TARGET_QUESTIONS = 8
SILENCE_THRESHOLD = 1500  # ms for VAD

# Memory settings
SIMILARITY_THRESHOLD = 0.70  # duplicate detection
MAX_TOPIC_DEPTH = 3

# Grading scale
A: 90-100, B: 80-89, C: 70-79, D: 60-69, F: 0-59
```

**Full Configuration:** See [PRODUCTION_README.md](PRODUCTION_README.md#configuration)

---

## 🎯 API Endpoints

| Endpoint                 | Method | Description                         |
| ------------------------ | ------ | ----------------------------------- |
| `/api/upload-resume`     | POST   | Upload resume + JD + interview type |
| `/api/transcribe-audio`  | POST   | Whisper STT transcription           |
| `/api/analyze-resume-jd` | POST   | Resume-JD matching analysis         |

**Socket.IO Events:**

- `join_interview`, `submit_answer`, `request_evaluation`
- `new_question`, `interview_complete`, `evaluation_ready`

**Full API Reference:** See [PRODUCTION_README.md](PRODUCTION_README.md#api-endpoints)

---

## 📁 Project Structure

```
interviewer/
├── backend/
│   ├── streaming_app.py          # Flask + Socket.IO server
│   ├── langgraph_agent.py        # Interview state machine
│   ├── memory_manager.py         # Duplicate detection
│   ├── evaluator.py              # A-F grading + JD alignment
│   ├── resume_jd_matcher.py      # JD analysis (NEW)
│   ├── groq_whisper_stt.py       # Whisper STT (NEW)
│   ├── resume_parser.py          # PDF/DOCX parsing
│   └── conversational_agent.py   # Backward compatibility
├── frontend/
│   ├── index_new.html            # Main upload page (NEW)
│   ├── resume_matcher.html       # JD matching page (NEW)
│   ├── streaming_script_new.js   # VAD + Whisper (NEW)
│   ├── resume_matcher.js         # Matching logic (NEW)
│   ├── neon_theme.css            # Neon theme (NEW)
│   └── styles.css                # Legacy styles
├── docs/
│   ├── PRODUCTION_README.md      # Comprehensive guide
│   ├── QUICKSTART.md             # 5-min setup
│   ├── IMPLEMENTATION_SUMMARY.md # Implementation details
│   ├── MIGRATION_GUIDE.md        # v1→v2 migration
│   └── PROJECT_STATUS.md         # Complete status
├── .env                          # API keys (not committed)
├── requirements.txt              # Python dependencies
├── interview_checkpoints.db      # SQLite state persistence
└── README.md                     # This file
```

---

## 🔍 How It Works

### 1. Resume + JD Processing

- Parses resume (PDF/DOCX)
- Extracts JD requirements (if provided)
- Plans interview with **70/30 JD/Resume split**

### 2. LangGraph State Machine

- 8-node workflow with conditional routing
- Semantic duplicate detection (70% threshold)
- Topic exhaustion tracking (max 3 per topic)
- Dynamic image question decision

### 3. Voice Activity Detection (VAD)

- Web Audio API monitors audio level
- 1.5s silence threshold triggers auto-submit
- Groq Whisper transcribes audio/webm

### 4. Evaluation System

- Weighted scoring (Technical 30%, Communication 25%, Experience 25%, Critical Thinking 20%)
- A-F grading with precise thresholds
- JD alignment analysis (if JD provided)
  **Detailed Flow:** See [PRODUCTION_README.md](PRODUCTION_README.md#interview-flow)

---

## 🛠️ Tech Stack

| Layer        | Technology                                          |
| ------------ | --------------------------------------------------- |
| **Backend**  | Python 3.10+, Flask, Socket.IO, LangGraph, SQLite   |
| **LLMs**     | Groq (Whisper + Conversational), Gemini (Reasoning) |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript, Web Audio API      |
| **State**    | SQLite checkpointing, LangGraph persistence         |
| **Voice**    | Groq Whisper API (whisper-large-v3)                 |

---

## 🐛 Troubleshooting

| Issue                             | Solution                                       |
| --------------------------------- | ---------------------------------------------- |
| **Microphone not working**        | Check browser permissions, use HTTPS/localhost |
| **Transcription fails**           | Verify `GROQ_API_KEY` in `.env`                |
| **Questions repetitive**          | Clear `interview_checkpoints.db`               |
| **No JD alignment score**         | Ensure JD text is provided before starting     |
| **Image questions not appearing** | Only for technical mode + good performance     |

**Full Troubleshooting:** See [PRODUCTION_README.md](PRODUCTION_README.md#troubleshooting)

---

## 🚀 Production Deployment

```bash
# Install production server
pip install gunicorn gevent gevent-websocket

# Run with Gunicorn
gunicorn -k geventwebsocket.gunicorn.workers.GeventWebSocketWorker \
  -w 1 \
  -b 0.0.0.0:5000 \
  backend.streaming_app:app
```

**Full Deployment Guide:** See [PRODUCTION_README.md](PRODUCTION_README.md#production-deployment)

---

## 🔐 Security

- ✅ API keys in `.env` (not committed)
- ✅ File upload validation (PDF/DOCX only)
- ✅ Session ID generation
- ✅ CORS configuration
- ✅ Input sanitization

---

## 📊 Performance

- **Response Times**: 2-5s per question, 5-8s for evaluation
- **Concurrent Users**: 10-20 (single worker)
- **Memory**: ~300MB (agent + checkpoints)
- **SQLite DB**: ~1MB per interview

---

## 🎯 What's New in v2.0

| Feature             | v1.0           | v2.0                            |
| ------------------- | -------------- | ------------------------------- |
| **JD Support**      | ❌             | ✅ 70/30 split logic            |
| **STT**             | Web Speech API | ✅ Groq Whisper + VAD           |
| **Evaluation**      | Basic scoring  | ✅ A-F grading + JD alignment   |
| **Interview Modes** | Technical only | ✅ Technical + Managerial       |
| **Theme**           | Basic CSS      | ✅ Neon green professional      |
| **Resume Matching** | ❌             | ✅ Standalone feature           |
| **Image Questions** | ❌             | ✅ Dynamic POC                  |
| **Memory**          | Basic          | ✅ Semantic duplicate detection |
| **State**           | In-memory      | ✅ SQLite persistence           |

---

## 🎓 Use Cases

- **Technical Hiring**: Screen candidates with JD-aligned technical questions
- **Skill Assessment**: Evaluate technical depth and problem-solving
- **Interview Practice**: Help candidates prepare for real interviews
- **Resume Optimization**: Use JD matcher to improve resume
- **Leadership Hiring**: Assess managerial skills with behavioral questions

---

## 📚 Resources

- **API Keys**:
  - Groq: https://console.groq.com/keys
  - Gemini: https://aistudio.google.com/app/apikey
- **Documentation**: See `docs/` folder
- **Support**: GitHub Issues

---

## 📝 License

MIT License - See LICENSE file for details

---

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create feature branch
3. Submit pull request

---

## 🙏 Acknowledgments

- Groq for Whisper STT and conversational LLM
- Google for Gemini reasoning capabilities
- LangGraph for state machine framework
- Flask-SocketIO for real-time communication

---

**Version:** 2.0.0  
**Status:** ✅ Production Ready  
**Last Updated:** January 2025

---

## 📞 Quick Links

- [5-Minute Setup](QUICKSTART.md)
- [Full Documentation](PRODUCTION_README.md)
- [Migration Guide](MIGRATION_GUIDE.md)
- [Implementation Details](IMPLEMENTATION_SUMMARY.md)
- [Project Status](PROJECT_STATUS.md)

---

🎊 **Start Building!** Run `python backend/streaming_app.py` and open http://localhost:5000/index_new.html

- Google Gemini for powerful LLM capabilities
- Flask for the backend framework
- Web Speech API for browser-based voice recognition
- pyttsx3 for text-to-speech functionality

---

**Happy Interviewing! 🎉**
