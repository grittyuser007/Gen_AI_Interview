// Enhanced Streaming Interview Client with Whisper STT and VAD
const API_BASE_URL = 'http://localhost:5000';
const SOCKET_URL = 'http://localhost:5000';

// Global state
let socket = null;
let sessionId = null;
let currentQuestionAudio = null;
let isListening = false;
let mediaRecorder = null;
let audioChunks = [];
let silenceTimer = null;
let vadCheckInterval = null;
let interviewType = 'technical';
let hasJD = false;
let interviewStartTime = null;
let interviewDurationSeconds = 0;
let timerInterval = null;

// Auto-submit settings
const AUTO_SUBMIT_DELAY_MS = 1500; // 1.5s delay before auto-submit (gives time to review)
let autoSubmitTimer = null;
let USE_BROWSER_TTS = true; // Use browser's natural voice
let speechUtterance = null;

// Interview state
let conversationHistory = [];
let currentTurn = 'agent'; // 'agent' or 'user'

// ⚡ VOICE-OPTIMIZED: Push-to-talk state
let isPushToTalkActive = false;
let currentlyPlaying = false;
let ttsQueue = [];

// Initialize on page load
window.onload = function () {
    // Check for existing session from test mode
    const existingSessionId = localStorage.getItem('session_id');
    const testMode = localStorage.getItem('test_mode');

    if (existingSessionId && testMode === 'true') {
        console.log('🧪 Test mode session detected:', existingSessionId);
        console.log('🚀 Auto-connecting to interview...');

        // Show test mode banner
        const uploadPage = document.getElementById('uploadPage');
        const banner = document.createElement('div');
        banner.style.cssText = 'background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 15px; text-align: center; border-radius: 8px; margin-bottom: 15px; font-weight: bold; box-shadow: 0 4px 6px rgba(0,0,0,0.1);';
        banner.innerHTML = '<span style="font-size: 20px; margin-right: 8px;">🧪</span>TEST MODE - Using dummy resume (Alex Johnson - Senior Full-Stack Engineer)';
        uploadPage.insertBefore(banner, uploadPage.firstChild);

        // Set session ID
        sessionId = existingSessionId;

        // Initialize socket first
        initializeSocket();

        // Wait for socket connection, then join interview
        const waitForConnection = setInterval(() => {
            if (socket && socket.connected) {
                clearInterval(waitForConnection);

                // Switch to interview page
                switchPage('interviewPage');

                // Join the interview session
                console.log('📡 Emitting join_interview with session_id:', sessionId);
                socket.emit('join_interview', { session_id: sessionId });

                // Clear test mode flag (but keep session_id for now)
                localStorage.removeItem('test_mode');
            }
        }, 100);

        // Timeout after 5 seconds
        setTimeout(() => {
            clearInterval(waitForConnection);
            if (!socket || !socket.connected) {
                console.error('❌ Failed to connect to server');
                alert('Failed to connect to server. Please check if the server is running.');
            }
        }, 5000);

    } else {
        // Normal flow - clear any leftover session data
        localStorage.removeItem('session_id');
        localStorage.removeItem('test_mode');

        initializeSocket();
        setupFileUpload();
        setupDragAndDrop();
    }

    // ⚡ Initialize push-to-talk system
    initializePushToTalk();

    // 🎙️ Initialize TTS voices
    initializeVoices();
};

// Initialize natural TTS voices
function initializeVoices() {
    if ('speechSynthesis' in window) {
        // Load voices
        window.speechSynthesis.getVoices();

        // Some browsers need a slight delay
        window.speechSynthesis.onvoiceschanged = () => {
            const voices = window.speechSynthesis.getVoices();
            console.log('🎙️ Available voices loaded:', voices.length);

            // Log natural voices
            const naturalVoices = voices.filter(v =>
                (v.name.includes('Natural') || v.name.includes('Premium') ||
                    v.name.includes('Enhanced') || v.name.includes('Google')) &&
                v.lang.startsWith('en')
            );

            if (naturalVoices.length > 0) {
                console.log('✅ Natural voice found:', naturalVoices[0].name);
            } else {
                console.log('ℹ️ Using default voice');
            }
        };
    }
}

// Toggle interview type
function toggleInterviewType() {
    const slider = document.getElementById('toggleSlider');
    const technicalOption = document.getElementById('technicalOption');
    const managerialOption = document.getElementById('managerialOption');

    if (slider.classList.contains('managerial')) {
        slider.classList.remove('managerial');
        technicalOption.classList.add('active');
        managerialOption.classList.remove('active');
        interviewType = 'technical';
    } else {
        slider.classList.add('managerial');
        technicalOption.classList.remove('active');
        managerialOption.classList.add('active');
        interviewType = 'managerial';
    }
}

// File upload handling
function setupFileUpload() {
    const fileInput = document.getElementById('resumeFile');
    fileInput.addEventListener('change', function (e) {
        const file = e.target.files[0];
        if (file) {
            document.getElementById('fileInfo').textContent = `Selected: ${file.name}`;
            document.getElementById('startBtn').disabled = false;
        }
    });
}

function setupDragAndDrop() {
    const uploadBox = document.getElementById('uploadBox');

    uploadBox.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadBox.classList.add('dragover');
    });

    uploadBox.addEventListener('dragleave', () => {
        uploadBox.classList.remove('dragover');
    });

    uploadBox.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadBox.classList.remove('dragover');

        const file = e.dataTransfer.files[0];
        if (file && (file.name.endsWith('.pdf') || file.name.endsWith('.docx'))) {
            document.getElementById('resumeFile').files = e.dataTransfer.files;
            document.getElementById('fileInfo').textContent = `Selected: ${file.name}`;
            document.getElementById('startBtn').disabled = false;
        }
    });
}

async function uploadResume() {
    const fileInput = document.getElementById('resumeFile');
    const file = fileInput.files[0];

    if (!file) {
        showStatus('Please select a resume file', 'error');
        return;
    }

    const duration = parseInt(document.getElementById('interviewDuration').value) || 20;
    const jobDescription = document.getElementById('jobDescription').value.trim();
    hasJD = jobDescription.length > 0;

    showLoading('Analyzing resume...');

    try {
        const formData = new FormData();
        formData.append('resume', file);
        formData.append('interviewDuration', duration);
        formData.append('interviewType', interviewType);
        // Get seniority level from dropdown if exists, otherwise default to 'mid'
        const senioritySelect = document.getElementById('seniorityLevel');
        const seniority = senioritySelect ? senioritySelect.value : 'mid';
        formData.append('seniorityLevel', seniority);
        if (hasJD) {
            formData.append('jobDescription', jobDescription);
        }

        console.log('📤 Uploading with:', { interviewType, seniority, duration, hasJD });

        // Store duration for timer
        interviewDurationSeconds = duration * 60;

        const response = await fetch(`${API_BASE_URL}/api/upload-resume`, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error('Failed to upload resume');
        }

        const data = await response.json();
        sessionId = data.session_id;

        hideLoading();
        showStatus(`Resume processed! Starting ${interviewType} interview...`, 'success');

        setTimeout(() => {
            switchPage('interviewPage');
            socket.emit('join_interview', { session_id: sessionId });
        }, 1500);

    } catch (error) {
        hideLoading();
        showStatus(`Error: ${error.message}`, 'error');
    }
}

// Socket.IO initialization
function initializeSocket() {
    socket = io(SOCKET_URL, {
        transports: ['websocket', 'polling'],
        reconnection: true
    });

    socket.on('connect', () => {
        console.log('Connected to server');
        updateConnectionStatus('connected', 'CONNECTED');
    });

    socket.on('disconnect', () => {
        console.log('Disconnected from server');
        updateConnectionStatus('disconnected', 'DISCONNECTED');
    });

    socket.on('joined_interview', (data) => {
        console.log('Joined interview:', data);
        updateConnectionStatus('active', 'INTERVIEW ACTIVE');

        // Start timer
        startInterviewTimer();
    });

    socket.on('new_question', (data) => {
        handleNewQuestion(data);
    });

    socket.on('interview_complete', (data) => {
        handleInterviewComplete(data);
    });

    socket.on('evaluation_ready', (data) => {
        handleEvaluationReady(data);
    });

    socket.on('error', (data) => {
        console.error('Socket error:', data);
        showStatus(data.message || 'An error occurred', 'error');
    });

    socket.on('inactivity_prompt', (data) => {
        handleInactivityPrompt(data);
    });

    // Start inactivity checker (checks every 15 seconds)
    setInterval(() => {
        // Don't check if user is actively recording or if agent is speaking
        if (sessionId && currentTurn === 'user' && !isPushToTalkActive && !isListening) {
            socket.emit('check_inactivity', { session_id: sessionId });
        }
    }, 15000); // Check every 15 seconds
}

function handleNewQuestion(data) {
    currentTurn = 'user';
    updateTurnIndicator('user');

    const questionText = data.question;
    const conversationalResponse = data.conversational_response || '';
    const questionNumber = data.question_number || conversationHistory.length + 1;

    // Display question in conversation
    addToConversation('agent', questionText);

    // Update current question box
    document.getElementById('questionText').textContent = questionText;
    document.getElementById('currentQuestionBox').style.display = 'block';

    // Update progress
    if (data.total_questions) {
        const progress = (questionNumber / data.total_questions) * 100;
        document.getElementById('progressBar').style.width = `${progress}%`;
    }

    // Enable answer controls
    document.getElementById('submitAnswerBtn').disabled = false;
    document.getElementById('listenBtn').disabled = false;

    // ⚡ VOICE-OPTIMIZED: Play conversational response BEFORE question
    if (conversationalResponse && USE_BROWSER_TTS) {
        console.log('💬 Playing conversational response:', conversationalResponse);
        speakTextWithCallback(conversationalResponse, () => {
            // Then play question after response
            speakTextWithCallback(questionText);
        });
    } else if (USE_BROWSER_TTS) {
        // Fallback: just play question
        speakTextWithCallback(questionText);
    }
}

function handleInactivityPrompt(data) {
    console.log('⏰ Inactivity prompt:', data);
    const message = data.message;
    const inactiveSeconds = data.inactive_seconds;

    // Don't do anything if user is currently recording
    if (isPushToTalkActive || isListening) {
        console.log('⏰ User is recording, skipping inactivity prompt');
        return;
    }

    // Display as agent message
    addToConversation('agent', message);

    // Speak it out only if not recording
    if (USE_BROWSER_TTS) {
        speakTextWithCallback(message);
    }

    // Show notification
    showStatus(`Inactive for ${inactiveSeconds}s - ${message}`, 'warning');
}

function handleInterviewComplete(data) {
    // Stop timer
    stopInterviewTimer();

    showLoading('Generating comprehensive evaluation...');
}

function handleEvaluationReady(data) {
    hideLoading();
    displayEvaluation(data.evaluation);
    switchPage('resultsPage');
}

// Voice recording with Whisper STT and VAD
async function toggleListening() {
    if (isListening) {
        stopListening();
    } else {
        await startListening();
    }
}

async function startListening() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

        // Setup audio context for VAD
        audioContext = new (window.AudioContext || window.webkitAudioContext)();
        const source = audioContext.createMediaStreamSource(stream);
        analyser = audioContext.createAnalyser();
        analyser.fftSize = 2048;
        source.connect(analyser);

        // Setup media recorder for Whisper
        mediaRecorder = new MediaRecorder(stream, {
            mimeType: 'audio/webm'
        });

        audioChunks = [];

        mediaRecorder.ondataavailable = (event) => {
            if (event.data.size > 0) {
                audioChunks.push(event.data);
            }
        };

        mediaRecorder.onstop = async () => {
            const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
            await transcribeAudio(audioBlob);
        };

        mediaRecorder.start();
        isListening = true;

        document.getElementById('listenText').textContent = '[RECORDING...]';
        document.getElementById('listeningIndicator').style.display = 'block';
        document.getElementById('listenBtn').style.background = 'var(--neon-green)';
        document.getElementById('listenBtn').style.color = 'var(--darker-bg)';

        // Start VAD monitoring
        startVADMonitoring();

        // Start silence detection
        lastSoundTime = Date.now();
        silenceTimer = setInterval(checkSilence, VAD_CHECK_INTERVAL);

    } catch (error) {
        console.error('Microphone error:', error);
        showStatus('Could not access microphone', 'error');
    }
}

function startVADMonitoring() {
    const bufferLength = analyser.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);

    vadCheckInterval = setInterval(() => {
        analyser.getByteTimeDomainData(dataArray);

        // Calculate audio level
        let sum = 0;
        for (let i = 0; i < bufferLength; i++) {
            const value = (dataArray[i] - 128) / 128;
            sum += value * value;
        }
        audioLevel = Math.sqrt(sum / bufferLength);

        // Threshold for voice detection (tune this value)
        const VOICE_THRESHOLD = 0.02;

        if (audioLevel > VOICE_THRESHOLD) {
            lastSoundTime = Date.now();
        }
    }, VAD_CHECK_INTERVAL);
}

function checkSilence() {
    const silenceDuration = Date.now() - lastSoundTime;

    if (silenceDuration > SILENCE_THRESHOLD && isListening) {
        console.log('Silence detected, auto-submitting...');
        stopListening();
        // Auto-submit will happen after transcription
    }
}

function stopListening() {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
    }

    // Clear auto-submit timer
    if (autoSubmitTimer) {
        clearTimeout(autoSubmitTimer);
        autoSubmitTimer = null;
    }

    isListening = false;
    document.getElementById('listenText').textContent = '[START RECORDING]';
    document.getElementById('listeningIndicator').style.display = 'none';
    document.getElementById('listenBtn').style.background = '';
    document.getElementById('listenBtn').style.color = '';
}

async function transcribeAudio(audioBlob) {
    showLoading('Transcribing...');

    try {
        const formData = new FormData();
        formData.append('audio', audioBlob, 'recording.webm');

        const response = await fetch(`${API_BASE_URL}/api/transcribe-audio`, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error('Transcription failed');
        }

        const data = await response.json();
        // Backend returns 'transcription', not 'text'
        const transcription = data.transcription || data.text || '';

        console.log('🎤 Transcription received:', transcription);

        // Update answer textarea
        const currentText = document.getElementById('answerText').value;
        const newText = currentText ? `${currentText} ${transcription}` : transcription;
        document.getElementById('answerText').value = newText;

        hideLoading();

        // Schedule auto-submit with delay (allows user to keep speaking)
        if (transcription.trim()) {
            console.log('📤 Scheduling auto-submit in', AUTO_SUBMIT_DELAY_MS, 'ms');
            if (autoSubmitTimer) clearTimeout(autoSubmitTimer);
            autoSubmitTimer = setTimeout(() => {
                const text = document.getElementById('answerText').value.trim();
                if (text.length > 2) {
                    console.log('📤 Auto-submitting answer:', text.substring(0, 50) + '...');
                    submitAnswer();
                }
            }, AUTO_SUBMIT_DELAY_MS);
        } else {
            console.log('⚠️ Empty transcription received');
        }

    } catch (error) {
        hideLoading();
        console.error('Transcription error:', error);
        showStatus('Transcription failed. Please type your answer.', 'error');
    }
}

function submitAnswer() {
    const answer = document.getElementById('answerText').value.trim();

    if (!answer) {
        showStatus('Please provide an answer', 'error');
        return;
    }

    // Add to conversation
    addToConversation('user', answer);

    // Send to server
    socket.emit('submit_answer', {
        session_id: sessionId,
        answer: answer
    });

    // Clear textarea
    document.getElementById('answerText').value = '';

    // Disable controls
    document.getElementById('submitAnswerBtn').disabled = true;
    document.getElementById('listenBtn').disabled = true;

    // Show agent thinking
    document.getElementById('agentThinking').classList.add('active');

    // Update turn
    currentTurn = 'agent';
    updateTurnIndicator('agent');
}

function addToConversation(speaker, text) {
    const conversationItems = document.getElementById('conversationItems');
    const item = document.createElement('div');
    item.className = `conversation-item ${speaker}`;

    const speakerLabel = document.createElement('div');
    speakerLabel.className = 'conversation-speaker';
    speakerLabel.textContent = speaker === 'agent' ? '[AGENT]:' : '[YOU]:';

    const textContent = document.createElement('div');
    textContent.className = 'conversation-text';
    textContent.textContent = text;

    item.appendChild(speakerLabel);
    item.appendChild(textContent);
    conversationItems.appendChild(item);

    // Scroll to bottom
    conversationItems.scrollTop = conversationItems.scrollHeight;

    // Store in history
    conversationHistory.push({ speaker, text });

    // Hide agent thinking
    document.getElementById('agentThinking').classList.remove('active');
}

function updateTurnIndicator(turn) {
    const indicator = document.getElementById('turnIndicator');
    if (turn === 'agent') {
        indicator.textContent = "AGENT'S TURN";
        indicator.style.borderColor = 'var(--neon-green)';
    } else {
        indicator.textContent = "YOUR TURN";
        indicator.style.borderColor = 'rgba(0, 255, 0, 0.5)';
    }
}

function speakQuestion(text) {
    // Stop any listening to avoid capturing TTS
    if (isListening) {
        stopListening();
    }

    // Cancel any ongoing speech
    if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel();
    }

    if (USE_BROWSER_TTS && 'speechSynthesis' in window) {
        try {
            speechUtterance = new SpeechSynthesisUtterance(text);

            // Select natural voice
            const voices = window.speechSynthesis.getVoices();
            const preferredVoice = voices.find(v =>
                (v.name.includes('Natural') || v.name.includes('Premium') ||
                    v.name.includes('Enhanced') || v.name.includes('Google')) &&
                v.lang.startsWith('en')
            ) || voices.find(v => v.lang === 'en-US' && v.localService === false) || voices[0];

            if (preferredVoice) {
                speechUtterance.voice = preferredVoice;
            }

            speechUtterance.rate = 1.1;  // Slightly faster for natural flow
            speechUtterance.pitch = 1.0;
            speechUtterance.volume = 0.9;
            speechUtterance.lang = 'en-US';
            speechUtterance.onend = () => {
                // Auto-start listening after speech ends
                setTimeout(() => {
                    if (!isListening) {
                        toggleListening();
                    }
                }, 300);
            };
            speechUtterance.onerror = (e) => {
                console.error('Speech synthesis error:', e);
                // Still start listening on error
                setTimeout(() => toggleListening(), 300);
            };
            window.speechSynthesis.speak(speechUtterance);
            return;
        } catch (e) {
            console.warn('Browser TTS failed', e);
        }
    }

    // Fallback: just start listening if TTS unavailable
    setTimeout(() => toggleListening(), 300);
}

function playQuestionAudio() {
    const questionText = document.getElementById('questionText').textContent;
    speakQuestion(questionText);
}

// Evaluation display
function displayEvaluation(evaluation) {
    // Overall score
    document.getElementById('finalScore').textContent = evaluation.overall_score.toFixed(1);
    document.getElementById('grade').textContent = evaluation.grade;

    // Individual scores
    const scores = evaluation.scores || {};
    animateScoreBar('techScore', 'techScoreText', scores.technical_competency || 0);
    animateScoreBar('commScore', 'commScoreText', scores.communication_skills || 0);
    animateScoreBar('expScore', 'expScoreText', scores.experience_alignment || 0);
    animateScoreBar('critScore', 'critScoreText', scores.critical_thinking || 0);

    // Summary
    document.getElementById('reportSummary').textContent = evaluation.summary || '';

    // Strengths
    populateList('strengthsList', evaluation.strengths || []);

    // Standout moments
    populateList('standoutList', evaluation.standout_moments || []);

    // Improvements
    populateList('improvementsList', evaluation.areas_for_improvement || []);

    // JD Alignment (if provided)
    if (evaluation.jd_provided) {
        document.getElementById('jdAlignmentSection').style.display = 'block';
        document.getElementById('jdAlignmentScore').textContent = evaluation.jd_alignment_score || 'N/A';
        populateList('jdGapsList', evaluation.jd_gaps || []);
        populateList('jdStrengthsList', evaluation.jd_strengths || []);
    }

    // Recommendation
    document.getElementById('recommendation').textContent = evaluation.recommendation || '';
    document.getElementById('recommendationReasoning').textContent = evaluation.recommendation_reasoning || '';

    // Next steps
    populateList('nextStepsList', evaluation.next_steps || []);

    // Analytics Visualizations (if available)
    if (evaluation.visualizations && Object.keys(evaluation.visualizations).length > 0) {
        displayAnalytics(evaluation.visualizations, evaluation.analytics);
    }
}

function displayAnalytics(visualizations, analytics) {
    // Show analytics section
    const analyticsSection = document.getElementById('analyticsSection');
    if (!analyticsSection) {
        return;
    }
    
    analyticsSection.style.display = 'block';

    // Display charts
    if (visualizations.quality_trend_chart) {
        const img = document.getElementById('qualityTrendChart');
        if (img) {
            img.src = visualizations.quality_trend_chart;
            img.onerror = () => console.error('Failed to load quality trend chart');
        }
    }
    
    if (visualizations.topic_heatmap) {
        const img = document.getElementById('topicHeatmapChart');
        if (img) {
            img.src = visualizations.topic_heatmap;
            img.onerror = () => console.error('Failed to load topic heatmap');
        }
    }
    
    if (visualizations.difficulty_curve_chart) {
        const img = document.getElementById('difficultyCurveChart');
        if (img) {
            img.src = visualizations.difficulty_curve_chart;
            img.onerror = () => console.error('Failed to load difficulty curve');
        }
    }
    
    if (visualizations.pacing_analysis_chart) {
        const img = document.getElementById('pacingAnalysisChart');
        if (img) {
            img.src = visualizations.pacing_analysis_chart;
            img.onerror = () => console.error('Failed to load pacing analysis');
        }
    }

    // Display analytics summary metrics
    if (analytics) {
        const summaryDiv = document.getElementById('analyticsSummary');
        if (!summaryDiv) {
            return;
        }
        
        let summaryHTML = '<h5>METRICS SUMMARY</h5>';

        if (analytics.pacing_metrics) {
            const pace = analytics.pacing_metrics;
            summaryHTML += `
                <div class="analytics-metric">
                    <span class="analytics-metric-label">Average Response Time</span>
                    <span class="analytics-metric-value">${pace.average_response_time?.toFixed(1) || 'N/A'}s</span>
                </div>
                <div class="analytics-metric">
                    <span class="analytics-metric-label">Speed Trend</span>
                    <span class="analytics-metric-value">${pace.speed_trend || 'N/A'}</span>
                </div>
            `;
        }

        if (analytics.quality_trend) {
            const quality = analytics.quality_trend;
            summaryHTML += `
                <div class="analytics-metric">
                    <span class="analytics-metric-label">Average Quality</span>
                    <span class="analytics-metric-value">${quality.average_quality?.toFixed(2) || 'N/A'}</span>
                </div>
                <div class="analytics-metric">
                    <span class="analytics-metric-label">Quality Trend</span>
                    <span class="analytics-metric-value">${quality.trend || 'N/A'}</span>
                </div>
            `;
        }

        if (analytics.time_per_question && analytics.time_per_question.length > 0) {
            const avgTime = (analytics.time_per_question.reduce((sum, q) => sum + q.response_time, 0) / analytics.time_per_question.length).toFixed(1);
            summaryHTML += `
                <div class="analytics-metric">
                    <span class="analytics-metric-label">Questions Asked</span>
                    <span class="analytics-metric-value">${analytics.time_per_question.length}</span>
                </div>
                <div class="analytics-metric">
                    <span class="analytics-metric-label">Total Time Spent</span>
                    <span class="analytics-metric-value">${(analytics.time_per_question.reduce((sum, q) => sum + q.response_time, 0)).toFixed(1)}s</span>
                </div>
            `;
        }

        summaryDiv.innerHTML = summaryHTML;
    }
}

function animateScoreBar(barId, textId, score) {
    const bar = document.getElementById(barId);
    const text = document.getElementById(textId);

    setTimeout(() => {
        bar.style.width = `${score}%`;
        text.textContent = score;
    }, 300);
}

function populateList(listId, items) {
    const list = document.getElementById(listId);
    list.innerHTML = '';
    items.forEach(item => {
        const li = document.createElement('li');
        li.textContent = item;
        list.appendChild(li);
    });
}

// Utility functions
function switchPage(pageId) {
    document.querySelectorAll('.page').forEach(page => {
        page.classList.remove('active');
    });
    document.getElementById(pageId).classList.add('active');
}

function updateConnectionStatus(status, text) {
    document.getElementById('statusText').textContent = text;
    const dot = document.querySelector('.status-dot');

    if (status === 'active') {
        dot.style.background = 'var(--neon-green)';
    } else if (status === 'disconnected') {
        dot.style.background = '#ff0000';
    }
}

function showLoading(message = 'PROCESSING...') {
    const overlay = document.getElementById('loadingOverlay');
    document.getElementById('loadingText').textContent = message;
    overlay.classList.add('active');
}

function hideLoading() {
    document.getElementById('loadingOverlay').classList.remove('active');
}

function showStatus(message, type = 'success') {
    const statusDiv = document.getElementById('uploadStatus');
    statusDiv.textContent = message;
    statusDiv.className = `status-message ${type}`;
    statusDiv.style.display = 'block';
}

function startNewInterview() {
    location.reload();
}

// ========== ⚡ VOICE-OPTIMIZED: PUSH-TO-TALK SYSTEM ==========

function initializePushToTalk() {
    document.addEventListener('keydown', handleSpacebarPress);
    document.addEventListener('keyup', handleSpacebarRelease);

    console.log('🎤 Push-to-talk initialized (Spacebar to speak)');
    showInstruction('Press and hold SPACEBAR to speak anytime', 4000);
}

async function handleSpacebarPress(e) {
    // Only trigger on spacebar
    if (e.code !== 'Space') return;

    // Prevent if already recording or typing in input field
    if (isPushToTalkActive || e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') {
        return;
    }

    e.preventDefault(); // Prevent page scroll

    // Keep question in view
    const questionBox = document.getElementById('currentQuestionBox');
    if (questionBox && questionBox.style.display !== 'none') {
        questionBox.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    console.log('🎤 Spacebar pressed - Starting recording');
    isPushToTalkActive = true;

    // ⚡ CRITICAL: Stop agent audio immediately
    stopAgentAudio();

    // Visual feedback
    document.getElementById('listenBtn').style.background = 'var(--neon-green)';
    document.getElementById('listenBtn').style.boxShadow = '0 0 30px var(--neon-green)';
    document.getElementById('listenText').textContent = '[RECORDING - HOLD SPACEBAR]';
    document.getElementById('listeningIndicator').style.display = 'block';

    // Start recording
    try {
        if (!mediaRecorder || mediaRecorder.state === 'inactive') {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

            mediaRecorder = new MediaRecorder(stream, {
                mimeType: 'audio/webm'
            });

            audioChunks = [];

            mediaRecorder.ondataavailable = (event) => {
                if (event.data.size > 0) {
                    audioChunks.push(event.data);
                }
            };

            mediaRecorder.onstop = async () => {
                const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                await transcribeAudio(audioBlob);
            };
        }

        mediaRecorder.start();
        isListening = true;

    } catch (error) {
        console.error('❌ Failed to start recording:', error);
        showStatus('Microphone access denied', 'error');
        isPushToTalkActive = false;
    }
}

function handleSpacebarRelease(e) {
    if (e.code !== 'Space' || !isPushToTalkActive) return;

    e.preventDefault();

    console.log('🎤 Spacebar released - Stopping recording');
    isPushToTalkActive = false;

    // Visual feedback
    document.getElementById('listenBtn').style.background = '';
    document.getElementById('listenBtn').style.boxShadow = '';
    document.getElementById('listenText').textContent = '[READY - PRESS SPACEBAR]';
    document.getElementById('listeningIndicator').style.display = 'none';

    // Stop recording and transcribe
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
        isListening = false;
    }
}

function stopAgentAudio() {
    // Stop browser TTS if playing
    if (currentlyPlaying) {
        window.speechSynthesis.cancel();
        currentlyPlaying = false;
        ttsQueue = []; // Clear queue
        console.log('⏹️ Agent audio interrupted by user');
    }

    // Stop any HTML5 audio
    if (currentQuestionAudio) {
        currentQuestionAudio.pause();
        currentQuestionAudio.currentTime = 0;
    }

    // Emit interrupt signal to backend (optional, for tracking)
    if (socket && socket.connected) {
        socket.emit('user_interrupted', { session_id: sessionId });
    }
}

function speakTextWithCallback(text, onComplete = null) {
    if (!USE_BROWSER_TTS) {
        if (onComplete) onComplete();
        return;
    }

    // Add to queue if currently playing
    if (currentlyPlaying) {
        ttsQueue.push({ text, onComplete });
        return;
    }

    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(text);

    // Select natural voice
    const voices = window.speechSynthesis.getVoices();
    const preferredVoice = voices.find(v =>
        (v.name.includes('Natural') || v.name.includes('Premium') ||
            v.name.includes('Enhanced') || v.name.includes('Google')) &&
        v.lang.startsWith('en')
    ) || voices.find(v => v.lang === 'en-US' && v.localService === false) || voices[0];

    if (preferredVoice) {
        utterance.voice = preferredVoice;
    }

    utterance.rate = 1.1;  // Slightly faster for natural flow
    utterance.pitch = 1.0;
    utterance.volume = 0.9;

    utterance.onstart = () => {
        currentlyPlaying = true;
        console.log('🔊 Playing:', text.substring(0, 50));
    };

    utterance.onend = () => {
        currentlyPlaying = false;
        console.log('✅ Finished playing');

        if (onComplete) {
            onComplete();
        }

        // Process next in queue
        if (ttsQueue.length > 0) {
            const next = ttsQueue.shift();
            speakTextWithCallback(next.text, next.onComplete);
        }
    };

    utterance.onerror = (error) => {
        currentlyPlaying = false;
        console.error('TTS error:', error);
        if (onComplete) onComplete();

        // Process next in queue
        if (ttsQueue.length > 0) {
            const next = ttsQueue.shift();
            speakTextWithCallback(next.text, next.onComplete);
        }
    };

    speechUtterance = utterance;
    window.speechSynthesis.speak(utterance);
}

function showInstruction(message, duration = 3000) {
    const instructionDiv = document.createElement('div');
    instructionDiv.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        background: rgba(102, 126, 234, 0.95);
        color: white;
        padding: 15px 20px;
        border-radius: 8px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        font-weight: bold;
        z-index: 10000;
        animation: slideInRight 0.3s ease-out;
    `;
    instructionDiv.innerHTML = `
        <div style="display: flex; align-items: center; gap: 10px;">
            <span style="font-size: 24px;">⌨️</span>
            <span>${message}</span>
        </div>
    `;

    document.body.appendChild(instructionDiv);

    setTimeout(() => {
        instructionDiv.style.animation = 'slideOutRight 0.3s ease-in';
        setTimeout(() => instructionDiv.remove(), 300);
    }, duration);
}

// Add CSS animations
const style = document.createElement('style');
style.textContent = `
    @keyframes slideInRight {
        from {
            transform: translateX(400px);
            opacity: 0;
        }
        to {
            transform: translateX(0);
            opacity: 1;
        }
    }
    
    @keyframes slideOutRight {
        from {
            transform: translateX(0);
            opacity: 1;
        }
        to {
            transform: translateX(400px);
            opacity: 0;
        }
    }
`;
document.head.appendChild(style);

// ========== END PUSH-TO-TALK SYSTEM ==========

// ========== TIMER SYSTEM ==========

function startInterviewTimer() {
    // Record start time
    interviewStartTime = Date.now();

    // Update display immediately
    updateTimerDisplay();

    // Update every second
    timerInterval = setInterval(updateTimerDisplay, 1000);

    console.log(`⏱️ Timer started: ${interviewDurationSeconds} seconds (${interviewDurationSeconds / 60} minutes)`);
}

function updateTimerDisplay() {
    if (!interviewStartTime || !interviewDurationSeconds) return;

    // Calculate elapsed time
    const elapsed = Math.floor((Date.now() - interviewStartTime) / 1000);
    const remaining = Math.max(0, interviewDurationSeconds - elapsed);

    // Format time as MM:SS
    const minutes = Math.floor(remaining / 60);
    const seconds = remaining % 60;
    const timeString = `${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')}`;

    // Update display
    const timeDisplay = document.getElementById('timeDisplay');
    if (timeDisplay) {
        timeDisplay.textContent = timeString;

        // Change color based on remaining time
        if (remaining <= 60) {
            timeDisplay.style.color = 'var(--neon-red)'; // Red for last minute
            timeDisplay.style.animation = 'pulse 1s ease-in-out infinite';
        } else if (remaining <= 180) {
            timeDisplay.style.color = '#FFD700'; // Yellow for last 3 minutes
        } else {
            timeDisplay.style.color = 'var(--neon-green)';
        }
    }

    // Stop timer when time runs out
    if (remaining === 0 && timerInterval) {
        clearInterval(timerInterval);
        timerInterval = null;
        console.log('⏱️ Timer expired');
    }
}

function stopInterviewTimer() {
    if (timerInterval) {
        clearInterval(timerInterval);
        timerInterval = null;
        console.log('⏱️ Timer stopped');
    }
}

// Add pulse animation for timer
const timerStyle = document.createElement('style');
timerStyle.textContent = `
    @keyframes pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.7; transform: scale(1.05); }
    }
`;
document.head.appendChild(timerStyle);

// ========== END TIMER SYSTEM ==========
