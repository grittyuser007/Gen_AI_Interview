// Streaming Interview Client with WebSocket
const API_BASE_URL = 'http://localhost:5000';
const SOCKET_URL = 'http://localhost:5000';

// Global state
let socket = null;
let sessionId = null;
let currentAudioBase64 = null;
let currentAudio = null;
let isListening = false;
let recognition = null;
let conversationHistory = [];

// Hands-free settings
let HANDSFREE_MODE = true;              // auto speak -> listen -> auto submit -> next
let USE_BROWSER_TTS = true;             // prefer client-side TTS for low latency
let awaitingAgentResponse = false;      // prevent talking over the agent's thinking
let autoSubmitDelayMs = 800;            // debounce before auto-submit
let autoSubmitTimer = null;
let speechUtterance = null;             // current SpeechSynthesisUtterance

// Initialize Socket.IO connection
function initializeSocket() {
    socket = io(SOCKET_URL, {
        transports: ['websocket', 'polling'],
        reconnection: true,
        reconnectionAttempts: 5,
        reconnectionDelay: 1000
    });

    // Connection events
    socket.on('connect', () => {
        console.log('Connected to server');
        updateConnectionStatus('connected', 'Connected');

        // Auto-rejoin interview room if we have a session already
        try {
            const interviewPage = document.getElementById('interviewPage');
            const isInterviewActive = interviewPage && interviewPage.classList.contains('active');
            if (sessionId && isInterviewActive) {
                console.log('Rejoining interview session after reconnect');
                socket.emit('join_interview', { session_id: sessionId });
            }
        } catch (e) {
            console.warn('Auto-rejoin failed:', e);
        }
    });

    socket.on('disconnect', () => {
        console.log('Disconnected from server');
        updateConnectionStatus('disconnected', 'Disconnected');
    });

    socket.on('connection_response', (data) => {
        console.log('Connection response:', data);
    });

    // Interview events
    socket.on('joined_interview', (data) => {
        console.log('Joined interview:', data);
        updateConnectionStatus('active', 'Interview Active');
    });

    socket.on('new_question', (data) => {
        handleNewQuestion(data);
    });

    socket.on('answer_received', (data) => {
        console.log('Answer received:', data);
        showAgentThinking(true);
        awaitingAgentResponse = true;
    });

    socket.on('interview_complete', (data) => {
        console.log('Interview complete:', data);
        showAgentThinking(false);
        
        // Display and speak the ending message
        if (data.message) {
            displayQuestion(data.message, null);
            
            // Speak the ending message
            if (isSpeechEnabled) {
                speakText(data.message);
            }
        }
        
        // Show evaluation loading after a brief delay
        setTimeout(() => {
            showLoading('Generating comprehensive evaluation...');
        }, 2000);
    });

    socket.on('evaluation_ready', (data) => {
        handleEvaluationReady(data);
    });

    socket.on('error', (data) => {
        console.error('Socket error:', data);
        showStatus(data.message || 'An error occurred', 'error');
        showAgentThinking(false);
        hideLoading();
    });
}

// Initialize Speech Recognition
if ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window) {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    recognition = new SpeechRecognition();
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.lang = 'en-US';

    recognition.onresult = (event) => {
        let interimTranscript = '';
        let finalTranscript = '';

        for (let i = event.resultIndex; i < event.results.length; i++) {
            const transcript = event.results[i][0].transcript;
            if (event.results[i].isFinal) {
                finalTranscript += transcript + ' ';
            } else {
                interimTranscript += transcript;
            }
        }

        const answerText = document.getElementById('answerText');
        // Show interim as placeholder so user sees live capture
        if (interimTranscript) {
            answerText.placeholder = interimTranscript;
        }
        if (finalTranscript) {
            // Append with a space if textbox already has content
            answerText.value = (answerText.value + ' ' + finalTranscript).trim();
            answerText.placeholder = '';
            // Schedule auto submit if hands-free and not waiting on agent
            if (HANDSFREE_MODE && !awaitingAgentResponse) {
                if (autoSubmitTimer) clearTimeout(autoSubmitTimer);
                autoSubmitTimer = setTimeout(() => {
                    const txt = answerText.value.trim();
                    if (txt.length > 2) {
                        submitAnswer();
                    }
                }, autoSubmitDelayMs);
            }
        }
    };

    recognition.onerror = (event) => {
        console.error('Speech recognition error:', event.error);
        stopListening();
    };

    recognition.onend = () => {
        // If actively listening and user paused, keep the mic hot
        if (isListening && !awaitingAgentResponse) {
            try {
                recognition.start();
            } catch (e) {
                console.error('Failed to restart recognition:', e);
                stopListening();
            }
        }
    };
}

// File upload handling
const uploadBox = document.getElementById('uploadBox');
const resumeFile = document.getElementById('resumeFile');
const fileInfo = document.getElementById('fileInfo');
const startBtn = document.getElementById('startBtn');

uploadBox.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadBox.classList.add('drag-over');
});

uploadBox.addEventListener('dragleave', () => {
    uploadBox.classList.remove('drag-over');
});

uploadBox.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadBox.classList.remove('drag-over');

    const files = e.dataTransfer.files;
    if (files.length > 0) {
        resumeFile.files = files;
        handleFileSelect();
    }
});

uploadBox.addEventListener('click', (e) => {
    if (e.target.tagName !== 'BUTTON') {
        resumeFile.click();
    }
});

resumeFile.addEventListener('change', handleFileSelect);

function handleFileSelect() {
    const file = resumeFile.files[0];
    if (file) {
        const fileSize = (file.size / 1024 / 1024).toFixed(2);
        fileInfo.textContent = `Selected: ${file.name} (${fileSize} MB)`;
        startBtn.disabled = false;
    }
}

// Upload resume and initialize session
async function uploadResume() {
    const file = resumeFile.files[0];
    if (!file) {
        showStatus('Please select a resume file', 'error');
        return;
    }

    const duration = document.getElementById('interviewDuration').value;

    const formData = new FormData();
    formData.append('resume', file);
    formData.append('duration', duration);

    showLoading('Processing your resume and initializing AI agent...');

    try {
        const response = await fetch(`${API_BASE_URL}/api/upload-resume`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (response.ok) {
            sessionId = data.session_id;
            hideLoading();

            // Initialize socket if not already done
            if (!socket) {
                initializeSocket();
            }

            // Wait a moment for socket connection
            setTimeout(() => {
                startStreamingInterview();
            }, 500);
        } else {
            hideLoading();
            showStatus(data.error || 'Failed to process resume', 'error');
        }
    } catch (error) {
        hideLoading();
        showStatus('Network error. Please check if the server is running.', 'error');
        console.error('Error:', error);
    }
}

// Start streaming interview via WebSocket
function startStreamingInterview() {
    if (!socket || !sessionId) {
        showStatus('Connection not ready', 'error');
        return;
    }

    switchPage('interviewPage');
    showLoading('Starting interview with autonomous AI agent...');

    // Join interview session
    socket.emit('join_interview', { session_id: sessionId });
}

// Handle new question from agent
function handleNewQuestion(data) {
    hideLoading();
    showAgentThinking(false);

    const question = data.question;
    const questionNumber = data.question_number;
    const totalQuestions = data.total_questions;
    const audioBase64 = data.audio;
    const isFollowUp = data.is_follow_up || false;
    const topic = data.topic || 'general';

    // Update UI
    document.getElementById('questionText').textContent = question;
    document.getElementById('questionCounter').textContent = `Question ${questionNumber} of ${totalQuestions}`;
    document.getElementById('questionBadge').textContent = topic.charAt(0).toUpperCase() + topic.slice(1);

    // Show follow-up badge if applicable
    const followUpBadge = document.getElementById('followUpBadge');
    if (isFollowUp) {
        followUpBadge.style.display = 'inline-block';
    } else {
        followUpBadge.style.display = 'none';
    }

    // Update progress bar
    const progress = (questionNumber / totalQuestions) * 100;
    document.getElementById('progressBar').style.width = `${progress}%`;

    // Store audio
    currentAudioBase64 = audioBase64;

    // Clear previous answer
    document.getElementById('answerText').value = '';
    document.getElementById('submitAnswerBtn').disabled = false;

    // Add to conversation log
    addToConversationLog('agent', question, isFollowUp);

    awaitingAgentResponse = false;

    // Auto-speak question hands-free
    setTimeout(() => speakQuestion(question, currentAudioBase64), 200);
}

// Speak question (prefers browser TTS for low latency)
function speakQuestion(text, serverAudioBase64) {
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
            showSpeakingIndicator(true);
            speechUtterance = new SpeechSynthesisUtterance(text);
            speechUtterance.rate = 1.0; // tweak to taste
            speechUtterance.pitch = 1.0;
            speechUtterance.lang = 'en-US';
            speechUtterance.onend = () => {
                showSpeakingIndicator(false);
                // Hands-free: start listening right after agent finishes
                if (HANDSFREE_MODE && !awaitingAgentResponse) {
                    startListening();
                }
            };
            speechUtterance.onerror = () => {
                showSpeakingIndicator(false);
                // Fallback to server audio
                if (serverAudioBase64) playQuestionAudio();
                else if (HANDSFREE_MODE) startListening();
            };
            window.speechSynthesis.speak(speechUtterance);
            return;
        } catch (e) {
            console.warn('Browser TTS failed, falling back to server audio', e);
        }
    }

    // Fallback: play server-provided audio
    playQuestionAudio();
}

// Play question audio
function playQuestionAudio() {
    if (!currentAudioBase64) {
        console.warn('No audio available');
        return;
    }

    // Stop any existing audio
    if (currentAudio) {
        currentAudio.pause();
        currentAudio = null;
    }

    // Create audio element
    const audioUrl = `data:audio/mp3;base64,${currentAudioBase64}`;
    currentAudio = new Audio(audioUrl);

    // Show speaking indicator
    showSpeakingIndicator(true);

    // Prevent ASR from capturing TTS
    if (isListening) stopListening();

    currentAudio.play()
        .then(() => {
            console.log('Playing question audio');
        })
        .catch(error => {
            console.error('Error playing audio:', error);
            showSpeakingIndicator(false);
        });

    currentAudio.onended = () => {
        showSpeakingIndicator(false);
        if (HANDSFREE_MODE && !awaitingAgentResponse) {
            startListening();
        }
    };

    currentAudio.onerror = () => {
        showSpeakingIndicator(false);
        console.error('Audio playback error');
        if (HANDSFREE_MODE && !awaitingAgentResponse) {
            startListening();
        }
    };
}

// Toggle voice recording
function toggleListening() {
    if (!recognition) {
        alert('Speech recognition is not supported in your browser. Please use Chrome or Edge.');
        return;
    }

    if (isListening) {
        stopListening();
    } else {
        startListening();
    }
}

function startListening() {
    try {
        // Barge-in: cancel any TTS/audio so user can speak immediately
        try {
            if (currentAudio) {
                currentAudio.pause();
                currentAudio = null;
            }
            if (speechUtterance && 'speechSynthesis' in window) {
                window.speechSynthesis.cancel();
            }
        } catch (e) { /* ignore */ }

        recognition.start();
        isListening = true;
        document.getElementById('listenBtn').classList.add('active');
        document.getElementById('listenText').textContent = 'Stop Speaking';
        document.getElementById('listeningIndicator').classList.add('active');
    } catch (error) {
        console.error('Error starting recognition:', error);
    }
}

function stopListening() {
    if (recognition) {
        recognition.stop();
    }
    isListening = false;
    document.getElementById('listenBtn').classList.remove('active');
    document.getElementById('listenText').textContent = 'Start Speaking';
    document.getElementById('listeningIndicator').classList.remove('active');

    // Also cancel any pending auto-submit to avoid accidental sends
    if (autoSubmitTimer) {
        clearTimeout(autoSubmitTimer);
        autoSubmitTimer = null;
    }
}

// Submit answer to agent
function submitAnswer() {
    const answer = document.getElementById('answerText').value.trim();

    if (!answer) {
        alert('Please provide an answer before submitting.');
        return;
    }

    if (!socket || !sessionId) {
        alert('Not connected to interview session');
        return;
    }

    // Stop listening if active
    if (isListening) {
        stopListening();
    }

    // Stop audio if playing
    if (currentAudio) {
        currentAudio.pause();
        showSpeakingIndicator(false);
    }

    // Disable submit button and prevent additional ASR
    document.getElementById('submitAnswerBtn').disabled = true;
    awaitingAgentResponse = true;

    // Add to conversation log
    addToConversationLog('user', answer);

    // Show agent thinking
    showAgentThinking(true);

    // Send to server
    socket.emit('submit_answer', {
        session_id: sessionId,
        answer: answer
    });
}

// Handle evaluation ready
function handleEvaluationReady(data) {
    hideLoading();
    const evaluation = data.evaluation;

    displayComprehensiveResults(evaluation);
    switchPage('resultsPage');
}

// Display comprehensive evaluation results
function displayComprehensiveResults(evaluation) {
    // Overall score and grade
    document.getElementById('finalScore').textContent = evaluation.overall_score.toFixed(1) + '%';
    document.getElementById('grade').textContent = evaluation.grade;

    // Individual scores
    const scores = evaluation.scores || {};
    setScoreBar('techScore', 'techScoreText', scores.technical_competency || 0);
    setScoreBar('commScore', 'commScoreText', scores.communication_skills || 0);
    setScoreBar('expScore', 'expScoreText', scores.experience_alignment || 0);
    setScoreBar('critScore', 'critScoreText', scores.critical_thinking || 0);

    // Summary
    document.getElementById('reportSummary').textContent = evaluation.summary || '';

    // Strengths
    const strengthsList = document.getElementById('strengthsList');
    strengthsList.innerHTML = (evaluation.strengths || []).map(s => `<li>${s}</li>`).join('');

    // Standout moments
    const standoutList = document.getElementById('standoutList');
    standoutList.innerHTML = (evaluation.standout_moments || []).map(s => `<li>${s}</li>`).join('');

    // Areas for improvement
    const improvementsList = document.getElementById('improvementsList');
    improvementsList.innerHTML = (evaluation.areas_for_improvement || []).map(a => `<li>${a}</li>`).join('');

    // Recommendation
    document.getElementById('recommendation').textContent = evaluation.recommendation || '';
    document.getElementById('recommendationReasoning').textContent = evaluation.recommendation_reasoning || '';

    // Next steps
    const nextStepsList = document.getElementById('nextStepsList');
    nextStepsList.innerHTML = (evaluation.next_steps || []).map(n => `<li>${n}</li>`).join('');

    // Detailed evaluations
    const detailedDiv = document.getElementById('detailedEvaluations');
    const questionResponses = evaluation.question_quality_responses || [];
    detailedDiv.innerHTML = questionResponses.map((item, index) => `
        <div class="eval-item">
            <h4>Question ${index + 1}</h4>
            <p class="eval-question"><strong>Q:</strong> ${item.question}</p>
            <p class="eval-answer"><strong>Answer:</strong> ${item.answer_summary}</p>
            <div class="eval-score">Score: ${item.score}/10</div>
            <p class="eval-comment">${item.comment}</p>
        </div>
    `).join('');
}

function setScoreBar(barId, textId, score) {
    const percentage = (score / 100) * 100;
    document.getElementById(barId).style.width = `${percentage}%`;
    document.getElementById(textId).textContent = score;
}

// Add message to conversation log
function addToConversationLog(sender, message, isFollowUp = false) {
    const log = document.getElementById('conversationItems');
    const item = document.createElement('div');
    item.className = `conversation-item ${sender}`;

    const label = sender === 'agent' ?
        (isFollowUp ? '🔄 Follow-up:' : '🤖 AI:') :
        '👤 You:';

    item.innerHTML = `
        <strong>${label}</strong>
        <p>${message}</p>
    `;

    log.appendChild(item);
    log.scrollTop = log.scrollHeight;

    conversationHistory.push({ sender, message, isFollowUp });
}

// UI Helper Functions
function showSpeakingIndicator(show) {
    const indicator = document.getElementById('speakingIndicator');
    if (show) {
        indicator.classList.add('active');
    } else {
        indicator.classList.remove('active');
    }
}

function showAgentThinking(show) {
    const thinking = document.getElementById('agentThinking');
    thinking.style.display = show ? 'flex' : 'none';
}

function updateConnectionStatus(status, text) {
    const statusDiv = document.getElementById('connectionStatus');
    statusDiv.className = `connection-status ${status}`;
    document.getElementById('statusText').textContent = text;
}

function switchPage(pageId) {
    document.querySelectorAll('.page').forEach(page => {
        page.classList.remove('active');
    });
    document.getElementById(pageId).classList.add('active');
}

function showLoading(message) {
    document.getElementById('loadingText').textContent = message;
    document.getElementById('loadingOverlay').classList.add('active');
}

function hideLoading() {
    document.getElementById('loadingOverlay').classList.remove('active');
}

function showStatus(message, type) {
    const statusDiv = document.getElementById('uploadStatus');
    statusDiv.textContent = message;
    statusDiv.className = `status-message ${type}`;
    statusDiv.style.display = 'block';

    setTimeout(() => {
        statusDiv.style.display = 'none';
    }, 5000);
}

function startNewInterview() {
    // Clean up
    if (socket) {
        socket.disconnect();
        socket = null;
    }

    sessionId = null;
    currentAudioBase64 = null;
    currentAudio = null;
    conversationHistory = [];

    if (isListening) {
        stopListening();
    }

    document.getElementById('resumeFile').value = '';
    document.getElementById('fileInfo').textContent = '';
    document.getElementById('startBtn').disabled = true;
    document.getElementById('conversationItems').innerHTML = '';

    switchPage('uploadPage');
}

// Cleanup on page unload
window.addEventListener('beforeunload', () => {
    if (isListening) {
        stopListening();
    }
    if (currentAudio) {
        currentAudio.pause();
    }
    if (socket) {
        socket.disconnect();
    }
});

// Initialize on page load
window.addEventListener('load', () => {
    console.log('Streaming Interview Client Ready');
});
