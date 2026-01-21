// Resume-JD Matcher JavaScript
const API_BASE_URL = 'http://localhost:5000';

let resumeFile = null;
let sessionId = null;

// File upload handling
document.getElementById('resumeFileInput').addEventListener('change', function(e) {
    resumeFile = e.target.files[0];
    if (resumeFile) {
        document.getElementById('resumeFileName').textContent = `Selected: ${resumeFile.name}`;
        checkReadyToAnalyze();
    }
});

document.getElementById('jdTextArea').addEventListener('input', checkReadyToAnalyze);

function checkReadyToAnalyze() {
    const jdText = document.getElementById('jdTextArea').value.trim();
    const analyzeBtn = document.getElementById('analyzeBtn');
    
    if (resumeFile && jdText.length > 50) {
        analyzeBtn.disabled = false;
    } else {
        analyzeBtn.disabled = true;
    }
}

async function analyzeResumeJD() {
    if (!resumeFile) {
        showStatus('Please upload a resume', 'error');
        return;
    }

    const jdText = document.getElementById('jdTextArea').value.trim();
    if (!jdText) {
        showStatus('Please paste job description', 'error');
        return;
    }

    showLoading(true);
    hideStatus();

    try {
        // Step 1: Upload resume
        const formData = new FormData();
        formData.append('resume', resumeFile);
        formData.append('duration', 20);

        const uploadResponse = await fetch(`${API_BASE_URL}/api/upload-resume`, {
            method: 'POST',
            body: formData
        });

        if (!uploadResponse.ok) {
            throw new Error('Failed to upload resume');
        }

        const uploadData = await uploadResponse.json();
        sessionId = uploadData.session_id;

        // Step 2: Analyze resume vs JD
        const analysisResponse = await fetch(`${API_BASE_URL}/api/analyze-resume-jd`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                session_id: sessionId,
                job_description: jdText
            })
        });

        if (!analysisResponse.ok) {
            throw new Error('Failed to analyze resume');
        }

        const analysis = await analysisResponse.json();
        displayResults(analysis);

    } catch (error) {
        console.error('Analysis error:', error);
        showStatus(`Error: ${error.message}`, 'error');
    } finally {
        showLoading(false);
    }
}

function displayResults(analysis) {
    const resultsContainer = document.getElementById('resultsContainer');
    resultsContainer.classList.add('active');

    // Scores
    animateScore('feasibilityScore', analysis.feasibility_score || 0);
    animateScore('atsScore', analysis.ats_compatibility_score || 0);

    // Overall Assessment
    document.getElementById('overallAssessment').textContent = analysis.overall_assessment || 'No assessment available';

    // Missing Keywords
    const keywordsContainer = document.getElementById('missingKeywords');
    keywordsContainer.innerHTML = '';
    if (analysis.missing_keywords && analysis.missing_keywords.length > 0) {
        analysis.missing_keywords.forEach(item => {
            const tag = document.createElement('span');
            tag.className = `keyword-tag ${item.importance === 'critical' ? 'critical' : ''}`;
            tag.innerHTML = `<strong>${item.keyword}</strong> - ${item.reason}`;
            keywordsContainer.appendChild(tag);
        });
    } else {
        keywordsContainer.innerHTML = '<p style="color: var(--text-muted);">All key keywords present</p>';
    }

    // Skills Gap
    const skillsGapContainer = document.getElementById('skillsGap');
    skillsGapContainer.innerHTML = '';
    if (analysis.skills_gap && analysis.skills_gap.length > 0) {
        analysis.skills_gap.forEach(item => {
            const gapDiv = document.createElement('div');
            gapDiv.className = 'gap-item';
            gapDiv.innerHTML = `
                <strong style="color: var(--neon-green);">${item.skill}</strong>
                <p style="color: var(--text-secondary); margin: 8px 0;">Type: ${item.gap_type}</p>
                <p style="color: var(--text-muted);">Suggestion: ${item.suggestion}</p>
            `;
            skillsGapContainer.appendChild(gapDiv);
        });
    } else {
        skillsGapContainer.innerHTML = '<p style="color: var(--text-muted);">No significant skills gap detected</p>';
    }

    // Problem Sections (Accordion)
    const problemSectionsContainer = document.getElementById('problemSections');
    problemSectionsContainer.innerHTML = '';
    if (analysis.problem_sections && analysis.problem_sections.length > 0) {
        analysis.problem_sections.forEach((section, index) => {
            const accordion = document.createElement('div');
            accordion.className = 'accordion';
            
            const header = document.createElement('div');
            header.className = 'accordion-header';
            header.innerHTML = `
                <span><strong>${section.section}</strong> - ${section.importance.toUpperCase()}</span>
                <span>[+]</span>
            `;
            header.onclick = () => toggleAccordion(index);
            
            const content = document.createElement('div');
            content.className = 'accordion-content';
            content.id = `accordion-${index}`;
            content.innerHTML = `
                <p style="color: var(--text-primary); margin-bottom: 15px;"><strong>ISSUES:</strong></p>
                <ul class="suggestion-list">
                    ${section.issues.map(issue => `<li>${issue}</li>`).join('')}
                </ul>
                <p style="color: var(--text-primary); margin: 15px 0;"><strong>SUGGESTIONS:</strong></p>
                <ul class="suggestion-list">
                    ${section.suggestions.map(suggestion => `<li>${suggestion}</li>`).join('')}
                </ul>
            `;
            
            accordion.appendChild(header);
            accordion.appendChild(content);
            problemSectionsContainer.appendChild(accordion);
        });
    } else {
        problemSectionsContainer.innerHTML = '<p style="color: var(--neon-green);">All sections look good!</p>';
    }

    // Strengths
    const strengthsList = document.getElementById('strengthsList');
    strengthsList.innerHTML = '';
    if (analysis.strengths && analysis.strengths.length > 0) {
        analysis.strengths.forEach(strength => {
            const li = document.createElement('li');
            li.textContent = strength;
            strengthsList.appendChild(li);
        });
    }

    // Action Items
    const actionItemsList = document.getElementById('actionItemsList');
    actionItemsList.innerHTML = '';
    if (analysis.action_items && analysis.action_items.length > 0) {
        analysis.action_items.forEach(action => {
            const li = document.createElement('li');
            li.textContent = action;
            actionItemsList.appendChild(li);
        });
    }

    // ATS Recommendations
    const atsRecommendationsList = document.getElementById('atsRecommendationsList');
    atsRecommendationsList.innerHTML = '';
    if (analysis.ats_recommendations && analysis.ats_recommendations.length > 0) {
        analysis.ats_recommendations.forEach(recommendation => {
            const li = document.createElement('li');
            li.textContent = recommendation;
            atsRecommendationsList.appendChild(li);
        });
    }

    // Scroll to results
    resultsContainer.scrollIntoView({ behavior: 'smooth' });
}

function toggleAccordion(index) {
    const content = document.getElementById(`accordion-${index}`);
    const allContents = document.querySelectorAll('.accordion-content');
    
    // Close all other accordions
    allContents.forEach((item, i) => {
        if (i !== index) {
            item.classList.remove('active');
        }
    });
    
    // Toggle current
    content.classList.toggle('active');
}

function animateScore(elementId, targetScore) {
    const element = document.getElementById(elementId);
    let currentScore = 0;
    const increment = targetScore / 50;
    const interval = setInterval(() => {
        currentScore += increment;
        if (currentScore >= targetScore) {
            currentScore = targetScore;
            clearInterval(interval);
        }
        element.textContent = Math.round(currentScore);
    }, 20);
}

function showLoading(show) {
    const overlay = document.getElementById('loadingOverlay');
    if (show) {
        overlay.classList.add('active');
    } else {
        overlay.classList.remove('active');
    }
}

function showStatus(message, type = 'success') {
    const statusDiv = document.getElementById('statusMessage');
    statusDiv.textContent = message;
    statusDiv.className = `status-message ${type}`;
    statusDiv.style.display = 'block';
}

function hideStatus() {
    document.getElementById('statusMessage').style.display = 'none';
}
