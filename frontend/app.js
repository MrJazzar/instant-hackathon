const API_URL = "/api";
let currentSessionId = generateUUID();

// DOM Elements
const searchForm = document.getElementById('search-form');
const userInput = document.getElementById('user-input');
const sendBtn = document.getElementById('send-btn');

const uploadBtn = document.getElementById('upload-btn');
const fileUpload = document.getElementById('file-upload');
const uploadStatus = document.getElementById('upload-status');

const evidencePanel = document.getElementById('evidence-panel');
const loadingIndicator = document.getElementById('loading-indicator');

const statusBadge = document.getElementById('status-badge');
const qualityBadge = document.getElementById('quality-badge');
const answerText = document.getElementById('answer-text');
const evidenceTbody = document.getElementById('evidence-tbody');
const actionBanner = document.getElementById('action-banner');
const errorBanner = document.getElementById('error-banner');
const evaluationNote = document.getElementById('evaluation-note');
const precisionValue = document.getElementById('precision-value');
const recallValue = document.getElementById('recall-value');
const f1Value = document.getElementById('f1-value');
const mrrValue = document.getElementById('mrr-value');
const ndcgValue = document.getElementById('ndcg-value');
const pageTitle = document.getElementById('page-title');
const sidebarHealth = document.getElementById('sidebar-health');
const healthDetails = document.getElementById('health-details');
const historyList = document.getElementById('history-list');
const sessionList = document.getElementById('session-list');
const newSessionBtn = document.getElementById('new-session-btn');
const currentSessionLabel = document.getElementById('current-session-label');
const evaluationEmpty = document.getElementById('evaluation-empty');
const evaluationSummary = document.getElementById('evaluation-summary');
const evaluationScore = document.getElementById('evaluation-score');
const evaluationMetricsPage = document.getElementById('evaluation-metrics-page');
const clearHistoryBtn = document.getElementById('clear-history-btn');

// Event Listeners
searchForm.addEventListener('submit', handleSearch);
uploadBtn.addEventListener('click', () => fileUpload.click());
fileUpload.addEventListener('change', handleFileUpload);
document.querySelectorAll('.nav-item, [data-page-target]').forEach(button => {
    button.addEventListener('click', () => showPage(button.dataset.page || button.dataset.pageTarget));
});
document.querySelectorAll('.prompt-chip').forEach(button => {
    button.addEventListener('click', () => {
        userInput.value = button.textContent;
        userInput.focus();
    });
});
clearHistoryBtn.addEventListener('click', clearHistory);
newSessionBtn.addEventListener('click', createNewSession);
loadHealth();
loadHistory();
loadSessions();

function generateUUID() {
    return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function(c) {
        var r = Math.random() * 16 | 0, v = c == 'x' ? r : (r & 0x3 | 0x8);
        return v.toString(16);
    });
}

async function handleFileUpload(e) {
    const file = e.target.files[0];
    if (!file) return;

    if (file.type !== "application/pdf" && !file.name.toLowerCase().endsWith(".pdf")) {
        uploadStatus.textContent = "Only PDF files allowed.";
        uploadStatus.className = "upload-status error";
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    uploadBtn.disabled = true;
    uploadStatus.textContent = "Uploading and indexing...";
    uploadStatus.className = "upload-status";

    try {
        const response = await fetch(`${API_URL}/upload`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();
        
        if (response.ok) {
            uploadStatus.textContent = `Indexed ${data.chunks_indexed} chunks.`;
            uploadStatus.className = "upload-status success";
        } else {
            uploadStatus.textContent = data.detail || "Upload failed.";
            uploadStatus.className = "upload-status error";
        }
    } catch (err) {
        uploadStatus.textContent = "Network error.";
        uploadStatus.className = "upload-status error";
    } finally {
        uploadBtn.disabled = false;
        fileUpload.value = ''; // reset
    }
}

function showError(message) {
    errorBanner.textContent = message;
    errorBanner.classList.remove('hidden');
}

async function handleSearch(e) {
    e.preventDefault();
    
    const text = userInput.value.trim();
    if (!text) return;
    
    // UI State
    userInput.disabled = true;
    sendBtn.disabled = true;
    evidencePanel.classList.add('hidden');
    loadingIndicator.classList.remove('hidden');
    errorBanner.classList.add('hidden');
    actionBanner.classList.add('hidden');
    
    let timeoutId;
    try {
        const controller = new AbortController();
        timeoutId = setTimeout(() => controller.abort(), 120000);
        const response = await fetch(`${API_URL}/chat`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                question: text,
                session_id: currentSessionId
            }),
            signal: controller.signal
        });
        clearTimeout(timeoutId);
        
        loadingIndicator.classList.add('hidden');
        
        if (response.ok) {
            const data = await response.json();
            renderEvidencePanel(data);
            renderEvaluationPage(data.evaluation);
            loadHistory();
        } else {
            let message = "Server error while processing your request.";
            try {
                const errorData = await response.json();
                if (errorData.detail) message = errorData.detail;
            } catch (parseError) {}
            showError(message);
        }
    } catch (err) {
        loadingIndicator.classList.add('hidden');
        showError(err.name === 'AbortError'
            ? "The backend is still starting or taking too long. Wait for Backend online, then try again."
            : "Network error. Please check your connection to the server.");
    } finally {
        clearTimeout(timeoutId);
        userInput.disabled = false;
        sendBtn.disabled = false;
        userInput.focus();
    }
}

function renderEvidencePanel(data) {
    evidencePanel.classList.remove('hidden');
    
    // Status Badge
    let statusText = data.status.charAt(0).toUpperCase() + data.status.slice(1);
    statusBadge.textContent = `Status: ${statusText}`;
    
    // Evidence Quality Badge (mocked based on scores)
    let maxScore = 0;
    if (data.citations && data.citations.length > 0) {
        maxScore = Math.max(...data.citations.map(c => c.score || 0));
    }
    
    if (maxScore > 0.8) {
        qualityBadge.textContent = "Evidence quality: High";
        qualityBadge.style.background = "var(--badge-quality-bg)";
        qualityBadge.style.color = "var(--badge-quality-text)";
    } else if (maxScore > 0.5) {
        qualityBadge.textContent = "Evidence quality: Medium";
        qualityBadge.style.background = "#fef3c7";
        qualityBadge.style.color = "#b45309";
    } else {
        qualityBadge.textContent = "Evidence quality: Low/None";
        qualityBadge.style.background = "#fef2f2";
        qualityBadge.style.color = "#b91c1c";
    }
    
    // Keep generated clinical answers readable without allowing raw HTML through.
    answerText.innerHTML = renderAnswer(data.answer);
    
    // Banners
    if (data.clinical_disclaimer) {
        actionBanner.textContent = "Disclaimer: " + data.clinical_disclaimer;
        actionBanner.classList.remove('hidden');
    }
    
    if (data.status === 'error' || data.status === 'insufficient_evidence') {
        errorBanner.textContent = "Retrieval warning: Not enough evidence or error.";
        errorBanner.classList.remove('hidden');
    }
    
    // Table
    evidenceTbody.innerHTML = '';
    
    if (data.citations && data.citations.length > 0) {
        data.citations.forEach(c => {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td>${c.source}</td>
                <td>${c.section || '-'}</td>
                <td>${c.page_number ?? '-'}</td>
                <td>${c.chunk_number ?? '-'}</td>
                <td>${c.score != null ? c.score.toFixed(2) : '-'}</td>
            `;
            evidenceTbody.appendChild(tr);
        });
    } else {
        const tr = document.createElement('tr');
        tr.innerHTML = `<td colspan="5" style="text-align:center;">No evidence available.</td>`;
        evidenceTbody.appendChild(tr);
    }
}

function renderAnswer(value) {
    const source = String(value || '').replace(/\r\n?/g, '\n');
    const mathTokens = [];
    const escaped = escapeHTML(source).replace(/\$\$([\s\S]+?)\$\$|\$([^$\n]+?)\$/g, (_, block, inline) => {
        const token = `MATH_TOKEN_${mathTokens.length}`;
        mathTokens.push({ token, value: block || inline, display: Boolean(block) });
        return token;
    });

    const html = window.marked
        ? marked.parse(escaped, { breaks: true, headerIds: false, mangle: false })
        : `<p>${escaped.replace(/\n/g, '<br>')}</p>`;

    return mathTokens.reduce((result, item) => {
        const className = item.display ? 'math-block' : 'math-inline';
        const mathValue = item.value
            .replaceAll('\\le', '≤')
            .replaceAll('\\ge', '≥')
            .replaceAll('\\times', '×');
        return result.replaceAll(item.token, `<span class="${className}">${mathValue}</span>`);
    }, html);
}

function renderEvaluation(evaluation) {
    if (!evaluation) {
        const scores = [...document.querySelectorAll('#evidence-tbody tr td:last-child')]
            .map(cell => Number.parseFloat(cell.textContent))
            .filter(score => Number.isFinite(score));
        evaluation = buildFallbackEvaluation(scores);
    }
    if (!evaluation) return;

    const formatMetric = value => Number.isFinite(Number(value)) ? `${(Number(value) * 100).toFixed(1)}%` : 'N/A';
    if (precisionValue) precisionValue.textContent = formatMetric(evaluation.precision_at_k);
    if (recallValue) recallValue.textContent = formatMetric(evaluation.recall_at_k);
    if (f1Value) f1Value.textContent = formatMetric(evaluation.f1_at_k);
    if (mrrValue) mrrValue.textContent = formatMetric(evaluation.mrr);
    if (ndcgValue) ndcgValue.textContent = formatMetric(evaluation.ndcg_at_k);
    if (evaluationNote) evaluationNote.textContent = evaluation.ground_truth_available
        ? 'Labelled retrieval metrics for the ranked evidence.'
        : 'Labelled ground truth is required to calculate Precision, Recall, F1, MRR, and NDCG.';
}

function buildFallbackEvaluation(scores) {
    if (!scores.length) return null;
    const k = scores.length;
    return {
        k,
        top_confidence: Math.max(...scores),
        mean_confidence: scores.reduce((total, score) => total + score, 0) / k,
        lowest_confidence: Math.min(...scores),
        confidence_spread: Math.max(...scores) - Math.min(...scores),
        ground_truth_available: false
    };
}

function showPage(pageId) {
    document.querySelectorAll('.page-view').forEach(page => {
        page.classList.toggle('active-page', page.id === pageId);
    });
    document.querySelectorAll('.nav-item').forEach(item => {
        item.classList.toggle('active', item.dataset.page === pageId);
    });
    const titles = {
        'ask-page': 'Ask the assistant',
        'evaluation-page': 'Evaluation',
        'documents-page': 'Upload documents',
        'history-page': 'History'
    };
    pageTitle.textContent = titles[pageId] || titles['ask-page'];
}

function renderEvaluationPage(evaluation) {
    if (!evaluation) {
        const scores = [...document.querySelectorAll('#evidence-tbody tr td:last-child')]
            .map(cell => Number.parseFloat(cell.textContent))
            .filter(score => Number.isFinite(score));
        evaluation = buildFallbackEvaluation(scores);
    }
    if (!evaluation) return;
    evaluationEmpty.classList.add('hidden');
    evaluationSummary.classList.remove('hidden');
    const formatPercent = value => value == null || !Number.isFinite(Number(value))
        ? 'N/A'
        : `${(Number(value) * 100).toFixed(1)}%`;
    const formatNumber = value => value == null || !Number.isFinite(Number(value))
        ? 'N/A'
        : Number(value).toFixed(3);
    const groundTruthAvailable = evaluation.ground_truth_available === true;

    evaluationScore.textContent = formatPercent(evaluation.mean_confidence);
    evaluationMetricsPage.innerHTML = [
        ['Precision@K', formatPercent(evaluation.precision_at_k)],
        ['Recall@K', formatPercent(evaluation.recall_at_k)],
        ['F1@K', formatPercent(evaluation.f1_at_k)],
        ['MRR', formatNumber(evaluation.mrr)],
        ['NDCG@K', formatNumber(evaluation.ndcg_at_k)],
        ['Metric source', groundTruthAvailable ? 'Labels' : 'Confidence threshold'],
        ['Top confidence', formatPercent(evaluation.top_confidence)],
        ['Mean confidence', formatPercent(evaluation.mean_confidence)],
        ['Lowest confidence', formatPercent(evaluation.lowest_confidence)],
        ['Confidence spread', formatNumber(evaluation.confidence_spread)],
        ['Evaluated chunks', Number.isFinite(Number(evaluation.evaluated_chunks)) ? evaluation.evaluated_chunks : 'N/A']
    ].map(([label, value]) => `<div class="metric-item"><span class="metric-label">${label}</span><strong class="metric-value">${value}</strong></div>`).join('');
}

async function loadHealth() {
    try {
        const response = await fetch(`${API_URL}/health`);
        const data = await response.json();
        sidebarHealth.textContent = 'Backend online';
        healthDetails.innerHTML = `<span><strong>Status</strong> ${data.status}</span><span><strong>Indexed chunks</strong> ${data.chunks_indexed}</span><span><strong>Active sessions</strong> ${data.sessions_active}</span>`;
    } catch (err) {
        sidebarHealth.textContent = 'Backend unavailable';
        healthDetails.textContent = 'Could not reach the backend.';
    }
}

async function loadHistory() {
    try {
        const response = await fetch(`${API_URL}/history/${currentSessionId}`);
        const data = await response.json();
        historyList.innerHTML = data.turns.length
            ? data.turns.map(turn => `<div class="history-item"><span class="history-role">${escapeHTML(turn.role)}</span>${escapeHTML(turn.content)}</div>`).join('')
            : '<p class="muted-text">No questions asked yet.</p>';
        currentSessionLabel.textContent = `Session ${currentSessionId.slice(0, 8)}`;
    } catch (err) {
        historyList.innerHTML = '<p class="muted-text">History is unavailable right now.</p>';
    }
}

async function loadSessions() {
    try {
        const response = await fetch(`${API_URL}/sessions`);
        const data = await response.json();
        sessionList.innerHTML = data.sessions.length
            ? data.sessions.map(session => `
                <button type="button" class="session-item ${session.session_id === currentSessionId ? 'active' : ''}" data-session-id="${session.session_id}">
                    <strong>${escapeHTML(session.title)}</strong><span>${session.message_count / 2} turns</span>
                </button>`).join('')
            : '<p class="muted-text">No saved sessions yet.</p>';
        sessionList.querySelectorAll('.session-item').forEach(item => {
            item.addEventListener('click', () => selectSession(item.dataset.sessionId));
        });
    } catch (err) {
        sessionList.innerHTML = '<p class="muted-text">Saved sessions are unavailable right now.</p>';
    }
}

async function selectSession(sessionId) {
    currentSessionId = sessionId;
    await loadHistory();
    await loadSessions();
    showPage('history-page');
}

function createNewSession() {
    currentSessionId = generateUUID();
    historyList.innerHTML = '<p class="muted-text">No questions asked yet.</p>';
    currentSessionLabel.textContent = `Session ${currentSessionId.slice(0, 8)}`;
    loadSessions();
    showPage('ask-page');
    userInput.focus();
}

async function clearHistory() {
    try {
        await fetch(`${API_URL}/history/${currentSessionId}`, { method: 'DELETE' });
        historyList.innerHTML = '<p class="muted-text">No questions asked yet.</p>';
        await loadSessions();
    } catch (err) {
        showError('Could not clear this session.');
    }
}

function escapeHTML(value) {
    return String(value).replace(/[&<>'"]/g, character => ({
        '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;'
    }[character]));
}
