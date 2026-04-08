/* =====================================================
   Hybrid Intelligence Council — Frontend Logic
   ===================================================== */

let ws = null;
let currentPage = 'dashboard';

// ==================== Init ====================

document.addEventListener('DOMContentLoaded', () => {
    setupNavigation();
    connectWebSocket();
    loadDashboard();
});

// ==================== Navigation ====================

function setupNavigation() {
    document.querySelectorAll('.nav-item').forEach(item => {
        item.addEventListener('click', () => {
            const page = item.dataset.page;
            navigateTo(page);
        });
    });
}

function navigateTo(page) {
    currentPage = page;
    document.querySelectorAll('.nav-item').forEach(i => i.classList.remove('active'));
    document.querySelector(`.nav-item[data-page="${page}"]`)?.classList.add('active');

    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    const pageEl = document.getElementById(`page-${page}`);
    if (pageEl) pageEl.classList.add('active');

    closeSidebar();

    if (page === 'dashboard') loadDashboard();
    else if (page === 'history') loadHistory();
    else if (page === 'settings') loadSettings();
    else if (page === 'docs') loadDocs();
    else if (page === 'source') loadSourceTree();
}

function toggleSidebar() {
    document.getElementById('sidebar').classList.toggle('open');
}

function closeSidebar() {
    document.getElementById('sidebar').classList.remove('open');
}

// ==================== WebSocket ====================

function connectWebSocket() {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    ws = new WebSocket(`${proto}://${location.host}/ws`);

    ws.onopen = () => {
        setInterval(() => {
            if (ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ type: 'ping' }));
            }
        }, 30000);
    };

    ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        handleWSMessage(msg);
    };

    ws.onclose = () => {
        setTimeout(connectWebSocket, 3000);
    };
}

function handleWSMessage(msg) {
    if (msg.type === 'progress') {
        addProgressLog(msg.message, 'info');
        updateProgressBar(msg.phase);
    } else if (msg.type === 'complete') {
        addProgressLog(msg.message, 'success');
        setProgressBar(100);
    } else if (msg.type === 'error') {
        addProgressLog('Error: ' + msg.message, 'error');
    }
}

// ==================== Dashboard ====================

async function loadDashboard() {
    try {
        const res = await fetch('/api/status');
        const data = await res.json();

        const activeKeys = Object.values(data.api_keys).filter(v => v).length;
        document.getElementById('statKeys').textContent = activeKeys + '/5';
        document.getElementById('statSessions').textContent = data.total_sessions;
        document.getElementById('statPython').textContent = data.python_version;

        const badge = document.getElementById('statusBadge');
        const dot = badge.querySelector('.status-dot');
        if (data.status === 'ready') {
            dot.className = 'status-dot ready';
            badge.querySelector('span:last-child').textContent = '';
        } else {
            dot.className = 'status-dot';
            badge.querySelector('span:last-child').textContent = '';
        }

        loadRecentSessions();
    } catch (e) {
        console.error('Status load failed:', e);
    }
}

async function loadRecentSessions() {
    try {
        const res = await fetch('/api/sessions');
        const data = await res.json();
        const container = document.getElementById('recentSessions');

        if (!data.sessions || data.sessions.length === 0) {
            container.innerHTML = '<p class="text-muted">‌.</p>';
            return;
        }

        const recent = data.sessions.slice(0, 3);
        container.innerHTML = recent.map(s => `
            <div class="history-item" onclick="this.classList.toggle('expanded')">
                <div class="history-header">
                    <span class="history-prompt">${escapeHtml(s.prompt.substring(0, 80))}${s.prompt.length > 80 ? '...' : ''}</span>
                    <span class="history-time">${formatTime(s.timestamp)}</span>
                </div>
                <div class="history-badges">
                    <span class="meta-badge ${s.is_success ? 'success' : 'fail'}">${s.is_success ? '✅' : '❌'}</span>
                    <span class="meta-badge info">⏱️ ${s.elapsed_seconds.toFixed(1)}s</span>
                </div>
                <div class="history-output">${escapeHtml(s.final_output || 'Output')}</div>
            </div>
        `).join('');
    } catch (e) {
        console.error('Recent sessions load failed:', e);
    }
}

// ==================== Ask ====================

function quickAsk() {
    const input = document.getElementById('quickAskInput');
    const prompt = input.value.trim();
    if (!prompt) return;
    document.getElementById('askInput').value = prompt;
    navigateTo('ask');
    submitAsk();
}

async function submitAsk() {
    const prompt = document.getElementById('askInput').value.trim();
    if (!prompt) {
        showToast('', 'error');
        return;
    }

    const timeout = parseFloat(document.getElementById('askTimeout').value) || 120;

    document.getElementById('askBtn').disabled = true;
    document.getElementById('askBtnText').textContent = 'Processing...';
    document.getElementById('askSpinner').classList.remove('hidden');

    const progressCard = document.getElementById('progressCard');
    const resultCard = document.getElementById('resultCard');
    progressCard.classList.remove('hidden');
    resultCard.classList.add('hidden');
    document.getElementById('progressLog').innerHTML = '';
    setProgressBar(0);

    addProgressLog('Submit...', 'info');

    try {
        const res = await fetch('/api/ask', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt, timeout }),
        });
        const data = await res.json();

        setProgressBar(100);
        addProgressLog('Processing completed!', 'success');

        resultCard.classList.remove('hidden');
        renderResult(data);
        showToast(data.is_success ? '!' : '', data.is_success ? 'success' : 'error');
    } catch (e) {
        addProgressLog(': ' + e.message, 'error');
        showToast(': ' + e.message, 'error');
    } finally {
        document.getElementById('askBtn').disabled = false;
        document.getElementById('askBtnText').textContent = '🚀';
        document.getElementById('askSpinner').classList.add('hidden');
    }
}

function renderResult(data) {
    const meta = document.getElementById('resultMeta');
    meta.innerHTML = `
        <span class="meta-badge ${data.is_success ? 'success' : 'fail'}">${data.is_success ? '✅' : '❌'}</span>
        <span class="meta-badge info">⏱️ ${data.elapsed_seconds.toFixed(1)}</span>
        <span class="meta-badge info">🔢 ${data.total_tokens.toLocaleString()}</span>
        ${data.phases_completed.map(p => `<span class="meta-badge warn">📌 ${p}</span>`).join('')}
    `;

    const output = document.getElementById('resultOutput');
    output.textContent = data.final_output || (data.errors.length ? 'Error: ' + data.errors.join(', ') : 'Output');
}

// ==================== Progress ====================

function addProgressLog(message, type = '') {
    const log = document.getElementById('progressLog');
    const entry = document.createElement('div');
    entry.className = `log-entry ${type}`;
    entry.textContent = `[${new Date().toLocaleTimeString('fa')}] ${message}`;
    log.appendChild(entry);
    log.scrollTop = log.scrollHeight;
}

function setProgressBar(percent) {
    document.getElementById('progressFill').style.width = percent + '%';
}

function updateProgressBar(phase) {
    const phases = { starting: 5, meta_router: 15, research: 35, analysis: 50, debate: 65, synthesis: 80, review: 90, finalize: 95 };
    setProgressBar(phases[phase] || 10);
}

// ==================== History ====================

async function loadHistory() {
    try {
        const res = await fetch('/api/sessions');
        const data = await res.json();
        const container = document.getElementById('historyList');

        if (!data.sessions || data.sessions.length === 0) {
            container.innerHTML = '<div class="card"><div class="empty-state"><span class="empty-icon">📋</span><p>‌</p></div></div>';
            return;
        }

        container.innerHTML = data.sessions.map(s => `
            <div class="history-item" onclick="this.classList.toggle('expanded')">
                <div class="history-header">
                    <span class="history-prompt">${escapeHtml(s.prompt.substring(0, 100))}${s.prompt.length > 100 ? '...' : ''}</span>
                    <span class="history-time">${formatTime(s.timestamp)}</span>
                </div>
                <div class="history-badges">
                    <span class="meta-badge ${s.is_success ? 'success' : 'fail'}">${s.is_success ? '✅' : '❌'}</span>
                    <span class="meta-badge info">⏱️ ${s.elapsed_seconds.toFixed(1)}s</span>
                    <span class="meta-badge info">🔢 ${s.total_tokens.toLocaleString()}</span>
                    ${s.phases_completed.map(p => `<span class="meta-badge warn">${p}</span>`).join('')}
                </div>
                <div class="history-output">${escapeHtml(s.final_output || 'Output')}</div>
            </div>
        `).join('');
    } catch (e) {
        console.error('History load failed:', e);
    }
}

// ==================== Settings ====================

async function loadSettings() {
    try {
        const [envRes, cfgRes] = await Promise.all([
            fetch('/api/env'),
            fetch('/api/config'),
        ]);
        const envData = await envRes.json();
        const cfgData = await cfgRes.json();

        document.getElementById('configEditor').value = cfgData.content || '';

        const keyMap = {
            'OPENAI_API_KEY': 'key_OPENAI_API_KEY',
            'ANTHROPIC_API_KEY': 'key_ANTHROPIC_API_KEY',
            'GOOGLE_API_KEY': 'key_GOOGLE_API_KEY',
            'GROQ_API_KEY': 'key_GROQ_API_KEY',
            'GROK_API_KEY': 'key_GROK_API_KEY',
        };

        for (const [envKey, inputId] of Object.entries(keyMap)) {
            const el = document.getElementById(inputId);
            if (el && envData.keys && envData.keys[envKey]) {
                el.placeholder = envData.keys[envKey];
            }
        }
    } catch (e) {
        console.error('Settings load failed:', e);
    }
}

async function saveApiKeys() {
    const keys = {};
    const keyIds = ['OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'GOOGLE_API_KEY', 'GROQ_API_KEY', 'GROK_API_KEY'];

    for (const key of keyIds) {
        const val = document.getElementById(`key_${key}`).value.trim();
        if (val) keys[key] = val;
    }

    if (Object.keys(keys).length === 0) {
        showToast('', 'error');
        return;
    }

    try {
        const res = await fetch('/api/env', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ keys }),
        });
        const data = await res.json();

        const status = document.getElementById('keySaveStatus');
        if (data.success) {
            status.textContent = '✅ Save';
            status.style.color = 'var(--success)';
            showToast('Save', 'success');
            loadDashboard();
        } else {
            status.textContent = '❌ Error: ' + data.error;
            status.style.color = 'var(--error)';
        }
    } catch (e) {
        showToast('', 'error');
    }
}

async function saveConfig() {
    const content = document.getElementById('configEditor').value;

    try {
        const res = await fetch('/api/config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ content }),
        });
        const data = await res.json();

        const status = document.getElementById('configSaveStatus');
        if (data.success) {
            status.textContent = '✅ Save';
            status.style.color = 'var(--success)';
            showToast('Configuration saved successfully.', 'success');
        } else {
            status.textContent = '❌ ' + data.error;
            status.style.color = 'var(--error)';
        }
    } catch (e) {
        showToast('', 'error');
    }
}

function togglePassword(inputId) {
    const el = document.getElementById(inputId);
    el.type = el.type === 'password' ? 'text' : 'password';
}

// ==================== Docs ====================

let docsCache = null;

async function loadDocs() {
    try {
        if (!docsCache) {
            const res = await fetch('/api/docs');
            docsCache = await res.json();
        }

        const sidebar = document.getElementById('docsSidebar');
        const grouped = {};
        for (const doc of docsCache.docs) {
            if (!grouped[doc.category]) grouped[doc.category] = [];
            grouped[doc.category].push(doc);
        }

        let html = '';
        for (const [category, docs] of Object.entries(grouped)) {
            html += `<div class="docs-category">${category}</div>`;
            for (const doc of docs) {
                const name = doc.name.replace(/_/g, ' ').replace(/^\d+\s*/, '');
                html += `<a class="docs-link" onclick="loadDoc('${doc.path}')" title="${doc.name}">${name}</a>`;
            }
        }
        sidebar.innerHTML = html;
    } catch (e) {
        console.error('Docs load failed:', e);
    }
}

async function loadDoc(path) {
    try {
        document.querySelectorAll('.docs-link').forEach(l => l.classList.remove('active'));
        event.target.classList.add('active');

        const res = await fetch(`/api/docs/${path}`);
        const data = await res.json();

        const viewer = document.getElementById('docsViewer');
        viewer.innerHTML = renderMarkdown(data.content || '');
    } catch (e) {
        console.error('Doc load failed:', e);
    }
}

// ==================== Source ====================

async function loadSourceTree() {
    try {
        const res = await fetch('/api/source-tree');
        const data = await res.json();
        const sidebar = document.getElementById('sourceSidebar');

        const grouped = {};
        for (const f of data.files) {
            const parts = f.path.split('/');
            const dir = parts.length > 2 ? parts.slice(0, 2).join('/') : parts[0];
            if (!grouped[dir]) grouped[dir] = [];
            grouped[dir].push(f);
        }

        let html = '';
        for (const [dir, files] of Object.entries(grouped)) {
            html += `<div class="docs-category">${dir}</div>`;
            for (const f of files) {
                const name = f.path.split('/').pop();
                const size = (f.size / 1024).toFixed(1);
                html += `<a class="docs-link" onclick="loadSource('${f.path}')" title="${f.path}">${name} <small style="color:var(--text-muted)">(${size}KB)</small></a>`;
            }
        }
        sidebar.innerHTML = html;
    } catch (e) {
        console.error('Source tree load failed:', e);
    }
}

async function loadSource(path) {
    try {
        document.querySelectorAll('#sourceSidebar .docs-link').forEach(l => l.classList.remove('active'));
        event.target.classList.add('active');

        const res = await fetch(`/api/source/${path}`);
        const data = await res.json();

        const viewer = document.getElementById('sourceViewer');
        if (data.content) {
            const lines = data.content.split('\n');
            const numbered = lines.map((line, i) => {
                const num = String(i + 1).padStart(4, ' ');
                return `<span style="color:var(--text-muted);user-select:none">${num}</span>  ${escapeHtml(line)}`;
            }).join('\n');
            viewer.innerHTML = `<pre style="margin:0;font-size:13px;line-height:1.6">${numbered}</pre>`;
        } else {
            viewer.textContent = '';
        }
    } catch (e) {
        console.error('Source load failed:', e);
    }
}

// ==================== Markdown Renderer ====================

function renderMarkdown(md) {
    let html = md;

    html = html.replace(/```(\w*)\n([\s\S]*?)```/g, (_, lang, code) => {
        return `<pre><code>${escapeHtml(code.trim())}</code></pre>`;
    });

    html = html.replace(/`([^`]+)`/g, '<code>$1</code>');

    html = html.replace(/^### (.+)$/gm, '<h3>$1</h3>');
    html = html.replace(/^## (.+)$/gm, '<h2>$1</h2>');
    html = html.replace(/^# (.+)$/gm, '<h1>$1</h1>');

    html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/\*([^*]+)\*/g, '<em>$1</em>');

    html = html.replace(/^> (.+)$/gm, '<blockquote>$1</blockquote>');

    html = html.replace(/^---$/gm, '<hr>');

    html = html.replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2" target="_blank" style="color:var(--accent)">$1</a>');

    html = html.replace(/^\| (.+) \|$/gm, (match) => {
        const cells = match.split('|').filter(c => c.trim());
        if (cells.some(c => /^[\s-:]+$/.test(c))) return '';
        const row = cells.map(c => `<td>${c.trim()}</td>`).join('');
        return `<tr>${row}</tr>`;
    });
    html = html.replace(/(<tr>[\s\S]*?<\/tr>[\s]*)+/g, (match) => {
        const rows = match.trim();
        if (!rows) return '';
        const firstRow = rows.match(/<tr>(.*?)<\/tr>/);
        if (firstRow) {
            const headerRow = firstRow[1].replace(/<td>/g, '<th>').replace(/<\/td>/g, '</th>');
            const rest = rows.replace(firstRow[0], '');
            return `<table><thead><tr>${headerRow}</tr></thead><tbody>${rest}</tbody></table>`;
        }
        return `<table>${rows}</table>`;
    });

    html = html.replace(/^- (.+)$/gm, '<li>$1</li>');
    html = html.replace(/(<li>.*<\/li>\s*)+/g, (match) => `<ul>${match}</ul>`);

    html = html.replace(/^(\d+)\. (.+)$/gm, '<li>$2</li>');

    const lines = html.split('\n');
    const result = [];
    for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed) {
            result.push('');
        } else if (trimmed.startsWith('<')) {
            result.push(trimmed);
        } else {
            result.push(`<p>${trimmed}</p>`);
        }
    }

    return result.join('\n');
}

// ==================== Utilities ====================

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function formatTime(ts) {
    if (!ts) return '';
    const d = new Date(ts * 1000);
    return d.toLocaleString('fa-IR');
}

function showToast(message, type = 'info') {
    const container = document.getElementById('toastContainer');
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => toast.remove(), 4000);
}
