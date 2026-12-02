/**
 * XAI-PE Analyzer - frontend
 * Scan queue, session history, report rendering and the model view.
 */

const MAX_UPLOAD_BYTES = 100 * 1024 * 1024;
const HISTORY_KEY = 'xaipe.history';
const HISTORY_LIMIT = 25;
const ALLOWED_EXT = ['exe', 'dll', 'sys', 'scr', 'ocx'];
const ENTROPY_MAX = 8;
const ENTROPY_HIGH = 7;
const TOAST_MS = 2400;

const $ = (id) => document.getElementById(id);

const dom = {
    uploadArea: $('uploadArea'), fileInput: $('fileInput'),
    pathForm: $('pathForm'), pathInput: $('pathInput'), pathHelp: $('pathHelp'), scanPathBtn: $('scanPathBtn'),
    historyList: $('historyList'), historyEmpty: $('historyEmpty'), clearHistoryBtn: $('clearHistoryBtn'),
    report: $('resultsSection'), emptyState: $('emptyState'), loading: $('loadingOverlay'), loadingText: $('loadingText'),
    errorState: $('errorState'), errorText: $('errorText'), retryBtn: $('retryBtn'), sampleBtn: $('sampleBtn'),
    resultView: $('resultView'), resultFile: $('resultFile'), resultPath: $('resultPath'),
    exportBtn: $('exportBtn'), newScanBtn: $('newScanBtn'),
    verdict: $('verdictContainer'), verdictLabel: $('verdictLabel'), confidenceText: $('confidenceText'),
    probMalware: $('probMalware'), confidenceFill: $('confidenceFill'),
    whySummary: $('whySummary'), featuresList: $('featuresList'), toggleZeroBtn: $('toggleZeroBtn'),
    peBlock: $('peBlock'), fileInfoGrid: $('fileInfoGrid'),
    sectionsBlock: $('sectionsBlock'), sectionsBody: $('sectionsBody'),
    importsBlock: $('importsBlock'), importsSummary: $('importsSummary'), suspiciousList: $('suspiciousList'), dllList: $('dllList'),
    hashList: $('hashList'),
    modelStatus: $('modelStatus'), importanceList: $('importanceList'), importanceState: $('importanceState'),
    trainForm: $('trainForm'), sampleCount: $('sampleCount'), trainBtn: $('trainBtn'), trainHelp: $('trainHelp'), trainMetrics: $('trainMetrics'),
    toast: $('toast'),
};

const state = {
    history: loadHistory(),
    queue: [],
    running: false,
    currentId: null,
    currentResult: null,
    lastJob: null,
    showZero: false,
    trainArmed: false,
};

/* ---------- small helpers ---------- */

function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    Object.entries(attrs).forEach(([key, value]) => {
        if (value === null || value === undefined || value === false) return;
        if (key === 'className') node.className = value;
        else if (key === 'style') Object.entries(value).forEach(([prop, v]) => node.style.setProperty(prop, v));
        else if (key.startsWith('on')) node.addEventListener(key.slice(2).toLowerCase(), value);
        else node.setAttribute(key, value === true ? '' : value);
    });
    children.flat().forEach((child) => {
        if (child === null || child === undefined || child === false) return;
        node.append(child instanceof Node ? child : String(child));
    });
    return node;
}

function formatBytes(bytes) {
    if (!Number.isFinite(bytes)) return 'Unknown';
    const units = ['B', 'KB', 'MB', 'GB'];
    let value = bytes;
    let unit = 0;
    while (value >= 1024 && unit < units.length - 1) { value /= 1024; unit += 1; }
    return `${value.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`;
}

function formatPercent(value) {
    if (!Number.isFinite(value)) return '-';
    return value < 0.01 && value > 0 ? '<0.01%' : `${value.toFixed(2)}%`;
}

function formatCompiled(epoch) {
    if (!epoch) return 'Not recorded';
    const date = new Date(epoch * 1000);
    // reproducible builds store a hash in this field, not a date: say so rather than print a nonsense year
    const year = date.getUTCFullYear();
    if (Number.isNaN(date.getTime()) || year < 1995 || date.getTime() > Date.now() + 86400000) {
        return `Not a date (0x${epoch.toString(16)})`;
    }
    return date.toISOString().slice(0, 10);
}

function extensionOf(name) {
    const dot = name.lastIndexOf('.');
    return dot === -1 ? '' : name.slice(dot + 1).toLowerCase();
}

let toastTimer = null;
function toast(message) {
    dom.toast.textContent = message;
    dom.toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { dom.toast.hidden = true; }, TOAST_MS);
}

async function copyText(text, label) {
    try {
        await navigator.clipboard.writeText(text);
        toast(`${label} copied`);
    } catch (error) {
        toast(`Could not copy ${label}: ${error.message}`);
    }
}

async function requestJSON(url, options) {
    let response;
    try {
        response = await fetch(url, options);
    } catch (error) {
        throw new Error(`The analyzer server did not answer. Is app.py still running? (${error.message})`);
    }
    let body;
    try {
        body = await response.json();
    } catch {
        throw new Error(`The server sent an unreadable reply (HTTP ${response.status}).`);
    }
    if (!response.ok || body.error) throw new Error(body.error || `Request failed (HTTP ${response.status}).`);
    return body;
}

/* ---------- history ---------- */

function loadHistory() {
    try {
        const raw = JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]');
        return Array.isArray(raw) ? raw.filter((item) => item && item.result) : [];
    } catch {
        return [];
    }
}

function saveHistory() {
    const done = state.history
        .filter((item) => item.result)
        .slice(0, HISTORY_LIMIT)
        .map(({ id, filename, path, status, result, scanned_at }) => ({ id, filename, path, status, result, scanned_at }));
    try {
        localStorage.setItem(HISTORY_KEY, JSON.stringify(done));
    } catch (error) {
        console.warn('History not saved:', error);
    }
}

function historyLabel(item) {
    if (item.status === 'running') return ['Scanning', 'running'];
    if (item.status === 'error') return ['Failed', 'error'];
    if (!item.result) return ['Queued', 'queued'];
    const word = item.result.prediction === 'MALWARE' ? 'Malware' : 'Benign';
    return [`${word} ${formatPercent(item.result.probability_malware)}`, item.result.prediction];
}

function renderHistory() {
    dom.historyList.replaceChildren(...state.history.map((item) => {
        const [label, verdict] = historyLabel(item);
        const selectable = Boolean(item.result) || item.status === 'error';
        return el('li', {},
            el('button', {
                type: 'button',
                className: 'history__item',
                'aria-current': item.id === state.currentId ? 'true' : null,
                disabled: !selectable,
                title: item.path || item.filename,
                onClick: () => selectHistory(item.id),
            },
            el('span', { className: 'history__name' }, item.filename),
            el('span', { className: 'history__state', 'data-verdict': verdict }, label)));
    }));
    const empty = state.history.length === 0;
    dom.historyEmpty.hidden = !empty;
    dom.clearHistoryBtn.hidden = empty;
}

function selectHistory(id) {
    const item = state.history.find((entry) => entry.id === id);
    if (!item) return;
    state.currentId = id;
    if (item.result) showResult(item.result);
    else if (item.status === 'error') showError(item.error, item.job);
    renderHistory();
}

/* ---------- queue ---------- */

function enqueue(job) {
    const item = {
        id: `${Date.now()}-${Math.random().toString(16).slice(2, 8)}`,
        filename: job.file ? job.file.name : job.path.split(/[\\/]/).pop(),
        path: job.path || null,
        status: 'queued',
        job,
    };
    state.history.unshift(item);
    state.queue.push(item);
    renderHistory();
    runQueue();
}

async function runQueue() {
    if (state.running) return;
    state.running = true;
    while (state.queue.length) {
        const item = state.queue.shift();
        item.status = 'running';
        state.currentId = item.id;
        renderHistory();
        showLoading(item.filename, state.queue.length);
        try {
            item.result = await runJob(item.job);
            item.status = 'done';
            item.scanned_at = new Date().toISOString();
            if (state.currentId === item.id) showResult(item.result);
        } catch (error) {
            item.status = 'error';
            item.error = error.message;
            if (state.currentId === item.id) showError(error.message, item.job);
        }
        saveHistory();
        renderHistory();
    }
    state.running = false;
}

function runJob(job) {
    if (job.file) {
        const form = new FormData();
        form.append('file', job.file);
        return requestJSON('/api/analyze', { method: 'POST', body: form });
    }
    return requestJSON('/api/scan-path', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: job.path }),
    });
}

function queueFiles(fileList) {
    const rejected = [];
    Array.from(fileList).forEach((file) => {
        if (!ALLOWED_EXT.includes(extensionOf(file.name))) rejected.push(`${file.name} is not a PE type`);
        else if (file.size > MAX_UPLOAD_BYTES) rejected.push(`${file.name} is over 100 MB`);
        else enqueue({ file });
    });
    if (rejected.length) toast(`Skipped: ${rejected.join('; ')}`);
}

/* ---------- report states ---------- */

function showOnly(view) {
    [dom.emptyState, dom.loading, dom.errorState, dom.resultView].forEach((node) => { node.hidden = node !== view; });
    dom.report.setAttribute('aria-busy', String(view === dom.loading));
}

function showLoading(name, waiting) {
    dom.loadingText.textContent = waiting
        ? `Analyzing ${name}. ${waiting} more in the queue.`
        : `Analyzing ${name}`;
    showOnly(dom.loading);
}

function showError(message, job) {
    dom.errorText.textContent = message;
    dom.retryBtn.hidden = !job;
    state.lastJob = job || null;
    showOnly(dom.errorState);
}

function showEmpty() {
    state.currentId = null;
    showOnly(dom.emptyState);
    renderHistory();
}

function showResult(result) {
    state.currentResult = result;
    state.showZero = false;
    renderHeader(result);
    renderVerdict(result);
    renderFeatures(result);
    renderPE(result.pe);
    renderHashes(result.hashes || {});
    showOnly(dom.resultView);
}

function renderHeader(result) {
    dom.resultFile.textContent = result.filename;
    dom.resultPath.textContent = result.path || 'Uploaded file';
}

function renderVerdict(result) {
    const malware = result.prediction === 'MALWARE';
    dom.verdict.classList.toggle('malware', malware);
    dom.verdictLabel.textContent = malware ? 'Malware' : 'Benign';
    dom.confidenceText.textContent = `${formatPercent(result.confidence)} confident`;
    dom.probMalware.textContent = formatPercent(result.probability_malware);
    dom.confidenceFill.style.setProperty('--p', String(Math.min(Math.max(result.probability_malware / 100, 0), 1)));
}

function renderFeatures(result) {
    const features = (result.explanation && result.explanation.top_features) || [];
    const moving = features.filter((f) => Math.abs(f.shap_value) > 1e-6);
    const still = features.length - moving.length;
    const visible = state.showZero ? features : moving;
    const maxAbs = Math.max(...moving.map((f) => Math.abs(f.shap_value)), 1e-6);

    dom.featuresList.replaceChildren(...visible.map((feature, index) => featureRow(feature, index + 1, maxAbs)));

    if (!moving.length) {
        dom.whySummary.textContent = 'No feature moved this verdict away from the model\'s baseline.';
    } else {
        const top = moving[0];
        const toward = top.shap_value > 0 ? 'malware' : 'benign';
        dom.whySummary.textContent = `${moving.length} of the top ${features.length} features moved the verdict. ${top.description || top.name} pushed hardest, toward ${toward}.`;
    }

    dom.toggleZeroBtn.hidden = still === 0;
    dom.toggleZeroBtn.setAttribute('aria-expanded', String(state.showZero));
    dom.toggleZeroBtn.textContent = state.showZero
        ? 'Hide features with no effect'
        : `Show ${still} more with no effect`;
}

function featureRow(feature, rank, maxAbs) {
    const value = feature.shap_value;
    const share = Math.abs(value) / maxAbs;
    const zero = Math.abs(value) <= 1e-6;
    const direction = value > 0 ? 'toward malware' : 'toward benign';
    return el('li', { className: `shap__row${zero ? ' shap__row--zero' : ''}` },
        el('span', { className: 'shap__rank' }, rank),
        el('span', { className: 'shap__name' }, feature.description || feature.name,
            el('span', { className: 'shap__meta' }, `${feature.category}, ${feature.name}`)),
        el('span', { className: 'shap__bar', role: 'img', 'aria-label': zero ? 'No effect' : `${Math.round(share * 100)}% of the strongest pull, ${direction}` },
            el('span', { className: 'shap__half shap__half--benign' },
                el('span', { className: 'shap__fill', style: { '--w': value < 0 ? share.toFixed(3) : '0' } })),
            el('span', { className: 'shap__half shap__half--malware' },
                el('span', { className: 'shap__fill', style: { '--w': value > 0 ? share.toFixed(3) : '0' } }))),
        el('span', { className: 'shap__value' }, `${value > 0 ? '+' : ''}${value.toFixed(3)}`));
}

function fact(label, value, flag) {
    return el('div', {}, el('dt', {}, label), el('dd', { 'data-flag': flag || null }, value));
}

function sectionRow(section) {
    const high = section.entropy > ENTROPY_HIGH;
    const wx = section.write && section.execute;
    const flag = (on, letter) => el('span', on ? {} : { 'data-off': '' }, on ? letter : '-');
    return el('tr', {},
        el('td', {}, section.name),
        el('td', { className: 'num' }, formatBytes(section.raw_size)),
        el('td', { className: 'num' }, formatBytes(section.virtual_size)),
        el('td', {},
            el('span', { className: 'entropy', 'data-high': high || null },
                el('span', { className: 'entropy__track', 'aria-hidden': 'true' },
                    el('span', { className: 'entropy__fill', style: { '--e': (section.entropy / ENTROPY_MAX).toFixed(3) } })),
                `${section.entropy.toFixed(2)}${high ? ' high' : ''}`)),
        el('td', {},
            el('span', { className: 'access', 'data-wx': wx || null, title: wx ? 'Writable and executable' : null },
                flag(section.read, 'R'), flag(section.write, 'W'), flag(section.execute, 'X'))));
}

function renderPE(pe) {
    const hasPE = Boolean(pe);
    dom.peBlock.hidden = !hasPE;
    dom.sectionsBlock.hidden = !hasPE || !pe.sections.length;
    dom.importsBlock.hidden = !hasPE;
    if (!hasPE) return;

    dom.fileInfoGrid.replaceChildren(
        fact('Size', formatBytes(pe.size)),
        fact('Type', pe.kind),
        fact('Architecture', pe.machine || 'Unknown'),
        fact('Subsystem', pe.subsystem || 'Unknown'),
        fact('Compiled', formatCompiled(pe.compiled)),
        fact('Embedded signature', pe.signed ? 'Present' : 'None', pe.signed ? null : 'warn'),
        fact('Debug info', pe.has_debug ? 'Present' : 'None'),
        fact('TLS callbacks', pe.has_tls ? 'Present' : 'None'),
    );

    dom.sectionsBody.replaceChildren(...pe.sections.map(sectionRow));

    const imports = pe.imports;
    const flagged = imports.suspicious.length;
    dom.importsSummary.textContent = `${imports.function_count} functions from ${imports.dll_count} libraries. ${flagged ? `${flagged} flagged as often abused.` : 'None flagged.'}`;
    dom.suspiciousList.hidden = !flagged;
    dom.suspiciousList.replaceChildren(...imports.suspicious.map((name) => el('li', {}, name)));
    dom.dllList.replaceChildren(...imports.dlls.map((name) => el('li', {}, name)));
    dom.dllList.closest('details').hidden = imports.dlls.length === 0;
}

function renderHashes(hashes) {
    const order = [['md5', 'MD5'], ['sha1', 'SHA-1'], ['sha256', 'SHA-256'], ['imphash', 'Imphash']];
    dom.hashList.replaceChildren(...order.filter(([key]) => hashes[key]).map(([key, label]) =>
        el('div', {},
            el('dt', {}, label),
            el('dd', {}, hashes[key]),
            el('button', {
                type: 'button',
                className: 'btn btn--outline btn--sm',
                'aria-label': `Copy ${label}`,
                onClick: () => copyText(hashes[key], label),
            }, 'Copy'))));
}

function exportResult() {
    const result = state.currentResult;
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = el('a', { href: url, download: `${result.filename}.xaipe.json` });
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/* ---------- model view ---------- */

async function loadModelInfo() {
    try {
        const info = await requestJSON('/api/model-info');
        dom.modelStatus.textContent = info.model_loaded ? 'Model ready' : 'Model not trained';
        dom.modelStatus.dataset.state = info.model_loaded ? 'ready' : 'error';
        renderImportance(info.top_features || []);
    } catch (error) {
        dom.modelStatus.textContent = 'Model unavailable';
        dom.modelStatus.dataset.state = 'error';
        dom.importanceState.hidden = false;
        dom.importanceState.textContent = error.message;
    }
}

function renderImportance(allFeatures) {
    const features = allFeatures.filter((f) => f.importance > 0);
    const weightless = allFeatures.length - features.length;
    const max = Math.max(...features.map((f) => f.importance), 1e-6);
    dom.importanceList.replaceChildren(...features.map((feature) =>
        el('li', {},
            el('span', { className: 'importance__name' }, feature.name),
            el('span', { className: 'importance__track', 'aria-hidden': 'true' },
                el('span', { className: 'importance__fill', style: { '--w': (feature.importance / max).toFixed(3) } })),
            el('span', { className: 'importance__value' }, feature.importance.toFixed(4)))));
    let note = '';
    if (!features.length) note = 'The model reports no feature importance.';
    else if (weightless) note = `The other ${weightless} of the top ${allFeatures.length} carry no weight in this model, so its verdicts rest on the features above.`;
    dom.importanceState.hidden = !note;
    dom.importanceState.textContent = note;
}

function setTrainHelp(message, tone = '') {
    dom.trainHelp.dataset.tone = tone;
    dom.trainHelp.textContent = message;
}

function disarmTrain() {
    state.trainArmed = false;
    dom.trainBtn.textContent = 'Retrain';
}

async function retrain(event) {
    event.preventDefault();
    const count = Number(dom.sampleCount.value);
    const valid = Number.isInteger(count) && count >= 500 && count <= 20000;
    dom.sampleCount.setAttribute('aria-invalid', String(!valid));
    if (!valid) {
        setTrainHelp('Use a whole number from 500 to 20000.', 'error');
        dom.sampleCount.focus();
        return;
    }
    if (!state.trainArmed) {
        state.trainArmed = true;
        dom.trainBtn.textContent = 'Confirm retrain';
        setTrainHelp('This replaces the current model. Press again to confirm.');
        return;
    }
    disarmTrain();
    dom.trainBtn.disabled = true;
    dom.trainBtn.setAttribute('aria-busy', 'true');
    dom.trainBtn.textContent = 'Training';
    setTrainHelp(`Training on ${count} synthetic samples. This can take a minute.`);
    try {
        const { metrics } = await requestJSON('/api/train', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ n_samples: count }),
        });
        dom.trainMetrics.replaceChildren(
            fact('Test accuracy', formatPercent(metrics.test_accuracy * 100)),
            fact('Test AUC', metrics.test_auc.toFixed(4)),
            fact('Test F1', metrics.test_f1.toFixed(4)),
            fact('Train AUC', metrics.train_auc.toFixed(4)),
        );
        dom.trainMetrics.hidden = false;
        setTrainHelp('Trained and saved. Scans now use the new model.');
        loadModelInfo();
    } catch (error) {
        setTrainHelp(error.message, 'error');
    } finally {
        dom.trainBtn.disabled = false;
        dom.trainBtn.removeAttribute('aria-busy');
        dom.trainBtn.textContent = 'Retrain';
    }
}

/* ---------- tabs ---------- */

const tabs = Array.from(document.querySelectorAll('[role="tab"]'));

function selectTab(tab, focus) {
    tabs.forEach((t) => {
        const on = t === tab;
        t.setAttribute('aria-selected', String(on));
        t.tabIndex = on ? 0 : -1;
        $(t.getAttribute('aria-controls')).hidden = !on;
    });
    if (focus) tab.focus();
    const hash = tab.id === 'tab-model' ? '#model' : '';
    if (location.hash !== hash) history.replaceState(null, '', hash || location.pathname);
}

tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => selectTab(tab, false));
    tab.addEventListener('keydown', (event) => {
        const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
        if (!step) return;
        event.preventDefault();
        selectTab(tabs[(index + step + tabs.length) % tabs.length], true);
    });
});

/* ---------- wiring ---------- */

// the whole region opens the picker; the button inside is the keyboard route and bubbles here
dom.uploadArea.addEventListener('click', () => dom.fileInput.click());
dom.uploadArea.addEventListener('dragover', (event) => { event.preventDefault(); dom.uploadArea.classList.add('dragover'); });
dom.uploadArea.addEventListener('dragleave', (event) => { event.preventDefault(); dom.uploadArea.classList.remove('dragover'); });
dom.uploadArea.addEventListener('drop', (event) => {
    event.preventDefault();
    dom.uploadArea.classList.remove('dragover');
    if (event.dataTransfer.files.length) queueFiles(event.dataTransfer.files);
});
dom.fileInput.addEventListener('change', (event) => {
    if (event.target.files.length) queueFiles(event.target.files);
    dom.fileInput.value = '';
});

dom.pathForm.addEventListener('submit', (event) => {
    event.preventDefault();
    const path = dom.pathInput.value.trim().replace(/^"(.*)"$/, '$1');
    if (!path) {
        dom.pathInput.setAttribute('aria-invalid', 'true');
        dom.pathInput.setAttribute('aria-describedby', 'pathHelp');
        dom.pathHelp.dataset.tone = 'error';
        dom.pathHelp.textContent = 'Type the full path to an executable, such as C:\\Windows\\System32\\notepad.exe.';
        dom.pathInput.focus();
        return;
    }
    dom.pathInput.removeAttribute('aria-invalid');
    dom.pathHelp.dataset.tone = '';
    dom.pathHelp.textContent = '';
    enqueue({ path });
});

dom.sampleBtn.addEventListener('click', () => {
    dom.pathInput.value = dom.sampleBtn.dataset.path;
    enqueue({ path: dom.sampleBtn.dataset.path });
});
dom.retryBtn.addEventListener('click', () => { if (state.lastJob) enqueue(state.lastJob); });
dom.newScanBtn.addEventListener('click', () => { showEmpty(); dom.pathInput.focus(); });
dom.exportBtn.addEventListener('click', exportResult);
dom.toggleZeroBtn.addEventListener('click', () => {
    state.showZero = !state.showZero;
    renderFeatures(state.currentResult);
});
dom.clearHistoryBtn.addEventListener('click', () => {
    state.history = state.history.filter((item) => item.status === 'queued' || item.status === 'running');
    saveHistory();
    showEmpty();
    toast('History cleared');
});
dom.trainForm.addEventListener('submit', retrain);
dom.sampleCount.addEventListener('input', () => {
    if (state.trainArmed) { disarmTrain(); setTrainHelp(''); }
});

/* ---------- start ---------- */

renderHistory();
// ?path=C:\...\a.exe&path=... scans those files on load, in order: a link that opens straight onto a report
const linkedPaths = new URLSearchParams(location.search).getAll('path').map((p) => p.trim()).filter(Boolean);
if (linkedPaths.length) linkedPaths.forEach((path) => enqueue({ path }));
else if (state.history.length) selectHistory(state.history[0].id);
if (location.hash === '#model') selectTab($('tab-model'), false);
loadModelInfo();
