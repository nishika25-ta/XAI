/**
 * XAI-PE Analyzer - Frontend JavaScript
 */

// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const pathInput = document.getElementById('pathInput');
const scanPathBtn = document.getElementById('scanPathBtn');
const resultsSection = document.getElementById('resultsSection');
const loadingOverlay = document.getElementById('loadingOverlay');
const newScanBtn = document.getElementById('newScanBtn');

// Verdict elements
const verdictContainer = document.getElementById('verdictContainer');
const verdictIcon = document.getElementById('verdictIcon');
const verdictLabel = document.getElementById('verdictLabel');
const confidenceText = document.getElementById('confidenceText');
const confidenceFill = document.getElementById('confidenceFill');

// Info elements
const fileInfoGrid = document.getElementById('fileInfoGrid');
const featuresList = document.getElementById('featuresList');

// Event Listeners
uploadArea.addEventListener('click', () => fileInput.click());
uploadArea.addEventListener('dragover', handleDragOver);
uploadArea.addEventListener('dragleave', handleDragLeave);
uploadArea.addEventListener('drop', handleDrop);
fileInput.addEventListener('change', handleFileSelect);
scanPathBtn.addEventListener('click', handlePathScan);
newScanBtn.addEventListener('click', resetUI);

// Handle keyboard enter on path input
pathInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
        handlePathScan();
    }
});

// Drag and Drop Handlers
function handleDragOver(e) {
    e.preventDefault();
    uploadArea.classList.add('dragover');
}

function handleDragLeave(e) {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
}

function handleDrop(e) {
    e.preventDefault();
    uploadArea.classList.remove('dragover');

    const files = e.dataTransfer.files;
    if (files.length > 0) {
        analyzeFile(files[0]);
    }
}

function handleFileSelect(e) {
    const files = e.target.files;
    if (files.length > 0) {
        analyzeFile(files[0]);
    }
}

// Analyze file via upload
async function analyzeFile(file) {
    showLoading();

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/api/analyze', {
            method: 'POST',
            body: formData
        });

        const result = await response.json();

        if (result.error) {
            showError(result.error);
        } else {
            displayResults(result);
        }
    } catch (error) {
        showError('Failed to analyze file: ' + error.message);
    } finally {
        hideLoading();
    }
}

// Handle path scan
async function handlePathScan() {
    const path = pathInput.value.trim();

    if (!path) {
        showError('Please enter a file path');
        return;
    }

    showLoading();

    try {
        const response = await fetch('/api/scan-path', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ path })
        });

        const result = await response.json();

        if (result.error) {
            showError(result.error);
        } else {
            displayResults(result);
        }
    } catch (error) {
        showError('Failed to analyze file: ' + error.message);
    } finally {
        hideLoading();
    }
}

// Display results
function displayResults(result) {
    resultsSection.style.display = 'block';

    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

    // Update verdict
    const isMalware = result.prediction === 'MALWARE';
    verdictContainer.className = 'verdict-container ' + (isMalware ? 'malware' : 'benign');
    verdictIcon.textContent = isMalware ? '⚠️' : '✅';
    verdictLabel.textContent = result.prediction;
    confidenceText.textContent = `Confidence: ${result.confidence}%`;
    confidenceFill.style.width = `${result.confidence}%`;

    // Update file info
    fileInfoGrid.innerHTML = '';

    addInfoItem('Filename', result.filename);
    addInfoItem('P(Malware)', `${result.probability_malware}%`);
    addInfoItem('P(Benign)', `${result.probability_benign}%`);

    if (result.hashes) {
        if (result.hashes.md5) {
            addInfoItem('MD5', result.hashes.md5);
        }
        if (result.hashes.sha256) {
            addInfoItem('SHA256', result.hashes.sha256.substring(0, 32) + '...');
        }
        if (result.hashes.imphash) {
            addInfoItem('Imphash', result.hashes.imphash);
        }
    }

    // Update features
    featuresList.innerHTML = '';

    if (result.explanation && result.explanation.top_features) {
        result.explanation.top_features.slice(0, 8).forEach((feature, index) => {
            addFeatureItem(index + 1, feature);
        });
    }
}

function addInfoItem(label, value) {
    const item = document.createElement('div');
    item.className = 'info-item';
    item.innerHTML = `
        <label>${label}</label>
        <div class="value">${value}</div>
    `;
    fileInfoGrid.appendChild(item);
}

function addFeatureItem(rank, feature) {
    const item = document.createElement('div');
    item.className = 'feature-item';

    const shapClass = feature.shap_value > 0 ? 'positive' : 'negative';
    const shapSign = feature.shap_value > 0 ? '+' : '';

    item.innerHTML = `
        <div class="feature-rank">${rank}</div>
        <div class="feature-info">
            <div class="feature-name">${feature.description || feature.name}</div>
            <div class="feature-category">${feature.category} • ${feature.name}</div>
        </div>
        <span class="feature-shap ${shapClass}">${shapSign}${feature.shap_value.toFixed(3)}</span>
    `;
    featuresList.appendChild(item);
}

// UI Helpers
function showLoading() {
    loadingOverlay.style.display = 'flex';
}

function hideLoading() {
    loadingOverlay.style.display = 'none';
}

function showError(message) {
    hideLoading();
    alert('Error: ' + message);
}

function resetUI() {
    resultsSection.style.display = 'none';
    fileInput.value = '';
    pathInput.value = '';
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

// Initialize
console.log('🔬 XAI-PE Analyzer UI Loaded');
