// State variables
let videos = [];
let currentIndex = 0;
let shuffled = false;
let annotations = [];
let annotationMap = {};
let currentData = {};
let csvFileHandle = null;
let currentFilter = { field: '', value: '' };

// Duration of one video frame in seconds; estimated per video while it plays (25 fps until then).
const DEFAULT_FRAME_DURATION = 1 / 25;
let frameDuration = DEFAULT_FRAME_DURATION;
let frameTrackingToken = 0;

const BASE_REQUIRED_FIELDS = ['camera_angle', 'player_visibility', 'foot', 'run_speed', 'fake',
    'in_out', 'side', 'height'];  // contact_time is optional: it can be marked in a later pass

function requiredFields(data = currentData) {
    return data.in_out === 'in' ? [...BASE_REQUIRED_FIELDS, 'saved'] : BASE_REQUIRED_FIELDS;
}

// A row loaded from the CSV can be partially filled: it counts as annotated only when complete.
function isAnnotated(videoName) {
    const annotation = annotationMap[videoName];
    return Boolean(annotation) && requiredFields(annotation).every(f => annotation[f]);
}

// Initialize event listeners when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    initializeEventListeners();
});

function initializeEventListeners() {
    const videoPlayer = document.getElementById('videoPlayer');
    videoPlayer.addEventListener('timeupdate', updateTimeInfo);
    videoPlayer.addEventListener('seeked', updateTimeInfo);

    // Keyboard shortcuts: "," / "." step one frame, "c" marks the contact frame
    document.addEventListener('keydown', (e) => {
        if (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
        if (e.key === ',') stepFrame(-1);
        else if (e.key === '.') stepFrame(1);
        else if (e.key === 'c' || e.key === 'C') markContact();
    });

    // CSV input handler
    document.getElementById('csvInput').addEventListener('change', handleCSVLoad);

    // Video input handler
    document.getElementById('videoInput').addEventListener('change', handleVideoLoad);

    // Loop checkbox
    document.getElementById('loopCheckbox').addEventListener('change', (e) => {
        document.getElementById('videoPlayer').loop = e.target.checked;
    });

    // Filter handlers
    document.getElementById('filterField').addEventListener('change', handleFilterFieldChange);
    document.getElementById('filterValue').addEventListener('change', handleFilterValueChange);

    // Button groups
    document.querySelectorAll('.btn-group').forEach(group => {
        const field = group.dataset.field;
        group.querySelectorAll('.btn-option').forEach(btn => {
            btn.addEventListener('click', () => handleButtonClick(group, btn, field));
        });
    });

    // Grid cells
    document.querySelectorAll('.grid-cell').forEach(cell => {
        cell.addEventListener('click', () => handleGridCellClick(cell));
    });
}

function handleFilterFieldChange(e) {
    const field = e.target.value;
    const valueSelect = document.getElementById('filterValue');

    if (!field || field === '__unannotated') {
        valueSelect.style.display = 'none';
        currentFilter = { field, value: '' };
        updateVideoList();
        return;
    }

    // Get unique values for this field
    const values = new Set();
    videos.forEach(video => {
        const annotation = annotationMap[video.name];
        if (annotation && annotation[field]) {
            values.add(annotation[field]);
        }
    });

    valueSelect.innerHTML = '<option value="">Select value...</option>';
    Array.from(values).sort().forEach(value => {
        const option = document.createElement('option');
        option.value = value;
        option.textContent = value;
        valueSelect.appendChild(option);
    });

    valueSelect.style.display = 'block';
    currentFilter.field = field;
    currentFilter.value = '';
    updateVideoList();
}

function handleFilterValueChange(e) {
    currentFilter.value = e.target.value;
    updateVideoList();
}

async function handleCSVLoad(e) {
    const file = e.target.files[0];
    if (!file) return;

    csvFileHandle = file;

    const text = await file.text();
    const lines = text.split('\n');

    annotations = [];
    annotationMap = {};

    for (let i = 1; i < lines.length; i++) {
        const line = lines[i].trim();
        if (!line) continue;

        const parts = line.split(',');
        if (parts.length >= 10) {
            const annotation = {
                video_file: parts[0],
                foot: parts[1],
                side: parts[2],
                height: parts[3],
                in_out: parts[4],
                saved: parts[5],
                camera_angle: parts[6],
                player_visibility: parts[7],
                run_speed: parts[8],
                fake: parts[9],
                contact_time: parts[10] || ''
            };
            annotations.push(annotation);
            annotationMap[parts[0]] = annotation;
        }
    }

    updateVideoList();
    // Fill the form of the video already on screen, without waiting for a click on it.
    if (videos.length > 0) {
        loadAnnotationForCurrentVideo();
    }
    alert(`Loaded CSV with ${annotations.length} existing annotations`);
}

function handleVideoLoad(e) {
    const files = Array.from(e.target.files);
    videos = files.filter(f => f.type.startsWith('video/'));
    sortVideos();
    currentIndex = 0;
    updateVideoList();
    if (videos.length > 0) {
        loadVideo(0);
    }
}

// The browser lists the files of a folder in no particular order.
function sortVideos() {
    videos.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
    setShuffled(false);
}

function shuffleVideos() {
    for (let i = videos.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [videos[i], videos[j]] = [videos[j], videos[i]];
    }
    setShuffled(true);
}

function setShuffled(value) {
    shuffled = value;
    document.getElementById('shuffleButton').textContent = value ? '🔢 Sort by name' : '🔀 Shuffle';
}

// Change the order of the list and stay on the current video.
function toggleShuffle() {
    if (!videos.length) return;
    const current = videos[currentIndex];
    if (shuffled) sortVideos();
    else shuffleVideos();
    currentIndex = videos.indexOf(current);
    updateVideoList();
}

function handleButtonClick(group, btn, field) {
    group.querySelectorAll('.btn-option').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentData[field] = btn.dataset.value;

    if (field === 'in_out') {
        document.getElementById('savedGroup').style.display =
            btn.dataset.value === 'in' ? 'block' : 'none';
        if (btn.dataset.value === 'out') {
            currentData.saved = 'out';
        }
    }

    updateSummary();
}

function handleGridCellClick(cell) {
    document.querySelectorAll('.grid-cell').forEach(c => c.classList.remove('active'));
    cell.classList.add('active');
    currentData.side = cell.dataset.side;
    currentData.height = cell.dataset.height;
    updateSummary();
}

function updateVideoList() {
    const container = document.getElementById('videoListContainer');
    container.innerHTML = '';

    // Filter videos
    let filteredVideos = videos;
    if (currentFilter.field === '__unannotated') {
        filteredVideos = videos.filter(video => !isAnnotated(video.name));
    } else if (currentFilter.field && currentFilter.value) {
        filteredVideos = videos.filter(video => {
            const annotation = annotationMap[video.name];
            return annotation && annotation[currentFilter.field] === currentFilter.value;
        });
    }

    filteredVideos.forEach((video) => {
        const index = videos.indexOf(video);
        const item = document.createElement('div');
        item.className = 'video-item';

        const annotated = isAnnotated(video.name);
        if (annotated) {
            item.classList.add('annotated');
        }
        if (index === currentIndex) {
            item.classList.add('active');
        }

        item.innerHTML = `
            ${annotated ? '<span class="check">✓</span>' : '<span style="width:12px;display:inline-block;"></span>'}
            <span class="name" title="${video.name}">${video.name}</span>
        `;

        item.onclick = () => loadVideo(index);
        container.appendChild(item);

        // Scroll to active item
        if (index === currentIndex) {
            setTimeout(() => {
                item.scrollIntoView({ behavior: 'smooth', block: 'center' });
            }, 100);
        }
    });

    const annotated = videos.filter(v => isAnnotated(v.name)).length;
    const filterInfo = filteredVideos !== videos
        ? ` | Filtered: ${filteredVideos.length}`
        : '';
    document.getElementById('progress').textContent =
        `Video: ${currentIndex + 1}/${videos.length} | Annotated: ${annotated}/${videos.length}${filterInfo}`;
}

function loadVideo(index) {
    currentIndex = index;
    const video = videos[currentIndex];
    const url = URL.createObjectURL(video);
    const videoPlayer = document.getElementById('videoPlayer');
    videoPlayer.muted = true;
    videoPlayer.src = url;
    trackFrameDuration(videoPlayer);

    videoPlayer.onloadeddata = () => {
        videoPlayer.play();
    };

    updateVideoList();
    loadAnnotationForCurrentVideo();
}

function loadAnnotationForCurrentVideo() {
    const videoName = videos[currentIndex].name;
    const existingAnnotation = annotationMap[videoName];

    resetForm();
    currentData.video_file = videoName;

    if (existingAnnotation) {
        currentData = { ...existingAnnotation };

        Object.keys(existingAnnotation).forEach(field => {
            if (field === 'video_file') return;

            const value = existingAnnotation[field];

            const group = document.querySelector(`[data-field="${field}"]`);
            if (group) {
                group.querySelectorAll('.btn-option').forEach(btn => {
                    if (btn.dataset.value === value) {
                        btn.classList.add('active');
                    }
                });
            }

            if (field === 'side' || field === 'height') {
                const side = existingAnnotation.side;
                const height = existingAnnotation.height;
                document.querySelectorAll('.grid-cell').forEach(cell => {
                    if (cell.dataset.side === side && cell.dataset.height === height) {
                        cell.classList.add('active');
                    }
                });
            }
        });

        if (existingAnnotation.in_out === 'in') {
            document.getElementById('savedGroup').style.display = 'block';
        }

        updateContactInfo();
        updateSummary();
    }
}

function resetForm() {
    currentData = { video_file: videos[currentIndex].name };
    document.querySelectorAll('.btn-option').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.grid-cell').forEach(c => c.classList.remove('active'));
    document.getElementById('savedGroup').style.display = 'none';
    document.getElementById('summary').style.display = 'none';
    updateContactInfo();
}

// Estimate the frame duration from consecutive presented frames (median of a few deltas).
function trackFrameDuration(video) {
    frameDuration = DEFAULT_FRAME_DURATION;
    const token = ++frameTrackingToken;
    if (!('requestVideoFrameCallback' in HTMLVideoElement.prototype)) return;

    const deltas = [];
    let last = null;
    const onFrame = (now, meta) => {
        if (token !== frameTrackingToken) return;
        if (last && meta.presentedFrames - last.presentedFrames === 1) {
            const delta = meta.mediaTime - last.mediaTime;
            if (delta > 0) deltas.push(delta);
        }
        if (deltas.length >= 10) {
            deltas.sort((a, b) => a - b);
            frameDuration = deltas[Math.floor(deltas.length / 2)];
            return;
        }
        last = meta;
        video.requestVideoFrameCallback(onFrame);
    };
    video.requestVideoFrameCallback(onFrame);
}

function stepFrame(direction) {
    const video = document.getElementById('videoPlayer');
    if (!video.src) return;
    video.pause();
    const target = video.currentTime + direction * frameDuration;
    video.currentTime = Math.min(Math.max(0, target), video.duration || target);
}

// Store the foot-ball contact as a time in seconds; the frame index is computed
// later in Python from the video's real fps (round(contact_time * fps)).
function markContact() {
    const video = document.getElementById('videoPlayer');
    if (!video.src || !videos.length) return;
    video.pause();
    currentData.contact_time = video.currentTime.toFixed(3);
    updateContactInfo();
    updateSummary();
}

function updateTimeInfo() {
    const video = document.getElementById('videoPlayer');
    const fps = Math.round(1 / frameDuration);
    document.getElementById('timeInfo').textContent =
        `t = ${video.currentTime.toFixed(3)} s (~frame ${Math.round(video.currentTime * fps)} @ ${fps} fps)`;
}

function updateContactInfo() {
    const info = document.getElementById('contactInfo');
    info.textContent = currentData.contact_time
        ? `Contact: ${currentData.contact_time} s`
        : 'Contact: not marked';
}

function updateSummary() {
    const allFilled = requiredFields().every(f => currentData[f]);

    if (allFilled) {
        const summary = document.getElementById('summary');
        summary.style.display = 'block';
        summary.innerHTML = `
            <div class="summary-row"><span>Camera:</span><span>${currentData.camera_angle}</span></div>
            <div class="summary-row"><span>Visibility:</span><span>${currentData.player_visibility}</span></div>
            <div class="summary-row"><span>Foot:</span><span>${currentData.foot}</span></div>
            <div class="summary-row"><span>Speed:</span><span>${currentData.run_speed}</span></div>
            <div class="summary-row"><span>Fake:</span><span>${currentData.fake}</span></div>
            <div class="summary-row"><span>Position:</span><span>${currentData.side}-${currentData.height}</span></div>
            <div class="summary-row"><span>Result:</span><span>${currentData.in_out}</span></div>
            <div class="summary-row"><span>Saved:</span><span>${currentData.saved}</span></div>
            <div class="summary-row"><span>Contact:</span><span>${currentData.contact_time ? currentData.contact_time + ' s' : 'not marked'}</span></div>
        `;
    }
}

function saveAnnotation() {
    if (!requiredFields().every(f => currentData[f])) {
        alert('Please complete all fields!');
        return;
    }

    const videoName = videos[currentIndex].name;

    annotations = annotations.filter(a => a.video_file !== videoName);

    annotations.push({ ...currentData });
    annotationMap[videoName] = { ...currentData };

    updateVideoList();

    goToNextUnannotated();
}

function exportCSV() {
    const headers = ['video_file', 'foot', 'side', 'height', 'in_out', 'saved',
        'camera_angle', 'player_visibility', 'run_speed', 'fake', 'contact_time'];

    let csv = headers.join(',') + '\n';
    annotations.forEach(a => {
        csv += headers.map(h => a[h] || '').join(',') + '\n';
    });

    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;

    if (csvFileHandle) {
        a.download = csvFileHandle.name;
    } else {
        a.download = 'annotations.csv';
    }

    a.click();
    URL.revokeObjectURL(url);

    alert(`✅ CSV exported with ${annotations.length} annotations!`);
}

function skipVideo() {
    goToNextUnannotated();
}

function goToNextUnannotated() {
    for (let i = currentIndex + 1; i < videos.length; i++) {
        if (!isAnnotated(videos[i].name)) {
            loadVideo(i);
            return;
        }
    }

    for (let i = 0; i < currentIndex; i++) {
        if (!isAnnotated(videos[i].name)) {
            loadVideo(i);
            return;
        }
    }

    alert('✅ Annotation saved. There are no unannotated videos left: use "💾 Export CSV" to write the file.');
}

function playVideo() {
    document.getElementById('videoPlayer').play();
}

function replayVideo() {
    const video = document.getElementById('videoPlayer');
    video.currentTime = 0;
    video.play();
}
