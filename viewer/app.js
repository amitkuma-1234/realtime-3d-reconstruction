// Viewer page: demo scenes (static, works on GitHub Pages) + upload to the FastAPI backend when it is reachable.
const mv = document.getElementById('mv');
const sceneSel = document.getElementById('scene');
const stats = document.getElementById('stats');
const download = document.getElementById('download');
const rotateBtn = document.getElementById('rotate');

const params = new URLSearchParams(location.search);
// API base: same origin when served by `uvicorn recon3d.api:app`, or ?api=http://host:8000
const API = (params.get('api') || '').replace(/\/$/, '');

const fmt = {
  stream_fps: ['Streaming speed', (v) => `${v} FPS`],
  keyframes: ['Keyframes', (v) => v],
  fused_keyframes: ['Fused keyframes', (v) => v],
  ms_depth_per_keyframe: ['Depth net / keyframe', (v) => `${v} ms`],
  triangles: ['Triangles (full mesh)', (v) => v.toLocaleString()],
  glb_triangles: ['Triangles (this view)', (v) => v.toLocaleString()],
};

function showStats(summary) {
  stats.innerHTML = '';
  for (const [k, [label, f]] of Object.entries(fmt)) {
    if (summary?.[k] == null) continue;
    const dt = document.createElement('dt');
    dt.textContent = label;
    const dd = document.createElement('dd');
    dd.textContent = f(summary[k]);
    stats.append(dt, dd);
  }
}

function load(src, summary) {
  mv.src = src;
  download.href = src;
  showStats(summary);
}

// Scanned colours look best without specular highlights.
mv.addEventListener('load', () => {
  for (const m of mv.model?.materials ?? []) {
    m.pbrMetallicRoughness.setMetallicFactor(0);
    m.pbrMetallicRoughness.setRoughnessFactor(1);
  }
});
mv.addEventListener('progress', (e) => {
  document.getElementById('mvbar').style.width = `${Math.round(e.detail.totalProgress * 100)}%`;
});

rotateBtn.addEventListener('click', () => {
  const on = !mv.autoRotate;
  mv.autoRotate = on;
  rotateBtn.setAttribute('aria-pressed', String(on));
});

async function loadScenes() {
  try {
    const scenes = await (await fetch('models/scenes.json')).json();
    for (const s of scenes) {
      const o = document.createElement('option');
      o.value = s.file;
      o.textContent = s.name;
      o.dataset.summary = JSON.stringify(s.summary ?? {});
      sceneSel.append(o);
    }
    const pick = () => {
      const o = sceneSel.selectedOptions[0];
      if (o) load(o.value, JSON.parse(o.dataset.summary));
    };
    sceneSel.addEventListener('change', pick);
    pick();
  } catch (e) {
    console.warn('no demo scenes', e);
  }
}

// ---------------------------------------------------------------- upload
async function apiAvailable() {
  try {
    const r = await fetch(`${API}/health`, { cache: 'no-store' });
    return r.ok && (await r.json()).status === 'ok';
  } catch {
    return false;
  }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function poll(id) {
  const bar = document.getElementById('jobbar');
  const text = document.getElementById('jobtext');
  for (;;) {
    const j = await (await fetch(`${API}/jobs/${id}`, { cache: 'no-store' })).json();
    const pct = j.total_frames ? Math.min(100, (100 * j.frames_done) / j.total_frames) : 0;
    bar.style.width = `${pct.toFixed(0)}%`;
    if (j.status === 'queued') text.textContent = 'Waiting for the GPU worker…';
    else if (j.status === 'running') text.textContent = `Tracking + depth + fusion: frame ${j.frames_done}${j.total_frames ? ' / ' + j.total_frames : ''}`;
    else if (j.status === 'done') {
      bar.style.width = '100%';
      text.textContent = `Done: ${j.result.keyframes} keyframes, ${j.result.triangles.toLocaleString()} triangles.`;
      const o = document.createElement('option');
      o.value = `${API}${j.artifacts['mesh.glb']}`;
      o.textContent = `Your video (${id})`;
      o.dataset.summary = JSON.stringify(j.result);
      sceneSel.prepend(o);
      sceneSel.value = o.value;
      load(o.value, j.result);
      return;
    } else {
      text.textContent = `Failed: ${j.error}`;
      return;
    }
    await sleep(1000);
  }
}

document.getElementById('form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const go = document.getElementById('go');
  go.disabled = true;
  document.getElementById('job').hidden = false;
  document.getElementById('jobtext').textContent = 'Uploading…';
  try {
    const r = await fetch(`${API}/reconstruct`, { method: 'POST', body: new FormData(e.target) });
    if (!r.ok) throw new Error((await r.json()).detail ?? r.statusText);
    await poll((await r.json()).id);
  } catch (err) {
    document.getElementById('jobtext').textContent = `Error: ${err.message}`;
  } finally {
    go.disabled = false;
  }
});

loadScenes();
apiAvailable().then((ok) => { document.getElementById('upload').hidden = !ok; });
