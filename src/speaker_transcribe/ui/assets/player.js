// Media player + editable transcript, rendered inside a Streamlit component.
// Globals injected before this script: FILE, SEGS, SPEAKERS, PALETTE, LABELS.
// Editing and exporting happen in the browser, so they never rerun the app.
window.addEventListener('message', ({source, data}) => {
  if (source !== window.parent || data?.type !== 'studio-theme' || !data.theme) return;
  const {textColor, base, backgroundColor} = data.theme;
  const root = document.documentElement;
  if (backgroundColor) root.style.setProperty("--studio-bg", backgroundColor);
  if (textColor && CSS.supports('color', textColor)) {
    root.style.setProperty('--studio-text', textColor);
  }
  if (base === 'light' || base === 'dark') {
    root.style.colorScheme = base;
  } else if (backgroundColor && CSS.supports('color', backgroundColor)) {
    const sample = document.createElement('canvas').getContext('2d');
    sample.fillStyle = backgroundColor;
    sample.fillRect(0, 0, 1, 1);
    const [red, green, blue] = sample.getImageData(0, 0, 1, 1).data;
    root.style.colorScheme = 0.213 * red + 0.715 * green + 0.072 * blue < 128 ? 'dark' : 'light';
  }
});

const player = document.getElementById('player');
// Keep the same media element so the waveform and transcript retain their listeners.
function audioFallback() {
  const alt = player.dataset.fallback;
  if (!alt || player.dataset.fellBack) return;
  player.dataset.fellBack = '1';
  player.hidden = true;
  player.style.height = '54px';
  player.style.background = 'transparent';
  const note = document.createElement('div');
  note.style.cssText = 'opacity:.8;font-size:.85rem;margin:6px 0;';
  player.after(note);
  let attempts = 0;
  let timer;
  function failed() {
    clearTimeout(timer);
    player.hidden = true;
    note.textContent = LABELS.fallbackFailed + ' ';
    const retry = document.createElement('button');
    retry.textContent = LABELS.retry;
    retry.onclick = () => { attempts = 0; poll(); };
    note.append(retry);
  }
  function load(url, onFailure) {
    player.onloadedmetadata = () => {
      player.hidden = false;
      note.textContent = LABELS.fallbackPlaying;
    };
    player.onerror = onFailure;
    player.src = url;
    player.load();
  }
  async function poll() {
    player.onerror = null;
    player.hidden = true;
    note.textContent = LABELS.fallbackPreparing;
    try {
      const result = await fetch(alt, {method:'HEAD', cache:'no-store', signal:AbortSignal.timeout(6000)});
      if (result.ok && (result.headers.get('content-type') || '').startsWith('audio/')) {
        load(alt, failed);
        return;
      }
    } catch { /* The encoder publishes the complete file atomically. */ }
    if (++attempts >= 90) failed();
    else timer = setTimeout(poll, 2000);
  }
  note.textContent = LABELS.fallbackPreparing;
  if (player.dataset.quick && player.canPlayType('audio/mp4; codecs="mp4a.40.2"')) {
    load(player.dataset.quick, poll);
  } else poll();
}
if (player) {
  player.addEventListener('error', audioFallback, {once:true});
  if (player.error) audioFallback();
}
const list = document.getElementById('transcript');
const caption = document.getElementById('caption');
const spkBar = document.getElementById('speakers');
const nameInput = document.getElementById('name');
const include = document.getElementById('ex_spk');
const statusNote = document.getElementById('draft');
const saved = FILE.draft || {};
let changes = saved.changes || {};
let structured = !!saved.rows;
const initialRows=SEGS.map(s=>({...s}));
if(structured){SEGS.length=0; saved.rows.forEach(s=>SEGS.push(s));}
let revision = saved.rev;
nameInput.placeholder = FILE.name;
nameInput.value = saved.name ?? FILE.name;
include.checked = saved.include ?? true;
if (saved.speakers) SPEAKERS.splice(0, SPEAKERS.length, ...saved.speakers);
for (const [i, values] of Object.entries(changes)) {
  if (values.text !== SEGS[i].text) delete SEGS[i].words;
  Object.assign(SEGS[i], values);
}
function saveDraft(record=true, action=null) {
  if(record) remember();
  revision = Date.now() + '-' + Math.random();
  queueHistory();
  statusNote.textContent = LABELS.saving;
  parent.postMessage({type:'edit',value:{action,rev:revision, name:nameInput.value,
    include:include.checked, speakers:SPEAKERS, changes:structured?{}:changes, ...(structured?{rows:SEGS}:{})}}, '*');
}
addEventListener('message', ({source,data}) => {
  if (source !== parent || data.type !== 'ack') return;
  if (data.document) {
    const file = data.document;
    const bytes = Uint8Array.from(atob(file.bytes), c => c.charCodeAt(0));
    download(file.name, bytes, file.name.endsWith('.docx')
      ? 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
      : 'text/markdown;charset=utf-8');
  }
  if (data.failed) statusNote.textContent = LABELS.storageError;
  else if (data.rev === revision) statusNote.textContent = LABELS.saved;
});
nameInput.addEventListener('input', saveDraft);
include.addEventListener('change', saveDraft);
function exportName() {
  const clean = s => s.trim().replace(/[\\/:*?"<>|\x00-\x1f]/g, '_').replace(/[. ]+$/, '');
  const value = clean(nameInput.value);
  const base = value === FILE.name ? value : value.replace(/\.(txt|srt|vtt|json|md|docx)$/i, '');
  return base || clean(FILE.name) || 'transcript';
}

let spkSeq = SPEAKERS.length;
let rows = [];
let activeIdx = -1;

function getSpk(key) {
  for (const s of SPEAKERS) if (s.key === key) return s;
  return { key: key, name: key, color: '#888888' };
}
function pad(n, l) { return String(n).padStart(l, '0'); }
function fmt(t) {
  t = Math.max(0, t);
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
  const ss = s.toFixed(1).padStart(4, '0');
  return h ? h + ':' + pad(m, 2) + ':' + ss : pad(m, 2) + ':' + ss;
}
function tsCode(t, sep) {
  t = Math.max(0, t);
  let h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = Math.floor(t % 60);
  let ms = Math.round((t - Math.floor(t)) * 1000);
  if (ms === 1000) { s += 1; ms = 0; }
  return pad(h, 2) + ':' + pad(m, 2) + ':' + pad(s, 2) + sep + pad(ms, 3);
}
function seek(t) {
  if (!player) return;
  player.currentTime = t;
  const p = player.play();
  if (p && p.catch) p.catch(() => {});
}

function newSpeaker(name) {
  do { spkSeq++; } while (SPEAKERS.some(s => s.key === 'spk_' + spkSeq));
  const sp = {
    key: 'spk_' + spkSeq, name: name,
    color: PALETTE[SPEAKERS.length % PALETTE.length],
  };
  SPEAKERS.push(sp);
  return sp;
}

function renderSpeakerBar() {
  spkBar.innerHTML = '';
  const lbl = document.createElement('span');
  lbl.className = 'lbl';
  lbl.textContent = LABELS.speakers;
  spkBar.appendChild(lbl);
  SPEAKERS.forEach((sp) => {
    const chip = document.createElement('span');
    chip.className = 'spkchip';
    const col = document.createElement('input');
    col.type = 'color';
    col.value = sp.color;
    const nm = document.createElement('input');
    nm.type = 'text';
    nm.value = sp.name;
    nm.setAttribute('aria-label', LABELS.speaker + ' · ' + sp.key);
    col.setAttribute('aria-label', LABELS.speaker + ' · ' + sp.name);
    col.addEventListener('input', () => {
      sp.color = col.value;
      saveDraft();
      renderTranscript();
    });
    nm.addEventListener('input', () => {
      sp.name = nm.value || sp.key;
      saveDraft();
      renderTranscript();
    });
    chip.appendChild(col);
    chip.appendChild(nm);
    spkBar.appendChild(chip);
  });
  const add = document.createElement('button');
  add.id = 'addspk';
  add.textContent = '+ ' + LABELS.addSpeaker;
  add.addEventListener('click', () => {
    newSpeaker(LABELS.speaker + ' ' + (spkSeq + 1));
    saveDraft();
    render();
  });
  spkBar.appendChild(add);
}

function makeSelect(seg, index) {
  const sel = document.createElement('select');
  sel.className = 'spk';
  sel.setAttribute('aria-label', LABELS.speaker + ' · ' + fmt(seg.start));
  SPEAKERS.forEach((sp) => {
    const o = document.createElement('option');
    o.value = sp.key;
    o.textContent = sp.name;
    o.style.background = sp.color;
    o.style.color = '#ffffff';
    sel.appendChild(o);
  });
  const nw = document.createElement('option');
  nw.value = '__new__';
  nw.textContent = '+ ' + LABELS.newSpeaker;
  sel.appendChild(nw);
  sel.value = seg.spk;
  sel.style.background = getSpk(seg.spk).color;
  sel.addEventListener('change', () => {
    if (sel.value === '__new__') {
      const name = prompt(LABELS.newSpeakerPrompt);
      if (name) {
        seg.spk = newSpeaker(name).key;
        changes[index] = {...changes[index], text: seg.text, spk: seg.spk};
        saveDraft();
      }
      render();
      return;
    }
    seg.spk = sel.value;
    changes[index] = {...changes[index], text: seg.text, spk: seg.spk};
    saveDraft();
    sel.style.background = getSpk(seg.spk).color;
    renderTranscript();
  });
  return sel;
}

function renderTranscript() {
  list.innerHTML = '';
  rows = [];
  SEGS.forEach((seg, index) => {
    const row = document.createElement('div');
    row.className = 'line';
    const ts = document.createElement('button');
    ts.className = 'ts';
    ts.textContent = fmt(seg.start);
    ts.title = LABELS.jumpTo + ' ' + fmt(seg.start);
    ts.addEventListener('click', () => { selectRow(index); seek(seg.start); });
    const tx = document.createElement('span');
    tx.className = 'tx';
    tx.textContent = seg.text;
    tx.setAttribute('contenteditable', 'plaintext-only');
    if (tx.contentEditable !== 'plaintext-only') tx.contentEditable = 'true';
    tx.spellcheck = true;
    function locate(){
      const sel=getSelection();
      if(!sel.rangeCount || !tx.contains(sel.focusNode))return;
      const range=document.createRange();
      range.selectNodeContents(tx);
      range.setEnd(sel.focusNode,sel.focusOffset);
      selectRow(index,range.toString().length);
    }
    tx.onkeyup=tx.onmouseup=tx.onfocus=locate;
    tx.addEventListener('input', () => {
      delete seg.words;
      if(player)tx.title=LABELS.jump+' · '+LABELS.approx;
      seg.text = tx.innerText || '';
      locate();mark();
      changes[index] = {...changes[index], text: seg.text, spk: seg.spk};
      saveDraft();
    });
    bindLine(row, tx, seg, index);
    row.appendChild(ts);
    row.appendChild(makeSelect(seg, index));
    row.appendChild(tx);
    list.appendChild(row);
    rows.push(row);
  });
  activeIdx = -1;
  if(rows.length)selectRow(Math.min(selected,rows.length-1));
  refreshFilters();
}

function render() { renderSpeakerBar(); renderTranscript(); }

function currentIndex(t) {
  for (let i = 0; i < SEGS.length; i++) {
    if (t >= SEGS[i].start && t < SEGS[i].end) return i;
    if (SEGS[i].start > t) break;
  }
  return -1;
}
function sync(scroll) {
  if (!player) return;
  const idx = currentIndex(player.currentTime);
  if (idx !== activeIdx) {
    if (rows[activeIdx]) rows[activeIdx].classList.remove('active');
    activeIdx = idx;
    if (rows[idx]) {
      rows[idx].classList.add('active');
      if (scroll && !rows[idx].hidden) rows[idx].scrollIntoView({ block: 'nearest' });
    }
  }
  paintWord(idx);
  if (caption && !player.dataset.fellBack && caption.textContent!==(SEGS[idx]?.text||'')) {
    caption.replaceChildren();
    if(SEGS[idx])element('span',caption,SEGS[idx].text);
  }
}
if (player) {
  player.addEventListener('timeupdate', () => sync(true));
  ['seeked', 'play', 'pause', 'loadedmetadata'].forEach(
    (ev) => player.addEventListener(ev, () => sync(false))
  );
}

function withSpk() { return document.getElementById('ex_spk').checked; }
function toTxt() {
  const spk = withSpk();
  const out = [];
  let prev = null;
  SEGS.forEach((s) => {
    if (spk) {
      const n = getSpk(s.spk).name;
      if (n !== prev) { out.push('\n[' + n + ']'); prev = n; }
    }
    out.push(s.text);
  });
  return out.join('\n').trim() + '\n';
}
function toSrt() {
  const spk = withSpk();
  return SEGS.map((s, i) =>
    (i + 1) + '\n' + tsCode(s.start, ',') + ' --> ' + tsCode(s.end, ',') +
    '\n' + (spk ? '[' + getSpk(s.spk).name + '] ' : '') + s.text + '\n'
  ).join('\n');
}
function toVtt() {
  const spk = withSpk();
  const out = ['WEBVTT\n'];
  SEGS.forEach((s) => {
    out.push(
      tsCode(s.start, '.') + ' --> ' + tsCode(s.end, '.') +
      '\n' + (spk ? '<v ' + getSpk(s.spk).name + '>' : '') + s.text + '\n'
    );
  });
  return out.join('\n');
}
function toJson() {
  const spk = withSpk();
  const data = SEGS.map((s) => spk
    ? { start: s.start, end: s.end, speaker: getSpk(s.spk).name, text: s.text }
    : { start: s.start, end: s.end, text: s.text });
  return JSON.stringify(data, null, 2) + '\n';
}
function download(name, text, type='text/plain;charset=utf-8') {
  const blob = new Blob([text], { type });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
const EXPORTS = { ex_txt: toTxt, ex_srt: toSrt, ex_vtt: toVtt, ex_json: toJson };
const quickDownload = document.getElementById('quickDownload');
const formatPicker = document.getElementById('format');
const formatKey = 'speaker-transcribe.export-format';
function setFormat(fmt) {
  formatPicker.value = fmt;
  quickDownload.textContent = '↓  ' + LABELS.download;
  quickDownload.title = exportName() + '.' + fmt;
}
function downloadCurrent(fmt) {
  setFormat(fmt);
  const name = exportName() + '.' + fmt;
  if (fmt === 'docx' || fmt === 'md') saveDraft(false, {format:fmt, name});
  else download(name, EXPORTS['ex_' + fmt]());
}
function chooseFormat(fmt) {
  setFormat(fmt);
  try { localStorage.setItem(formatKey, fmt); } catch { /* Private browsing */ }
}
try {
  const preferred = localStorage.getItem(formatKey);
  if (Array.from(formatPicker.options).some(o => o.value === preferred)) formatPicker.value = preferred;
} catch { /* Keep TXT when storage is disabled. */ }
setFormat(formatPicker.value);
formatPicker.onchange = () => chooseFormat(formatPicker.value);
nameInput.addEventListener('input', () => setFormat(formatPicker.value));
quickDownload.onclick = () => downloadCurrent(formatPicker.value);
Object.keys(EXPORTS).forEach(id => {
  document.getElementById(id).onclick = () => {
    chooseFormat(id.slice(3));
    downloadCurrent(formatPicker.value);
  };
});
