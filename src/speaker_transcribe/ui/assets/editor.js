// Structural edits use full rows. Older drafts store only changed lines.
const toolbar = document.createElement('div');
toolbar.id='tools';
list.before(toolbar);
function control(id, label, action) {
  const button=document.createElement('button');
  button.id=id;
  button.textContent=label;
  button.onclick=action;
  toolbar.append(button);
  return button;
}
function field(id, label) {
  const input=document.createElement('input');
  input.id=id;
  input.placeholder=label;
  input.setAttribute('aria-label',label);
  toolbar.append(input);
  return input;
}
const query=field('query',LABELS.find);
const counter=document.createElement('small');
toolbar.append(counter);
control('prev','↑',()=>navigate(-1));
control('next','↓',()=>navigate(1));
control('replaceToggle',LABELS.replace,()=>{
  replaceBar.hidden=!replaceBar.hidden;
  if (!replaceBar.hidden) replacement.focus();
});
function historyControl(id, direction) {
  const button = control(id, '', () => restore(direction));
  button.title = LABELS[id];
  button.setAttribute('aria-label', LABELS[id]);
  button.innerHTML = '<svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" ' +
    'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" ' +
    'stroke-linejoin="round"><path d="M8 5 3 10l5 5M3 10h10a8 8 0 0 1 8 8"/></svg>';
  return button;
}
const undo = historyControl('undo', -1);
const redo = historyControl('redo', 1);
const replaceBar=document.createElement('div');
replaceBar.id='replaceBar';
replaceBar.hidden=true;
const replacement=field('replacement',LABELS.newText);
const one=control('one',LABELS.replace,()=>substitute(false));
const all=control('all',LABELS.all,()=>substitute(true));
replaceBar.append(replacement,one,all);
list.before(replaceBar);
const actions=document.createElement('div');
actions.id='actions';
const split=control('split',LABELS.split,splitLine);
const merge=control('merge',LABELS.merge,mergeLine);
const hint=document.createElement('small');
actions.append(split,merge,hint);
list.after(actions);
let selected=0, caret=0, matches=[], cursor=0;
function selectRow(index,offset=0){
  rows[selected]?.classList.remove('chosen');
  selected=index;
  caret=offset;
  rows[index]?.classList.add('chosen');
  split.disabled=offset<=0 || offset>=SEGS[index].text.length;
  merge.disabled=index>=SEGS.length-1;
  hint.textContent=LABELS.hint;
  selectionChanged();
}
function mark() {
  matches=[];
  if(query.value){
    const regex=new RegExp(query.value.replace(/[.*+?^${}()|[\]\\]/g,'\\$&'),'giu');
    SEGS.forEach((s,i)=>{
      if(rows[i]?.hidden) return;
      for(const m of s.text.matchAll(regex)) matches.push({i,at:m.index,len:m[0].length});
    });
  }
  cursor=Math.min(cursor,Math.max(0,matches.length-1));
  counter.textContent=query.value ? (matches.length?cursor+1:0)+' / '+matches.length : '';
  one.disabled=all.disabled=!matches.length;
  rows.forEach((row,i)=>row.classList.toggle('found',matches[cursor]?.i===i));
  if (CSS.highlights && typeof Highlight!=='undefined') {
    const ranges=[];
    for(const {i,at,len} of matches){
      const node=rows[i].querySelector('.tx').firstChild;
      if(node?.nodeType!==3 || node.length<at+len) continue;
      const r=new Range();
      r.setStart(node,at);r.setEnd(node,at+len);ranges.push(r);
    }
    CSS.highlights.set('hits',new Highlight(...ranges));
    CSS.highlights.set('current',new Highlight(...ranges.slice(cursor,cursor+1)));
  }
}
function navigate(step){
  if(matches.length) cursor=(cursor+step+matches.length)%matches.length;
  mark();
  if(matches.length){
    const {i,at}=matches[cursor];
    selectRow(i,at);
    rows[i].scrollIntoView({block:'nearest'});
  }
}
query.oninput=()=>{cursor=0;mark();navigate(0)};
query.onkeydown=e=>{if(e.key==='Enter')navigate(e.shiftKey?-1:1)};
function substitute(every){
  for(const {i,at,len} of (every?matches.slice().reverse():[matches[cursor]])){
    const s=SEGS[i];
    delete s.words;
    s.text=s.text.slice(0,at)+replacement.value+s.text.slice(at+len);
  }
  commit(selected);
  navigate(0);
}
function splitLine(){
  const s=SEGS[selected], left=s.text.slice(0,caret).trimEnd(), right=s.text.slice(caret).trimStart();
  const t=Math.round((s.start+(s.end-s.start)*caret/s.text.length)*1000)/1000;
  if(!left || !right || t<=s.start || t>=s.end) return;
  delete s.words;
  SEGS.splice(selected,1,{...s,end:t,text:left},{spk:s.spk,end:s.end,start:t,text:right});
  commit(selected+1);
}
function mergeLine(){
  const a=SEGS[selected], b=SEGS[selected+1];
  if(a.spk!==b.spk && !confirm(LABELS.confirm))return;
  delete a.words;
  if (b.star) a.star = true;
  if (b.note) a.note = [a.note,b.note].filter(Boolean).join('\n');
  SEGS.splice(selected,2,{...a,end:Math.max(a.end,b.end),text:a.text.trimEnd()+' '+b.text.trimStart()});
  commit(selected);
}
function commit(index){
  structured=true;
  renderTranscript();
  if(rows[index].hidden)return saveDraft();
  selectRow(index);
  rows[index].scrollIntoView({block:'nearest'});
  saveDraft();
}
function snapshot(){
  return JSON.stringify({speakers:SPEAKERS,rows:structured?SEGS:null,
    changes:structured?{}:changes,name:nameInput.value,include:include.checked});
}
const original=initialRows;
const historyStack=[snapshot()];
let step=0;
// Only restore history for the same recording and exact saved draft.
const historyKey='studio.undo.'+FILE.id;
let historyTimer;
// Store just the difference from the adjacent snapshot. A single edited
// character should not make a long recording lose its entire undo stack.
function deltaBetween(a,b){
  const limit=Math.min(a.length,b.length);
  let i=0,tail=0;
  while(i<limit && a[i]===b[i])i++;
  while(tail<limit-i && a[a.length-tail-1]===b[b.length-tail-1])tail++;
  return [i,a.length-tail,b.slice(i,b.length-tail)];
}
function chain(direction,budget){
  const deltas=[];
  for(let i=step;historyStack[i+direction];i+=direction){
    const patch=deltaBetween(historyStack[i],historyStack[i+direction]);
    budget-=patch[2].length;
    if(budget<0)break;
    deltas.push(patch);
  }
  return deltas;
}
function storeHistory(){
  if(!FILE.id || !revision) return;
  try {
    const back=chain(-1,350000),forward=chain(1,150000);
    sessionStorage.setItem(historyKey,JSON.stringify({revision,back,forward}));
  } catch { /* Storage may be disabled or full. In-memory undo still works. */ }
}
function queueHistory(){
  clearTimeout(historyTimer);
  historyTimer=setTimeout(storeHistory,400);
}
window.addEventListener('pagehide',storeHistory);
function unpack(patches){
  let base=historyStack[0];
  return patches.map(([start,end,insert])=>{
    base=base.slice(0,start)+insert+base.slice(end);
    JSON.parse(base);
    return base;
  });
}
try {
  const prior=JSON.parse(sessionStorage.getItem(historyKey));
  if (revision && prior?.revision===revision){
    const back=unpack(prior.back),forward=unpack(prior.forward);
    historyStack.splice(0,1,...back.reverse(),historyStack[0],...forward);
    step=back.length;
  }
} catch { /* Ignore stale sessions. */ }
function historyButtons(){
  undo.disabled=!step;
  redo.disabled=step===historyStack.length-1;
}
function remember(){
  const state=snapshot();
  if(historyStack[step]===state)return;
  historyStack.splice(++step,Infinity,state);
  // Bound memory for long transcripts as well as action count.
  let size=historyStack.reduce((n,value)=>n+value.length,0);
  while(historyStack.length>2 && (historyStack.length>40 || size>8000000)){
    size-=historyStack.shift().length;step--;
  }
  historyButtons();
}
function restore(delta){
  if(!historyStack[step+delta])return;
  step+=delta;
  const state=JSON.parse(historyStack[step]);
  changes=state.changes;
  structured=!!state.rows;
  SEGS.length=0;
  (state.rows||original).forEach((s,i)=>SEGS.push({...s,...changes[i]}));
  SEGS.forEach((s,i)=>{if(changes[i] && changes[i].text!==original[i]?.text)delete s.words;});
  SPEAKERS.splice(0,SPEAKERS.length,...state.speakers);
  nameInput.value=state.name;
  include.checked=state.include;
  render();
  historyButtons();
  saveDraft(false);
}
document.addEventListener('keydown',e=>{
  if(e.defaultPrevented||!(e.ctrlKey||e.metaKey)||[query,replacement].includes(e.target)||e.target.matches('textarea'))return;
  if(e.code==='KeyZ'||e.code==='KeyY'){
    e.preventDefault();restore(e.shiftKey||e.code==='KeyY'?1:-1);
  }
});
historyButtons();

const findToggle = control('findToggle', '⌕  ' + LABELS.find, () => {
  showFind(!toolbar.classList.contains('searching'));
});
toolbar.prepend(findToggle);
function showFind(open) {
  toolbar.classList.toggle('searching', open);
  findToggle.setAttribute('aria-expanded', String(open));
  if (open) {
    query.focus();
    query.select();
  } else {
    replaceBar.hidden = true;
    query.value = '';
    mark();
  }
}
showFind(false);
document.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'f') {
    e.preventDefault();
    showFind(true);
  } else if (e.key === 'Escape' && toolbar.classList.contains('searching')) {
    showFind(false);
    findToggle.focus();
  }
});

// Review only on request. These are editing hints, not model confidence scores.
function reviewFlags(segments) {
  const flags = [];
  let previous = '';
  segments.forEach(({text,start,end}, i) => {
    const clean = text.trim().toLowerCase().replace(/\s+/gu, ' ');
    const reasons = [];
    if (!clean) reasons.push(LABELS.empty);
    if ((clean.length >= 10 && clean === previous) ||
        /(?:^|\s)(\S{2,})(?:\s+\1){3,}(?:\s|$)/u.test(clean)) reasons.push(LABELS.repeat);
    if (i && start < segments[i-1].end - 0.25) reasons.push(LABELS.overlap);
    if (clean.length > Math.max(12, (end-start)*25)) reasons.push(LABELS.fast);
    const gap = i ? start - segments[i-1].end : 0;
    if (gap >= 12) reasons.push(LABELS.gap + ' · ' + fmt(gap));
    if (reasons.length) flags.push({i, reason:reasons.join(' · '), time:gap >= 12 ? segments[i-1].end : start});
    previous = clean;
  });
  return flags;
}
let reviewCursor = -1;
const review = control('review', LABELS.review, () => {
  const flags = reviewFlags(SEGS).filter(f=>!rows[f.i].hidden);
  rows.forEach(row => row.classList.remove('flagged'));
  flags.forEach(f => rows[f.i].classList.add('flagged'));
  reviewCursor = flags.length ? (reviewCursor + 1) % flags.length : -1;
  review.textContent = flags.length ? LABELS.review + ' ' + (reviewCursor+1) + '/' + flags.length : LABELS.clearReview;
  reviewNote.textContent = '';
  if (!flags.length) return;
  const {i,reason,time} = flags[reviewCursor];
  selectRow(i);
  reviewNote.textContent = reason;
  rows[i].scrollIntoView({block:'nearest'});
  seek(time);
});
const reviewNote = document.createElement('small');
reviewNote.setAttribute('role','status');
toolbar.insertBefore(review, undo);
toolbar.insertBefore(reviewNote,review);
const retryLine = control('retryLine', LABELS.retryLine, () => {
  player?.pause();
  const action = {line:selected};
  const sel = getSelection();
  const tx = rows[selected]?.querySelector('.tx');
  if (tx && sel?.rangeCount && !sel.isCollapsed) {
    const range = sel.getRangeAt(0);
    if (tx.contains(range.commonAncestorContainer)) {
      const prefix = document.createRange();
      prefix.selectNodeContents(tx);
      prefix.setEnd(range.startContainer, range.startOffset);
      // Count Unicode code points to match Python substring indexes.
      const offset = Array.from(prefix.toString()).length;
      const text = range.toString();
      if (text.trim()) action.selection = [offset, offset + Array.from(text).length, text];
    }
  }
  saveDraft(false, action);
});
// Do not collapse the transcript selection when pressing the button.
retryLine.onmousedown = e => e.preventDefault();
actions.insertBefore(retryLine,hint);
