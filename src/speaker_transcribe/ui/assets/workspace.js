// Secondary controls stay folded while reading.
function element(tag, parent, text) {
  const el=document.createElement(tag);
  if(text!==undefined) el.textContent=text;
  parent.append(el);
  return el;
}
function tool(parent, id, label, fn) {
  const b=control(id,label,fn);
  b.title=label;
  parent.append(b);
  return b;
}
function check(parent, label) {
  const box=element('label',parent);
  const input=element('input',box);
  input.type='checkbox';
  box.append(' '+label);
  return input;
}
function chooser(parent, label) {
  const el=element('select',parent);
  el.setAttribute('aria-label',label);
  el.title=label;
  return el;
}
const panel=document.createElement('div');
panel.id='editorPanel';
panel.hidden=true;
toolbar.after(panel);
const toggle=control('editorToggle',LABELS.options+' ▾',()=>{
  panel.hidden=!panel.hidden;
  toggle.setAttribute('aria-expanded',String(!panel.hidden));
});
toggle.setAttribute('aria-expanded','false');
toolbar.insertBefore(toggle,undo);
const screenButton=control('fullEditor','⛶',async()=>{
  try {
    if(document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch { statusNote.textContent=LABELS.noFull; }
});
function screenLabel(){
  screenButton.title=document.fullscreenElement?LABELS.leave:LABELS.full;
  screenButton.setAttribute('aria-label',screenButton.title);
}
document.addEventListener('fullscreenchange',screenLabel);
screenLabel();

const filters=element('div',panel);
const who=chooser(filters,LABELS.everyone);
const onlyStars=check(filters,LABELS.starred);
const flowing=check(filters,LABELS.flow);
filters.append(waveTools);
flowing.onchange=()=>list.classList.toggle('flow',flowing.checked);
const mergeBox=element('details',panel);
element('summary',mergeBox,LABELS.combine);
const combineRow=element('div',mergeBox);
const sourceSpeaker=chooser(combineRow,LABELS.fromSpeaker);
element('span',combineRow,'→');
const keepSpeaker=chooser(combineRow,LABELS.into);
const combine=tool(combineRow,'joinSpeakers',LABELS.combine,()=>{
  const from=sourceSpeaker.value,to=keepSpeaker.value;
  if(!from || !to || from===to)return;
  for(const s of SEGS) if(s.spk===from)s.spk=to;
  SPEAKERS.splice(SPEAKERS.findIndex(sp=>sp.key===from),1);
  if(who.value===from)who.value=to;
  structured=true;
  render();
  saveDraft();
  mergeBox.open=false;
});
function speakerOptions(el,all=false){
  const current=el.value;
  el.replaceChildren();
  if(all)el.add(new Option(LABELS.everyone,''));
  for(const sp of SPEAKERS)el.add(new Option(sp.name,sp.key));
  if([...el.options].some(o=>o.value===current))el.value=current;
}
function updateTarget(){
  for(const opt of keepSpeaker.options)opt.disabled=opt.value===sourceSpeaker.value;
  if(keepSpeaker.selectedOptions[0]?.disabled)
    keepSpeaker.selectedIndex=[...keepSpeaker.options].findIndex(o=>!o.disabled);
  combine.disabled=!keepSpeaker.value;
}
sourceSpeaker.onchange=updateTarget;
const empty=element('small',panel,LABELS.noMatch);
const resetFilters=tool(toolbar,'resetFilters','',()=>{
  who.value='';
  onlyStars.checked=false;
  filterRows();
});
function filterRows(){
  const active=!!who.value||onlyStars.checked;
  resetFilters.hidden=!active;
  resetFilters.textContent=[who.value&&getSpk(who.value).name,onlyStars.checked&&'★'].filter(Boolean).join(' · ')+' ×';
  rows.forEach((row,i)=>{
    const s=SEGS[i];
    row.hidden=!!((who.value && s.spk!==who.value)||(onlyStars.checked&&!s.star));
  });
  const first=rows.findIndex(r=>!r.hidden);
  empty.hidden=first>=0;
  if(first<0 && active){
    panel.hidden=false;
    toggle.setAttribute('aria-expanded','true');
  }
  if(rows[selected]?.hidden && first>=0)selectRow(first);
  selectionChanged();
  mark();
}
function refreshFilters(){
  speakerOptions(who,true);
  speakerOptions(sourceSpeaker);
  speakerOptions(keepSpeaker);
  mergeBox.hidden=SPEAKERS.length<2;
  updateTarget();
  filterRows();
}
who.onchange=onlyStars.onchange=filterRows;

const shortcuts=element('details',panel);
element('summary',shortcuts,LABELS.keys);
const keys=element('div',shortcuts);
for(const [key,label] of [['Space',LABELS.play],['← / →',LABELS.skip],['↑ / ↓',LABELS.next],
  ['B',LABELS.bookmark],['F',LABELS.full],['Ctrl/⌘ F',LABELS.find],['Ctrl/⌘ Z',LABELS.undo]]){
  const item=element('span',keys);
  element('kbd',item,key);
  item.append(' '+label);
}
function star(i){
  if(!rows[i]||rows[i].hidden)return;
  const s=SEGS[i];
  s.star=!s.star;
  if(!structured)changes[i]={...changes[i],text:s.text,spk:s.spk,star:s.star};
  updateStar(rows[i],s);
  filterRows();
  saveDraft();
}
function updateStar(row,s){
  const button=row.querySelector('.star');
  button.textContent=s.star?'★':'☆';
  button.setAttribute('aria-pressed',String(!!s.star));
}
const comment=tool(actions,'comment',LABELS.note,()=>{
  const row=rows[selected];
  if(!row||row.hidden)return;
  const input=row.querySelector('textarea')||addNote(row,SEGS[selected],selected);
  input.hidden=false;
  input.focus();
});
actions.insertBefore(comment,hint);
function selectionChanged(){
  const offline=!rows[selected]||rows[selected].hidden;
  retryLine.disabled=comment.disabled=offline;
  split.disabled=offline || caret<=0 || caret>=SEGS[selected].text.length;
  merge.disabled=offline || !rows[selected+1] || rows[selected+1].hidden;
  if(selectionChanged.index!==selected || selectionChanged.offline!==offline){
    selectionChanged.index=selected;
    selectionChanged.offline=offline;
    document.dispatchEvent(new Event('linechange'));
  }
}
function bindLine(row,tx,s,i){
  const pin=element('button',row);
  pin.className='star';
  pin.title=LABELS.bookmark;
  pin.setAttribute('aria-label',LABELS.bookmark+' · '+fmt(s.start));
  pin.onclick=()=>star(i);
  updateStar(row,s);
  if(s.note)addNote(row,s,i);
  bindSeek(tx,s);
}
function addNote(row,s,i){
  const note=element('textarea',row);
  note.rows=1;
  note.value=s.note||'';
  note.hidden=!s.note;
  note.placeholder=LABELS.note;
  note.setAttribute('aria-label',LABELS.note+' · '+fmt(s.start));
  note.onfocus=()=>selectRow(i);
  note.onblur=()=>{note.hidden=!note.value;};
  note.oninput=()=>{
    s.note=note.value;
    if(!structured)changes[i]={...changes[i],text:s.text,spk:s.spk,note:s.note};
    saveDraft();
  };
  return note;
}
function bindSeek(tx,s){
  if(!player)return;
  tx.title=LABELS.jump+' · '+(s.words?.length?LABELS.exact:LABELS.approx);
  tx.addEventListener('click',e=>{
    if(e.detail!==1||!getSelection()?.isCollapsed||e.shiftKey)return;
    const tokens=timedWords(s);
    const token=tokens.find(w=>caret>=w.at&&caret<w.end)||tokens.find(w=>caret===w.end);
    if(token)player.currentTime=token.start;
  });
}

// Keep editable text as a single text node. CSS ranges never change the caret.
let wordCache, painted;
function timedWords(s){
  if(wordCache?.s===s && wordCache.text===s.text && wordCache.start===s.start && wordCache.end===s.end)return wordCache.tokens;
  const tokens=[];
  let cursor=0;
  for(const [a,b,raw] of s.words||[]){
    const token=raw.trim();
    if(!token)continue;
    const at=s.text.indexOf(token,cursor);
    if(at<0){tokens.length=0;break;}
    cursor=at+token.length;
    tokens.push({at,end:cursor,start:a,stop:b});
  }
  if(!tokens.length){
    const scale=(s.end-s.start)/Math.max(1,s.text.length);
    const parts=typeof Intl.Segmenter==='function'
      ? new Intl.Segmenter(undefined,{granularity:'word'}).segment(s.text)
      : s.text.matchAll(/\S+/gu);
    for(const m of parts){
      if(m.isWordLike===false)continue;
      const end=m.index+(m.segment??m[0]).length;
      tokens.push({at:m.index,end,start:s.start+m.index*scale,stop:s.start+end*scale});
    }
  }
  wordCache={s,text:s.text,start:s.start,end:s.end,tokens};
  return tokens;
}
function paintWord(i){
  if(!CSS.highlights||typeof Highlight==='undefined')return;
  if(painted?.w && painted.i===i && painted.w.start<=player.currentTime && player.currentTime<painted.w.stop && painted.node.isConnected && wordCache?.text===SEGS[i]?.text)return;
  const node=rows[i]?.querySelector('.tx').firstChild;
  const t=player.currentTime;
  const w=node?.nodeType===3 && timedWords(SEGS[i]).find(x=>x.start<=t&&t<x.stop);
  if(painted?.node===node&&painted?.w===w)return;
  painted={node,w,i};
  CSS.highlights.delete('spoken');
  if(!w||node.length<w.end)return;
  const r=new Range();
  r.setStart(node,w.at);
  r.setEnd(node,w.end);
  CSS.highlights.set('spoken',new Highlight(r));
}

if(player){
  const playback=element('div',document.body);
  playback.id='playback';
  const zoom=document.getElementById('zoom');
  (zoom||document.getElementById('stage')).after(playback);
  const rate=chooser(playback,LABELS.speed);
  rate.id='rate';
  for(const n of [.5,.75,1,1.25,1.5,1.75,2,2.5,3])rate.add(new Option(n+'×',n));
  rate.value='1';
  rate.onchange=()=>{player.playbackRate=Number(rate.value);};
  player.addEventListener('ratechange',()=>{rate.value=String(player.playbackRate);});
  const stop=check(playback,LABELS.stop);
  if(zoom)playback.append(zoom);
  let frame=0, boundary=null;
  function resetBoundary(){
    boundary=stop.checked?SEGS.find(s=>s.end>player.currentTime+0.001)?.end:null;
  }
  function tick(){
    if(player.paused)return;
    if(!player.seeking && boundary!=null && player.currentTime>=boundary){
      const end=boundary;
      boundary=null;
      player.pause();
      player.currentTime=end;
      return;
    }
    const current=SEGS[activeIdx];
    if(current && current.start<=player.currentTime && player.currentTime<current.end)
      paintWord(activeIdx);
    else if(current)sync(true);
    frame=requestAnimationFrame(tick);
  }
  stop.onchange=resetBoundary;
  player.addEventListener('seeked',resetBoundary);
  player.addEventListener('playing',()=>{
    cancelAnimationFrame(frame);
    resetBoundary();
    tick();
  });
  player.addEventListener('pause',()=>cancelAnimationFrame(frame));
  new MutationObserver(resetBoundary).observe(list,{childList:true});
}
document.addEventListener('keydown',e=>{
  if(e.ctrlKey||e.metaKey||e.altKey||e.shiftKey||e.defaultPrevented||
    e.target.closest('input,textarea,select,[contenteditable],button,summary,video,audio'))return;
  if(e.code==='KeyF')screenButton.click();
  else if(e.code==='KeyB')star(selected);
  else if(e.code==='Space'&&player)player.paused?player.play().catch(()=>{}):player.pause();
  else if(['ArrowLeft','ArrowRight'].includes(e.key)&&player)
    player.currentTime+=e.key==='ArrowRight'?5:-5;
  else if(['ArrowUp','ArrowDown'].includes(e.key)){
    const delta=e.key==='ArrowUp'?-1:1;
    let i=selected+delta;
    while(rows[i]?.hidden)i+=delta;
    if(rows[i]){
      selectRow(i);
      rows[i].scrollIntoView({block:'nearest'});
      if(player)player.currentTime=SEGS[i].start;
    }
  } else return;
  e.preventDefault();
});
render();
