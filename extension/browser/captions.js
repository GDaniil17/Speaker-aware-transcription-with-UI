// Subtitles share a single native track, including in browser fullscreen.
function parseSubs(text){
 const stamp=s=>s.replace(',','.').split(':').reduce((n,x)=>n*60+Number(x),0);
 const parsed=[];
 for(const block of text.replace(/\r/g,'').trim().split(/\n[ \t]*\n/)){
  if(/^(NOTE|STYLE|REGION)\b/.test(block))continue;
  const m=block.match(/^((?:\d+:)?\d\d:\d\d[.,]\d+)\s+-->\s+((?:\d+:)?\d\d:\d\d[.,]\d+).*\n([\s\S]+)/m);
  if(!m)continue;
  const start=stamp(m[1]),end=stamp(m[2]);
  const body=m[3].replace(/<[^>]+>/g,'').replace(/\s+/g,' ').replaceAll('&lt;','<')
   .replaceAll('&gt;','>').replaceAll('&amp;','&').trim();
  if(body&&end>start&&Number.isFinite(end))parsed.push({start,end,text:body,speaker:'—'});
 }
 return parsed.sort((a,b)=>a.start-b.start);
}

function paired(top,bottom){
 // End and start events at the same timestamp are applied before the next interval.
 const events=[],active=[new Set(),new Set()],out=[];
 for(const [side,track] of [top,bottom].entries()){
  for(const r of track)if(r.end>r.start){
   events.push([r.start,side,r,true],[r.end,side,r,false]);
  }
 }
 events.sort((a,b)=>a[0]-b[0]);
 let start=0;
 for(const [end,side,r,add] of events){
  if(end>start&&(active[0].size||active[1].size)){
   const [a,b]=active.map(set=>[...new Set(Array.from(set,x=>x.text))].join(' '));
   const extra=a===b?'':b;
   const speaker=active[0].values().next().value?.speaker||'—';
   const last=out.at(-1);
   if(last&&last.end===start&&last.text===a&&last.extra===extra&&last.speaker===speaker)last.end=end;
   else out.push({start,end,text:a,extra,speaker});
  }
  if(add)active[side].add(r);else active[side].delete(r);
  start=end;
 }
 return out;
}

// Keep each sentence once in the reading pane, even when cue boundaries differ.
function readingPairs(top,bottom){
 const lines=top.map(r=>({...r,extra:''}));
 let cursor=0;
 const gaps=[];
 for(const second of bottom){
  while(cursor<top.length&&top[cursor].end<=second.start)cursor++;
  let best=-1,overlap=0;
  for(let i=cursor;i<top.length&&top[i].start<second.end;i++){
   const duration=Math.min(top[i].end,second.end)-Math.max(top[i].start,second.start);
   if(duration>overlap){best=i;overlap=duration}
  }
  if(best<0)gaps.push({...second,text:'',extra:second.text,speaker:'—'});
  else{
   const row=lines[best];
   if(row.text!==second.text)row.extra=[row.extra,second.text].filter(Boolean).join(' ');
   row.start=Math.min(row.start,second.start);
   row.end=Math.max(row.end,second.end);
  }
 }
 return lines.concat(gaps).sort((a,b)=>a.start-b.start);
}

// Apply offsets to source intervals before joining the tracks. Keep incoming rows intact.
function shifted(track,ms,duration){
 if(!ms)return track;
 const result=[];
 for(const row of track){
  const start=Math.max(0,(row.start*1000+ms)/1000);
  const end=Math.min(duration||Infinity,(row.end*1000+ms)/1000);
  if(end>start)result.push({...row,start,end});
 }
 return result;
}

function subtitleFile(rows,format){
 const vtt=format==='vtt',blocks=[];
 function stamp(ms){
  const pad=n=>String(n).padStart(2,'0');
  return [Math.floor(ms/3600000),Math.floor(ms/60000)%60,Math.floor(ms/1000)%60].map(pad).join(':')+
   (vtt?'.':',')+String(ms%1000).padStart(3,'0');
 }
 for(const row of rows){
  const start=Math.max(0,Math.round(row.start*1000)),end=Math.round(row.end*1000);
  const text=row.text.trim().replace(/\r\n?/g,'\n').replace(/\n(?:[ \t]*\n)+/g,'\n')
   .replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
  if(!text||!Number.isFinite(end)||!(end>start))continue;
  blocks.push((vtt?'':(blocks.length+1)+'\n')+stamp(start)+' --> '+stamp(end)+'\n'+text);
 }
 return blocks.length?(vtt?'WEBVTT\n\n':'')+blocks.join('\n\n')+'\n':'';
}
function subtitleName(title,label,format){
 const clean=s=>s.replace(/[<>:"/\\|?*\x00-\x1f]/g,' ').replace(/\s+/g,' ').trim();
 return [clean(title||'Видео').slice(0,55),clean(label).replace(/\.(srt|vtt)$/i,'').slice(0,42)].join(' — ')+'.'+format;
}
