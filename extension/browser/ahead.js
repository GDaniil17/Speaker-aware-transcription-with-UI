// Read audio ahead of the playhead. build.py puts this file in front of player.js.
const AHEAD=180;
function hlsAttrs(line){
 const out={};
 for(const [,k,quoted,plain] of line.matchAll(/([A-Z0-9-]+)=(?:"([^"]*)"|([^,]*))/g))out[k]=quoted??plain;
 return out;
}
// Returns {playlists} for a master, {segments} for a finished clear stream, otherwise null.
function parseHls(text,base,seen=[]){
 if(!text.trimStart().startsWith('#EXTM3U'))return null;
 const lines=text.split(/\r?\n/).map(s=>s.trim()).filter(Boolean);
 const abs=uri=>new URL(uri,base).href;
 if(text.includes('#EXT-X-STREAM-INF')){
  const audio=[],variants=[];
  lines.forEach((line,i)=>{
   const a=hlsAttrs(line);
   if(line.startsWith('#EXT-X-MEDIA:')&&a.TYPE==='AUDIO'&&a.URI)audio.push({url:abs(a.URI),main:a.DEFAULT==='YES'});
   if(line.startsWith('#EXT-X-STREAM-INF:')&&lines[i+1]&&!lines[i+1].startsWith('#'))
    variants.push({url:abs(lines[i+1]),rate:Number(a.BANDWIDTH)||0});
  });
  // The rendition the player loaded last is the one being heard.
  audio.sort((a,b)=>seen.lastIndexOf(b.url)-seen.lastIndexOf(a.url)||b.main-a.main);
  variants.sort((a,b)=>a.rate-b.rate);
  return {playlists:[...audio.slice(0,1),...variants.slice(0,1)].map(x=>x.url)};
 }
 if(!text.includes('#EXT-X-ENDLIST')||text.includes('#EXT-X-BYTERANGE'))return null;
 const segments=[];
 let start=0,length=0,init=null,group=0;
 for(const line of lines){
  if(line.startsWith('#EXT-X-KEY:')&&hlsAttrs(line).METHOD!=='NONE')return null;
  if(line.startsWith('#EXT-X-MAP:')){
   const a=hlsAttrs(line);
   if(a.BYTERANGE)return null;
   init=abs(a.URI);group++;
  }else if(line.startsWith('#EXT-X-DISCONTINUITY')&&!line.includes('SEQUENCE'))group++;
  else if(line.startsWith('#EXTINF:'))length=parseFloat(line.slice(8))||0;
  else if(!line.startsWith('#')){
   segments.push({url:abs(line),init,group,start,end:start+length});
   start+=length;
  }
 }
 return segments.length?{segments}:null;
}
// A short block first, so captions appear quickly. Longer ones once there is a lead.
function nextBlock(segments,done,time){
 const i=segments.findIndex((s,n)=>!done.has(n)&&s.end>time&&s.start<time+AHEAD);
 if(i<0)return null;
 const first=segments[i],size=first.start-time<10?8:24;
 let end=i+1;
 while(end<segments.length&&!done.has(end)&&segments[end].group===first.group&&
   segments[end-1].end-first.start<size&&segments[end].end-first.start<=36)end++;
 return {from:i,to:end,start:first.start,end:segments[end-1].end};
}
// Hold a line briefly after its last word, never over the next one.
function textAt(rows,time){
 return [...new Set(rows.filter((r,i)=>r.start<=time&&
   time<Math.max(r.end,Math.min(r.end+.6,rows[i+1]?.start??Infinity))).map(r=>r.text))].join(' ');
}
async function load(url){
 const res=await fetch(url,{signal:AbortSignal.timeout(20000)});
 if(!res.ok)throw Error('HTTP '+res.status);
 return res;
}
// Read a possible playlist, dropping the connection as soon as it proves to be something else.
async function readPlaylist(url){
 const stop=new AbortController(),timer=setTimeout(()=>stop.abort(),6000);
 try{
  const res=await fetch(url,{signal:stop.signal});
  if(!res.ok||!res.body)return '';
  const reader=res.body.getReader(),decoder=new TextDecoder();
  let text='';
  for(;;){
   const {done,value}=await reader.read();
   if(done)return text;
   text+=decoder.decode(value,{stream:true});
   if(text.length>6&&!text.trimStart().startsWith('#EXTM3U')||text.length>8e6){stop.abort();return ''}
  }
 }catch{return ''}finally{clearTimeout(timer)}
}
async function findSources(video){
 const direct=/^https?:/.test(video.currentSrc)?video.currentSrc:null;
 const entries=performance.getEntriesByType('resource');
 const seen=entries.map(e=>e.name);
 const isList=url=>/m3u8/i.test(url);
 // Some sites serve playlists from addresses without an extension.
 const others=entries.filter(e=>['xmlhttprequest','fetch'].includes(e.initiatorType)&&!isList(e.name)&&
   !/\.(ts|m4s|mp4|aac|js|css|json|vtt|srt|key|jpe?g|png|webp|gif|svg|woff2?)(\?|$)/i.test(e.name)).map(e=>e.name);
 const queue=[...new Set([...(direct&&isList(direct)?[direct]:[]),...seen.filter(isList).reverse(),...others.slice(0,15)])].slice(0,30);
 const visited=new Set(),found=[];
 const fits=s=>Math.abs(s.at(-1).end-video.duration)<Math.max(3,video.duration*.01);
 async function visit(url,preferred){
  if(visited.has(url))return;
  visited.add(url);
  const list=parseHls(await readPlaylist(url),url,seen);
  if(list?.segments&&fits(list.segments))found.push({segments:list.segments,preferred});
  for(const next of list?.playlists||[]){visited.delete(next);await visit(next,true)}
 }
 for(const url of queue){
  await visit(url,false);
  if(found.some(s=>s.preferred))break;
 }
 found.sort((a,b)=>b.preferred-a.preferred);
 if(direct&&!isList(direct)&&Number.isFinite(video.duration)){
  const segments=[];
  for(let t=0;t<video.duration;t+=8)segments.push({start:t,end:Math.min(t+8,video.duration),group:0});
  found.push({segments,file:direct});
 }
 return found;
}
