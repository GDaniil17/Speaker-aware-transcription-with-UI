const api=globalThis.browser ?? chrome;
globalThis.speakerLive?.stop();
let cleanup=()=>{},runs=0;
const area=el=>el.clientWidth*el.clientHeight;
function shadowOf(el){
 try{return el.openOrClosedShadowRoot??globalThis.chrome?.dom?.openOrClosedShadowRoot(el)??el.shadowRoot}
 catch{return el.shadowRoot}
}
// Custom players often keep the video or its iframe inside a shadow root.
function findAll(selector,root=document){
 const found=[...root.querySelectorAll(selector)];
 for(const el of root.querySelectorAll('*')){
  const shadow=shadowOf(el);
  if(shadow)found.push(...findAll(selector,shadow));
 }
 return found;
}
const findVideo=()=>findAll('video').sort((a,b)=>
  Number(a.paused)-Number(b.paused)||area(b)-area(a))[0];
function probe(){
 const video=findVideo();
 const frames=[];
 for(const el of findAll('iframe')){
  if(el.clientWidth<200||el.clientHeight<100)continue;
  try{
   const url=new URL(el.src);
   if(/^https?:$/.test(url.protocol))frames.push({host:url.hostname,origin:url.protocol+'//'+url.hostname+'/*',area:area(el)});
  }catch{}
 }
 return {video:video?{playing:!video.paused,ready:video.readyState>=2,area:area(video)}:null,frames};
}
globalThis.speakerLive={probe,stop:()=>{runs++;cleanup()},start:async config=>{
 const run=++runs;
 cleanup();
 const video=findVideo();
 if(!video)return 'Видео на странице не найдено';
 if(video.readyState<2)return 'Видео ещё загружается. Повторите через пару секунд.';
 if(video.mediaKeys)return 'Защищённое видео недоступно';
 const subs=config.subs?parseSubs(config.subs):[];
 if(config.subs&&!subs.length)return 'В файле нет реплик';
 const sources=await findSources(video);
 if(run!==runs)return 'Остановлено';
 let stream,audio,ctx,source,node;
 let sum=0,count=0,phase=0;
 const box=document.createElement('div');
 box.style.cssText='position:fixed;z-index:2147483647;pointer-events:none;text-align:center;transform:translateY(-100%)';
 const shadow=box.attachShadow({mode:'closed'});
 const lines=[0,1].map(i=>{
  const line=document.createElement('div');
  line.style.cssText='width:fit-content;max-width:96%;margin:3px auto;border-radius:7px;background:#070a10df;padding:4px 10px;overflow-wrap:anywhere;font:600 '+(i?'0.83':'1')+'em/1.3 system-ui;color:'+(i?'#c3ef99':'white');
  shadow.append(line);return line;
 });
 const show=(a,b='')=>[a,b].forEach((text,i)=>{
  lines[i].textContent=text;lines[i].hidden=!text;
 });
 const track=config.second==='site'?[...video.textTracks].find(t=>t.mode==='showing'&&['subtitles','captions'].includes(t.kind))||
  [...video.textTracks].find(t=>['subtitles','captions'].includes(t.kind)):null;
 const mode=track?.mode;
 if(track)track.mode='hidden';
 let stopped=false,generation=0,busy=false,pending=[],used=0,block=new Int16Array(48000),timer,expiry;
 const rows=[],done=new Set();
 let plan=null,notice='',samples=[],moved=0;
 const badge=document.createElement('div');
 badge.style.cssText='position:fixed;z-index:2147483647;pointer-events:none;border-radius:7px;background:#070a10df;color:#c3ef99;padding:4px 9px;font:600 13px/1.4 system-ui';
 const onMove=()=>{moved=Date.now()};
 // Seconds of audio per second of work over the last blocks, including download.
 function measure(audio,elapsed){samples=[...samples,[audio,Math.max(elapsed,.001)]].slice(-5)}
 function info(){
  const time=video.currentTime,ranges=[];
  plan?.segments.forEach((s,i)=>{
   if(!done.has(i))return;
   const last=ranges.at(-1);
   if(last&&s.start-last[1]<.01)last[1]=s.end;else ranges.push([s.start,s.end]);
  });
  const range=ranges.find(([a,b])=>a<=time&&time<b);
  const sum=k=>samples.reduce((n,x)=>n+x[k],0);
  return {ahead:!!plan,speed:samples.length?sum(0)/sum(1):null,rate:video.playbackRate,paused:video.paused,
   time,duration:plan?.segments.at(-1).end??video.duration,lead:range?range[1]-time:0,ranges,notice};
 }
 function pace(){
  const {speed,rate,lead,ahead}=info();
  // Shown while the pointer moves, like the player's own controls, or when recognition falls behind.
  badge.hidden=speed==null||!(Date.now()-moved<3000||ahead&&speed<rate&&lead<20);
  if(badge.hidden)return;
  badge.textContent='Распознавание ×'+(speed<10?speed.toFixed(1):Math.round(speed))+
   (ahead?' · запас '+Math.floor(lead/60)+':'+String(Math.floor(lead%60)).padStart(2,'0'):'');
  const r=video.getBoundingClientRect();
  Object.assign(badge.style,{left:r.left+12+'px',top:r.top+12+'px'});
 }
 const second=()=>track?Array.from(track.cues||[],c=>({start:c.startTime,end:c.endTime,text:c.text||''})):subs;
 const wait=ms=>new Promise(r=>setTimeout(r,ms));
 function render(){
  const t=video.currentTime,main=textAt(rows,t);
  const covered=plan.segments.some((s,i)=>done.has(i)&&s.start<=t&&t<s.end);
  const extra=textAt(second(),t);
  show(main||(covered?'':notice||'Готовлю субтитры…'),extra===main?'':extra);
 }
 async function request(block){
  const common={model:config.model,lang:config.lang,vad:config.vad};
  if(plan.file)return api.runtime.sendMessage({...common,kind:'url',
    source:{url:plan.file,start:block.start,duration:block.end-block.start,referer:location.origin+'/'}});
  const group=plan.segments.slice(block.from,block.to);
  const urls=[...(group[0].init?[group[0].init]:[]),...group.map(s=>s.url)];
  const parts=await Promise.all(urls.map(async url=>(await load(url)).arrayBuffer()));
  const blob=new Blob(parts);
  if(blob.size>4e7)throw Error('Large block');
  const data=await new Promise((ok,fail)=>{
   const reader=new FileReader();
   reader.onload=()=>ok(reader.result);reader.onerror=fail;reader.readAsDataURL(blob);
  });
  return api.runtime.sendMessage({...common,kind:'media',audio:data.slice(data.indexOf(',')+1)});
 }
 // One block at a time, always starting from the first gap after the playhead.
 async function readAhead(){
  let failures=0,worked=false;
  while(!stopped){
   const block=nextBlock(plan.segments,done,video.currentTime);
   if(!block){await wait(500);continue}
   let res;
   const began=performance.now();
   try{res=await request(block)}catch(e){res={error:String(e),status:422}}
   if(stopped)return;
   if(res.error&&res.status!==422){notice=res.error;await wait(3000);continue}
   if(res.error){
    if(++failures<3){await wait(700*failures);continue}
    failures=0;
    if(!worked){
     plan=sources.shift();
     done.clear();
     if(plan)continue;
     const problem=live();
     if(problem)show(problem);
     return;
    }
   }else{
    failures=0;worked=true;notice='';
    measure(block.end-block.start,(performance.now()-began)/1000);
    for(const r of res.rows)rows.push({...r,start:block.start+r.start,end:Math.min(block.start+r.end,block.end)});
    rows.sort((a,b)=>a.start-b.start);
    console.debug('Speaker Live ahead',{start:block.start,end:block.end,at:video.currentTime,server:res.seconds});
   }
   for(let i=block.from;i<block.to;i++)done.add(i);
  }
 }
 function place(){
  if(!video.isConnected)return cleanup();
  if(plan)render();
  if(audio?.muted&&!video.paused&&video.readyState>=3)show('Нет звука · проверьте доступ к дорожке');
  let full=document.fullscreenElement;
  for(let inner;full&&(inner=shadowOf(full)?.fullscreenElement);)full=inner;
  const parent=full&&full!==video?full:document.body;
  if(box.parentNode!==parent)parent.append(badge,box);
  pace();
  const r=video.getBoundingClientRect();
  Object.assign(box.style,{left:r.left+'px',width:r.width+'px',top:(r.bottom-r.height*.11)+'px',
   fontSize:Math.min(38,Math.max(15,r.width*.028))+'px'});
 }
 function reset(){
  if(plan)return;
  generation++;sum=count=phase=used=0;pending=[];clearTimeout(expiry);show('');
 }
 cleanup=()=>{
  if(stopped)return;
  stopped=true;clearTimeout(expiry);clearInterval(timer);box.remove();badge.remove();
  globalThis.speakerLive.info=null;window.removeEventListener('mousemove',onMove,true);
  for(const [event,fn] of Object.entries(events))video.removeEventListener(event,fn);
  window.removeEventListener('pagehide',cleanup);
  if(track)track.mode=mode;
  if(node)node.onaudioprocess=null;
  source?.disconnect();node?.disconnect();ctx?.close();
  stream?.getTracks().forEach(t=>t.stop());
 };
 async function drain(){
  if(busy||!pending.length||stopped)return;
  busy=true;
  const job=pending.shift();
  try{
   let raw='';
   const bytes=new Uint8Array(job.samples.buffer);
   for(let i=0;i<bytes.length;i+=8192)raw+=String.fromCharCode(...bytes.subarray(i,i+8192));
   const res=await api.runtime.sendMessage({kind:'pcm',audio:btoa(raw),model:config.model,lang:config.lang,vad:config.vad});
   if(job.generation!==generation)return;
   if(res.error){show(res.error);return}
   measure(job.samples.length/16000,res.seconds);
   const rows=res.rows.map(r=>({...r,start:job.start+r.start*job.rate,end:job.start+r.end*job.rate}));
   const timeline=paired(rows,job.other);
   const main=[...new Set(timeline.map(r=>r.text).filter(Boolean))].join(' ');
   const extra=[...new Set(timeline.map(r=>r.extra).filter(Boolean))].join(' ');
   clearTimeout(expiry);
   show(main,extra);
   if(main)console.debug('Speaker Live', {start:job.start,end:job.end,shown:video.currentTime,server:res.seconds});
   expiry=setTimeout(()=>show(''),3800);
  }catch{if(!stopped)show('Нет связи со Speaker Live')}
  finally{busy=false;drain()}
 }
 function flush(){
  if(used<1600)return;
  const end=video.currentTime,rate=video.playbackRate,start=Math.max(0,end-used/16000*rate);
  const other=second();
  pending.push({generation,start,end,rate,samples:block.slice(0,used),
    other:other.filter(r=>r.start<end&&r.end>start)});
  used=0;
  if(pending.length>2){pending.shift();show('Модель отстаёт · пропущен фрагмент')}
  drain();
 }
 const events={seeking:reset,emptied:cleanup,ended:flush,pause:flush,play:()=>ctx?.resume(),ratechange:reset};
 for(const [event,fn] of Object.entries(events))video.addEventListener(event,fn);
 window.addEventListener('pagehide',cleanup);
 plan=sources.shift()||null;
 // Fallback: the sound can only be recorded while it plays, so captions trail it.
 function live(){
 const capture=video.captureStream||video.mozCaptureStream;
 if(!capture)return 'Браузер не поддерживает захват видео';
 try{stream=capture.call(video)}catch{return 'Сайт ограничил доступ к звуку'}
 audio=stream.getAudioTracks()[0];
 if(!audio){
  stream.getTracks().forEach(t=>t.stop());
  return 'Нет доступной аудиодорожки. Проверьте ограничения сайта.';
 }
 ctx=new AudioContext();
 source=ctx.createMediaStreamSource(new MediaStream([audio]));
 node=ctx.createScriptProcessor(1024,1,1);
 show('Слушаю…');
 node.onaudioprocess=e=>{
  if(stopped||video.paused||video.seeking||video.readyState<3)return;
  for(const sample of e.inputBuffer.getChannelData(0)){
   sum+=sample;count++;phase+=16000;
   if(phase<ctx.sampleRate)continue;
   phase-=ctx.sampleRate;
   block[used++]=Math.max(-32768,Math.min(32767,sum/count*32768));
   sum=count=0;
   if(used===block.length)flush();
  }
 };
 source.connect(node);node.connect(ctx.destination);
 ctx.resume();
 }
 if(!plan){
  const problem=live();
  if(problem){cleanup();return problem}
 }
 place();timer=setInterval(place,100);
 globalThis.speakerLive.info=info;
 window.addEventListener('mousemove',onMove,{capture:true,passive:true});
 const ahead=!!plan;
 if(ahead)readAhead();
 return (ahead?'Включено · звук читается заранее':'Включено · с задержкой: сайт не даёт прочитать звук заранее')+(config.second==='site'&&!track?' · встроенных субтитров нет':'');
}};
