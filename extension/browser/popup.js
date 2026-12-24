const api=globalThis.browser ?? chrome;
const el=id=>document.getElementById(id);
const say=text=>el('status').textContent=text;
api.storage.local.get(['key','model','lang','second','vad']).then(saved=>{
 for(const k of Object.keys(saved))el(k).value=saved[k];
});
function system(name){
 for(const os of ['win','mac']){
  el(os).setAttribute('aria-pressed',os===name);
  el(os+'-steps').hidden=os!==name;
 }
}
for(const os of ['win','mac'])el(os).onclick=()=>system(os);
system(/mac/i.test(navigator.platform)?'mac':'win');
// Server state: offline, wrong key, downloading, loading or ready.
let shownSetup=false;
function showServer(res){
 const model=res.model||{},busy=!res.error&&['wait','check','download','load'].includes(model.stage);
 el('state').textContent=res.error||(model.stage==='idle'?'Speaker Live запущен':model.text)+
  (model.stage==='download'&&model.fraction!=null?' · '+Math.floor(model.fraction*100)+'%':'');
 el('server').className='card '+(res.error||model.stage==='error'?'bad':busy?'':'good');
 el('load').hidden=!busy;
 if(model.stage==='download'&&model.fraction!=null)el('load').value=model.fraction;
 else el('load').removeAttribute('value');
 if(!shownSetup&&(res.offline||res.status===403)){
  shownSetup=true;
  el('setup').open=true;
  el('manual').open=res.status===403;
 }
}
const factor=x=>'×'+(x<10?x.toFixed(1):Math.round(x));
const clock=s=>Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0');
function showPace(info){
 el('pace').hidden=!info;
 if(!info)return;
 const {speed,rate,paused,lead,ahead,ranges,duration,time}=info;
 const finished=ahead&&time+lead>=duration-.5;
 el('speed').textContent=speed==null?'Замер…':factor(speed);
 el('rate').textContent=paused?'Пауза':factor(rate);
 el('lead').textContent=ahead?clock(lead):'Нет';
 el('line').hidden=!ahead;
 const place=(tag,from,to)=>{
  const mark=document.createElement(tag);
  mark.style.left=from/duration*100+'%';
  if(to)mark.style.width=(to-from)/duration*100+'%';
  return mark;
 };
 if(ahead)el('line').replaceChildren(...ranges.map(([a,b])=>place('i',a,b)),place('b',time));
 el('advice').textContent=!ahead?'Сайт не даёт прочитать звук заранее, субтитры отстают':finished?'Готово до конца':
  info.notice||(!lead?'Этот фрагмент ещё готовится':speed==null||speed>=rate?'Успевает':
  'Медленнее просмотра. Поставьте на паузу, чтобы накопить запас'+(el('model').value==='cohere'?', или выберите Whisper':''));
 el('pace').className='card '+(speed!=null&&speed<rate&&!finished?'bad':'good');
}
async function poll(){
 const [server,frames]=await Promise.all([
  api.runtime.sendMessage({kind:'ping'}),
  api.tabs.query({currentWindow:true,active:true}).then(([tab])=>api.scripting.executeScript({
   target:{tabId:tab.id,allFrames:true},func:()=>globalThis.speakerLive?.info?.()})).catch(()=>[]),
 ]);
 showServer(server);
 showPace(frames.find(f=>f.result)?.result);
}
(async()=>{for(;;){await poll().catch(()=>{});await new Promise(r=>setTimeout(r,1000))}})();
el('lang').onchange=el('model').onchange=()=>{
 if(el('lang').value==='ru'&&el('model').value==='cohere'){
  el('model').value='whisper';say('Cohere не знает русского, выбран Whisper.');
 }
};
el('second').onchange=()=>el('file').hidden=el('second').value!=='file';
// Prefer a playing video, then the largest one, across every frame we may access.
async function findPlayer(tabId){
 const target={tabId,allFrames:true};
 await api.scripting.executeScript({target,files:['player.js']});
 const found=(await api.scripting.executeScript({target,func:()=>globalThis.speakerLive?.probe()})).filter(r=>r.result);
 const best=found.filter(r=>r.result.video).sort((a,b)=>{
  const x=a.result.video,y=b.result.video;
  return y.playing-x.playing||y.ready-x.ready||y.area-x.area;
 })[0];
 const video=best?.result.video;
 if(video?.playing&&video.ready)return {frameId:best.frameId};
 const frames=found.flatMap(r=>r.result.frames).sort((a,b)=>b.area-a.area);
 for(const frame of frames){
  if(video&&frame.area<=video.area)break;
  if(!await api.permissions.contains({origins:[frame.origin]}))return {ask:frame};
 }
 return {frameId:best?.frameId,embedded:frames.length>0};
}
function askAccess({host,origin}){
 el('allow').textContent='Разрешить доступ к '+host;
 el('allow').hidden=false;
 // The request must be the first call in the click handler (Firefox).
 el('allow').onclick=()=>api.permissions.request({origins:[origin]}).then(ok=>{
  if(!ok)return say('Без доступа к плееру распознавание не запустится.');
  return run(true);
 }).catch(e=>say(e.message));
 say('Плеер встроен с другого сайта. Разрешите доступ. Если окно закроется, откройте его и снова нажмите «Запустить».');
}
async function run(start){
 el('allow').hidden=true;
 const [tab]=await api.tabs.query({currentWindow:true,active:true});
 const target={tabId:tab.id};
 if(!start){
  await api.scripting.executeScript({target:{...target,allFrames:true},func:()=>globalThis.speakerLive?.stop()});
  return say('Остановлено');
 }
 const config={model:el('model').value,lang:el('lang').value,second:el('second').value,vad:el('vad').value};
 await api.storage.local.set({...config,second:config.second==='file'?'site':config.second,key:el('key').value.trim()});
 const check=await api.runtime.sendMessage({kind:'ping'});
 if(check.error){
  shownSetup=false;showServer(check);
  return say(check.offline?'Сначала запустите Speaker Live по инструкции выше.':check.error);
 }
 if(!check.ahead||config.vad&&!check.vad?.includes(config.vad))return say('Перезапустите Speaker Live: запущена старая версия.');
 if(check.model?.engine!==config.model||check.model.stage==='error')await api.runtime.sendMessage({kind:'load',model:config.model});
 if(config.second==='file'){
  const file=el('file').files[0];
  if(!file||file.size>4000000)return say('Выберите SRT/VTT до 4 МБ');
  config.subs=await file.text();
 }
 const player=await findPlayer(tab.id);
 if(player.ask)return askAccess(player.ask);
 if(player.frameId===undefined)return say(player.embedded?
  'Видео внутри встроенного плеера недоступно. Откройте плеер в отдельной вкладке.':'Видео на странице не найдено');
 say('Ищу звуковую дорожку…');
 const [response]=await api.scripting.executeScript({target:{tabId:tab.id,frameIds:[player.frameId]},func:opts=>globalThis.speakerLive.start(opts),args:[config]});
 say(response.result||'Нет доступа к видео');
}
for(const id of ['start','stop'])el(id).onclick=()=>run(id==='start').catch(()=>say('Откройте страницу с видео и включите воспроизведение.'));
