const api=globalThis.browser ?? chrome;
// The launcher writes key.json next to these files. A key typed in the popup is the fallback.
async function keys(){
 const file=await fetch(api.runtime.getURL('key.json'),{cache:'no-store'}).then(r=>r.json()).catch(()=>({}));
 const {key}=await api.storage.local.get('key');
 return [...new Set([file.key,key].filter(Boolean))];
}
async function call(msg){
 const body=msg.audio?Uint8Array.from(atob(msg.audio),c=>c.charCodeAt(0)):msg.source?JSON.stringify(msg.source):null;
 const list=await keys();
 let res;
 for(const key of list.length?list:['']){
  const headers={Authorization:'Bearer '+key,Model:msg.model||'cohere',Language:msg.lang||'',Vad:msg.vad||''};
  res=await fetch('http://127.0.0.1:8786/'+msg.kind,{method:'POST',headers,body,redirect:'error'});
  if(res.status!==403)break;
 }
 if(res.ok)return res.json();
 const info=res.status===503?await res.json():{};
 return {status:res.status,model:info.model,error:info.message||({403:'Неверный ключ подключения',
  400:'Проверьте язык и модель'}[res.status]??'Ошибка распознавания. Проверьте окно Speaker Live.')};
}
api.runtime.onMessage.addListener((msg,sender,reply)=>{
 if(sender.id!==api.runtime.id || !['pcm','ping','load','media','url'].includes(msg.kind))return;
 const pending=call(msg).catch(e=>e instanceof TypeError?
  {offline:true,error:'Speaker Live не запущен на компьютере'}:{error:e.message});
 if(globalThis.browser)return pending;
 pending.then(reply);
 return true;
});
