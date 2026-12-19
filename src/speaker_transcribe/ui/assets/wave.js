if (player && FILE.peaks?.length) {
  const canvas = document.createElement('canvas');
  canvas.id = 'wave';
  canvas.width = 1320;
  canvas.height = 176;
  canvas.tabIndex = 0;
  canvas.setAttribute('role','slider');
  canvas.setAttribute('aria-label', LABELS.jumpTo);
  document.getElementById('stage').after(canvas);
  const ctx = canvas.getContext('2d');
  const peaks = FILE.peaks;
  let bars, start = 0, span = 0, zoom = 1;
  const controls = document.createElement('div');
  controls.id = 'zoom';
  canvas.after(controls);
  const readout = document.createElement('small');
  controls.append(readout);
  for (const [label, factor] of [['−',0.5],['+',2]]) {
    const button = document.createElement('button');
    button.textContent = label;
    button.onclick = () => {
      zoom = Math.min(maxZoom(), Math.max(1, zoom * factor));
      rebuild();
    };
    controls.append(button);
  }
  function maxZoom() {
    return Math.max(1, 2 ** Math.floor(Math.log2(player.duration / 30)));
  }
  function timeAt(e) {
    return start + e.offsetX / canvas.clientWidth * span;
  }
  const base = document.createElement('canvas');
  base.width = canvas.width;
  base.height = canvas.height;
  const bg = base.getContext('2d');
  function rebuild() {
    if (!Number.isFinite(player.duration) || !player.duration) return;
    span = player.duration / zoom;
    start = Math.max(0, Math.min(player.duration - span, player.currentTime - span/2));
    const scale = canvas.width / span;
    controls.hidden = maxZoom() === 1;
    controls.children[1].disabled = zoom === 1;
    controls.children[2].disabled = zoom >= maxZoom();
    readout.textContent = fmt(start) + ' – ' + fmt(start+span) + '   ·   ' + zoom + '×';
    bars = Array.from({length:220}, (_, i) => {
      const first = Math.floor((start + span*i/220) * peaks.length / player.duration);
      const last = Math.ceil((start + span*(i+1)/220) * peaks.length / player.duration);
      const values = peaks.slice(first,last);
      return (0.32*Math.max(...values) + 0.68*values.reduce((a,b)=>a+b,0)/values.length)/255;
    });
    canvas.setAttribute('aria-valuemax',player.duration);
    bg.clearRect(0,0,canvas.width,canvas.height);
    for (const s of SEGS) {
      bg.fillStyle = getSpk(s.spk).color;
      bg.fillRect((s.start-start)*scale,131,Math.max(1,(s.end-s.start)*scale-0.5),8);
    }
    bg.fillStyle='#8491a8';
    bg.font='20px system-ui';
    for(let i=0;i<5;i++) bg.fillText(fmt(start+i*span/5),i*264+4,166);
    draw();
  }
  function draw() {
    if (!Number.isFinite(player.duration) || !player.duration) return;
    if (!span || player.currentTime < start || player.currentTime > start+span+0.001) {
      rebuild();
      return;
    }
    const pos = (player.currentTime-start)/span;
    ctx.clearRect(0,0,canvas.width,canvas.height);
    ctx.drawImage(base,0,0);
    bars.forEach((v,i)=>{
      const h=2+105*v;
      ctx.fillStyle=i/220<pos?'#4265ea':'#8197c9';
      ctx.fillRect(i*6,64-h/2,4,h);
    });
    ctx.fillStyle='#ef5252';
    ctx.fillRect(pos*canvas.width,0,3,140);
    canvas.setAttribute('aria-valuenow',player.currentTime);
  }
  canvas.onclick=e=>{if(Number.isFinite(player.duration))seek(timeAt(e))};
  canvas.onmousemove=e=>{if(Number.isFinite(player.duration))canvas.title=fmt(timeAt(e))};
  canvas.onkeydown=e=>{
    if(['ArrowLeft','ArrowRight'].includes(e.key)){
      e.preventDefault();
      player.currentTime+=e.key==='ArrowRight'?5:-5;
    }
  };
  player.addEventListener('durationchange',rebuild);
  player.addEventListener('timeupdate',draw);
  new MutationObserver(rebuild).observe(list,{childList:true});
  rebuild();
}
