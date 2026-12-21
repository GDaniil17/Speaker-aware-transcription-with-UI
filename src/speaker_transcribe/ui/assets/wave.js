if (player && FILE.peaks?.length) {
  const canvas = document.createElement('canvas');
  canvas.id = 'wave';
  // Draw at 2x CSS resolution on both axes, including after history is pinned.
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
  base.height = canvas.height;
  const bg = base.getContext('2d');
  function rebuild() {
    if (!Number.isFinite(player.duration) || !player.duration) return;
    const width = Math.max(2, canvas.clientWidth * 2);
    if (canvas.width !== width || base.width !== width) {
      canvas.width = base.width = width;
    }
    const count = Math.max(1, Math.floor(width / 7));
    span = player.duration / zoom;
    start = Math.max(0, Math.min(player.duration - span, player.currentTime - span/2));
    const scale = canvas.width / span;
    controls.hidden = maxZoom() === 1;
    controls.children[1].disabled = zoom === 1;
    controls.children[2].disabled = zoom >= maxZoom();
    readout.textContent = fmt(start) + ' – ' + fmt(start+span) + '   ·   ' + zoom + '×';
    bars = Array.from({length:count}, (_, i) => {
      const first = Math.floor((start + span*i/count) * peaks.length / player.duration);
      const last = Math.ceil((start + span*(i+1)/count) * peaks.length / player.duration);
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
    bg.font = '24px system-ui';
    const spacing = bg.measureText(fmt(start + span)).width + 48;
    const ticks = Math.max(1, Math.min(5, Math.floor(width / spacing)));
    for (let i = 0; i < ticks; i++) {
      bg.fillText(fmt(start + i * span / ticks), i * width / ticks + 8, 168);
    }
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
    const step = canvas.width / bars.length;
    bars.forEach((v,i)=>{
      const h=2+105*v;
      ctx.fillStyle=i/bars.length<pos?'#4265ea':'#8197c9';
      ctx.fillRect(i*step,64-h/2,step*0.68,h);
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
  new ResizeObserver(rebuild).observe(canvas);
  new MutationObserver(rebuild).observe(list,{childList:true});
  rebuild();
}
