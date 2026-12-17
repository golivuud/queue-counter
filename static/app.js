const $ = id => document.getElementById(id);
const canvas = $('frame'), ctx = canvas.getContext('2d'), video = $('video');
const colors = ['#d3dce6','#30f5b1','#ffb332'];
const examples = {
  checkout: [[690,75,850,320],[690,320,850,425]],
  airport: [[310,360,845,535],[155,360,310,535]]
};
const zones = [...document.querySelectorAll('.zone')];
const fmt = new Intl.NumberFormat('ru',{maximumFractionDigits:2});
const decimal = n => fmt.format(n);
const time = s => Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0');
let file, example, info, result, rects, saved, start, selected=0, index=0;
let busy=false, editing=false, playable=false, still, fallback=[], speed=1;

function lock(message='') {
  busy=!!message;
  $('busy').hidden=!busy;
  $('busy').textContent=message;
  for(const id of ['file','checkout','airport','run','model','area']) $(id).disabled=busy;
  $('edit').disabled=busy || !info || editing;
  $('cancel').disabled=busy || !result;
  $('play').disabled=busy || !playable || !result || editing;
  $('seek').disabled=busy || !result || editing;
  $('speed').disabled=$('play').disabled;
  zones.forEach(b=>b.disabled=busy);
}
function error(msg='') {
  $('error').hidden=!msg;
  $('error').textContent=msg;
}
async function request(action, settings={}) {
  const res=await fetch('/'+action+'?settings='+encodeURIComponent(JSON.stringify(settings)), {
    method:'POST',headers:{'Content-Type':'application/octet-stream'},body:file
  });
  const data=await res.json();
  if(!res.ok) throw Error(data.error || 'Не удалось обработать файл.');
  return data;
}
async function jpeg(data) {
  const image=new Image();
  image.src='data:image/jpeg;base64,'+data;
  await image.decode();
  return image;
}
function setup(on) {
  video.pause();
  editing=on;
  $('live').hidden=on;
  $('settings').hidden=!on;
  $('results').hidden=on || !result;
  canvas.classList.toggle('editing',on);
  if(on) {
    saved={rects:structuredClone(rects), area:$('area').value, model:$('model').value};
    $('info').textContent='Пересечение относится к обслуживанию. Анализ заново обработает каждый кадр.';
    selectZone(0);
  }
  lock();
  paint();
}
async function load(name, upload) {
  if(busy) return;
  video.pause();
  error();
  lock('Открываю видео…');
  try {
    let next=upload;
    if(name) {
      const response=await fetch('/static/'+name+'.mp4');
      if(!response.ok) throw Error('Пример недоступен. Выбери видео на компьютере.');
      next=new File([await response.blob()],name+'.mp4');
    }
    if(!next?.size || next.size>100*1024**2) throw Error('Нужен непустой файл до 100 МиБ.');
    const previous=file;
    file=next;
    let preview;
    try { preview=await request('preview'); }
    catch(e) {file=previous; throw e;}
    info=preview;
    example=name;
    index=0;
    result=null;
    fallback=[];
    still=await jpeg(info.image);
    const {width:w,height:h,count,fps}=info;
    rects=name ? structuredClone(examples[name]) :
      [[0,Math.floor(h*.35),Math.floor(w*.65),h],[Math.floor(w*.65),Math.floor(h*.35),w,h]];
    canvas.width=w; canvas.height=h;
    canvas.style.aspectRatio=w+'/'+h;
    canvas.style.maxWidth=58*w/h+'vh';
    $('model').value='yolox';
    $('area').value='';
    $('all').checked=false;
    for(const key of Object.keys(examples)) $(key).setAttribute('aria-pressed',name===key);
    $('play').textContent='▶ Смотреть';
    $('duration').textContent=time(Math.round(count/fps));
    $('seek').value=0;
    $('clock').textContent='0:00';
    $('meta').textContent=file.name+' · '+w+' × '+h;
    if(video.src) URL.revokeObjectURL(video.src);
    playable=await new Promise(resolve=>{
      video.onloadeddata=()=>resolve(true);
      video.onerror=()=>resolve(false);
      video.src=URL.createObjectURL(file);
      video.load();
    });
    setup(true);
    if(name) await analyze(false);
  } catch(e) {error(e.message);}
  finally {lock();}
}
async function analyze(recompute) {
  if(!$('area').reportValidity()) return;
  error();
  video.pause();
  lock(recompute ? 'Ищу людей и отслеживаю перемещения…' : 'Загружаю разметку примера…');
  try {
    const model=$('model').value;
    const area=$('area').value ? Number($('area').value) : null;
    const data=await request('analyze',{waiting:rects[0],service:rects[1],area,
      model, example, recompute, fallback:!playable});
    fallback=await Promise.all(data.samples.map(s=>jpeg(s.image)));
    result=data;
    index=0;
    if(playable) video.currentTime=0;
    $('play').textContent='▶ Смотреть';
    $('seek').max=(playable ? data.rows : data.samples).length-1;
    $('seek').value=0;
    $('meta').textContent=file.name+' · '+(model==='hog'?'HOG + SVM':'YOLOX-Tiny')+
      ' · '+data.rows.length+' кадр.'+(!playable?' · Браузер поддерживает только просмотр снимков':'');
    describe();
    setup(false);
    paint();
  } catch(e) {error(e.message);}
  finally {lock();}
}
for(const name of Object.keys(examples)) $(name).onclick=()=>load(name);
$('file').onchange=e=>{if(e.target.files.length) load(null,e.target.files[0]); e.target.value='';};
$('screen').ondragover=e=>e.preventDefault();
$('screen').ondrop=e=>{e.preventDefault();load(null,e.dataTransfer.files[0]);};
$('edit').onclick=()=>setup(true);
$('cancel').onclick=()=>{
  rects=saved.rects;
  $('model').value=saved.model;
  $('area').value=saved.area;
  error();
  setup(false);
};
$('run').onclick=()=>analyze(true);
function selectZone(i) {
  selected=i;
  zones.forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
}
zones.forEach((b,i)=>b.onclick=()=>selectZone(i));
function point(e) {
  const r=canvas.getBoundingClientRect();
  return [Math.round(Math.max(0,Math.min(1,(e.clientX-r.left)/r.width))*info.width),
          Math.round(Math.max(0,Math.min(1,(e.clientY-r.top)/r.height))*info.height)];
}
canvas.onpointerdown=e=>{
  if(busy || !editing || !e.isPrimary) return;
  canvas.setPointerCapture(e.pointerId);
  start=point(e);
};
canvas.onpointermove=e=>{
  if(!start || busy || !editing || !e.isPrimary) return;
  const [x,y]=start, [r,b]=point(e);
  if(x===r || y===b) return;
  rects[selected]=[Math.min(x,r),Math.min(y,b),Math.max(x,r),Math.max(y,b)];
  paint();
};
canvas.onlostpointercapture=()=>start=null;

function paint() {
  if(!info || !still) return;
  const row=editing ? null : result?.rows[index];
  const image=!row ? still : (playable ? video : fallback[+$('seek').value]);
  if(!image || (image===video && video.readyState<2)) return;
  ctx.drawImage(image,0,0,canvas.width,canvas.height);
  const u=canvas.width/canvas.clientWidth;
  ctx.lineWidth=2*u;
  ctx.font='bold '+13*u+'px system-ui';
  rects.forEach(([x,y,r,b],i)=>{
    ctx.fillStyle=colors[i+1]+'35';
    ctx.strokeStyle=colors[i+1];
    ctx.setLineDash([6*u,4*u]);
    ctx.fillRect(x,y,r-x,b-y);
    ctx.strokeRect(x,y,r-x,b-y);
  });
  ctx.setLineDash([]);
  if(!row) return;
  for(const [id,x,y,w,h,zone,missing] of row.boxes) {
    if(!zone && !$('all').checked) continue;
    const color=colors[zone];
    ctx.strokeStyle=ctx.fillStyle=color;
    ctx.lineWidth=(zone?2.5:1)*u;
    ctx.setLineDash(missing?[4*u,3*u]:[]);
    ctx.strokeRect(x,y,w,h);
    ctx.beginPath();ctx.arc(x+w/2,y+h,5*u,0,2*Math.PI);ctx.fill();
    const label='#'+id+(example==='checkout' && zone ? (zone===1?' ждёт':' у кассы'):'');
    const width=ctx.measureText(label).width+12*u;
    const side=example==='checkout' && zone && x+w+width<canvas.width;
    const left=side ? x+w : Math.max(0,Math.min(canvas.width-width,x));
    const top=side ? Math.min(y,canvas.height-23*u) : Math.max(0,y-23*u);
    ctx.fillRect(left,top,width,23*u);
    ctx.fillStyle='#102239';
    ctx.fillText(label,left+6*u,top+16*u);
  }
  $('clock').textContent=time(index/info.fps);
  $('position').textContent='Кадр '+row.frame;
  const inside=row.boxes.filter(b=>b[5]).sort((a,b)=>a[5]-b[5] || a[0]-b[0]);
  $('waiting').textContent=row.queue_length;
  $('service').textContent=inside.length-row.queue_length;
  const event=result.events[0];
  if(example==='checkout' && event && $('model').value==='yolox' &&
      JSON.stringify(rects)===JSON.stringify(examples.checkout)) {
    const after=index>=event.end;
    $('title').textContent=after?'Покупатель № '+event.id+' подошёл к кассе':'Следи за покупателем № '+event.id;
    $('hint').textContent=after ?
      'Теперь рамка оранжевая. В очереди мы видели покупателя '+decimal(event.seconds)+' с. Он ждал ещё до начала записи.' :
      'Покупатель в красной кепке ждёт у средней кассы. Когда он подойдёт к кассиру, рамка станет оранжевой, а очередь уменьшится на одного.';
  }
  $('people').innerHTML=inside.map(([id,,,,,zone,missing])=>
    '<div class="person"><span class="dot '+(zone===2?'orange':'')+'"></span>№ '+id+
    (missing?' · оценка':'')+'<b>'+(zone===1?'Ждёт · '+decimal((index-result.starts[index][id])/info.fps)+' с':'На обслуживании')+'</b></div>'
  ).join('') || '<p>В выделенных зонах никого не видно.</p>';
  chart();
}

function describe() {
  const {events,rows}=result;
  result.starts=[];
  for(const row of rows) {
    const prev=result.starts.at(-1) || {};
    const current={};
    for(const box of row.boxes) if(box[5]===1) current[box[0]]=prev[box[0]] ?? result.starts.length;
    result.starts.push(current);
  }
  const counts=rows.map(r=>r.queue_length);
  const mean=counts.reduce((s,n)=>s+n,0)/counts.length;
  $('summary').textContent='В среднем '+decimal(mean)+' чел. · Максимум '+Math.max(...counts)+' чел.'+
    ($('area').value?' · '+decimal(mean/Number($('area').value))+' чел/м²':'');
  $('events').replaceChildren();
  for(const event of events) {
    const button=document.createElement('button');
    button.textContent='▶ Кадр '+(event.end+1)+' · № '+event.id+' · '+(event.first_seen?'от ':'')+
      decimal(event.seconds)+' с в очереди'+(event.estimated?' (оценка)':'');
    button.onclick=()=>jump(event.end);
    $('events').append(button);
  }
  if(!events.length) $('events').textContent='Подтверждённых переходов нет.';
  $('note').textContent=events.length ?
    'Нажми на переход, чтобы увидеть его в кадре. «От» означает, что человека впервые заметили уже в очереди. Полное время ожидания неизвестно.' :
    'Для перехода один и тот же человек должен находиться в каждой зоне около 0,4 с или дольше.';
  $('title').textContent='Как читать разметку';
  $('hint').textContent='Зелёный — ждёт, оранжевый — обслуживается. Зону определяет точка у ног. Пунктирная рамка человека означает пропуск детектора.';
  if(example==='airport') {
    $('hint').textContent='Зелёные рамки — люди в зоне ожидания. Камера слегка движется, люди перекрывают друг друга. Счётчик может ошибаться.';
  }
}
function chart() {
  if(!result || editing) return;
  const c=$('chart'),g=c.getContext('2d'),w=c.clientWidth;
  c.width=w*2;c.height=208;g.scale(2,2);
  const a=result.rows.map(r=>r.queue_length),max=Math.max(1,...a);
  const x=i=>24+(w-40)*i/a.length;
  const y=n=>80-68*n/max;
  g.fillStyle='#53677c';g.font='12px system-ui';
  for(const n of new Set([0,Math.floor(max/2),max])) {
    g.fillText(n,0,y(n)+4);g.fillRect(24,y(n),w-40,.4);
  }
  g.fillText('0:00',22,101);
  g.fillText(time(Math.round(a.length/info.fps)),w-37,101);
  g.beginPath();g.moveTo(x(0),80);
  a.forEach((v,i)=>{g.lineTo(x(i),y(v));g.lineTo(x(i+1),y(v));});
  g.strokeStyle='#008568';g.lineWidth=2;g.stroke();
  g.lineTo(x(a.length),80);g.fillStyle='#0099781f';g.fill();
  g.fillStyle='#e48408';
  for(const e of result.events) g.fillRect(x(e.end)-1,6,2,76);
  g.fillStyle='#18283e';g.fillRect(x(index)-1,4,2,80);
  g.beginPath();g.arc(x(index),y(a[index]),4,0,Math.PI*2);g.fill();
}
function jump(i) {
  if(!result || editing || busy) return;
  video.pause();
  index=Math.max(0,Math.min(result.rows.length-1,i));
  if(playable) {
    $('seek').value=index;
    video.currentTime=(index+0.2)/info.fps;
  } else {
    const samples=result.samples;
    const k=samples.reduce((best,s,k)=>Math.abs(s.index-index)<Math.abs(samples[best].index-index)?k:best,0);
    $('seek').value=k;
    index=samples[k].index;
    paint();
  }
}
$('chart').onclick=e=>{
  if(result) jump(Math.round((e.offsetX-24)/($('chart').clientWidth-40)*result.rows.length));
};
$('seek').oninput=e=>jump(playable ? +e.target.value : result.samples[+e.target.value].index);
$('all').onchange=paint;
window.onresize=paint;
$('speed').onclick=()=>{
  speed=speed===1 ? 0.5 : speed===0.5 ? 0.25 : 1;
  $('speed').textContent=decimal(speed)+'×';
  video.playbackRate=speed;
};
$('play').onclick=async()=>{
  if(!video.paused) return video.pause();
  if(index>=result.rows.length-1) video.currentTime=0;
  video.playbackRate=speed;
  try {await video.play();} catch {error('Браузер не смог запустить видео.');}
};
canvas.onclick=()=>{if(!editing && !busy) $('play').click();};
video.onseeked=()=>{if(!busy && !editing) paint();};
let tick;
function update() {
  if(video.paused || !result || editing || busy) return;
  const current=Math.min(result.rows.length-1,Math.floor(video.currentTime*info.fps));
  if(index!==current) {
    index=current;
    $('seek').value=index;
    paint();
  }
  tick=requestAnimationFrame(update);
}
video.onplaying=()=>{cancelAnimationFrame(tick);$('play').textContent='Ⅱ Пауза';update();};
video.onpause=()=>{cancelAnimationFrame(tick);$('play').textContent='▶ Смотреть';};
video.onended=()=>{
  index=result.rows.length-1;
  $('seek').value=index;
  $('play').textContent='↻ Повторить';
  paint();
};
$('save').onclick=()=>{
  const link=document.createElement('a');
  const data=result.rows.map(r=>JSON.stringify(r)).join('\n')+'\n';
  link.href=URL.createObjectURL(new Blob([data]));
  link.download='queue.jsonl';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
load('checkout');
