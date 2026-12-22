'use strict';
const $ = q => document.querySelector(q);
const $$ = q => Array.from(document.querySelectorAll(q));
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const attr = (el, key, value) => el.setAttribute(key, String(value));
const pressed = (el, val) => attr(el, 'aria-pressed', val);
const icon = (el, id) => attr(el.querySelector('use'), 'href', '#ico-' + id);
const timecode = s => Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0');

function menu(open) {
  $('#navigation').classList.toggle('open', open);
  attr($('#menu'), 'aria-expanded', open);
  icon($('#menu'), open ? 'close' : 'menu');
}
$('#menu').onclick = () => menu(!$('#navigation').classList.contains('open'));
document.addEventListener('click', e => { if (!e.target.closest('#menu')) menu(false); });
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && $('#navigation').classList.contains('open')) { menu(false); $('#menu').focus(); }
});
const links = $$('nav a');
function setLocation() {
  const active = links.filter(a => $(a.hash).getBoundingClientRect().top <= innerHeight * .34).pop() || links[0];
  for (const link of links) {
    if (active === link && $('#citation').getBoundingClientRect().top > innerHeight * .4) attr(link, 'aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}
addEventListener('scroll', setLocation, {passive:true});
setLocation();

// Both views use the same pose and camera. This is a rendering, not an experimental view.
const art = $('#art'), mix = $('#mix');
function blend(v) {
  const value = Math.min(100, Math.max(0, Math.round(v)));
  mix.value = value;
  mix.style.setProperty('--pos', value + '%');
  art.style.setProperty('--cut', (value * 1.22 - 11) + '%');
  art.style.setProperty('--dim', .24 + value * .0076);
  attr(mix, 'aria-valuetext', value === 0 ? 'Point cloud' : value === 100 ? 'Solid' : value + '% solid');
}
mix.oninput = () => blend(+mix.value);
let animation;
for (const b of $$('[data-art]')) b.onclick = () => {
  cancelAnimationFrame(animation);
  const start = +mix.value, end = +b.dataset.art, t = performance.now();
  const step = now => {
    const f = reduced.matches ? 1 : Math.max(0,Math.min(1,(now - t) / 480));
    blend(start + (end-start) * f*f*(3-2*f));
    if (f < 1) animation = requestAnimationFrame(step);
  };
  animation = requestAnimationFrame(step);
};
let drag;
art.addEventListener('pointerdown', e => {
  cancelAnimationFrame(animation);
  if (e.target.closest('.art-ctrl') || !e.isPrimary || e.button !== 0) return;
  art.setPointerCapture(e.pointerId);
  drag = {x:e.clientX, value:+mix.value};
});
art.onpointermove = e => {
  if (drag && art.hasPointerCapture(e.pointerId)) blend(drag.value + (e.clientX-drag.x) / art.clientWidth * 142);
};
art.onlostpointercapture = () => { drag = null; };
blend(+mix.value);
if (!reduced.matches && !location.hash) {
  const start=performance.now(), end=+mix.value;
  const reveal=now=>{
    const pct=Math.min(1,Math.max(0,(now-start)/1450));
    blend(end + 30*(1-pct)*(1-pct));
    if(pct<1)animation=requestAnimationFrame(reveal);
  };
  animation=requestAnimationFrame(reveal);
}
mix.addEventListener('keydown',()=>cancelAnimationFrame(animation));
const objects = [
  {id:'strawberry',name:'Strawberry',crop:'16% 38%',zoom:1.87,
    sft:{take:'st2b26',speed:8,seconds:14},rl:{take:'st2b07',speed:8,crop:'96% 36%',seconds:15}},
  {id:'bowl',name:'Bowl',crop:'90% 8%',zoom:1.67,
    sft:{take:'bw2b30',speed:7,seconds:14},rl:{take:'bw2b25',speed:7,crop:'52% 18%',seconds:14}},
  {id:'toothpaste',name:'Toothpaste',crop:'7% 18%',zoom:1.75,
    sft:{take:'tp1b29',speed:18,seconds:16},rl:{take:'tp1b11',speed:20,crop:'5% 31%',seconds:16}}
];
const gallery = $('#gallery'), viewer = $('#viewer'), movie = $('#movie');
let model = 'sft', selected = 0;
const modelName = () => model === 'rl' ? 'Datum-4B-SFT+RL' : 'Datum-4B-SFT';
const clip = ob => 'media/' + model + '-' + ob.id + '-' + ob[model].take;
const canPreview = matchMedia('(hover:hover) and (pointer:fine)');
const ensemble=$('#together');
let groupState='idle';
function groupLabel(state) {
  groupState=state;
  const label={idle:'Play all three',playing:'Pause all',paused:'Resume all',ended:'Replay all'}[state];
  ensemble.querySelector('span').textContent=label;
  icon(ensemble,state==='playing'?'pause':'play');
  gallery.classList.toggle('together',state!=='idle');
}
function stopPreviews() {
  groupLabel('idle');
  for (const v of $$('.film video')) { v.pause(); v.remove(); }
  for (const el of $$('.film.playing')) el.classList.remove('playing');
}
function pauseAll() {
  if(groupState!=='playing')return;
  $$('.film video').forEach(v=>v.pause());
  groupLabel('paused');
}
function playAll() {
  if(groupState==='playing') { pauseAll();return; }
  if(groupState!=='paused') {
    stopPreviews();
    $$('.film').forEach((film,i)=>{
      const v=document.createElement('video');
      v.muted=v.playsInline=true;
      v.src=clip(objects[i])+'.mp4';
      v.onplaying=()=>{if(v.isConnected)film.classList.add('playing');};
      v.ontimeupdate=()=>film.style.setProperty('--progress',(v.currentTime/v.duration*100 || 0)+'%');
      v.onended=()=>{
        if(v.isConnected && $$('.film video').every(m=>m.ended))groupLabel('ended');
      };
      film.style.setProperty('--progress','0%');
      film.append(v);
    });
  }
  groupLabel('playing');
  for (const v of $$('.film video')) {
    if (!v.ended) v.play().catch(()=>{
      if(v.isConnected && groupState==='playing') {
        stopPreviews();
        selected=0;
        openVideo();
      }
    });
  }
}
ensemble.onclick=playAll;
document.addEventListener('visibilitychange',()=>{if(document.hidden)pauseAll()});
new IntersectionObserver(entries=>{if(!entries[0].isIntersecting)pauseAll()}).observe(gallery);
const smallGallery=matchMedia('(max-width:740px)');
smallGallery.addEventListener('change',()=>stopPreviews());

function trialButton(ob, index) {
  const el = document.createElement('button');
  el.className = 'trial';
  const asset = clip(ob);
  attr(el,'aria-label','Play ' + modelName() + ' · ' + ob.name + ' · Placed');
  attr(el,'aria-haspopup','dialog');
  el.innerHTML = '<span class="film"><img loading="lazy" alt="" src="' + asset + '.jpg"><span class="play"><svg><use href="#ico-play"/></svg></span><span class="duration"></span></span>' +
    '<span class="trial-name">' + ob.name + '<span class="outcome"><svg><use href="#ico-check"/></svg>Placed</span></span>';
  el.style.setProperty('--crop', ob[model].crop || ob.crop);
  el.style.setProperty('--zoom', ob.zoom);
  const film = el.querySelector('.film');
  film.querySelector('.duration').textContent = ob[model].speed + '×  ·  ' + timecode(ob[model].seconds);
  let timer;
  el.addEventListener('pointerenter', () => {
    if (groupState!=='idle' || !canPreview.matches || reduced.matches || viewer.open) return;
    timer = setTimeout(() => {
      if (groupState!=='idle' || !el.matches(':hover') || !el.isConnected || viewer.open) return;
      stopPreviews();
      const v = document.createElement('video');
      v.muted = v.loop = v.playsInline = true;
      v.src = asset + '.mp4'; film.append(v);
      v.onplaying = () => { if (v.isConnected) film.classList.add('playing'); };
      v.play().catch(() => v.remove());
    },350);
  });
  el.onpointerleave = () => { clearTimeout(timer); if(groupState==='idle')stopPreviews(); };
  el.onclick = () => { selected = index; clearTimeout(timer); stopPreviews(); openVideo(); };
  return el;
}
function fillGallery() {
  stopPreviews();
  gallery.replaceChildren(...objects.map(trialButton));
  for (const b of $$('[data-model]')) pressed(b,b.dataset.model === model);
}
function openVideo() {
  const ob = objects[selected], file = clip(ob);
  $('#trial-title').textContent = ob.name + ' · ' + modelName();
  $('#trial-desc').textContent = 'Pick up the ' + (ob.id==='toothpaste'?'tube of toothpaste':ob.name.toLowerCase()) + ' and place it in the basket. Shown at ' + ob[model].speed + '× speed.';
  movie.poster = file + '.jpg';
  movie.src = file + '.mp4';
  if (!viewer.open) viewer.showModal();
  movie.play().catch(() => {});
}
viewer.querySelector('.icon-only').onclick = () => viewer.close();
viewer.onclick = e => {
  if(e.target === viewer) {
    const r = viewer.getBoundingClientRect();
    if(e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) viewer.close();
  }
};
viewer.onclose = () => {
  movie.pause(); movie.removeAttribute('src'); movie.load();
  gallery.children[selected]?.focus({preventScroll:true});
};
for (const b of $$('[data-model]')) b.onclick = () => {
  if (model === b.dataset.model) return;
  const resumeGroup=groupState==='playing';
  model = b.dataset.model;
  fillGallery();
  if(resumeGroup) playAll();
  if (viewer.open) openVideo();
};
fillGallery();

const sim = $('#replay'), scrub = $('#scrub'), playSim = $('#play-sim');
const steps = [
  [0,'Move above the chocolate pudding. Keep the gripper open.'],
  [1.1,'Lower the gripper 12 cm to the grasp point.'],
  [2.3,'We close the fingers 3 cm off target to make the gripper miss the box.'],
  [3.5,'Open the empty gripper and lift it 5 cm to try again.'],
  [4.7,'Move by −2.4 cm along x and +1.8 cm along y while raising the open gripper 7 cm.'],
  [5.6,'Lower the open gripper onto the pudding.'],
  [6.8,'Close the fingers around the pudding.'],
  [7.9,'Lift 10 cm and check whether the pudding moves with the gripper.'],
  [9.2,'Raise the pudding another 6.8 cm to clear the rim.'],
  [10,'Carry the pudding above the basket.'],
  [12.4,'Lower the pudding and correct the remaining offset.'],
  [13.7,'Open the fingers to release the pudding into the basket.']
];
const chapters = $$('.chapters button');
function syncReplay() {
  const t = sim.currentTime;
  const idx = steps.findLastIndex(([s]) => t >= s);
  scrub.value = t;
  scrub.style.setProperty('--pos',t/15.6*100+'%');
  $('#time').textContent = timecode(t)+' / 0:15';
  $('#step-title').textContent = 'Step ' + String(idx + 1).padStart(2,'0');
  $('#step-kind').textContent = idx === 2 ? 'Deliberate error' : 'Training target';
  $('#step-txt').textContent = steps[idx][1];
  const chapter = [0,2,3,6,9,11].findLastIndex(j=>idx>=j);
  chapters.forEach((b,i) => pressed(b,i===chapter));
}
// Some static servers do not support byte ranges. Load this short clip
// as a local blob once if the browser cannot seek to a chapter directly.
let requestedTime = 3.6;
let fallbackStarted = false;
async function jump(t) {
  requestedTime = t;
  sim.pause();
  if (!sim.readyState) return;
  if (!fallbackStarted && /^https?:/.test(sim.src) &&
      (!sim.seekable.length || sim.seekable.end(0) === 0)) {
    fallbackStarted = true;
    try {
      const response = await fetch(sim.src);
      if (!response.ok) throw new Error('Replay unavailable');
      const file = await response.blob();
      sim.src = URL.createObjectURL(file);
      sim.load();
      return;
    } catch {
      sim.controls = true;
    }
  }
  sim.currentTime = t;
  syncReplay();
}
sim.onloadedmetadata = () => jump(requestedTime);
if (sim.readyState) sim.onloadedmetadata();
sim.ontimeupdate = syncReplay;
scrub.oninput = () => jump(+scrub.value);
for(const btn of chapters) btn.onclick = () => jump(+btn.dataset.sec);
sim.onclick = playSim.onclick = () => {
  if (!sim.paused) {sim.pause();return;}
  if(sim.ended || sim.currentTime >= 15.55) sim.currentTime = 0;
  sim.play().catch(()=>{sim.controls=true;});
};
sim.onplay = sim.onpause = () => {
  icon(playSim,sim.paused?'play':'pause');
  attr(playSim,'aria-label',(sim.paused?'Play':'Pause')+' simulation');
};
new IntersectionObserver(entries=>{if(!entries[0].isIntersecting)sim.pause();}).observe(sim);

function revealProbe() {
  if (location.hash === '#insight') $('#insight').open = true;
}
addEventListener('hashchange', revealProbe);
revealProbe();
// These are four measured prompt conditions on the same 120 episodes.
const probes = [['No extra cues',1],['Rules & examples',20],['Object positions',40],['Both cues',58]];
const cueButtons = $$('.cues button');
function readProbe() {
  const id = cueButtons.reduce((n,el,i) => n + (el.matches('[aria-pressed=true]') ? 1<<i : 0),0);
  const [name,solved]=probes[id];
  $('#cue-name').textContent=name;
  $('#cue-score').textContent=solved+' / 120';
  $('#cue-meter').style.setProperty('--pct',solved/120*100+'%');
  $('#cue-gap').textContent=Math.round(100*(solved-1)/(93-1))+'%';
}
for(const b of cueButtons) b.onclick=()=>{ pressed(b,b.getAttribute('aria-pressed')!=='true'); readProbe(); };
for(const b of $$('.ctrl-select button')) b.onclick=()=>{
  const rev=b.dataset.rule==='reversed';
  for(const other of $$('.ctrl-select button')) pressed(other,b===other);
  $('#rule-text').textContent=rev?'Close +1   Open −1':'Close −1   Open +1';
  $('#rule-count').textContent=rev?'Successes out of 100':'Successes out of 800';
  $('#reverse-view').hidden=!rev;
  $('#standard-view').hidden=rev;
};

const metrics = [
  {
    values: [74.3, 74.4, 80.6],
    note: $('#bench-note').textContent, title: $('#bench-title').textContent,
    text: $('#bench-text').textContent, detail: $('#bench-rl').innerHTML
  },
  {
    values: [63.4, 61.8, 68.3],
    note: 'Success across four changes, with 112 trials each.',
    title: 'New goals were harder after RL',
    text: 'Across four changes, further RL raised average success from 63.4% to 68.3%. The largest gain came when the objects changed appearance.',
    detail: 'When we changed the goal but kept the scene the same, success fell from 65.2% to 61.6%. PEAR-27B reached 53.6% on these trials.'
  },
  {
    values: [63.6, 60.3, 73.2],
    note: 'Success across seven changes, with 112 trials each.',
    title: 'RL helped most when the camera moved',
    text: 'On LIBERO-Plus, we changed one aspect of each task at a time. The agent improved after RL under all seven changes, including shifts in lighting and camera position.',
    detail: 'With the camera in a new position, the model completed 82 of 112 trials after RL, up from 59 after SFT alone.'
  },
  {
    values: [86, 948, 84], unit: 'GPU-s',
    note: 'Mean GPU-seconds per episode on a shared LIBERO subset. Lower is better.',
    title: 'How much compute does one episode take?',
    text: 'Datum-4B-SFT used 91% less GPU time per episode than PEAR-27B. We added up time across devices and included failed attempts.',
    detail: 'PEAR keeps earlier images and commands in context. Datum makes each decision from the current observation and instructions. The comparison covers simulation only.'
  }
];
for (const btn of $$('#benchmarks button')) btn.onclick = () => {
  const {values, note, title, text, detail, unit} = metrics[+btn.dataset.bench];
  const limit = unit ? Math.max(...values) : 100;
  $$('#benchmarks button').forEach(b=>pressed(b,b===btn));
  attr($('#bars'), 'aria-label', unit ? 'Mean GPU-seconds per episode' : 'Task success');
  $$('#bars .bar-row').forEach((row,i)=>{
    row.querySelector('i').style.setProperty('--val',values[i]/limit*100+'%');
    row.querySelector('b').textContent=unit ? values[i]+' '+unit : values[i].toFixed(1)+'%';
  });
  $('#bench-note').textContent=note;
  $('#bench-title').textContent=title;
  $('#bench-text').textContent=text;
  $('#bench-rl').innerHTML=detail;
};
$('#benchmarks [data-bench="2"]').onclick();
const copyLabel = $('#copy span').textContent;
let restore;
$('#copy').onclick=async()=>{
  const btn=$('#copy');
  let success=false;
  try{ await navigator.clipboard.writeText($('#quickstart').textContent);success=true; }
  catch{
    const selection=getSelection(),r=document.createRange();r.selectNodeContents($('#quickstart'));selection.removeAllRanges();selection.addRange(r);
    try{success=document.execCommand('copy');}catch{}
    if(success)selection.removeAllRanges();
  }
  if(success)icon(btn,'check');
  btn.querySelector('span').textContent=success?'Copied':'Select and copy';
  clearTimeout(restore);
  restore=setTimeout(()=>{btn.querySelector('span').textContent=copyLabel;icon(btn,'copy');},2200);
};

// The LIBERO-only cost for PEAR is an estimate based on its share of updates.
const plot = $('#plot');
const estimate = $('#scope-note').textContent;
const costs = [
  [37.5,74.3,'Datum-4B-SFT'],
  [58.2,77.8,'Datum-4B · 10 RL updates'],
  [80.2,79.8,'Datum-4B · 20 RL updates'],
  [105.8,81.1,'Datum-4B · 30 RL updates'],
  [130.1,80.6,'Datum-4B-SFT+RL · 40 updates'],
  [33000,74.4,'PEAR-27B · LIBERO only']
];
let zoom=false,active=0;
function costNote(index) {
  active=index;
  const [hours,score,label] = costs[index];
  $('#run').textContent = label;
  $('#cost').textContent = (index===5?'≈33,000':hours) + ' GPU-hours';
  $('#score').textContent = score.toFixed(1)+'% success';
  $$('#plot button').forEach((b,i)=>pressed(b,i===index));
}
function renderPlot() {
  const w=plot.clientWidth, h=plot.clientHeight, narrow=w<570;
  if(!w) return;
  const l=narrow?34:52, r=w-(narrow?25:30), bottom=h-38;
  const x = val => l+(r-l)*(zoom ? (val-28)/112 : Math.log(val/21)/Math.log(52000/21));
  const y = val => bottom-(val-70)/14*(bottom-10);
  const label=(a,b,t,anchor='middle',cls='')=>'<text x="'+a+'" y="'+b+'" text-anchor="'+anchor+'" class="'+cls+'">'+t+'</text>';
  const path=(d,c)=>'<path d="'+d+'" class="'+c+'"/>';
  let svg='';
  const data=costs.slice(0,zoom?5:6);
  for(let s=70;s<=84;s+=2) svg+=path('M'+l+' '+y(s)+'H'+r,'tick')+label(l-8,y(s)+4,s+'%','end');
  const ticks=zoom?(narrow?[40,70,100,130]:[30,50,70,90,110,130]):(narrow?[37.5,500,5000,33000]:[37.5,100,500,2000,10000,33000]);
  for (const t of ticks) {
    const key = t===37.5 || t===33000;
    if (key) svg+='<path d="M'+x(t)+' '+(y(t===37.5?74.3:74.4)+9)+'V'+bottom+'" stroke="#a1b8ac" stroke-dasharray="3 4"/>';
    svg+=label(x(t),bottom+25,(t===33000?'≈':'')+t.toLocaleString('en-US'),'middle',key?(t===37.5?'flag':'flag pear'):'');
  }
  svg+=path('M'+data.slice(0,5).map(d=>x(d[0])+','+y(d[1])).join(' L'),'curve');
  if(zoom) {
    data.forEach(([hour,score],i)=>{
      const above = i!==4 && i!==0;
      svg+=label(x(hour),y(score)+(above?-19:26),score.toFixed(1)+'%','middle','flag');
    });
  } else {
    svg+=label(x(37.5)+8,y(74.3)+23,narrow?'SFT 74.3%':'Datum-4B · SFT  74.3%','start','flag');
    svg+=label(x(130.1)+(narrow?9:16),y(80.6)+5,narrow?'+ RL 80.6%':'Datum-4B · 40 RL updates  80.6%','start','flag');
    svg+=label(x(33000)-12,y(74.4)-10,narrow?'PEAR 74.4%':'PEAR-27B · LIBERO only  74.4%','end','flag pear');
  }
  plot.innerHTML='<svg aria-hidden="true" viewBox="0 0 '+w+' '+h+'">'+svg+'</svg>';
  data.forEach(([hour,score,name],i)=>{
    const el=document.createElement('button');
    el.className='pin'+(i===5?' pear':'');
    el.style.left=(100*x(hour)/w)+'%';el.style.top=(100*y(score)/h)+'%';
    attr(el,'aria-label',name+', '+(i===5?'approximately ':'')+hour+' H100-equivalent GPU-hours, '+score+'% success');
    el.onfocus=el.onclick=()=>costNote(i);
    el.onpointerenter=e=>{if(e.pointerType==='mouse') costNote(i);};
    plot.append(el);
  });
  costNote(active);
}
$$('#scale button').forEach(b=>b.onclick=()=>{
  zoom=b.dataset.zoom==='1';
  active=zoom?4:0;
  $$('#scale button').forEach(k=>pressed(k,b===k));
  $('#scale-label').textContent='H100-equivalent GPU-hours · '+(zoom?'linear':'log')+' scale';
  $('#scope-note').textContent=zoom?
    'We chose 40 updates before training. Success peaked at 81.1% after 30 updates and reached 80.6% after 40.':
    estimate;
  renderPlot();
});
new ResizeObserver(renderPlot).observe(plot);

// Each camera pair is the observation at one decision. The final pair is held for inspection.
{
  const screen = $('.match-screen');
  const video = $('#match-video');
  const choices = $$('.match-info [data-steps]');
  const slider = $('#match-step');
  const play = $('#play-match');
  const expand = $('#expand-match');
  const error = $('#match-error');
  const tasks = {
    pair: $('#match-task').textContent,
    block: 'The instruction tells the robot to pick up the yellow block. It then has to choose the basket that matches the block.',
    basket: 'The instruction names the yellow basket. The robot has to choose the matching block from the four on the table and place it in that basket.'
  };
  const setups = {
    pair: $('#match-context').textContent,
    block: 'There were four blocks and two baskets. The yellow block had to go into the yellow basket.',
    basket: 'There were four blocks and one yellow basket. The robot had to pick the yellow block.'
  };
  const prompts = {
    pair: $('#match-prompt').textContent,
    block: 'pick up the yellow block, then put it into the basket that is the same color as this block',
    basket: 'pick up the block that is the same color as the yellow basket, then put it into the yellow basket'
  };
  const secondsPerStep = 0.5;
  const format = n => String(n).padStart(2, '0');
  let source = video.getAttribute('src');
  let pendingTime = null;
  let loading = null;
  let localUrl = null;
  function syncStep() {
    const count = Number(slider.max);
    const step = Math.min(count, 1 + Math.floor((pendingTime ?? video.currentTime) / secondsPerStep));
    slider.value = step;
    attr(slider, 'aria-valuetext', 'Observation ' + step + ' of ' + count);
    slider.style.setProperty('--pos', (step - 1) * 100 / (count - 1) + '%');
    $('#match-count').textContent = format(step) + ' / ' + format(count);
  }
  function syncPlay() {
    icon(play, video.paused ? 'play' : 'pause');
    attr(play, 'aria-label', (video.paused ? 'Play' : 'Pause') + ' color matching');
  }
  function failed() { error.hidden = false; syncPlay(); }
  function start() {
    pauseAll();
    sim.pause();
    error.hidden = true;
    if (video.ended) video.currentTime = 0;
    video.play().catch(e => { if (e.name !== 'AbortError') failed(); });
  }
  video.onplay = video.onpause = syncPlay;
  video.ontimeupdate = video.onseeked = syncStep;
  video.onended = () => { syncStep(); syncPlay(); };
  video.onerror = failed;
  play.onclick = video.onclick = () => video.paused ? start() : video.pause();
  // A static host without byte ranges can play a clip but cannot seek in it.
  // Only on those hosts, use a local copy when the viewer first scrubs.
  async function seek() {
    if (pendingTime === null || loading || !video.readyState) return;
    if (pendingTime > 0 && /^https?:/.test(video.src) &&
        (!video.seekable.length || !video.seekable.end(0))) {
      const request = new AbortController();
      loading = request;
      try {
        const response = await fetch(source, {signal:request.signal});
        if (!response.ok) throw new Error('Replay unavailable');
        const data = await response.blob();
        if (request.signal.aborted) return;
        localUrl = URL.createObjectURL(data);
        video.src = localUrl;
      } catch (e) {
        if (e.name !== 'AbortError') { pendingTime = null; failed(); }
      } finally {
        if (loading === request) loading = null;
      }
      return;
    }
    video.currentTime = pendingTime;
    pendingTime = null;
    syncStep();
  }
  video.onloadedmetadata = seek;
  slider.oninput = () => {
    video.pause();
    pendingTime = (Number(slider.value) - 1) * secondsPerStep;
    syncStep();
    if (!video.readyState && video.networkState !== video.NETWORK_LOADING) video.load();
    seek();
  };
  for (const a of choices) {
    a.onclick = e => {
      if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      e.preventDefault();
      const url = a.getAttribute('href');
      const [, task, stage] = url.match(/match-(pair|block|basket)-(rl|sft)\.mp4$/);
      if (source !== url) {
        video.pause();
        loading?.abort();
        loading = null;
        pendingTime = null;
        if (localUrl) URL.revokeObjectURL(localUrl);
        localUrl = null;
        source = url;
        choices.forEach(c => c.removeAttribute('aria-current'));
        attr(a, 'aria-current', 'true');
        const cue = a.closest('tr').querySelector('th').textContent;
        const label = (stage === 'rl' ? 'SFT + RL' : 'SFT only') + ' · ' + cue;
        $('#match-label').textContent = label;
        $('#match-task').textContent = tasks[task];
        $('#match-context').textContent = setups[task];
        $('#match-prompt').textContent = prompts[task];
        attr(video, 'aria-label', label + '. External and wrist camera observations.');
        $('#match-error a').href = url;
        slider.max = a.dataset.steps;
        video.removeAttribute('poster');
        video.src = url;
        syncStep();
      } else if (video.readyState) {
        video.currentTime = 0;
      }
      const r = screen.getBoundingClientRect();
      if (r.top < $('#site-header').offsetHeight || r.bottom > innerHeight) {
        screen.scrollIntoView({block:'center',behavior:reduced.matches ? 'instant' : 'smooth'});
      }
      start();
    };
  }
  if (screen.requestFullscreen && document.fullscreenEnabled) {
    expand.onclick = () => document.fullscreenElement ? document.exitFullscreen() : screen.requestFullscreen();
    document.addEventListener('fullscreenchange', () => attr(expand,'aria-label',
      document.fullscreenElement === screen ? 'Exit full screen' : 'Full screen'));
  } else if (video.webkitEnterFullscreen) {
    expand.onclick = () => { start(); video.webkitEnterFullscreen(); };
  } else expand.hidden = true;
  new IntersectionObserver(([entry]) => { if (!entry.isIntersecting) video.pause(); }).observe(screen);
  document.addEventListener('visibilitychange', () => { if (document.hidden) video.pause(); });
  sim.addEventListener('play', () => video.pause());
  gallery.addEventListener('play', () => video.pause(), true);
  movie.addEventListener('play', () => video.pause());
  syncStep();
}

// Figure 3. Rotating the coordinate axes 90° counterclockwise maps (x, y) to (y, −x).
;(() => {
  const figure = document.getElementById('datum-motion');
  if (!figure) return;
  const selectors = figure.querySelectorAll('button[data-frame]');
  for (const button of selectors) {
    button.addEventListener('click', () => {
      const rotated = button.dataset.frame === 'rotated';
      figure.toggleAttribute('data-rotated', rotated);
      const arm = {x:rotated ? -1.6 : 9.8, y:rotated ? -9.8 : -1.6, z:-11.3, roll:0, pitch:0, yaw:0};
      $('#reach-command').textContent = JSON.stringify({arm,gripper:{width:0}});
      figure.querySelector('.xy-explanation').textContent = rotated
        ? 'After rotation, +x becomes −y and −y becomes −x. The same move is now 1.6 cm along −x and 9.8 cm along −y.'
        : 'The target is 9.8 cm along +x and 1.6 cm along −y.';
      selectors.forEach(b => b.setAttribute('aria-pressed', String(b === button)));
      figure.querySelector('[data-dx]').textContent = rotated ? '−1.6' : '9.8';
      figure.querySelector('[data-dy]').textContent = rotated ? '−9.8' : '−1.6';
      figure.querySelector('[data-horizontal]').textContent = rotated ? 'y = −9.8' : 'x = 9.8';
      figure.querySelector('[data-vertical]').textContent = rotated ? 'x = −1.6' : 'y = −1.6';
    });
  }
})();

// Results links open the relevant notes even when a visitor follows a deep link.
function revealDetails() {
  const section = document.getElementById(location.hash.slice(1));
  if (section?.matches('details')) section.open = true;
}
window.addEventListener('hashchange', revealDetails);
revealDetails();
