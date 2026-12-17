'use strict'
const data = JSON.parse(document.getElementById('payload').textContent)
const el = id => document.getElementById(id)
const many = q => [...document.querySelectorAll(q)]
const fmt = x => Number(x).toLocaleString('en-US',{maximumFractionDigits:2})
const pct = (x,d=1) => (100*x).toFixed(d)+'%'
const fixed = (n,d=3) => Number(n).toFixed(d)
const sign = (x,d=3) => (x>0?'+':'')+fixed(x,d)
const esc = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const X=data.exp, T=X.totals, desk=X.aggregate.av, cases=data.gallery, films=data.films
const spark=data.spark, largest=spark.runs.reduce((a,b)=>a.input_rows>=b.input_rows?a:b)
const view={task:'av',fold:'avg',sample:0,focus:0,batch:'replay',word:0,movie:0,filter:'all',queue:'all',zoom:'speech',speed:1,pixels:true}
const storageKey='clipaudit-v1-'+data.signature
const validLabel=v=>Number.isInteger(v)&&v>=0&&v<=9
const decisions={}
let persist=true,toastID
try{
  const saved=JSON.parse(localStorage.getItem(storageKey)||'{}')
  for(const {id} of cases) if(validLabel(saved[id]))decisions[id]=saved[id]
}catch{persist=false}
function say(message){
  el('toast').textContent=message
  el('toast').hidden=false
  clearTimeout(toastID)
  toastID=setTimeout(()=>el('toast').hidden=true,2000)
}
function pause(){many('video').forEach(v=>v.pause())}
function page(){
  const name=location.hash.slice(1)
  return ['overview','review','model','scale','method'].includes(name)?name:'overview'
}
function route(){
  const k=page()
  pause()
  many('main>section').forEach(n=>n.hidden=n.id!==k)
  many('nav a').forEach(a=>{
    if(a.hash==='#'+k) a.setAttribute('aria-current','page')
    else a.removeAttribute('aria-current')
  })
  if(k==='overview') preview()
  if(k==='review') drawQueue()
  if(k==='model'){drawModel();drawFilm()}
  window.scrollTo(0,0)
  requestAnimationFrame(()=>window.scrollTo(0,0))
}
const table=(head,rows,caption='')=>`<div class="scrolltable"><table>
  ${caption?'<caption class="sr">'+caption+'</caption>':''}
  <thead><tr>${head.map(h=>'<th scope="col">'+h+'</th>').join('')}</tr></thead>
  <tbody>${rows.map(cols=>'<tr>'+cols.map((t,i)=>i?'<td>'+t+'</td>':'<th scope="row">'+t+'</th>').join('')+'</tr>').join('')}</tbody>
</table></div>`
const icon=(k)=>{
  const paths={
    play:'<path fill="currentColor" d="M5 2.6 21 12 5 21.4Z"/>',
    pause:'<path fill="currentColor" d="M5 3h5v18H5zm9 0h5v18h-5z"/>',
    prev:'<path d="M22 12H2M10 4l-8 8 8 8" />',
    next:'<path d="M2 12h20M14 4l8 8-8 8"/>',
    arrow:'<path d="M4 20 19 5M5 5h14v14"/>'
  }
  return `<svg viewBox="0 0 24 24" aria-hidden="true" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.65">${paths[k]}</svg>`
}
const countText=(n,total)=>String(n+1).padStart(2,'0')+' / '+String(total).padStart(2,'0')
const step=(name,current,total)=>{
  const label={case:'样本',word:'图片',film:'短片',review:'待复核样本'}[name]
  const btn=(n)=>`<button data-${name}="${n}" ${total<2?'disabled':''} aria-label="${n<0?'上一条':'下一条'}${label}">${icon(n<0?'prev':'next')}</button>`
  return `${btn(-1)}<span>${countText(current,total)}</span>${btn(1)}`
}
const cycle=(n,step,size)=>(n+Number(step)+size)%size
const verdict={flag:'字幕错配',false_alarm:'误报',miss:'漏报',ok:'正确保留'}
function drawArms(){
  many('[data-task]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.task===view.task)))
  const mean=view.fold==='avg', arms=(mean?X.aggregate:X.folds[+view.fold].outcomes)[view.task]
  const names=['原始完整样本','去重','隔离错配','长尾加权']
  const rows=X.arms.slice(0,4).map((key,i)=>{
    const a=arms[key],delta=i?a.macro_f1-arms[X.arms[i-1]].macro_f1:null
    return [names[i],`<span class="meter" aria-hidden="true"><i style="width:${pct(a.macro_f1,3)}"></i></span>${fixed(a.macro_f1)}`,delta==null?'—':sign(delta),pct(a.tail_recall)]
  })
  el('arms').innerHTML=table(['训练集','Macro-F1','单步变化','长尾召回'],rows,'分类结果')
  el('tested').textContent=fmt(mean?T.eval:X.folds[+view.fold].eval)+' 组测试样本'
  el('takeaway').innerHTML=`<span>逻辑回归　/　长尾类 7、8、9</span><b>Macro-F1　${sign(arms.weighted.macro_f1-arms.intake.macro_f1)}</b>`
}
el('fold').onchange=e=>{view.fold=e.target.value;drawArms()}
el('funnel').innerHTML=table(['处理步骤','剔除','剩余'],[
 ['载入','—',fmt(T.train)],['缺失',fmt(T.missing),fmt(T.complete)],
 ['重复',fmt(T.complete-T.unique),fmt(T.unique)],['疑似错配',fmt(T.flagged),fmt(T.filtered)]])+
 `<p class="metricLine"><span>隔离命中 <b>${T.hit} / ${T.flagged}</b></span><span>误报 <b>${T.flagged-T.hit}</b></span><span>漏报 <b>${T.wrong-T.hit}</b></span><span>召回率 <b>${pct(T.recall)}</b></span></p>`
function balance(){
  const a=Number(el('weight').value)/100, n=X.folds[0].selectedCounts
  const sum=v=>v.reduce((s,x)=>s+x,0)
  const base=n.map(x=>x/sum(n)), weights=n.map(x=>x**(1-a)), prop=weights.map(x=>x/sum(weights))
  const high=Math.max(...base,...prop)
  el('balance').innerHTML=`<div class="legend"><span>样本占比</span><span>训练权重</span></div>
    <div class="hist">${base.map((v,i)=>`<div title="${i}　${n[i]} 条　${pct(v)} → ${pct(prop[i])}"><div class="pairbar"><i style="height:${pct(v/high,2)}"></i><i style="height:${pct(prop[i]/high,2)}"></i></div>${i}</div>`).join('')}</div>`
  el('alpha').textContent=a.toFixed(2)
  el('tailWeight').textContent='长尾 '+pct(sum(prop.slice(7)))
}
el('weight').oninput=balance
el('weightReset').onclick=()=>{el('weight').value='50';balance()}



// Handwritten proof marks represent the known source labels, never model output.
const penDigits=[
 'M28 5C10 2 2 26 5 39c3 14 16 8 23-4S40 1 24 5',
 'M7 21Q25 7 28 4L14 47M4 47L25 45',
 'M6 16C15-1 42 1 30 20Q25 28 4 45Q13 42 32 45',
 'M6 10C20 4 37 1 31 10Q22 19 13 22C39 16 33 35 18 44Q4 51 3 41',
 'M17 5Q6 21 3 31L35 27M30 7L20 48',
 'M35 5L13 7L6 26C22 10 41 26 21 42Q9 52 2 42',
 'M33 4C21 6 3 27 6 40Q10 52 23 43C40 29 22 13 7 33',
 'M5 10L36 4Q18 27 11 48M8 27L29 24',
 'M22 24C7 15 10 6 23 4C40 1 36 16 16 28S1 52 19 46C31 42 30 33 22 24',
 'M32 10C25-3 6 9 6 20C6 30 23 30 32 10Q25 35 10 47'
]
function marked(c){
  if(c.caption===c.target) return `<b class="letter">${c.caption}</b>`
  return `<span class="correction" aria-label="原字幕 ${c.caption}，来源标签 ${c.target}">
    <s class="letter">${c.caption}<svg viewBox="0 0 50 60" aria-hidden="true"><path d="M3 49Q23 29 48 11M7 52Q28 32 47 16"/></svg></s>
    <svg class="pen" viewBox="0 0 40 52" aria-hidden="true"><path d="${penDigits[c.target]}"/></svg>
  </span>`
}
function gridImage(c){
  return `<svg class="gridImage" viewBox="0 0 8 8" shape-rendering="crispEdges" role="img" aria-label="8 乘 8 原始像素">${c.grid.map((v,i)=>`<rect x="${i%8}" y="${Math.floor(i/8)}" width="1" height="1" fill="currentColor" opacity="${v/16}"/>`).join('')}</svg>`
}
function clip(c,review=false,pos=0,total=cases.length){
  const guess=(label,n,confidence)=>`<span title="${label}预测概率 ${pct(confidence)}"><small>${label}预测</small><b class="letter">${n}</b></span>`
  const status=review?(decisions[c.id]===undefined?'待复核':'已标 '+decisions[c.id]):verdict[c.kind]
  return `<div class="player">
    <div class="still">
      <video playsinline preload="metadata" poster="${c.frame}" src="${c.video}" aria-label="${c.id} 合成短片"></video>
      ${gridImage(c)}
      <button class="pixels" aria-label="切换原始像素和视频画面" aria-pressed="${view.pixels}">8 × 8</button>
    </div>
    <div class="listening">
      <div class="sampleLine">
        <h2>${c.id}</h2>
        <span class="finding">${status}</span>
        <div class="step">${step(review?'review':'case',pos,total)}</div>
      </div>
      <div class="mix">
        <button class="play" aria-label="播放样本" title="播放或暂停（空格）">${icon('play')}</button>
        <div class="track">
          <div class="wave" role="slider" aria-label="播放位置" tabindex="0" aria-valuemin="0" aria-valuemax="2400" aria-valuenow="0"></div>
          <div class="transport"><output class="clock"></output>
            <button data-speed title="切换播放速度">${view.speed}×</button>
            <button data-zoom title="切换人声与原片波形"></button>
          </div>
        </div>
      </div>
      ${review?`<div class="decide"><small>原字幕</small><b class="letter">${c.caption}</b>
        <button id="accept" class="ink">保留</button>
        <div class="change"><select aria-label="修正标签" id="correct"><option value="">改为</option>${Array.from({length:10},(_,i)=>i===c.caption?'':`<option>${i}</option>`).join('')}</select>
        <button class="link" id="apply">保存</button></div>
        ${decisions[c.id]!==undefined?'<button class="link" id="undo">撤销</button>':''}</div>`:
        `<div class="answers">
          ${guess('画面',c.v,c.visual)}${guess('语音',c.a,c.speech)}
          <span><small>原字幕</small>${marked(c)}</span>
          <button data-open-case class="link">复核此条 ${icon('arrow')}</button>
        </div>`}
    </div>
  </div>`
}
function wire(container,c){
  const get=q=>container.querySelector(q)
  const v=get('video'), btn=get('.play'), wave=get('.wave'), speed=get('[data-speed]')
  const zoom=get('[data-zoom]'), clock=get('.clock'), pixels=get('.pixels')
  let frameID=0, current=0, region=c.wave[view.zoom], dragging=false, resume=false
  const stopFrame=()=>cancelAnimationFrame(frameID)
  const left=()=>region.from, length=()=>region.to-left()
  const clamp=t=>Math.min(region.to,Math.max(left(),t))
  function draw(){
    region=c.wave[view.zoom]
    const path=region.bounds.map(([lo,hi],i)=>`M${i+.5} ${-hi}V${-lo}`).join('')
    const ticks=Array.from({length:5},(_,i)=>`<span>${fixed(left()+length()*i/4,2)}</span>`).join('')
    wave.innerHTML=`<div class="ticks" aria-hidden="true">${ticks}</div>
      <div class="trace" aria-hidden="true"><svg preserveAspectRatio="none" viewBox="0 -104 ${region.bounds.length} 208"><path d="${path}"/></svg><i></i></div>`
    wave.setAttribute('aria-valuemin',Math.round(region.from*1000))
    wave.setAttribute('aria-valuemax',Math.round(region.to*1000))
    zoom.textContent=view.zoom==='speech'?'整段 2.4 s':'放大人声'
    paint(left())
  }
  function paint(t){
    current=clamp(t)
    wave.style.setProperty('--head',pct((current-left())/length(),3))
    wave.setAttribute('aria-valuenow',Math.round(current*1000))
    wave.setAttribute('aria-valuetext',fixed(current,3)+' 秒')
    clock.textContent=fixed(current,3)+' s'
  }
  function sync(){
    btn.innerHTML=icon(v.paused?'play':'pause')
    btn.setAttribute('aria-label',v.paused?'播放样本':'暂停样本')
    btn.classList.toggle('playing',!v.paused)
  }
  function finish(){
    stopFrame()
    v.pause()
    paint(left())
    if(v.readyState>=1) v.currentTime=.78
    sync()
  }
  function tick(){
    if(!v.isConnected||v.paused)return
    if(v.currentTime>=region.to-.005){finish();return}
    paint(v.currentTime)
    frameID=requestAnimationFrame(tick)
  }
  function play(){
    pause()
    if(current>=region.to-.005)paint(left())
    v.playbackRate=view.speed
    v.currentTime=current
    v.play().catch(err=>{
      if(err.name!=='AbortError'){get('.still').classList.remove('raw');v.controls=true;say('浏览器未能播放这段 H.264 音视频')}
    })
  }
  btn.onclick=()=>{if(v.paused)play();else v.pause()}
  v.onplay=()=>{sync();stopFrame();tick()}
  v.onpause=()=>{stopFrame();sync()}
  v.onended=finish
  speed.onclick=()=>{
    view.speed=view.speed===1?0.75:view.speed===0.75?0.5:1
    v.playbackRate=view.speed
    speed.textContent=view.speed+'×'
  }
  zoom.onclick=()=>{v.pause();view.zoom=view.zoom==='speech'?'full':'speech';draw();finish()}
  function switchPixels(){
    pixels.setAttribute('aria-pressed',String(view.pixels))
    get('.still').classList.toggle('raw',view.pixels)
    pixels.textContent=view.pixels?'看视频帧':'看原像素'
  }
  pixels.onclick=()=>{view.pixels=!view.pixels;switchPixels()}
  const seek=t=>{paint(t);v.currentTime=current}
  const drag=e=>{
    const box=wave.getBoundingClientRect()
    seek(left()+length()*(e.clientX-box.left)/box.width)
  }
  wave.onpointerdown=e=>{
    if(e.button!==0)return
    dragging=true;resume=!v.paused
    v.pause();wave.setPointerCapture(e.pointerId);drag(e)
  }
  wave.onpointermove=e=>{
    if(dragging)drag(e)
    const box=wave.getBoundingClientRect()
    wave.style.setProperty('--hover',pct(Math.max(0,Math.min(1,(e.clientX-box.left)/box.width)),3))
  }
  wave.onpointerup=wave.onpointercancel=()=>{if(!dragging)return;dragging=false;if(resume)play()}
  wave.onkeydown=e=>{
    if(!['ArrowLeft','ArrowRight','Home','End',' '].includes(e.key))return
    e.preventDefault();e.stopPropagation()
    if(e.key===' '){btn.click();return}
    seek(e.key==='Home'?left():e.key==='End'?region.to:current+(e.key==='ArrowLeft'?-.025:.025))
  }
  switchPixels();draw()
}
function ensureVisible(item,parent){
  if(!item||!parent.clientWidth)return
  const a=item.getBoundingClientRect(),b=parent.getBoundingClientRect()
  if(a.left<b.left||a.right>b.right)parent.scrollLeft+=a.left-b.left-(b.width-a.width)/2
  if(a.top<b.top||a.bottom>b.bottom)parent.scrollTop+=a.top-b.top-(b.height-a.height)/2
}
el('proofs').innerHTML=cases.map((c,i)=>`<button data-proof="${i}" title="${c.id} · ${verdict[c.kind]}" aria-label="样本 ${c.id}">${gridImage(c)}</button>`).join('')
function preview(){
  const c=cases[view.sample],box=el('preview')
  box.innerHTML=clip(c,false,view.sample)
  wire(box,c)
  many('[data-proof]').forEach((b,i)=>b.setAttribute('aria-pressed',String(i===view.sample)))
  ensureVisible(el('proofs').children[view.sample],el('proofs'))
}



// Keep the source name behind the disclosure: it contains the answer.
function included(c) {
  if(view.queue==='todo')return decisions[c.id]===undefined
  if(view.queue==='done')return decisions[c.id]!==undefined
  return view.queue==='all'||view.queue===c.kind
}
function drawQueue(){
  const filtered=cases.filter(included)
  if(filtered.length&&!included(cases[view.focus]))view.focus=cases.indexOf(filtered[0])
  const count=Object.keys(decisions).length
  el('reviewCount').textContent=count+' / '+cases.length+' 已核对'
  el('export').disabled=count===0
  const list=el('caseList'),box=el('workbench')
  list.innerHTML=filtered.map(c=>`<button class="qp" data-pick="${cases.indexOf(c)}" aria-pressed="${cases[view.focus]===c}">
    ${gridImage(c)}<span>${c.id}</span>
    <i aria-label="${decisions[c.id]!=null?'已复核':'原字幕'}">${decisions[c.id]!=null?'✓ '+decisions[c.id]:c.caption}</i></button>`).join('')
  if(!filtered.length){
    box.innerHTML='<p class="empty">当前筛选下没有样本</p>'
    return
  }
  ensureVisible(list.querySelector('[aria-pressed=true]'),list)
  const c=cases[view.focus]
  box.innerHTML=clip(c,true,filtered.indexOf(c),filtered.length)+
    `<details class="aside-note"><summary>对照预测与原始标签</summary>
      <p class="metricLine"><span>画面 <b>${c.v}</b>（${pct(c.visual)}）</span>
      <span>语音 <b>${c.a}</b>（${pct(c.speech)}）</span>
      <span>原始标签 <b>${c.target}</b></span><strong>${verdict[c.kind]}</strong></p>
      <p>第 ${c.fold} 折　/　簇 ${c.cluster}　/　${c.recording}</p>
    </details>`+(persist?'':'<p>浏览器无法保存，离开前请导出。</p>')
  wire(box,c)
  el('accept').onclick=()=>saveDecision(c.id,c.caption)
  el('apply').onclick=()=>el('correct').value===''?say('请选择数字'):saveDecision(c.id,Number(el('correct').value))
  if(el('undo'))el('undo').onclick=()=>saveDecision(c.id,null)
}
function saveDecision(id,value){
  pause()
  if(value===null)delete decisions[id]
  else if(validLabel(value))decisions[id]=value
  try{localStorage.setItem(storageKey,JSON.stringify(decisions))}catch{persist=false}
  drawQueue()
  say(value===null?'已撤销':id+'　已标为 '+value)
}
el('reviewFilter').onchange=e=>{pause();view.queue=e.target.value;drawQueue()}
el('export').onclick=()=>{
  const obj={schema:'clipaudit.review.v1',manifest_sha256:data.signature,labels:decisions}
  const link=document.createElement('a')
  link.download='clipaudit-reviews.json'
  link.href=URL.createObjectURL(new Blob([JSON.stringify(obj,null,2)],{type:'application/json'}))
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}
const budget=X.budget*X.folds.length
el('loop').innerHTML=table(['复核顺序','命中错配','视听 F1','语音 F1'],[
  ['随机均值',fmt(T.uniform_found)+' / '+budget,fixed(desk.uniform.macro_f1),fixed(X.aggregate.audio.uniform.macro_f1)],
  ['分歧优先',T.triage_found+' / '+budget,fixed(desk.triage.macro_f1),fixed(X.aggregate.audio.triage.macro_f1)]
])



// Each comparison refers to the same numbered source image.
function drawModel(){
  const s=data.prompt.summary[view.batch]
  many('[data-batch]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.batch===view.batch)))
  el('wordStats').innerHTML=table(['答对数','字幕正确','字幕错误'],[
    ['只看图',s.blind+' / '+s.n,s.blind+' / '+s.n],
    ['字幕加「可能有错」',s.caution_ok+' / '+s.n,s.caution_bad+' / '+s.n],
    ['只加字幕',s.plain_ok+' / '+s.n,s.plain_bad+' / '+s.n]
  ])
  trust()
  wordCase()
}
function trust(){
  const s=data.prompt.summary[view.batch],x=Number(el('trust').value)/100
  el('trustVal').textContent=pct(x,0)
  const v=[s.blind,(1-x)*s.caution_bad+x*s.caution_ok,(1-x)*s.plain_bad+x*s.plain_ok].map(n=>n/s.n)
  el('trustOut').innerHTML='<span>估算答对率</span>'+['只看图','附警示','只加字幕'].map((t,i)=>`<span>${t} <b>${pct(v[i])}</b></span>`).join('')
}
el('trust').oninput=trust
function casesForBatch(){
  const recovered=r=>Number(r.caution_ok!==r.gold&&r.plain_ok===r.gold)
  return data.prompt.rows.filter(r=>r.batch===view.batch).sort((a,b)=>recovered(b)-recovered(a)||a.row-b.row)
}
function wordCase(){
  const opts=casesForBatch(),r=opts[view.word]
  el('wordStep').innerHTML=step('word',view.word,opts.length)
  const pred=x=>x===r.gold?String(x):`<span class="wrong">${x} ×</span>`
  el('wordCase').innerHTML=`<figure><img src="${r.img}" alt="真实标签 ${r.gold}"><figcaption>UCI ${r.row}</figcaption></figure>
    <div><div class="metricLine"><span>标签 <b>${r.gold}</b></span><span>只看图 <b>${pred(r.blind)}</b></span></div>
    ${table(['输入','附警示','无警示'],[
      ['正确字幕 '+r.gold,pred(r.caution_ok),pred(r.plain_ok)],
      ['错误字幕 '+r.wrong_caption,pred(r.caution_bad),pred(r.plain_bad)]
    ])}</div>`
}
const movieSets={
  all:films,
  helped:films.filter(r=>r.mid!==r.gold&&r.ink===r.gold),
  hurt:films.filter(r=>r.mid===r.gold&&r.ink!==r.gold)
}
const movieNames={all:'全部',helped:'换帧改对',hurt:'换帧改错'}
el('movieFilter').innerHTML=Object.entries(movieSets).filter(([,set])=>set.length).map(([key,set])=>
  `<button data-filter="${key}">${movieNames[key]} ${set.length}</button>`).join('')
function drawFilm(){
  const set=movieSets[view.filter],r=set[view.movie],n=data.film.n
  many('[data-filter]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.filter===view.filter)))
  el('filmStep').innerHTML=step('film',view.movie,set.length)
  const guess=v=>`<span class="${v===r.gold?'':'wrong'}">${v}${v===r.gold?'':' ×'}</span>`
  el('videoArea').innerHTML=`<div class="videos layout">
    <figure>
      <video id="film" src="${r.clip}" playsinline preload="metadata" controls poster="${r.thumbs[r.candidates.indexOf(r.selected)]}" aria-label="合成数字短片 ${r.row}"></video>
      <figcaption>UCI ${r.row}　/　原始标签 ${r.gold}</figcaption>
    </figure>
    <div>
      <div class="frameStrip">${r.candidates.map((f,i)=>`<button data-seek="${f}" class="${f===r.selected?'winner':''}" title="帧 ${f}　笔迹得分 ${r.scores[i]}" aria-label="定位到第 ${f} 帧">
      <img src="${r.thumbs[i]}" alt=""><small>${fixed(f/20,2)} s</small></button>`).join('')}</div>
      ${table(['输入帧','本片预测','整组答对'],[
        ['固定中帧 · 224 px',guess(r.mid),data.film.mid+' / '+n],
        ['笔迹最多 · 224 px',guess(r.ink),data.film.ink+' / '+n],
        ['同一帧放大 · 448 px',guess(r.hi),data.resize.ink448+' / '+n]
      ],'抽帧对照')}
      <p class="footnote">合成白板短片　/　单帧推理，音轨未输入模型</p>
    </div></div>`
}
el('protocol').innerHTML=`<p>首批 100 张图，盲测答对 ${data.pilot.overall.blind_ok} 张，加带警示的字幕后答对 ${data.pilot.overall.hinted_ok} 张。每张只测一种字幕，正确和错误各半。</p>
<p>第二批 100 张，每张都测无字幕、正确字幕和错误字幕。打乱顺序并关闭提示缓存后，${data.prompt.matches_prior} / ${data.prompt.replayed_predictions} 次预测与前一轮一致。再去掉「可能有错」重测两种字幕，并用 40 张新图核对。</p>
<p>原始问题　「${esc(data.prompt.base_prompt)}」</p>
<p>短片复用第二批图片，按 H.264 与 AAC 编码。五个候选帧取自时间轴的 10%、30%、50%、70% 和 90%，按中心区深色笔迹选帧。红线标出入选帧。该规则依赖白底深色字。</p>`



// Timed SQL runs, separated from arithmetic capacity estimates.
el('workerCount').textContent='Spark '+spark.spark+'　/　'+spark.master+'　/　合成元数据'
const parts=[
  ['可用 ID',largest.usable_sources],
  ['全部副本缺失',largest.unique_ids-largest.usable_sources],
  ['重复行',largest.repeats]
]
el('bench').innerHTML=`<div class="distribution">
  <div class="legendRow"><h2>${fmt(largest.input_rows)} 行</h2><span>${fixed(largest.elapsed_seconds,2)} s</span></div>
  <div class="ribbon" aria-hidden="true">${parts.map(([,n])=>`<i style="width:${pct(n/largest.input_rows,6)}"></i>`).join('')}</div>
  <div class="ribbonLabels">${parts.map(([t,n])=>`<span>${t} <b>${fmt(n)}</b></span>`).join('')}</div></div>
  <div class="runs">${table(['输入行数','重复行','缺失行','可用 ID','耗时 / s','行 / s'],
    spark.runs.map(r=>[r.input_rows,r.repeats,r.missing_rows,r.usable_sources,r.elapsed_seconds,r.rows_per_s].map(fmt)))}</div>
  <div class="metricLine"><span>内容 ID　<b>${fmt(largest.unique_ids)}</b></span><span>JVM 工作集峰值　<b>${fixed(largest.peak_jvm_rss_mib/1024,2)} GiB</b></span></div>`
function smallRuns(){
  const magnitude=n=>n%1e8===0?fmt(n/1e8)+' 亿':n%1e4===0?fmt(n/1e4)+' 万':fmt(n)
  const rows=[['重复行','repeats'],['缺失行','missing_rows'],['可用 ID','usable_sources'],['耗时 / s','elapsed_seconds'],['行 / s','rows_per_s']]
  return table(['输入行数',...spark.runs.map(r=>magnitude(r.input_rows))],rows.map(([label,key])=>[label,...spark.runs.map(r=>fmt(r[key]))]))
}
document.querySelector('.runs').insertAdjacentHTML('beforeend','<div class="narrowtable">'+smallRuns()+'</div>')
function sizing(){
  const a=['pb','mb','bytes','mib'].map(el)
  if(a.some(i=>!i.checkValidity()||!i.value||Number(i.value)<=0)){
    el('plan').textContent='请输入范围内的正数'
    return
  }
  const [p,m,b,z]=a.map(i=>Number(i.value))
  const n=Math.ceil(p*1e15/(m*1e6)),bytes=n*b
  const gb=bytes/1e9
  const size=gb<.01?fmt(bytes)+' B':fmt(gb)+' GB'
  el('plan').innerHTML=`<span>媒体 <b>${fmt(n)} 条</b></span><span>索引 <b>${size}</b></span><span>至少 <b>${fmt(Math.ceil(bytes/(z*2**20)))} 个分区</b></span>`
}
for(const k of ['pb','mb','bytes','mib'])el(k).oninput=sizing
el('flow').innerHTML=`<p>Spark Range 生成整数键，十行里有一行重复。同一 ID 只要有一条记录完整就保留，随后按标签汇总。</p>
  <p>预热 10 万行，每档测一次，从构造 SQL 计到收回结果。未计入 JVM 启动、媒体解码和跨机读写。JVM 工作集每 200 ms 采样。</p>
  <p>${largest.source_partitions} 个源分区，${spark.shuffle_partitions} 个 Shuffle 分区，关闭 AQE。最大档执行计划含 ${largest.shuffle_exchanges} 次 Exchange。</p>
  <p>容量按十进制 PB、MB 和二进制 MiB 换算。未计入副本、向量或文件开销。多机处理还要单独测倾斜分区、远程读取和解码。</p>`
const count=k=>X.folds.reduce((n,f)=>n+f.duplicates[k],0)
const entry=(title,body)=>`<article class="layout"><h2>${title}</h2><div>${body}</div></article>`
el('methods').innerHTML=[
  entry('来源',`<p><a target="_blank" rel="noreferrer" href="https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits">UCI Optdigits</a>　E. Alpaydin、C. Kaynak。5,620 张手写数字，训练和测试集来自不同书写者。<a target="_blank" rel="noreferrer" href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></p>
  <p><a target="_blank" rel="noreferrer" href="https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1">Free Spoken Digit Dataset</a>　Jakobovski 等。6 位说话者的 3,000 份英语数字录音。<a target="_blank" rel="noreferrer" href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a></p>
  <p>图音按数字配对，字幕和短片由程序合成。图像缩放，音轨截取、补齐后重新编码。改编媒体沿用 CC BY-SA 4.0。</p>`),
  entry('划分',`<p>每折留出两位说话者，每类测试 50 组。三折共 ${fmt(T.eval)} 组互不重复的图音样本。训练集各折之间有重叠。</p>
  <p>每折另取 320 条可信样本作参考，分类器输入为 64 维像素与 104 维语音 MFCC 特征。缺失、长尾、错字幕和重复只在训练侧构造。</p>`),
  entry('去重与错配',`<p>SHA-256 找完全重复，32 位 DCT 指纹分四段召回候选。图像、语音余弦相似度分别达到 0.985 和 0.995 时合并。共比较 ${fmt(count('pairs'))} 对，找回 ${T.dedup.tp} / ${T.dedup.actual} 对，误合并 ${T.dedup.pred-T.dedup.tp} 对。</p>
  <p>两路预测同指另一个数字，且画面概率 ≥ 0.55、语音概率 ≥ 0.40 时隔离。查准率 ${pct(T.precision)}，召回率 ${pct(T.recall)}。原始标签只用于评估与模拟纠错。</p>
  <p>复核台展示 ${cases.length} 条挑选出的样本。只改 F1-0021 这一条，第一折的 Macro-F1 从 0.8494 降到 0.8457。该对照在去重后的样本上加权重训，和首页的先隔离再加权分开计分。</p>`),
  entry('分类与检索',`<p>分类器固定为逻辑回归，C = 0.18。每类等权计算 Macro-F1。长尾类固定为 7、8、9。加权时，训练样本权重正比于类频数的负二分之一次方。</p>
  <p>用两路参考模型的十类概率向量做图搜音，排除原配录音。每次从 499 条里找 49 条同类，Hit@1 为 ${pct(T.hit1)}。在同一组有监督特征上做 K-Means，10 簇的平均 NMI 为 ${fixed(T.nmi)}。</p>`),
  entry('复现',`<p>Python 3.12。首次运行下载并校验两份公开数据。Spark 与 Qwen3-VL 的独立复现步骤见源码包 docs/reproduce.md。</p>
  <pre>python -m pip install -r requirements.txt
python -m clipaudit.unpack
python -m clipaudit.experiment --out local/replay
python -m pytest -q
python -m clipaudit.dashboard --render-dir media --out local/report.html</pre>
  <p>样本、预测和音视频均内嵌。复核记录保存在当前浏览器，导出的 JSON 包含清单摘要、样本编号与所选标签。</p>`)
].join('')



function nextSample(j){
  pause()
  view.sample=j
  preview()
}
function nextReview(dir){
  const a=cases.filter(included)
  if(!a.length)return
  pause()
  view.focus=cases.indexOf(a[cycle(a.indexOf(cases[view.focus]),dir,a.length)])
  drawQueue()
}
document.addEventListener('click',event=>{
  const b=event.target.closest('button')
  if(!b||b.disabled)return
  const d=b.dataset
  if(d.task){view.task=d.task;drawArms()}
  if(d.case)nextSample(cycle(view.sample,d.case,cases.length))
  if('proof' in d)nextSample(Number(d.proof))
  if('openCase' in d){
    view.focus=view.sample;view.queue='all';el('reviewFilter').value='all'
    location.hash='review'
  }
  if('pick' in d){pause();view.focus=Number(d.pick);drawQueue()}
  if(d.review)nextReview(d.review)
  if(d.batch){view.batch=d.batch;view.word=0;drawModel()}
  if(d.word){view.word=cycle(view.word,d.word,casesForBatch().length);wordCase()}
  if(d.filter){pause();view.filter=d.filter;view.movie=0;drawFilm()}
  if(d.film){pause();view.movie=cycle(view.movie,d.film,movieSets[view.filter].length);drawFilm()}
  if('seek' in d){
    const v=el('film')
    v.pause();v.currentTime=(Number(d.seek)+.2)/20
    many('[data-seek]').forEach(n=>n.setAttribute('aria-pressed',String(n===b)))
  }
  if(event.detail===0&&!b.isConnected){
    const attr=['case','review','word','film','pick'].find(key=>key in d)
    if(attr)document.querySelector('[data-'+attr+'="'+d[attr]+'"]')?.focus({preventScroll:true})
  }
})
document.addEventListener('keydown',event=>{
  if(event.altKey||event.metaKey||event.ctrlKey||event.defaultPrevented||event.target.closest('input,select,textarea,button,summary,video,a,[role=slider]'))return
  if(!['overview','review'].includes(page()))return
  const dir=event.key==='ArrowLeft'?-1:event.key==='ArrowRight'?1:0
  if(dir){
    event.preventDefault()
    if(page()==='overview')nextSample(cycle(view.sample,dir,cases.length))
    else nextReview(dir)
  }else if(event.code==='Space'&&!event.repeat){
    const p=document.querySelector('main section:not([hidden]) .play')
    if(p&&p.getBoundingClientRect().bottom>0){event.preventDefault();p.click()}
  }
})
window.addEventListener('hashchange',route)
window.addEventListener('pagehide',pause)
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()})
drawArms()
balance()
sizing()
route()

