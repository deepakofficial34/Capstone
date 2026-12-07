const $ = (selector) => document.querySelector(selector);
const form = $('#predict-form');
let project = null;
let lastPrediction = null;
const names = ['Logistic Regression','K-Nearest Neighbours','Decision Tree','Random Forest','XGBoost'];
const safe = (value, digits=3) => Number(value).toFixed(digits);
const staticRuntime = location.protocol === 'file:' || !['localhost','127.0.0.1','::1'].includes(location.hostname);

// A fresh load should open at the beginning, even if the previous session
// ended on an in-page section such as #about. Internal links still work.
history.scrollRestoration = 'manual';
window.addEventListener('pageshow', event => {
  const navigation = performance.getEntriesByType('navigation')[0];
  if (event.persisted || navigation?.type === 'back_forward') return;
  if (location.hash) history.replaceState(null, document.title, `${location.pathname}${location.search}`);
  // Safari can apply its previous scroll position after parsing the page.
  // Reset after the first paint so a fresh open or reload always begins at top.
  requestAnimationFrame(() => requestAnimationFrame(() => {
    document.documentElement.style.scrollBehavior = 'auto';
    window.scrollTo(0, 0);
    requestAnimationFrame(() => document.documentElement.style.removeProperty('scroll-behavior'));
  }));
}, {once: true});

// The decorative heart is a self-contained vector illustration. Pointer drag
// and the visible controls rotate it without loading an external 3D library.
const heartStage = $('#heart-stage');
if (heartStage) {
  let heartX = 0, heartY = 0, drag = null;
  const setHeart = () => {
    heartStage.style.setProperty('--heart-x', `${heartX}deg`);
    heartStage.style.setProperty('--heart-y', `${heartY}deg`);
  };
  heartStage.addEventListener('pointerdown', event => {
    if (event.target.closest('button')) return;
    drag = {x:event.clientX, y:event.clientY};
    heartStage.classList.add('is-dragging');
    heartStage.setPointerCapture(event.pointerId);
  });
  heartStage.addEventListener('pointermove', event => {
    if (!drag) return;
    heartY = Math.max(-24, Math.min(24, heartY + (event.clientX - drag.x) * .34));
    heartX = Math.max(-12, Math.min(12, heartX - (event.clientY - drag.y) * .22));
    drag = {x:event.clientX, y:event.clientY};
    setHeart();
  });
  const releaseHeart = () => { drag = null; heartStage.classList.remove('is-dragging'); };
  heartStage.addEventListener('pointerup', releaseHeart);
  heartStage.addEventListener('pointercancel', releaseHeart);
  heartStage.querySelectorAll('[data-heart-rotate]').forEach(button => button.addEventListener('click', () => {
    heartY = Math.max(-24, Math.min(24, heartY + Number(button.dataset.heartRotate) * 16));
    setHeart();
  }));
  heartStage.addEventListener('keydown', event => {
    if (!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(event.key)) return;
    event.preventDefault();
    if (event.key === 'ArrowLeft') heartY -= 8;
    if (event.key === 'ArrowRight') heartY += 8;
    if (event.key === 'ArrowUp') heartX -= 5;
    if (event.key === 'ArrowDown') heartX += 5;
    heartX = Math.max(-12, Math.min(12, heartX));
    heartY = Math.max(-24, Math.min(24, heartY));
    setHeart();
  });
}

// Animate on entry and re-arm only after the chart has left the viewport.
const chartObserver = 'IntersectionObserver' in window ? new IntersectionObserver(entries => {
  for (const entry of entries) {
    if (!entry.isIntersecting) entry.target.classList.remove('chart-playing');
    else if (entry.intersectionRatio >= 0.12) entry.target.classList.add('chart-playing');
  }
}, {threshold: [0, 0.12]}) : null;

function watchChart(chart) {
  chartObserver?.unobserve(chart);
  chart.classList.remove('chart-playing');
  chartObserver?.observe(chart);
}

function renderStudyCharts() {
  function replacePlot(file, markup) {
    const image = document.querySelector(`img[src="assets/${file}.png"]`);
    if (!image) return;
    const group = document.createElement('div');
    group.className = 'chart-panels';
    group.innerHTML = markup;
    image.replaceWith(group);
    group.querySelectorAll('.study-chart').forEach(watchChart);
  }

  function rows(title, items, maximum, format) {
    const bars = items.map(([name, value], index) => `
      <div class="study-row"><span>${name}</span><div class="study-track">
      <i style="width:${100 * value / maximum}%;--bar-index:${index}"></i></div>
      <b>${format(value)}</b></div>`).join('');
    return `<section class="study-chart"><h4>${title}</h4>${bars}</section>`;
  }

  const scores = project.evaluation.test;
  const panels = [['Test accuracy', 'accuracy'], ['Test F1-score', 'f1']].map(([title, key]) =>
    rows(title, names.map(name => [name, (scores[name].test || scores[name])[key]]),
         1, value => value.toFixed(3)));
  replacePlot('model_comparison', panels.join(''));

  const d = project.dataset;
  replacePlot('class_distribution', rows('Study records', [
    ['Heart disease recorded', d.disease_count],
    ['No heart disease recorded', d.rows - d.disease_count]
  ], d.rows, value => value.toLocaleString('en-US')));

  const confusionCards = names.map(name => {
    const result = scores[name];
    const matrix = result.test_confusion_matrix;
    const metrics = result.test || result;
    const [tn, fp] = matrix[0];
    const [fn, tp] = matrix[1];
    const cell = (count, type, label) => `<td class="cm-cell ${type}"><strong>${Number(count).toLocaleString('en-US')}</strong><span>${label}</span></td>`;
    return `<article class="confusion-card"><header><h3>${name}</h3><div class="cm-scores"><span><b>${(metrics.accuracy*100).toFixed(1)}%</b> accuracy</span><span><b>${metrics.roc_auc.toFixed(3)}</b> ROC-AUC</span></div></header>
      <table class="cm-table" aria-label="${name} confusion matrix on the independent test set"><thead><tr><th scope="col">Actual ↓<br>Predicted →</th><th scope="col">No disease<br>recorded</th><th scope="col">Disease<br>recorded</th></tr></thead>
      <tbody><tr><th scope="row">No disease<br>recorded</th>${cell(tn,'cm-correct','Correct no')}${cell(fp,'cm-error','False alarm')}</tr><tr><th scope="row">Disease<br>recorded</th>${cell(fn,'cm-error','Missed record')}${cell(tp,'cm-correct','Correct yes')}</tr></tbody></table></article>`;
  }).join('');
  $('#confusion-matrices').innerHTML = confusionCards;
}

async function loadProject(){
  // Public hosting is static-only: summaries and the exported best model are
  // bundled with the page, so no API call or patient-data upload is required.
  if(staticRuntime && window.CAPSTONE_DATA){
    project=window.CAPSTONE_DATA;
    renderMetrics(); renderDataset(); renderGlobalShap();
    return;
  }
  const response = await fetch('/api/summary', {cache:'no-store'});
  if(!response.ok) throw new Error('Model results are not ready. Run the training script first.');
  project = await response.json();
  renderMetrics(); renderDataset(); renderGlobalShap();
}
function renderMetrics(){
  const ev = project.evaluation, body = $('#metrics-body');
  $('#selected-model-name').textContent = ev.selected_model;
  $('#selected-model-auc').textContent = safe(ev.validation[ev.selected_model].roc_auc);
  body.innerHTML = names.map(name=>{
    const v=ev.validation[name], raw=ev.test[name], t=raw.test||raw, selected=name===ev.selected_model;
    return `<tr class="${selected?'selected-row':''}"><td>${name}${selected?' · selected':''}</td><td>${safe(v.roc_auc)}</td><td>${safe(t.accuracy)}</td><td>${safe(t.precision)}</td><td>${safe(t.recall)}</td><td>${safe(t.f1)}</td><td>${safe(t.roc_auc)}</td></tr>`;
  }).join('');
  $('#model-chip').textContent = ev.selected_model.toUpperCase();
}
function renderEDA(eda){
  if(!eda) return;
  const fmt=(value,digits=1)=>Number(value).toLocaleString('en-US',{minimumFractionDigits:digits,maximumFractionDigits:digits});
  const integer=value=>Number(value).toLocaleString('en-US');
  const quality=[
    ['SOURCE RECORDS',eda.raw_rows,'Original dataset'],
    ['RECORDS ANALYSED',eda.rows,'After validity checks'],
    ['MODEL INPUT FEATURES',11,'Health and lifestyle fields'],
    ['MISSING VALUES',eda.missing_values,'In source dataset'],
    ['EXACT DUPLICATES',eda.exact_duplicate_rows,'Removed before modelling'],
    ['RECORDS EXCLUDED',eda.removed_by_validity_rules,'Documented validity rules']
  ];
  $('#eda-quality').innerHTML=quality.map(([label,value,sub])=>`<article class="stat-card"><span class="section-index">${label}</span><strong>${integer(value)}</strong><span>${sub}</span></article>`).join('');

  const target=[['No heart disease recorded',eda.target.no_disease],['Heart disease recorded',eda.target.disease_recorded]];
  $('#eda-target').innerHTML=target.map(([name,count],i)=>`<div class="eda-target-row"><div class="eda-target-copy"><strong>${name}</strong><span>${integer(count)} records</span></div><div class="eda-target-detail"><b>${fmt(100*count/eda.rows,1)}%</b><span>of cleaned records</span></div><div class="eda-target-track"><i class="${i?'clay':''}" style="width:${100*count/eda.rows}%;--bar-index:${i}"></i></div></div>`).join('');
  watchChart($('#eda-target'));

  const metricRows=Object.entries(eda.numeric_stats).map(([name,s])=>`<tr><th>${name}</th><td>${integer(s.count)}</td><td>${fmt(s.mean)}</td><td>${fmt(s.std)}</td><td>${fmt(s.median)}</td><td>${fmt(s.q1)} – ${fmt(s.q3)}</td><td>${fmt(s.min)} – ${fmt(s.max)}</td></tr>`).join('');
  $('#eda-numeric-summary').innerHTML=`<table class="eda-table"><thead><tr><th>Feature</th><th>Count</th><th>Mean</th><th>Std. dev.</th><th>Median</th><th>Q1 – Q3</th><th>Min – max</th></tr></thead><tbody>${metricRows}</tbody></table>`;

  const histograms=Object.entries(eda.histograms);
  $('#eda-histograms').innerHTML=histograms.map(([name,chart])=>{
    const maximum=Math.max(...chart.bins.map(bin=>bin.count));
    const bars=chart.bins.map((bin,index)=>{
      const share=100*bin.count/eda.rows;
      const label=`${name}: ${fmt(bin.start,0)} to under ${fmt(bin.end,0)} ${chart.unit}; ${integer(bin.count)} records (${fmt(share,1)}%)`;
      return `<button class="hist-bar" type="button" aria-label="${label}" data-start="${fmt(bin.start,0)}" data-end="${fmt(bin.end,0)}" data-count="${bin.count}" data-share="${fmt(share,1)}" style="height:${100*bin.count/maximum}%;--bar-index:${index}"><span class="sr-only">${label}</span></button>`;
    }).join('');
    const min=chart.bins[0].start,max=chart.bins[chart.bins.length-1].end;
    return `<section class="study-chart histogram-chart"><h4>${name} <small>(${chart.unit})</small></h4><small>Peak: ${integer(maximum)} records in one bin</small><div class="hist-frame" data-title="${name}" data-unit="${chart.unit}"><div class="hist-tooltip" role="status" aria-live="polite"></div><div class="hist-bars" aria-label="${name} distribution; focus, hover, or tap a bar for its range and record count">${bars}</div></div><div class="hist-scale"><span>${fmt(min,0)} ${chart.unit}</span><span>${fmt(max,0)} ${chart.unit}</span></div></section>`;
  }).join('');
  attachHistogramTooltips($('#eda-histograms'));
  $('#eda-histograms').querySelectorAll('.study-chart').forEach(watchChart);

  const outcomeRows=Object.entries(eda.numeric_by_outcome).map(([name,row])=>`<tr><th>${name}</th><td>${fmt(row.no_disease_mean)} ${row.unit}</td><td>${fmt(row.disease_recorded_mean)} ${row.unit}</td><td>${fmt(row.no_disease_median)} / ${fmt(row.disease_recorded_median)} ${row.unit}</td></tr>`).join('');
  $('#eda-outcome-comparison').innerHTML=`<table class="eda-table"><thead><tr><th>Feature</th><th>Mean · no disease recorded</th><th>Mean · disease recorded</th><th>Median · no / disease</th></tr></thead><tbody>${outcomeRows}</tbody></table>`;
  $('#eda-age-groups').innerHTML=`<h4 class="eda-subheading">Heart disease recorded by age group</h4><div class="eda-rate-list">${eda.age_groups.map((group,index)=>`<div class="eda-rate-row"><span>${group.label} years</span><div class="eda-rate-track"><i style="width:${group.disease_recorded_pct}%;--bar-index:${index}"></i></div><b>${fmt(group.disease_recorded_pct,1)}%</b><small>${integer(group.count)} records</small></div>`).join('')}</div>`;
  watchChart($('#eda-age-groups'));

  $('#eda-categories').innerHTML=Object.entries(eda.categorical).map(([name,groups])=>{
    const rows=groups.map((group,index)=>`<div class="eda-category-row"><span class="eda-category-name">${group.label}</span><div class="eda-category-track"><i style="width:${group.share_pct}%;--bar-index:${index}"></i></div><b>${integer(group.count)} <small>(${fmt(group.share_pct,1)}%)</small></b><span class="eda-rate-pill">${fmt(group.disease_recorded_pct,1)}% recorded</span></div>`).join('');
    return `<section class="eda-category-card"><h4>${name}</h4>${rows}</section>`;
  }).join('');
  $('#eda-categories').querySelectorAll('.eda-category-card').forEach(watchChart);
}

function attachHistogramTooltips(root){
  root.querySelectorAll('.hist-frame').forEach(frame=>{
    const tip=frame.querySelector('.hist-tooltip');
    const hide=()=>{frame.classList.remove('has-tooltip','is-pinned');tip.textContent='';};
    const show=(bar,pin=false)=>{
      const {start,end,count,share}=bar.dataset;
      tip.innerHTML=`<strong>${frame.dataset.title}</strong><span><b>X</b> ${start} to &lt;${end} ${frame.dataset.unit}</span><span><b>Y</b> ${integerFormat(count)} records · ${share}%</span>`;
      const box=frame.getBoundingClientRect(),barBox=bar.getBoundingClientRect();
      const x=barBox.left+barBox.width/2-box.left;
      tip.style.left=`${Math.max(112,Math.min(box.width-112,x))}px`;
      tip.style.top=`${Math.max(5,barBox.top-box.top-77)}px`;
      frame.classList.add('has-tooltip');frame.classList.toggle('is-pinned',pin);
    };
    frame.querySelectorAll('.hist-bar').forEach(bar=>{
      bar.addEventListener('pointerenter',()=>{if(!frame.classList.contains('is-pinned'))show(bar);});
      bar.addEventListener('focus',()=>show(bar));
      bar.addEventListener('blur',()=>{if(!frame.classList.contains('is-pinned'))hide();});
      bar.addEventListener('click',()=>{
        if(frame.classList.contains('is-pinned')&&tip.textContent.includes(`${bar.dataset.start} to <${bar.dataset.end}`))hide();
        else show(bar,true);
      });
      bar.addEventListener('keydown',event=>{if(event.key==='Escape')hide();});
    });
    frame.addEventListener('pointerleave',()=>{if(!frame.classList.contains('is-pinned')&&!frame.contains(document.activeElement))hide();});
  });
}
const integerFormat=value=>Number(value).toLocaleString('en-US');

function renderDataset(){
  const d=project.dataset;
  renderEDA(window.CAPSTONE_EDA || project.eda);
}
function renderGlobalShap(){
  const data=Object.entries(project.global_shap).sort((a,b)=>b[1]-a[1]);
  const max=Math.max(...data.map(d=>d[1]),1e-8);
  const chart=$('#global-shap');
  chart.innerHTML=data.map(([name,value],index)=>`<div class="global-row"><span>${name}</span><div class="global-track"><i style="width:${Math.max(1,100*value/max)}%;--bar-index:${index}"></i></div><b>${(value*100).toFixed(2)} pp</b></div>`).join('');
  watchChart(chart);
  renderStudyCharts();
}
function inputPayload(){
  const data=Object.fromEntries(new FormData(form).entries());
  for(const key of Object.keys(data)) data[key]=Number(data[key]);
  return data;
}
function renderPrediction(data){
  lastPrediction = data;
  const resultContent=$('#result-content');
  $('#empty-result').hidden=true; resultContent.hidden=false;
  resultContent.classList.remove('result-arrive');
  const probability=data.probability, present=data.prediction===1;
  const resultPanel=resultContent.closest('.result-panel');
  document.body.classList.toggle('disease-predicted',present);
  resultPanel.classList.toggle('positive-result',present);
  resultPanel.classList.toggle('healthy-result',!present);
  $('#result-label').textContent='MODEL ESTIMATE';
  $('#result-title').textContent=present?'Heart disease predicted':'No heart disease predicted';
  $('#result-subtitle').textContent='Estimated chance that a similar profile appears among study records marked as having heart disease. The yes/no prediction uses a 50% threshold. This is not a diagnosis.';
  const percent=Math.max(0,Math.min(100,probability*100));
  $('#probability-value').textContent=`${percent.toFixed(1)}%`;
  $('#probability-gauge').setAttribute('aria-label',`Estimated chance that a similar profile appears among study records marked as having heart disease: ${(probability*100).toFixed(1)} percent`);
  const gaugeProgress=$('#gauge-progress');
  gaugeProgress.style.stroke=present?'#b86d4f':'#607c74';
  gaugeProgress.style.strokeDashoffset=String(2*Math.PI*44*(1-probability));
  $('#probability-fill').style.width=`${percent}%`;
  const contributions=data.contributions;
  const top=contributions[0];
  $('#top-factor').innerHTML=`<strong>Strongest influence:</strong> ${top.label} ${top.value>=0?'raised':'lowered'} this estimate by ${Math.abs(top.value*100).toFixed(2)} percentage points.`;
  const up=contributions.filter(c=>c.value>0).map(c=>c.label).join(', ')||'None';
  const down=contributions.filter(c=>c.value<0).map(c=>c.label).join(', ')||'None';
  $('#directional-factors').innerHTML=`<span><i class="key-up"></i><b>Raised the estimate:</b> ${up}</span><span><i class="key-down"></i><b>Lowered the estimate:</b> ${down}</span>`;
  const max=Math.max(...contributions.map(x=>Math.abs(x.value)),.000001);
  $('#shap-chart').innerHTML=contributions.map((c,index)=>{
    const width=Math.abs(c.value)/max*48;
    const direction=c.value>=0?'positive':'negative';
    return `<div class="shap-row"><span class="shap-label" title="${c.label}">${c.label}</span><div class="shap-bar-track"><i class="shap-bar ${direction}" style="width:${width.toFixed(2)}%;animation-delay:${index*70}ms"></i></div><span class="shap-value">${c.value>0?'+':''}${(c.value*100).toFixed(2)}</span></div>`;
  }).join('');
  watchChart($('#shap-chart'));
  watchChart($('.prob-track'));
  void resultContent.offsetWidth;
  resultContent.classList.add('result-arrive');
}
function staticPredict(profile){
  const model=window.CAPSTONE_MODEL, n=model.features.length, total=1<<n;
  const predict=(row)=>{
    let margin=model.base_margin;
    for(const tree of model.trees){
      let node=tree[0];
      while(node.leaf===undefined){
        const value=row[node.f];
        node=tree[value<node.s?node.y:node.n];
      }
      margin+=node.leaf;
    }
    return 1/(1+Math.exp(-margin));
  };
  const values=new Float64Array(total), factorial=[1];
  for(let i=1;i<=n;i++)factorial[i]=factorial[i-1]*i;
  for(let mask=0;mask<total;mask++){
    let mean=0;
    for(const bg of model.background){
      const row=profile.map((value,i)=>(mask&(1<<i))?value:bg[i]);
      mean+=predict(row);
    }
    values[mask]=mean/model.background.length;
  }
  const phi=new Array(n).fill(0), denom=factorial[n];
  for(let i=0;i<n;i++){
    const bit=1<<i;
    for(let mask=0;mask<total;mask++)if(!(mask&bit)){
      let size=0;for(let b=mask;b;b&=b-1)size++;
      const weight=factorial[size]*factorial[n-size-1]/denom;
      phi[i]+=weight*(values[mask|bit]-values[mask]);
    }
  }
  const probability=predict(profile);
  return {prediction:probability>=.5?1:0,probability,baseline_probability:values[0],
    contributions:model.features.map((feature,i)=>({feature,label:['Age','Gender','Height','Weight','Systolic BP','Diastolic BP','Cholesterol','Glucose','Smoking','Alcohol','Physical activity'][i],value:phi[i]})).sort((a,b)=>Math.abs(b.value)-Math.abs(a.value)),
    additivity_error:Math.abs(values[0]+phi.reduce((a,b)=>a+b,0)-probability)};
}
form.addEventListener('submit',async(event)=>{
  event.preventDefault();
  const error=$('#form-error'); error.hidden=true;
  const payload=inputPayload();
  if(payload.ap_hi<=payload.ap_lo){error.textContent='Systolic pressure must be greater than diastolic pressure.';error.hidden=false;return;}
  const button=form.querySelector('button[type="submit"]');
  button.disabled=true;button.querySelector('span:first-child').textContent='Calculating explanation…';
  try{
    if(staticRuntime && window.CAPSTONE_MODEL){
      // Static and file previews use the exported selected model and exact
      // 2^11-coalition interventional SHAP calculation in this browser.
      const result=staticPredict(Object.keys(payload).map(key=>payload[key]));
      renderPrediction(result);
      return;
    }
    const response=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload),cache:'no-store'});
    const result=await response.json();
    if(!response.ok) throw new Error(result.error||'Prediction failed.');
    renderPrediction(result);
  }catch(err){error.textContent=err.message;error.hidden=false;}
  finally{button.disabled=false;button.querySelector('span:first-child').textContent='Estimate probability';}
});

function offlineAdvice(signals){
  const guidance = {
    'Systolic BP': 'If blood pressure is a concern, keep a dated record of readings and review them with a qualified health professional.',
    'Diastolic BP': 'If blood pressure is a concern, keep a dated record of readings and review them with a qualified health professional.',
    Cholesterol: 'Ask a qualified health professional whether a cholesterol review or follow-up testing is appropriate for you.',
    Glucose: 'Ask a qualified health professional whether a glucose review or follow-up testing is appropriate for you.',
    Smoking: 'If tobacco use applies to you, a health professional can help you explore supportive ways to quit.',
    Alcohol: 'If alcohol use is something you want to change, a health professional can discuss supportive options with you.',
    'Physical activity': 'If it is safe for you, try to build regular movement gradually; ask a health professional what is suitable for your circumstances.',
    Weight: 'For any weight-related goal, focus on sustainable habits and seek individual guidance from a qualified health professional.',
    Age: 'Age is context used by this model, not a behavior to change. This estimate does not determine your health status.',
    Gender: 'Gender is context used by this model, not a behavior to change. This estimate does not determine your health status.',
    Height: 'Height is context used by this model, not a behavior to change. This estimate does not determine your health status.'
  };
  return signals.map((signal, index) => `${index + 1}. ${guidance[signal.feature] || 'For personal heart-health guidance, discuss your concerns with a qualified health professional.'}`).join('\n\n');
}

const adviceNote = $('#advice-note');
adviceNote.addEventListener('input', () => {
  $('#advice-note-count').textContent = `${adviceNote.value.length} / 500`;
});

function renderAdvice(container, text) {
  container.replaceChildren();
  const paragraphs = String(text).trim().split(/\n\s*\n/).filter(Boolean);
  paragraphs.forEach((paragraph, index) => {
    const item = document.createElement('article');
    item.className = 'advice-point';
    const number = document.createElement('span');
    number.className = 'advice-point-number';
    number.textContent = String(index + 1).padStart(2, '0');
    const copy = document.createElement('div');
    copy.className = 'advice-point-copy';
    const clean = paragraph.trim().replace(/^\s*(?:\d+[.)]|[-*])\s*/, '');
    const heading = clean.match(/^(?:\*\*)?([^:\n*]{2,48})(?:\*\*)?:\s*([\s\S]*)$/);
    if (heading) {
      const title = document.createElement('h5');
      title.textContent = heading[1].replace(/\*+/g, '').trim();
      const detail = document.createElement('p');
      detail.textContent = heading[2].replace(/\*+/g, '').trim();
      copy.append(title, detail);
    } else {
      const detail = document.createElement('p');
      detail.textContent = clean.replace(/\*+/g, '').trim();
      copy.append(detail);
    }
    item.append(number, copy);
    container.append(item);
  });
}

$('#advice-button').addEventListener('click', async () => {
  const button = $('#advice-button');
  const status = $('#advice-status');
  const result = $('#advice-result');
  const source = $('#advice-source');
  if (!lastPrediction) {
    status.textContent = 'Complete a profile estimate before requesting heart health guidance.';
    status.hidden = false;
    return;
  }

  const signals = lastPrediction.contributions.slice(0, 3).map(({label, value}) => ({
    feature: label,
    direction: value >= 0 ? 'raised' : 'lowered'
  }));
  const note = adviceNote.value.trim();
  button.disabled = true;
  button.querySelector('span:first-child').textContent = 'Preparing…';
  status.textContent = 'Preparing general guidance based on your note. This may take a few seconds.';
  status.hidden = false;
  result.hidden = true;
  source.hidden = true;
  try {
    const response = await fetch('/api/health-advice', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({signals, note}),
      cache: 'no-store'
    });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.error || 'AI guidance is unavailable right now.');
    renderAdvice(result, body.advice);
    result.hidden = false;
    source.textContent = 'Generated by Google Gemini · General education';
    source.hidden = false;
    status.hidden = true;
  } catch (error) {
    renderAdvice(result, offlineAdvice(signals));
    result.hidden = false;
    source.textContent = 'General suggestions · Gemini is unavailable';
    source.hidden = false;
    status.textContent = 'Gemini could not provide guidance. These general suggestions are based only on the model factors, not your note.';
  } finally {
    button.disabled = false;
    button.querySelector('span:first-child').textContent = 'Get heart health guidance';
  }
});
loadProject().catch(err=>{
  $('#selected-model-name').textContent='Training results unavailable';
  $('#metrics-body').innerHTML=`<tr><td colspan="7">${err.message}</td></tr>`;
  $('#global-shap').innerHTML=`<span class="loading-line">${err.message}</span>`;
});
