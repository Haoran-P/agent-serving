const workerSeries = new Set(['worker_request_width','worker_tokens','worker_prompt_positions','worker_output_positions']);
const rateSeries = new Set(['arrivals','completions','logical_input','worker_prompt','generated','prefix_hit_pct']);
const taskColumns = [
  ['benchmark','Benchmark'],['task_id','任务'],['status','状态'],['score','得分'],['llm_calls','模型调用'],
  ['input_tokens','输入 token'],['output_tokens','输出 token'],['tool_calls','工具调用'],
  ['tool_wait_s','工具阻塞 s'],['tool_wait_ratio','阻塞占比'],['agent_s','净作答 s'],['e2e_s','端到端 s']
];
function displayReading(value) {
  if (value === null || value === undefined) return '—';
  return typeof value === 'number' ? Number(value.toFixed(3)).toLocaleString('zh-CN',{maximumFractionDigits:3}) : String(value);
}
function setupService(raw) {
  const meta = raw.metadata || {};
  model.worker = meta.worker_batches;
  model.windowNs = meta.window_ns;
  const summaries = meta.task_summaries || [];
  $('task-summary').hidden = !summaries.length;
  const columns = summaries.some(t=>t.planned_s != null)
    ? [...taskColumns, ['planned_s','计划投放 s'], ['submitted_s','实际投放 s'], ['dispatch_lag_ms','投放偏差 ms']]
    : taskColumns;
  $('task-summary-columns').replaceChildren(...columns.map(([,label])=>mk('th',label)));
  const body=$('task-summary-rows');
  body.replaceChildren();
  for (const task of summaries) {
    const row=mk('tr');
    for (const [key] of columns) {
      const value=task[key];
      row.append(mk('td',key==='tool_wait_ratio' && value!=null ? (value*100).toFixed(2)+'%' : displayReading(value)));
    }
    body.append(row);
  }
  const steps=model.worker && model.worker.steps;
  $('batch-controls').hidden = !steps || !steps.length;
  if ($('batch-controls').hidden) return;
  let widest=0, broadest=0, peakWidth=0, peakFamilies=0;
  for (const [i,row] of steps.entries()) {
    const num=(row.length-3)/3;
    const families=batchFamilies(row).size;
    if (num>peakWidth) {peakWidth=num;widest=i;}
    if (families>peakFamilies) {peakFamilies=families;broadest=i;}
  }
  model.peakWidth=widest;model.peakFamilies=broadest;model.currentStep=0;
  $('batch-width').textContent='定位最宽同批（'+peakWidth+' 请求）';
  $('batch-families').textContent='定位最多类型同批（'+peakFamilies+' 类）';
  const input=$('batch-step');
  input.min=steps[0][0];input.max=steps[steps.length-1][0];input.value=steps[0][0];
  $('batch-readout').textContent=steps.length.toLocaleString()+' 个非空调度步';
}
function batchFamilies(row) {
  const families=new Set();
  for (let i=3;i<row.length;i+=3) families.add(model.worker.requests[row[i]][3]);
  return families;
}
function batchLines(row) {
  const members=[];
  let p=0,d=0;
  for (let j=3;j<row.length;j+=3) {
    const [label,turn,id]=model.worker.requests[row[j]];
    p+=row[j+1];d+=row[j+2];
    members.push(label+' · 请求 '+turn+'  |  prompt '+row[j+1]+' / 输出位置 '+row[j+2]+'  |  '+id);
  }
  return ['Worker step '+row[0]+' · '+members.length+' 请求 · '+batchFamilies(row).size+' 类 benchmark',
    '主机调用  '+time(row[1],true)+' → '+time(row[2],true),
    '调度 '+(p+d)+' tokens  |  prompt '+p+' / 输出位置 '+d,...members];
}
function selectStep(index,center) {
  if (!model.worker || !model.worker.steps.length) return;
  const idx=clamp(index,0,model.worker.steps.length-1), row=model.worker.steps[idx];
  model.currentStep=idx;$('batch-step').value=row[0];
  const lines=batchLines(row);
  $('batch-readout').textContent=lines[0]+' · '+time(row[2]);
  $('selection-title').textContent=lines[0];$('selection').replaceChildren(...lines.slice(1).map(s=>mk('p',s)));
  selected=null;$('focus').disabled=true;
  if (center) {
    const span=Math.min(model.extent,Math.max((row[2]-row[1])*8,250000000));
    setView((row[2]+row[1]-span)/2,span);
  }
}
function lookupStep() {
  if (!model.worker) return;
  const n=Number($('batch-step').value),steps=model.worker.steps;
  if (!Number.isSafeInteger(n)) return;
  const i=lowerBound(steps,r=>r[0]>=n);
  if (i<steps.length && steps[i][0]===n) selectStep(i,true);
  else $('batch-readout').textContent='未观测到这个调度步';
}
$('batch-go').onclick=lookupStep;
$('batch-step').addEventListener('keydown',e=>{if(e.key==='Enter') lookupStep();});
$('batch-prev').onclick=()=>selectStep(model.currentStep-1,true);
$('batch-next').onclick=()=>selectStep(model.currentStep+1,true);
$('batch-width').onclick=()=>selectStep(model.peakWidth,true);
$('batch-families').onclick=()=>selectStep(model.peakFamilies,true);
function requestFields(e) {
  const m=e.metadata || {}, lines=[];
  if ((e.category==='planned' || e.category==='submitted') && m.planned_s!=null && m.submitted_s!=null) {
    lines.push('计划投放  '+m.planned_s.toFixed(6)+' s', '实际投放  '+m.submitted_s.toFixed(6)+' s',
      '投放偏差  '+displayReading(m.dispatch_lag_ms)+' ms');
  }
  if (e.category==='turn') {
    lines.push('输入 '+displayReading(m.input_tokens)+' / 输出 '+displayReading(m.output_tokens)+' tokens',
      '服务端首次排队 '+displayReading(m.queue_time_ms)+' ms · 首 token '+displayReading(m.ttft_ms)+' ms');
    if (m.client_ttft_ms!=null) lines.push('客户端首 token '+displayReading(m.client_ttft_ms)+' ms');
    if (m.client_boundary) lines.push('请求边界  '+m.client_boundary);
  }
  if (m.scheduled_tokens!=null) lines.push(m.scheduled_tokens+' tokens · step '+m.first_step+'–'+m.last_step);
  return lines;
}
