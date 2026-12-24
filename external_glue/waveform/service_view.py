"""Install agent tables and measured worker batch inspection in the offline waveform."""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def template():
    base = (HERE / "viewer.html").read_text(encoding="utf-8")
    table = """<details id="task-summary" class="data-notes" open hidden><summary>逐任务指标</summary>
<div class="summary-scroll"><table><thead><tr id="task-summary-columns"></tr></thead><tbody id="task-summary-rows"></tbody></table></div>
<p>工具阻塞占比按阻塞区间的并集除以净作答时间。净作答时间扣除实验同步和评分，端到端耗时从运行器启动子进程到题目结束。破折号表示未观测或无定义。</p></details>"""
    controls = """<div class="toolbar" id="batch-controls" hidden>
<button id="batch-families" type="button">定位最多类型同批</button><button id="batch-width" type="button">定位最宽同批</button>
<label>Worker step <input id="batch-step" type="number" style="width:6em"></label>
<button id="batch-go" type="button">定位</button><button id="batch-prev" type="button" aria-label="上一个调度步">←</button>
<button id="batch-next" type="button" aria-label="下一个调度步">→</button><span class="stats" id="batch-readout"></span></div>"""
    css = """.summary-scroll{overflow:auto;margin-top:.6rem}
#task-summary table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:13px}
#task-summary th,#task-summary td{padding:.4rem .6rem;text-align:right;border-bottom:1px solid var(--edge);font-variant-numeric:tabular-nums}
#task-summary :is(th,td):nth-child(-n+3){text-align:left}#task-summary th{color:var(--muted)}
#task-summary p{font-size:12px}"""
    edits = {
      "</style>": css+"\n</style>",
      '<section class="workspace" aria-label="交互时间线">': table+'\n<section class="workspace" aria-label="交互时间线">',
      '<div class="toolbar">': controls+'\n<div class="toolbar">',
      '<h2>GPU 指标</h2>':'<h2>vLLM、请求与 GPU 指标</h2>',
      'aria-label="GPU 指标曲线"':'aria-label="vLLM、请求与 GPU 指标曲线"',
      'function useData(raw) {':(HERE / "service_view.js").read_text(encoding="utf-8")+'\nfunction useData(raw) {',
      'model=next; selected=null;':'model=next; setupService(raw); selected=null;',
      "if(e.track) lines.push('轨道  '+e.track);":"if(e.track) lines.push('轨道  '+e.track);\n  lines.push(...requestFields(e));",
      'const {m,at,point}=hit, lines=[m.label];':'''const {m,at,point}=hit, lines=[m.label];
  if(point && workerSeries.has(m.id) && model.worker) {
    const rows=model.worker.steps, i=lowerBound(rows,r=>r[2]>=point.at);
    if (i<rows.length && rows[i][2]===point.at) return [m.label+'  '+displayReading(point.value)+' '+m.unit,...batchLines(rows[i])];
  }
  if(point && model.windowNs && rateSeries.has(m.id)) {
    const a=Math.floor(point.at/model.windowNs)*model.windowNs;
    lines.push('统计窗口  '+time(a,true)+' → '+time(Math.min(a+model.windowNs,model.duration),true));
    if(m.id==='prefix_hit_pct' && point.value===null) lines.push('该窗口没有观测到查询 token');
  }''',
      'return {m,at,point:nearestMetricPoint(m,at,width/g.plotWidth)};':'''if (model.windowNs && rateSeries.has(m.id)) {
    const bin=Math.min(Math.floor(at/model.windowNs),m.samples.length-1);
    return {m,at,point:at>=0 && at<=model.duration && bin>=0 ? m.samples[bin] : null};
  }
  return {m,at,point:nearestMetricPoint(m,at,width/g.plotWidth)};''',
      '    let prior=null;const isolated=[];':'''    if (workerSeries.has(m.id) || rateSeries.has(m.id) && model.windowNs) {
      c.fillStyle=m.color;
      for(let k=start;k<end;k++) {
        const p=points[k];
        if(p.value==null) continue;
        if (workerSeries.has(m.id)) c.fillRect(toX(p.at)-1,toY(p.value)-1,2,2);
        else {
          const a=k*model.windowNs,b=Math.min(a+model.windowNs,model.duration);
          c.fillRect(toX(a),toY(p.value)-1,Math.max(1,toX(b)-toX(a)),2);
        }
      }
      c.restore();continue;
    }
    let prior=null;const isolated=[];''',
    }
    for before,after in edits.items():
        if base.count(before)!=1:
            raise ValueError("viewer template anchor changed: "+before[:70])
        base=base.replace(before,after)
    return base
