'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');

async function main() {
  const html=path.resolve(process.argv[2]),json=html.replace(/\.html$/,'.json');
  const raw=JSON.parse(fs.readFileSync(json,'utf8'));
  const browser=await chromium.launch({headless:true, executablePath:process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH,
    args:['--no-sandbox','--disable-gpu','--disable-webgl','--disable-dev-shm-usage']});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:980}});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto(pathToFileURL(html).href);
    const check=async()=>{
      assert.equal(await page.locator('#status').innerText(),'');
      assert.equal(await page.locator('#task-summary-rows tr').count(),raw.tasks.length);
      const steps=raw.metadata.worker_batches.steps, members=raw.metadata.worker_batches.requests;
      const families=r=>new Set(r.slice(3).filter((_,i)=>i%3===0).map(idx=>members[idx][3])).size;
      const count=r=>(r.length-3)/3;
      for (const [button,fn] of [['batch-width',count],['batch-families',families]]) {
        const largest=steps.reduce((max,r)=>Math.max(max,fn(r)),0);
        const row=steps.find(r=>fn(r)===largest);
        await page.locator('#'+button).click();
        assert.equal(Number(await page.locator('#batch-step').inputValue()),row[0]);
        assert.match(await page.locator('#selection-title').innerText(),new RegExp(count(row)+' 请求 · '+families(row)+' 类'));
        const text=await page.locator('#selection').innerText();
        for(let i=3;i<row.length;i+=3) assert(text.includes(members[row[i]][2]));
      }
      const coord=await page.evaluate(()=>{
        const row=model.worker.steps[model.currentStep];
        metricChart.scrollIntoView({block:'start'});
        const r=metricChart.getBoundingClientRect(),g=geometry();
        return {x:r.left+g.gutter+(row[2]-left)/width*g.plotWidth,y:r.top+25};
      });
      await page.mouse.move(coord.x,coord.y);
      await page.waitForFunction(()=>!tip.hidden && tip.textContent.includes('Worker step'));
      await page.locator('#fit').click();
      const extent=await page.evaluate(()=>width);
      await page.locator('#xplus').click();
      assert(await page.evaluate(()=>width)<extent);
      await page.locator('#fit').click();
      await page.locator('#browse').click();
      await page.locator('#search').fill('模型请求');
      await page.locator('#index-list button').first().click();
      assert.equal(await page.locator('#index').isVisible(),false);
      await page.waitForFunction(()=>selected && selected.category==='turn');
      const epos=await page.evaluate(()=>{
        chart.scrollIntoView({block:'start'});draw();
        const r=chart.getBoundingClientRect();
        for (const box of hitRows.values()) for(const s of box.shapes) if(s.e===selected) {
          const x=(s.x1+s.x2)/2, y=(s.y1+s.y2)/2;
          return {x:r.left+x,y:r.top+y};
        }
      });
      assert(epos);
      await page.mouse.move(epos.x,epos.y);
      await page.waitForFunction(()=>!tip.hidden && tip.textContent.includes('服务端首次排队'));
      const reqTip=await page.locator('#tip').innerText();
      assert(reqTip.includes('tokens') && reqTip.includes('首 token'));
    };
    await check();
    await page.locator('#open-file').setInputFiles(json);
    await page.waitForFunction(()=>document.getElementById('batch-readout').textContent.includes('非空'));
    await check();
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({html:path.basename(html),tasks:raw.tasks.length,requests:raw.metadata.worker_batches.requests.length,
      worker_steps:raw.metadata.worker_batches.steps.length,metrics:raw.metrics.length,offline_html:true,json_reload:true,interactive_tooltips:true}));
  } finally {
    await browser.close();
  }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
