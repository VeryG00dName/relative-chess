// CPU integration against isolated test services. The page loads workspace
// assets; its referee and engine requests go to ports owned by the Python test.
const {JSDOM} = require('jsdom')
const fs = require('node:fs'), path = require('node:path'), assert = require('node:assert/strict')
const ROOT = path.resolve(__dirname,'../..'), BASE=process.env.REFEREE_URL, ENGINE=process.env.TEST_ENGINE_URL
const sleep=ms=>new Promise(r=>setTimeout(r,ms))
async function until(f,name) {
  const end=Date.now()+30000
  while(Date.now()<end){if(f())return;await sleep(25)}
  throw Error('Timed out: '+name)
}
;(async()=>{
  const dom=new JSDOM(fs.readFileSync(path.join(ROOT,'web/index.html'),'utf8'),
    {url:BASE,pretendToBeVisual:true,runScripts:'dangerously'})
  const w=dom.window, errors=[], requests=[]
  w.fetch=(url,options)=>{
    const u=new URL(url,BASE)
    if(u.port==='8788'){u.host=new URL(ENGINE).host;requests.push(u.pathname)}
    return fetch(u,options)
  }
  w.HTMLCanvasElement.prototype.getContext=()=>new Proxy({},{get:(t,k)=>t[k]||(()=>{}),set:(t,k,v)=>(t[k]=v,true)})
  w.ResizeObserver=class{observe(){}}
  w.HTMLDialogElement.prototype.showModal=function(){this.open=true}
  w.HTMLDialogElement.prototype.close=function(){this.open=false}
  w.confirm=()=>true
  w.addEventListener('error',e=>errors.push(e.error?.stack || e.message))
  w.addEventListener('unhandledrejection',e=>errors.push(String(e.reason)))
  const ev=code=>w.eval(code), $=id=>w.document.getElementById(id)
  const change=(id,v)=>{$(id).value=String(v);$(id).dispatchEvent(new w.Event('change'))}
  const field=(label,v)=>{
    const node=[...$('analyze-engine').querySelectorAll('label')].find(l=>l.firstChild.textContent.trim()===label)
    assert.ok(node,'Missing engine field '+label)
    const input=node.querySelector('select,input');input.value=String(v);input.dispatchEvent(new w.Event('change'))
  }
  async function analyze(){
    const n=ev('state.game.record.reanalysis.length')
    assert.equal($('analyze').disabled,false)
    $('analyze').click()
    await until(()=>ev('state.game.record.reanalysis.length')>n || ev('analysis.error'),'analysis reply')
    assert.equal(ev('analysis.error'),null)
    return ev('state.game.record.reanalysis.at(-1).analysis')
  }
  try {
    for(const f of ['game.js','storage.js','app.js']){
      const script=w.document.createElement('script');script.textContent=fs.readFileSync(path.join(ROOT,'web',f),'utf8')
      w.document.body.append(script)
    }
    await until(()=>ev('state.game && !state.busy && state.checkpoints.length'),'page ready')
    field('Player','checkpoint');field('Checkpoint','runs/tiny/model-0001.pt');field('Fresh visits',64)
    const select=[...$('analyze-engine').querySelectorAll('select')].find(s=>[...s.options].some(o=>o.value==='16384'))
    assert.ok([...select.options].some(o=>o.value==='8192'))
    assert.equal(select.querySelector('[value="16384"]').textContent,'16,384')
    const a=await analyze(), b=await analyze()
    assert.equal(a.root_visits,64);assert.equal(b.root_visits,128);assert.equal(b.retained_visits,64)
    assert.equal(b.tree.id,undefined) // serialized game snapshots exclude transient handles
    assert.match($('analysis-summary').textContent,/64 retained \+ 64 fresh/)
    assert.match($('analysis-summary').textContent,/Depth .* max/)
    assert.equal($('analysis-summary').querySelectorAll('.pv-line').length,b.variations.length)
    assert.match($('analysis-summary').querySelector('.pv-line').textContent,/estimate for White/)
    const searches=requests.filter(x=>x==='/search').length
    change('line-limit',5)
    assert.equal($('analysis-reset').disabled,false,'Reset remains usable while cached inspection starts')
    await until(()=>!ev('inspectionPending') && requests.includes('/inspect'),'cached inspection')
    assert.equal(requests.filter(x=>x==='/search').length,searches)
    assert.equal(ev('state.game.record.reanalysis.at(-1).analysis.root_visits'),128)
    change('line-mode','root_moves');await until(()=>!ev('inspectionPending'),'root move view')
    assert.equal(ev('state.game.record.reanalysis.at(-1).analysis.line_mode'),'root_moves')
    change('pv-limit',1);await until(()=>!ev('inspectionPending'),'shortened lines')
    assert.ok(ev('state.game.record.reanalysis.at(-1).analysis.variations.every(v=>v.moves.length===1)'))
    $('analysis-reset').click();await until(()=>requests.includes('/reset'),'reset request')
    await until(()=>!ev('inspectionPending'),'reset completed')
    const reset=await analyze();assert.equal(reset.retained_visits,0);assert.equal(reset.root_visits,64)
    await ev("openRecord(G.newGame({start:state.presets.find(p=>p.id==='mate').position,name:'Mate UI test'}),0)")
    change('pv-limit',24)
    const mate=await analyze()
    assert.equal(mate.variations[0].evaluation.value,1)
    assert.match($('analysis-summary').textContent,/White wins.*verified mate in 1 ply/)
    const gameId=ev('state.game.record.id')
    $('analysis-summary').querySelector('.pv-moves button').click()
    await until(()=>ev('state.linePreview?.step===1'),'mate preview')
    assert.equal(ev('state.game.record.id'),gameId)
    assert.equal(ev('state.game.record.plies.length'),0)
    assert.deepEqual(errors,[])
    console.log(JSON.stringify({retained:b.retained_visits,total:b.root_visits,depth:b.depth,
      cachedInspection:true,reset:true,mate:mate.variations[0].evaluation,errors}))
  } finally {w.close()}
})().catch(e=>{console.error(e);process.exit(1)})
