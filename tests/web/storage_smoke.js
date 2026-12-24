// Real-browser IndexedDB persistence, legacy migration, rotation and export separation.
const {chromium}=require('playwright')
const assert=require('node:assert/strict'),fs=require('node:fs')
const G=require('../../web/game.js')
const BASE=process.env.BOARD_SMOKE_BASE||'http://127.0.0.1:8787'
;(async()=>{
  const browser=await chromium.launch({headless:true,args:['--no-sandbox']})
  const context=await browser.newContext({acceptDownloads:true})
  const page=await context.newPage(),errors=[],searches=[]
  page.on('pageerror',e=>errors.push(e.message))
  page.on('request',r=>{if(r.url().endsWith(':8788/search'))searches.push(r.url())})
  const start=JSON.parse(fs.readFileSync('eval/endgame-user-regressions-v1.json')).cases[1].position
  const legacy=G.newGame({start,name:'Legacy protected game'});legacy.id='legacy-storage-check'
  await context.addInitScript(record=>{
    if(!localStorage.getItem('storage-test-seeded')){
      localStorage.setItem('relative-chess-game:'+record.id,JSON.stringify(record))
      localStorage.setItem('relative-chess-current',record.id)
      localStorage.setItem('storage-test-seeded','1')
    }
  },legacy)
  await page.goto(BASE);await page.waitForFunction(()=>state.game&&!state.busy)
  assert.equal(await page.evaluate(()=>state.game.record.id),legacy.id)
  assert.equal(await page.evaluate(()=>libraryIndex().filter(e=>e.kind==='manual').length),1)
  assert.equal(await page.evaluate(()=>localStorage.getItem('relative-chess-game:legacy-storage-check')),null)
  await page.click('#save-game');await page.waitForFunction(()=>libraryIndex().filter(e=>e.kind==='manual').length===2)
  const snapshot=await page.evaluate(()=>libraryIndex().find(e=>e.kind==='manual'&&e.id!=='legacy-storage-check').key)
  await page.evaluate(async()=>{
    for(let i=0;i<12;i++){
      const record=G.newGame({start:state.game.record.start,name:'Auto game '+i})
      await openRecord(record)
    }
  })
  assert.equal(await page.evaluate(()=>libraryIndex().filter(e=>e.kind==='auto').length),10)
  assert.equal(await page.evaluate(()=>libraryIndex().filter(e=>e.kind==='manual').length),2)
  assert.equal(await page.evaluate(async key=>(await readGame(key)).name,snapshot),'Legacy protected game')
  const current=await page.evaluate(()=>state.game.record.id)
  await page.reload();await page.waitForFunction(()=>state.game&&!state.busy)
  assert.equal(await page.evaluate(()=>state.game.record.id),current)
  assert.equal(await page.evaluate(()=>state.storageError),null)
  // A full record larger than localStorage's usual quota fits IndexedDB,
  // including its analysis payload; neither the payload nor old manuals truncate.
  await page.evaluate(async()=>{
    const record=clone(state.game.record);record.id='large-storage-check'
    record.reanalysis=[{index:0,analysis:{debug:'x'.repeat(6*1024*1024)}}]
    await gameStorage.save(record,{kind:'manual',current:false})
  })
  assert.equal(await page.evaluate(async()=>(await readGame('manual:large-storage-check')).reanalysis[0].analysis.debug.length),6*1024*1024)
  const before=await page.evaluate(()=>libraryIndex().length)
  const download=page.waitForEvent('download');await page.click('#export');await download
  assert.equal(await page.evaluate(()=>libraryIndex().length),before,'export does not create a manual save')
  assert.equal(searches.length,0);assert.deepEqual(errors,[])
  console.log(JSON.stringify({legacyPreserved:true,autosaves:10,manuals:3,largeRecordBytes:6*1024*1024,reloadRestored:true,exportSeparate:true}))
  await browser.close()
})().catch(error=>{console.error(error);process.exit(1)})
