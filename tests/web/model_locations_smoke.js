// Read-only input geometry overlay against the local referee; no engine searches.
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
const BASE=process.env.BOARD_SMOKE_BASE || 'http://127.0.0.1:8787'
;(async()=>{
  const browser=await chromium.launch({headless:true,args:['--no-sandbox']})
  try {
    const context=await browser.newContext({viewport:{width:1500,height:1000}})
    const page=await context.newPage(),errors=[],searches=[]
    page.on('pageerror',e=>errors.push(e.message))
    page.on('request',r=>{if(r.url().endsWith(':8788/search'))searches.push(r.url())})
    await page.goto(BASE,{waitUntil:'domcontentloaded'})
    await page.waitForFunction(()=>state.game&&!state.busy&&state.actionsReady)
    const before=await page.evaluate(()=>JSON.stringify(state.game.record))
    await page.click('#model-locations')
    assert.equal(await page.locator('#model-locations').getAttribute('aria-pressed'),'true')
    await page.evaluate(()=>{state.inspect.rows=1;state.inspect.arrows=1;draw()})
    const all=await page.evaluate(()=>({actions:state.actions.length,
      expected:new Set(state.actions.map(a=>sq(a.mv.to))).size,shown:modelLocationMarkers.size}))
    assert.ok(all.actions>8)
    assert.equal(all.shown,all.expected,'all destinations survive row and arrow limits')
    assert.match(await page.locator('#model-location-count').textContent(),/distinct destinations/)
    await page.click('#model-location-fit')
    assert.match(await page.locator('#model-location-count').textContent(),/0 off screen/)
    await page.selectOption('#model-location-scope','selected')
    assert.match(await page.locator('#model-location-count').textContent(),/Select a side-to-move piece/)
    const selected=await page.evaluate(()=>{
      const id=state.actions[0].piece_id
      selectPiece(state.position.pieces.find(p=>p.id===id))
      const actions=state.actions.filter(a=>a.piece_id===id)
      return {expected:new Set(actions.map(a=>sq(a.mv.to))).size,shown:modelLocationMarkers.size}
    })
    assert.ok(selected.expected>0)
    assert.equal(selected.shown,selected.expected)
    await page.evaluate(()=>focus(modelLocationMarkers.values().next().value.at))
    const box=await page.locator('#board').boundingBox()
    await page.mouse.move(box.x+box.width/2,box.y+box.height/2)
    assert.match(await page.locator('#board').getAttribute('title'),/Policy destination.*\n[\s\S]*Δ \(/)
    assert.equal(await page.evaluate(()=>JSON.stringify(state.game.record)),before,'overlay does not play or modify a game')

    // Position changes clear the prior position's dots before an asynchronous reply.
    await page.route('**/api/moves',async route=>{
      await new Promise(resolve=>setTimeout(resolve,500));await route.continue()
    })
    await page.evaluate(()=>setView(0))
    assert.equal(await page.evaluate(()=>modelLocationMarkers.size),0)
    assert.match(await page.locator('#model-location-count').textContent(),/Generating/)
    await page.waitForFunction(()=>state.actionsReady)
    await page.unroute('**/api/moves')
    await page.selectOption('#model-location-scope','all')

    // Extreme legal coordinates must not round together or overflow the camera.
    await page.evaluate(async()=>{
      const start=clone(state.game.record.start)
      for (const p of start.pieces) p.at.x=String(BigInt(p.at.x)+9007199254740993n)
      if(start.rules?.bounds){start.rules.bounds.min_x=String(BigInt(start.rules.bounds.min_x)+9007199254740993n);start.rules.bounds.max_x=String(BigInt(start.rules.bounds.max_x)+9007199254740993n)}
      await openRecord(G.newGame({start,name:'Large-coordinate overlay check'}))
    })
    await page.waitForFunction(()=>state.actionsReady&&!state.busy)
    await page.click('#model-location-fit')
    assert.equal(await page.evaluate(()=>Number.isFinite(camera.cell)&&camera.cell>0),true)
    assert.equal(await page.evaluate(()=>modelLocationMarkers.size===new Set(state.actions.map(a=>sq(a.mv.to))).size),true)
    const id=await page.evaluate(async()=>{await flushAutosave();return state.game.record.id})
    await page.reload({waitUntil:'domcontentloaded'})
    await page.waitForFunction(()=>state.game&&!state.busy&&state.actionsReady)
    assert.equal(await page.evaluate(()=>state.game.record.id),id)
    assert.equal(await page.locator('#model-locations').getAttribute('aria-pressed'),'true')
    await page.click('#model-locations')
    assert.equal(await page.locator('#model-location-panel').isHidden(),true)
    assert.equal(await page.evaluate(()=>modelLocationMarkers.size),0)
    assert.equal(searches.length,0)
    assert.deepEqual(errors,[])
    console.log(JSON.stringify({all,selected,hover:true,staleCleared:true,largeCoordinates:true,preferencesRestored:true,gameUnchanged:true,engineSearches:0}))
  } finally {await browser.close()}
})().catch(error=>{console.error(error);process.exit(1)})
