// Real-browser board interaction checks against the local frontend (:8787).
// No engine searches/GPU inference. Needs playwright; optional screenshots:
// BOARD_SMOKE_OUTPUT=/existing/output NODE_PATH=/path/node_modules node tests/web/board_smoke.js
const {chromium} = require('playwright')
const assert = require('node:assert/strict')
const BASE = process.env.BOARD_SMOKE_BASE || 'http://127.0.0.1:8787'
const OUTPUT = process.env.BOARD_SMOKE_OUTPUT
const close = (a,b) => assert.ok(Math.abs(a-b)<1e-7,`${a} != ${b}`)
;(async () => {
  const browser = await chromium.launch({headless:true,args:['--no-sandbox']})
  const page = await browser.newPage({viewport:{width:1500,height:1100}})
  const errors = [], engineSearches = []
  page.on('pageerror',e=>errors.push(e.message))
  page.on('request',request=>{if (request.url().endsWith(':8788/search')) engineSearches.push(request.url())})
  await page.goto(BASE)
  await page.waitForFunction(()=>state.game && !state.busy)
  const ids = await page.evaluate(async () => {
    const position = clone(state.presets.find(p=>p.id==='classical').position)
    const queen = position.pieces.find(p=>p.kind==='Q' && p.color==='black')
    queen.at={x:'-9000000000000000000',y:'-1'}
    position.pieces.find(p=>p.color==='white' && p.kind==='P' && p.at.x==='5').at={x:'5',y:'4'}
    const bishop=position.pieces.find(p=>p.color==='white' && p.kind==='B' && p.at.x==='3')
    bishop.at={x:'5',y:'-1'}
    position.pieces.find(p=>p.color==='white' && p.kind==='R' && p.at.x==='8').at={x:'8',y:'-1'}
    position.castling=''
    await openRecord(G.newGame({start:position,name:'Distant queen viewer check'}))
    state.arrows=false;state.follow=false;camera.x=2n;camera.y=4n;camera.cell=58;draw()
    return {queen:queen.id,bishop:bishop.id}
  })
  const board=page.locator('#board')
  const at = async id => page.evaluate(id=>point(boardPosition().pieces.find(p=>p.id===id).at),id)
  const marker = async id => page.evaluate(id=>offscreen.find(m=>m.members.some(p=>p.id===id)),id)
  const click = async (p,button='right') => {
    const box=await board.boundingBox();await page.mouse.click(box.x+p.x,box.y+p.y,{button})
  }
  const snapshot = () => page.evaluate(()=>JSON.stringify({record:state.game.record,position:state.position,
    selected:state.selected,camera:{x:String(camera.x),y:String(camera.y),cell:camera.cell}}))
  const before=await snapshot(), q=await marker(ids.queen), qp=await at(ids.queen)
  close(q.y,qp.y);close(q.x,22)
  const box=await board.boundingBox()
  await page.mouse.move(box.x+q.x,box.y+q.y)
  assert.match(await board.getAttribute('title'),/-9000000000000000000,-1/)
  await click(q)
  assert.equal(await page.evaluate(()=>state.guide),ids.queen)
  assert.equal(await snapshot(),before,'right-click must not play/select a move or focus the far piece')
  assert.equal(await page.locator('#alignment-guide-info').isVisible(),true)
  assert.match(await page.locator('#alignment-guide-label').textContent(),/-9000000000000000000,-1/)
  if (OUTPUT) await page.locator('.board-shell').screenshot({path:OUTPUT+'/far-queen-alignment.png'})
  await click(q);assert.equal(await page.evaluate(()=>state.guide),null)

  // Every direction on an ordinary piece, camera pan, zoom and clearing.
  await click(await at(ids.bishop))
  assert.equal(await page.evaluate(()=>G.alignmentLines(boardPosition().pieces.find(p=>p.id===state.guide).at,camera).length),4)
  if (OUTPUT) await page.screenshot({path:OUTPUT+'/piece-guides-desktop.png',fullPage:true})
  const oldY=await page.evaluate(()=>G.alignmentLines(boardPosition().pieces.find(p=>p.id===state.guide).at,camera)[0].a.y)
  await page.mouse.move(box.x+200,box.y+250);await page.mouse.down()
  await page.mouse.move(box.x+316,box.y+192,{steps:6});await page.mouse.up()
  const newY=await page.evaluate(()=>G.alignmentLines(boardPosition().pieces.find(p=>p.id===state.guide).at,camera)[0].a.y)
  close(newY-oldY,-58)
  assert.equal(await page.evaluate(()=>state.guide),ids.bishop)
  const cell=await page.evaluate(()=>camera.cell)
  await page.mouse.wheel(0,-100)
  await page.waitForFunction(cell=>camera.cell>cell,cell)
  assert.equal(await page.evaluate(()=>state.guide),ids.bishop)
  assert.equal(await page.evaluate(()=>state.game.record.plies.length),0)
  await page.keyboard.press('Escape');assert.equal(await page.evaluate(()=>state.guide),null)
  await click(await at(ids.bishop));await page.click('#clear-alignment-guides')
  assert.equal(await page.evaluate(()=>state.guide),null)

  // Mobile layout and multiple pieces sharing exactly the same alignment marker.
  await page.setViewportSize({width:390,height:844})
  await page.evaluate(()=>{state.guide=state.game.record.start.pieces.find(p=>p.kind==='Q'&&p.color==='black').id;draw()})
  if (OUTPUT) await page.screenshot({path:OUTPUT+'/piece-guides-mobile.png',fullPage:true})
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1),false)
  await page.setViewportSize({width:1500,height:1100})
  const rookId=await page.evaluate(async()=>{
    const p=clone(state.game.record.start)
    const rook=p.pieces.find(p=>p.kind==='R'&&p.color==='white'&&p.at.x==='1')
    rook.at={x:'-8999999999999999900',y:'-1'}
    await openRecord(G.newGame({start:p,name:'Overlapping marker check'}))
    camera.x=2n;camera.y=4n;camera.cell=58;draw();return rook.id
  })
  const cluster=await marker(ids.queen)
  assert.equal(cluster.members.length,2)
  assert.equal(cluster.p.id,rookId,'the nearest far piece should be shown first')
  await click(cluster);assert.equal(await page.evaluate(()=>state.guide),rookId)
  await click(cluster);assert.equal(await page.evaluate(()=>state.guide),ids.queen)
  await click(cluster);assert.equal(await page.evaluate(()=>state.guide),null)
  await click(cluster);await click(cluster)
  await click(await marker(ids.queen),'left')
  assert.equal(await page.evaluate(()=>String(camera.x)),'-9000000000000000000')
  assert.equal(await page.evaluate(()=>String(camera.y)),'-1')
  assert.equal(await page.evaluate(()=>state.game.record.plies.length),0)

  // Guides track the displayed PV position while the game record remains intact.
  await page.evaluate(async()=>{
    camera.x=2n;camera.y=4n;camera.cell=58
    await previewLine({moves:[{from:{x:'5',y:'4'},to:{x:'5',y:'5'}}],stop:'unexpanded'},1)
  })
  const pawnId=await page.evaluate(()=>boardPosition().pieces.find(p=>p.kind==='P'&&p.color==='white'&&p.at.x==='5').id)
  await click(await at(pawnId))
  assert.equal(await page.evaluate(()=>state.guide),pawnId)
  assert.match(await page.locator('#alignment-guide-label').textContent(),/5,5/)
  assert.equal(await page.evaluate(()=>state.game.record.plies.length),0)
  await page.evaluate(()=>closeLine())
  assert.match(await page.locator('#alignment-guide-label').textContent(),/5,4/)

  // A far bishop whose coordinates differ by only one square keeps its diagonal.
  const bishopId=await page.evaluate(async()=>{
    const p=clone(state.presets.find(p=>p.id==='classical').position)
    const bishop=p.pieces.find(p=>p.kind==='B'&&p.color==='black'&&p.at.x==='3')
    bishop.at={x:'-9000000000000000000',y:'-8999999999999999999'}
    p.castling=''
    await openRecord(G.newGame({start:p,name:'Exact distant diagonal check'}))
    camera.x=0n;camera.y=0n;camera.cell=40;draw();return bishop.id
  })
  const diagonal=await marker(bishopId)
  const invariant=await page.evaluate(m=>(camera.height/2-m.y)/camera.cell-(m.x-camera.width/2)/camera.cell,diagonal)
  close(invariant,1)
  await click(diagonal)
  assert.equal(await page.evaluate(()=>state.guide),bishopId)
  if (OUTPUT) await page.locator('.board-shell').screenshot({path:OUTPUT+'/far-diagonal-alignment.png'})
  assert.deepEqual(errors,[])
  assert.deepEqual(engineSearches,[])
  console.log('PASS: rank/diagonal markers, right-click without moves, pan/zoom, clear, mobile, clusters, exact-coordinate focus, PV preview')
  await browser.close()
})().catch(e=>{console.error(e);process.exit(1)})
