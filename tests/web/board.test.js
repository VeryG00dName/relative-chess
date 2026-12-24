'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const G = require('../../web/game.js')
const view = {x:0n,y:4n,cell:60,width:1000,height:700}
const piece = (x,y,kind='Q') => ({kind,at:{x:String(x),y:String(y)}})
const close = (a,b) => assert.ok(Math.abs(a-b) < 1e-8,`${a} != ${b}`)

test('a distant queen marker stays on rank -1 instead of the screen centre', () => {
  for (const x of ['-9000000000000000000','9000000000000000000']) {
    const markers = G.boardMarkers(piece(x,-1),view)
    assert.equal(markers.length,1)
    assert.equal(markers[0].slope,'rank')
    close(markers[0].y,G.projectSquare({x:'0',y:'-1'},view).y)
    close(markers[0].x,x[0]==='-' ? 22 : 978)
  }
})

test('a distant rook keeps its exact file at the top or bottom edge', () => {
  for (const y of ['-9000000000000000000','9000000000000000000']) {
    const [marker] = G.boardMarkers(piece(2,y,'R'),view)
    assert.equal(marker.slope,'file')
    close(marker.x,620)
    close(marker.y,y[0]==='-' ? 678 : 22)
  }
})

test('diagonal markers preserve a one-square invariant across huge coordinates', () => {
  const v={...view,x:0n,y:0n,cell:40}
  for (const [x,y,slope,expected] of [
    ['9000000000000000000','9000000000000000001','rising',1],
    ['-9000000000000000000','-8999999999999999999','rising',1],
    ['9000000000000000000','-8999999999999999999','falling',1],
  ]) {
    const [marker] = G.boardMarkers(piece(x,y,'B'),v)
    assert.equal(marker.slope,slope)
    const wx=(marker.x-v.width/2)/v.cell,wy=(v.height/2-marker.y)/v.cell
    close(slope==='rising' ? wy-wx : wy+wx,expected)
  }
})

test('projection subtracts large camera coordinates before converting to pixels', () => {
  const v={...view,x:9000000000000000000n,y:-9000000000000000000n}
  const p=G.projectSquare({x:'9000000000000000001',y:'-8999999999999999999'},v)
  close(p.x,560);close(p.y,290)
})

test('a nearby off-board queen can expose three distinct alignment lanes', () => {
  const v={...view,width:800,height:600,cell:40,y:0n}
  const markers=G.boardMarkers(piece(-12,0),v)
  assert.deepEqual(markers.map(m=>m.slope),['rank','rising','falling'])
  assert.equal(new Set(markers.map(m=>m.y)).size,3)
  markers.forEach(m=>close(m.x,22))
})

test('position indicators remain available when no slider line crosses the view', () => {
  const markers=G.boardMarkers(piece(-9000000000000000000n,-1,'N'),view)
  assert.equal(markers[0].slope,'position');assert.equal(markers[0].inside,null)
  close(markers[0].y,650)
  assert.deepEqual(G.boardMarkers(piece(0,4),view),[])
})

test('right-click guides clip all four lines to the board and follow camera pan', () => {
  const square={x:'2',y:'4'}
  const guides=G.alignmentLines(square,view)
  assert.equal(guides.length,4)
  for (const {a,b} of guides) for (const p of [a,b]) {
    assert.ok(p.x >= -1e-8 && p.x <= view.width+1e-8 && p.y >= -1e-8 && p.y <= view.height+1e-8)
  }
  const panned=G.alignmentLines(square,{...view,y:5n})
  close(panned[0].a.y-guides[0].a.y,60)
})

test('off-board guides use the same exact rank and diagonal as the real square', () => {
  const lines=G.alignmentLines({x:'-9000000000000000000',y:'-1'},view)
  assert.equal(lines.length,1)
  close(lines[0].a.y,650);close(lines[0].b.y,650)
})
