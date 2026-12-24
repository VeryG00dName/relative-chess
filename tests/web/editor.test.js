'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const G=require('../../web/game.js')
const base=()=>({turn:'white',castling:'KQkq',ep:{x:'4',y:'6'},halfmove:7,fullmove:12,history:['123'],history_squares:[{x:'1',y:'1'}],
  rules:{bounds:null,fifty_move:true,white_promotion:'8',black_promotion:'1'},pieces:[
    {id:0,color:'white',kind:'K',at:{x:'5',y:'1'}},{id:1,color:'white',kind:'R',at:{x:'1',y:'1'}},
    {id:2,color:'white',kind:'R',at:{x:'8',y:'1'}},{id:3,color:'black',kind:'K',at:{x:'5',y:'8'}},
    {id:4,color:'black',kind:'R',at:{x:'1',y:'8'}},{id:5,color:'black',kind:'R',at:{x:'8',y:'8'}}]})

test('editor preserves exact distant coordinates and rejects overflow/fractions',()=>{
  assert.equal(G.exactCoordinate(' 9000000000000000001 '),'9000000000000000001')
  assert.equal(G.exactCoordinate('-09223372036854775808'),'-9223372036854775808')
  for(const value of ['9223372036854775808','-9223372036854775809','1.5','NaN',''])assert.throws(()=>G.exactCoordinate(value))
})
test('editor moves are isolated, clear old history and revoke only lost castling rights',()=>{
  const original=base(),copy=G.clone(original)
  const edited=G.editedPosition(original,{type:'move',id:2,at:{x:'9000000000000000001',y:'-1'}})
  assert.deepEqual(original,copy);assert.equal(edited.castling,'Qkq')
  assert.deepEqual(edited.history,[]);assert.deepEqual(edited.history_squares,[]);assert.equal(edited.ep,null)
  assert.equal(edited.pieces.find(p=>p.id===2).at.x,'9000000000000000001')
  assert.equal(G.editedPosition(edited,{type:'move',id:2,at:{x:'8',y:'1'}}).castling,'Qkq')
})
test('placing replaces an occupied square without duplicate IDs; erase and clear permit incomplete drafts',()=>{
  let p=G.editedPosition(base(),{type:'place',color:'black',kind:'N',at:{x:'1',y:'1'}})
  assert.equal(p.pieces.length,6);assert.equal(p.pieces.find(q=>q.at.x==='1'&&q.at.y==='1').kind,'N')
  assert.equal(new Set(p.pieces.map(q=>q.id)).size,p.pieces.length)
  p=G.editedPosition(p,{type:'remove',id:0});assert.ok(!p.pieces.some(q=>q.id===0))
  p=G.editedPosition(p,{type:'clear'});assert.deepEqual(p.pieces,[]);assert.equal(p.castling,'');assert.equal(p.fullmove,1)
})
const record=n=>({start:{step:0,history:[]},plies:Array.from({length:n},(_,i)=>({mv:{number:i}}))})
const referee=calls=>async({start,moves})=>{
  calls.push({start:G.clone(start),moves})
  const positions=[start]
  for(const mv of moves)positions.push({step:mv.number+1,history:[...positions.at(-1).history,mv.number]})
  return {positions,statuses:positions.map(()=>({state:'playing'}))}
}
test('batched replay preserves every exact boundary/history and reports progress once per batch',async()=>{
  const calls=[],progress=[]
  const result=await G.replay(record(70),referee(calls),{progress:(...x)=>progress.push(x)})
  assert.deepEqual(calls.map(c=>c.moves.length),[32,32,6]);assert.equal(calls[1].start.history.length,32)
  assert.equal(result.positions.length,71);assert.equal(result.positions.at(-1).history.length,70)
  assert.deepEqual(progress,[[0,70],[32,70],[64,70],[70,70]])
})
test('cancelled replay makes no more referee requests',async()=>{
  const controller=new AbortController(),calls=[]
  await assert.rejects(G.replay(record(70),referee(calls),{signal:controller.signal,progress:n=>{if(n===32)controller.abort()}}),/cancelled/)
  assert.equal(calls.length,1)
})
test('replay errors name the original ply and incomplete responses are rejected',async()=>{
  let calls=0
  await assert.rejects(G.replay(record(70),async request=>{
    if(++calls===2)throw Error('Move 2 does not replay: illegal')
    return referee([])(request)
  }),/Move 34 does not replay/)
  await assert.rejects(G.replay(record(1),async()=>({positions:[],statuses:[]})),/incomplete/)
})
test('an empty custom position record still gets exactly one referee validation',async()=>{
  const calls=[];const result=await G.replay(record(0),referee(calls))
  assert.equal(calls.length,1);assert.equal(result.positions.length,1)
})
