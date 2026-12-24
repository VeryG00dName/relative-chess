'use strict'
const test=require('node:test'),assert=require('node:assert/strict')
const {Store}=require('../../web/storage.js')
class MemoryStorage {
  constructor(limit=Infinity) {this.data=new Map();this.limit=limit}
  get length(){return this.data.size}
  key(i){return [...this.data.keys()][i]}
  getItem(k){return this.data.get(k) ?? null}
  removeItem(k){this.data.delete(k)}
  setItem(k,v){
    v=String(v);const next=new Map(this.data);next.set(k,v)
    if([...next].reduce((n,[k,v])=>n+2*(k.length+v.length),0)>this.limit){const e=Error('full');e.name='QuotaExceededError';throw e}
    this.data=next
  }
}
const record=(id,n=1,payload='')=>({id,name:id,updated:new Date(n*1000).toISOString(),plies:[],payload})
const setup=async(options={})=>{const local=new MemoryStorage();const store=new Store({localStorage:local,...options});await store.ready;return {store,local}}

test('autosaves rotate while manual snapshots remain unchanged and current restores',async()=>{
  const {store,local}=await setup({maxAutoGames:2})
  await store.save(record('same'),{kind:'manual',current:false})
  await store.save(record('same',2))
  await store.save(record('second',3));await store.save(record('third',4))
  assert.equal(await store.read('auto:same'),null)
  assert.equal((await store.read('manual:same')).updated,record('same').updated)
  assert.deepEqual(store.entries().filter(e=>e.kind==='auto').map(e=>e.id),['third','second'])
  const restored=new Store({localStorage:local});await restored.ready
  assert.equal(restored.current,'auto:third');assert.equal((await restored.read(restored.current)).name,'third')
  await restored.remove('manual:same');assert.equal(await restored.read('manual:same'),null)
})

test('byte budget evicts only autosaves and retains a complete oversized current game',async()=>{
  const {store}=await setup({maxAutoBytes:800})
  await store.save(record('manual',1,'keep'.repeat(100)),{kind:'manual',current:false})
  await store.save(record('old',2,'x'.repeat(100)))
  const large=record('large',3,'x'.repeat(2000));await store.save(large)
  assert.equal(await store.read('auto:old'),null)
  assert.equal((await store.read('auto:large')).payload.length,2000)
  assert.equal((await store.read('manual:manual')).payload.length,400)
})

test('quota failure rolls back and preserves manual and previous current data',async()=>{
  const {store,local}=await setup()
  await store.save(record('manual'),{kind:'manual',current:false});await store.save(record('current',2,'original'))
  const before=[...local.data];local.limit=5000
  await assert.rejects(store.save(record('current',3,'x'.repeat(5000))),{name:'QuotaExceededError'})
  assert.deepEqual([...local.data].sort(),before.sort())
  assert.equal((await store.read('auto:current')).payload,'original')
  assert.equal((await store.read('manual:manual')).name,'manual')
})

test('quota pressure reclaims older autosaves before giving up',async()=>{
  const {store,local}=await setup()
  await store.save(record('old',1,'x'.repeat(900)))
  await store.save(record('protected',2),{kind:'manual',current:false})
  local.limit=5200
  await store.save(record('current',3,'x'.repeat(1000)))
  assert.equal(await store.read('auto:old'),null)
  assert.equal((await store.read('manual:protected')).name,'protected')
  assert.equal((await store.read('auto:current')).payload.length,1000)
})

test('legacy indexed and orphaned records migrate to protected storage',async()=>{
  const local=new MemoryStorage()
  local.setItem('relative-chess-game:first',JSON.stringify(record('first')))
  local.setItem('relative-chess-game:orphan',JSON.stringify(record('orphan')))
  local.setItem('relative-chess-current','first')
  const store=new Store({localStorage:local,maxAutoGames:1});await store.ready
  assert.equal(store.current,'manual:first')
  assert.equal(store.entries().filter(e=>e.kind==='manual').length,2)
  assert.equal(local.getItem('relative-chess-game:first'),null)
  await store.save(record('new',3));await store.save(record('newer',4))
  assert.equal((await store.read('manual:orphan')).name,'orphan')
})

test('queued saves capture their requested snapshot before later mutations',async()=>{
  const {store}=await setup();const current=record('game',1,'before')
  const first=store.save(current,{kind:'manual',current:false});current.payload='after'
  const second=store.save(current);await Promise.all([first,second])
  assert.equal((await store.read('manual:game')).payload,'before')
  assert.equal((await store.read('auto:game')).payload,'after')
})
