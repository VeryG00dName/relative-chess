// Rolling autosaves and protected manual snapshots. File exports are separate.
;(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory()
  else root.RelativeStorage = factory()
})(typeof window === 'object' ? window : globalThis, function () {
  'use strict'
  const PREFIX = 'relative-chess-store:', INDEX = 'relative-chess-index-v2', CURRENT = 'relative-chess-current-v2'
  const quotaError = e => e?.name === 'QuotaExceededError' || e?.code === 22
  const summary = record => ({id:record.id,name:record.name,updated:record.updated,plies:record.plies.length,
    readonly:record.readonly,source:record.source?.kind || null,
    source_key:record.source?.kind === 'eval' ? `${record.source.path}#${record.source.index}` : null})

  class IndexedBackend {
    constructor(indexedDB) { this.indexedDB = indexedDB }
    async open() {
      this.db = await new Promise((resolve,reject) => {
        const r = this.indexedDB.open('relative-chess-games',1)
        r.onupgradeneeded = () => { for (const name of ['records','index','settings']) r.result.createObjectStore(name) }
        r.onsuccess = () => resolve(r.result); r.onerror = () => reject(r.error)
        r.onblocked = () => reject(Error('Close other Relative Chess tabs to open game storage.'))
      })
      return this
    }
    get(store,key) {
      return new Promise((resolve,reject) => {
        const r = this.db.transaction(store).objectStore(store).get(key)
        r.onsuccess = () => resolve(r.result); r.onerror = () => reject(r.error)
      })
    }
    async load() { return {entries:await this.get('settings','index') || [],current:await this.get('settings','current') || null} }
    read(key) { return this.get('records',key) }
    commit({key,text,entries,current,remove}) {
      return new Promise((resolve,reject) => {
        const tx = this.db.transaction(['records','index','settings'],'readwrite')
        const records = tx.objectStore('records'), index = tx.objectStore('index'), settings = tx.objectStore('settings')
        for (const id of remove) { records.delete(id); index.delete(id) }
        if (text != null) { records.put(text,key); index.put(entries.find(e => e.key === key),key) }
        settings.put(entries,'index'); settings.put(current,'current')
        tx.oncomplete = () => resolve(); tx.onabort = () => reject(tx.error || Error('Game save was aborted.'))
        tx.onerror = () => {} // onabort reports the failed transaction without committing the index
      })
    }
  }

  // Small-storage fallback for browsers without IndexedDB; retries reclaim
  // automatic entries only. A failed write restores every previous record.
  class LocalBackend {
    constructor(storage) { this.storage = storage }
    async open() { return this }
    async load() { return {entries:JSON.parse(this.storage.getItem(INDEX) || '[]'),current:this.storage.getItem(CURRENT)} }
    async read(key) { return this.storage.getItem(PREFIX+key) }
    async commit({key,text,entries,current,remove}) {
      const s = this.storage, keys = new Set([INDEX,CURRENT,...remove.map(k => PREFIX+k)])
      if (key) keys.add(PREFIX+key)
      const before = new Map([...keys].map(k => [k,s.getItem(k)]))
      try {
        for (const id of remove) s.removeItem(PREFIX+id)
        if (text != null) s.setItem(PREFIX+key,text)
        s.setItem(INDEX,JSON.stringify(entries))
        if (current) s.setItem(CURRENT,current); else s.removeItem(CURRENT)
      } catch (error) {
        // Remove partial writes first, so restoring the original contents fits.
        for (const k of keys) s.removeItem(k)
        for (const [k,v] of before) if (v != null) s.setItem(k,v)
        throw error
      }
    }
  }

  class Store {
    constructor({indexedDB,localStorage,backend,maxAutoGames=10,maxAutoBytes=64*1024*1024}={}) {
      this.local = localStorage; this.backend = backend || (indexedDB ? new IndexedBackend(indexedDB) : new LocalBackend(localStorage))
      this.maxAutoGames = maxAutoGames; this.maxAutoBytes = maxAutoBytes
      this.index = []; this.current = null; this.queue = Promise.resolve(); this.warnings = []
      this.ready = this.initialize()
    }
    async initialize() {
      await this.backend.open()
      const stored = await this.backend.load(); this.index = stored.entries; this.current = stored.current
      if (!this.local) return
      const keys = []
      for (let i=0;i<this.local.length;i++) { const k=this.local.key(i); if (k.startsWith('relative-chess-game:')) keys.push(k) }
      const previousCurrent = this.local.getItem('relative-chess-current')
      for (const k of keys) {
        try {
          const text = this.local.getItem(k), record = JSON.parse(text)
          if (!record?.id || !Array.isArray(record.plies)) throw Error('unrecognized record')
          const key = `manual:${record.id}`
          if (!this.index.some(e => e.key === key)) await this.write(record,'manual',record.id === previousCurrent)
          // Only remove a legacy copy AFTER the new transaction has committed.
          this.local.removeItem(k)
        } catch (e) { this.warnings.push(`Could not migrate ${k}: ${e.message}`) }
      }
      if (!this.warnings.length) { this.local.removeItem('relative-chess-library'); this.local.removeItem('relative-chess-current') }
    }
    entries() { return [...this.index].sort((a,b) => b.updated.localeCompare(a.updated)) }
    enqueue(fn) { const pending=this.queue.then(() => this.ready).then(fn); this.queue=pending.catch(() => {}); return pending }
    save(record,{kind='auto',current=true}={}) {
      // Capture now; a later move must not mutate an already requested snapshot.
      const snapshot=JSON.parse(JSON.stringify(record))
      return this.enqueue(() => this.write(snapshot,kind,current))
    }
    async write(record,kind,current) {
      if (!['auto','manual'].includes(kind)) throw Error('Unknown save collection')
      const key=`${kind}:${record.id}`,text=JSON.stringify(record)
      const entry={...summary(record),key,kind,bytes:text.length*2}
      let entries=this.index.filter(e => e.key !== key).concat(entry)
      const selected=current ? key : this.current
      const remove=[]
      const oldest=() => entries.filter(e => e.kind === 'auto' && e.key !== key && e.key !== selected)
        .sort((a,b) => a.updated.localeCompare(b.updated))[0]
      const evict=e => {remove.push(e.key);entries=entries.filter(x => x.key !== e.key)}
      let autos=entries.filter(e => e.kind === 'auto')
      while (autos.length > this.maxAutoGames || (autos.length > 1 && autos.reduce((n,e) => n+e.bytes,0) > this.maxAutoBytes)) {
        const victim=oldest();if (!victim) break;evict(victim);autos=entries.filter(e => e.kind === 'auto')
      }
      while (true) {
        try { await this.backend.commit({key,text,entries,current:selected,remove});break }
        catch (error) { const victim=quotaError(error) && oldest();if (!victim) throw error;evict(victim) }
      }
      this.index=entries;this.current=selected
      return key
    }
    async read(key) { await this.ready;const text=await this.backend.read(key);return text ? JSON.parse(text) : null }
    remove(key) {
      return this.enqueue(async() => {
        const entries=this.index.filter(e => e.key !== key),current=this.current === key ? null : this.current
        await this.backend.commit({key:null,text:null,entries,current,remove:[key]})
        this.index=entries;this.current=current
      })
    }
  }
  return {Store,IndexedBackend,LocalBackend}
})
