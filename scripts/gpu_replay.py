"""Separate policy-row and completed-episode value sampling."""
from collections import Counter, defaultdict
import math
import random


def value_sample_exposure(rows):
    """Diagnostic counts over actual draws; never samples or changes targets."""
    from gpu_targets import value_target
    buckets={name:dict(rows=0,sources=Counter(),source_targets={},solver_hint_uses=0,restart_sources=Counter())
             for name in ('all','six_or_fewer','eight_or_fewer')}
    for row in rows:
        source='endgame' if row.get('data_source')=='endgame' else 'normal'
        restart_source='endgame' if source=='endgame' else (row.get('restart_source') or 'default')
        target=value_target(row)
        label='unlabelled' if target is None else 'win' if target>0 else 'loss' if target<0 else 'draw'
        count=len(row['position']['pieces'])
        names=['all']+(['six_or_fewer'] if count<=6 else [])+(['eight_or_fewer'] if count<=8 else [])
        for name in names:
            b=buckets[name];b['rows']+=1;b['sources'][source]+=1;b['restart_sources'][restart_source]+=1
            b['source_targets'].setdefault(source,Counter())[label]+=1
            b['solver_hint_uses']+=bool(row.get('oracle'))
    for b in buckets.values():
        b['curriculum_fraction']=b['sources']['endgame']/max(1,b['rows'])
        b['archive_branch_ordinary_fraction']=b['restart_sources']['archive_branch']/max(1,b['sources']['normal'])
        b['sources']=dict(b['sources'])
        b['restart_sources']=dict(b['restart_sources'])
        b['source_targets']={k:dict(v) for k,v in b['source_targets'].items()}
    return buckets


class ReplaySampler:
    def __init__(self, rows):
        self._rows=rows
        self._source_samplers=None
        self.policy=[r for r in rows if len(r['policy'])]
        self.labelled=[r for r in rows if r['value'] is not None]
        grouped=defaultdict(list)
        for row in self.labelled:
            if not row.get('episode_id'):
                raise ValueError('Labelled replay requires a source-qualified episode_id')
            grouped[row['episode_id']].append(row)
        self.episodes=list(grouped.values())
        self._sqrt_weights=None
        self.outcomes=[]
        for episode in self.episodes:
            outcomes=set()
            seen=set()
            for row in episode:
                if row['ply'] in seen: raise ValueError('Duplicate episode/ply')
                seen.add(row['ply'])
                value=row['value']
                if value not in (-1.,0.,1.): raise ValueError('Value must be an actual game outcome')
                turn=row['position']['turn']
                outcomes.add('draw' if value==0 else turn if value>0 else
                             ('black' if turn=='white' else 'white'))
            if len(outcomes)!=1: raise ValueError('Contradictory episode outcomes')
            self.outcomes.append(next(iter(outcomes)))

    def policy_batch(self, size, rng):
        if not self.policy: raise ValueError('No search-policy targets')
        return rng.sample(self.policy,min(size,len(self.policy)))

    def policy_batches(self, updates, size, rng, fresh_round, mode='fresh-first', endgame_fraction=0.):
        """One round's policy batches. `fresh-first`: one shuffled pass over the rows
        admitted in `fresh_round`, spread evenly over the updates, each batch filled up
        with older rows sampled uniformly (no repeats within a batch), so every new row
        is trained on before FIFO eviction can drop it. `uniform`: independent uniform
        batches (the earlier sampler). Either way `plan` records the fresh coverage."""
        if endgame_fraction:
            if not 0 < endgame_fraction < .5:raise ValueError('Invalid endgame sample fraction')
            end_size=max(1,round(size*endgame_fraction));normal_size=size-end_size
            if normal_size<1:raise ValueError('Mixed policy batch needs both sources')
            sources=self._sources()
            normal=sources['normal'].policy_batches(updates,normal_size,rng,fresh_round,mode)
            end=sources['endgame'].policy_batches(updates,end_size,rng,fresh_round,mode)
            batches=[]
            for a,b in zip(normal,end):
                batch=a+b;rng.shuffle(batch);batches.append(batch)
            plans=[s.plan for s in sources.values()]
            fresh=sum(p['fresh_policy_rows'] for p in plans);covered=sum(p['fresh_rows_covered'] for p in plans)
            self.plan=dict(policy_sampling=mode,fresh_round=fresh_round,fresh_policy_rows=fresh,
                fresh_rows_covered=covered,fresh_row_uses=sum(p['fresh_row_uses'] for p in plans),
                policy_row_uses=sum(p['policy_row_uses'] for p in plans),fresh_coverage=covered/max(1,fresh),
                source_plans={name:s.plan for name,s in sources.items()},endgame_fraction=endgame_fraction)
            if mode=='fresh-first' and covered!=fresh:raise ValueError('Source budget cannot cover every fresh policy row')
            return batches
        if not self.policy: raise ValueError('No search-policy targets')
        fresh=[r for r in self.policy if r.get('admitted_round')==fresh_round]
        size=min(size,len(self.policy))
        if mode=='uniform':
            batches=[self.policy_batch(size,rng) for _ in range(updates)]
        elif mode=='fresh-first':
            older=[r for r in self.policy if r.get('admitted_round')!=fresh_round]
            order=list(fresh); rng.shuffle(order)
            batches=[]
            for k in range(updates):
                lo=len(order)*k//updates
                part=order[lo:min(len(order)*(k+1)//updates,lo+size)]
                extra=rng.sample(older,min(size-len(part),len(older)))
                if len(part)+len(extra)<size:  # too few older rows (the first rounds)
                    extra+=rng.sample(order[:lo]+order[lo+len(part):],size-len(part)-len(extra))
                batch=part+extra; rng.shuffle(batch)
                batches.append(batch)
        else: raise ValueError('Unknown policy sampler')
        fresh_ids={id(r) for r in fresh}
        covered={id(r) for b in batches for r in b if id(r) in fresh_ids}
        uses=sum(id(r) in fresh_ids for b in batches for r in b)
        self.plan={'policy_sampling':mode,'fresh_round':fresh_round,'fresh_policy_rows':len(fresh),
            'fresh_rows_covered':len(covered),'fresh_row_uses':uses,'policy_row_uses':sum(map(len,batches)),
            'fresh_coverage':len(covered)/max(1,len(fresh))}
        return batches

    def family_value_batch(self, size, rng, mode):
        """Uniform curriculum material, then the existing episode/row sampler."""
        from curriculum_pipeline import family
        if not hasattr(self,'_family_samplers'):
            grouped=defaultdict(list)
            for row in self.labelled:
                name=family(row['position']) or 'terminal-kings'
                grouped[name].append(row)
            self._family_samplers={k:ReplaySampler(v) for k,v in sorted(grouped.items())}
        if not self._family_samplers:return []
        names=list(self._family_samplers)
        return [self._family_samplers[rng.choice(names)].value_batch(1,rng,mode)[0] for _ in range(size)]

    def value_batch(self, size, rng, mode='episode', endgame_fraction=0., endgame_family_balanced=False):
        if endgame_fraction:
            if not 0 < endgame_fraction < .5:raise ValueError('Invalid endgame sample fraction')
            sources=self._sources();normal,end=sources['normal'],sources['endgame']
            if endgame_family_balanced:self._value_family_balanced=True
            ne=round(size*endgame_fraction) if end.labelled else 0
            nn=size-ne if normal.labelled else 0
            if not normal.labelled:ne=size if end.labelled else 0
            batch=normal.value_batch(nn,rng,mode)+(end.family_value_batch(ne,rng,mode) if endgame_family_balanced else end.value_batch(ne,rng,mode))
            rng.shuffle(batch);return batch
        if not self.labelled: return []
        if mode=='episode':
            return [rng.choice(rng.choice(self.episodes)) for _ in range(size)]
        if mode=='row':
            return rng.choices(self.labelled,k=size)
        if mode=='sqrt':
            # An episode's total weight is sqrt(retained labelled rows), giving
            # a continuous middle ground between episode- and row-uniform.
            if self._sqrt_weights is None:
                self._sqrt_weights=[math.sqrt(len(e)) for e in self.episodes]
            return [rng.choice(e) for e in rng.choices(self.episodes,weights=self._sqrt_weights,k=size)]
        raise ValueError('Unknown value sampler')

    def _sources(self):
        if self._source_samplers is None:
            self._source_samplers={name:ReplaySampler([r for r in self._rows if (r.get('data_source')=='endgame')==is_end])
                                  for name,is_end in (('normal',False),('endgame',True))}
        return self._source_samplers

    def report(self,value_sampling='episode'):
        descriptions=dict(episode='Uniform over retained completed episodes, then uniform retained row. Partial FIFO episodes retain one episode weight.',
                          sqrt='Episode weight sqrt(retained labelled rows), then uniform retained row.',
                          row='Uniform over retained labelled rows.')
        if value_sampling not in descriptions:raise ValueError('Unknown value sampler')
        draws=sum(r['value']==0 for r in self.labelled)
        archive_policy=sum(r.get('restart_source')=='archive_branch' for r in self.policy)
        archive_labelled=sum(r.get('restart_source')=='archive_branch' for r in self.labelled)
        result={'policy_rows':len(self.policy),'labelled_rows':len(self.labelled),
            'completed_episodes_retained':len(self.episodes),
            'episode_outcomes':dict(Counter(self.outcomes)),
            'draw_fraction_by_labelled_row':draws/max(1,len(self.labelled)),
            'draw_fraction_by_completed_episode':self.outcomes.count('draw')/max(1,len(self.episodes)),
            'value_sampling':value_sampling,'value_episode_sampling':descriptions[value_sampling],
            **(dict(archive_branch_policy_rows=archive_policy,archive_branch_labelled_rows=archive_labelled)
               if (archive_policy or archive_labelled) else {}),
            **({'plan':self.plan} if getattr(self,'plan',None) else {})}
        if self._source_samplers is not None:
            result['sources']={name:s.report(value_sampling) for name,s in self._source_samplers.items()}
        if getattr(self,'_value_family_balanced',False):result['endgame_value_family_balanced']=True
        if hasattr(self,'_family_samplers'):result['value_material_families']={k:len(s.labelled) for k,s in self._family_samplers.items()}
        return result


def sampler_checks():
    def episode(key, length, draw):
        return [{'episode_id':key,'ply':i,'position':{'turn':'white' if i%2==0 else 'black'},
                 'policy':[1.],'value':0. if draw else 1. if i%2==0 else -1.}
                for i in range(length)]
    short=episode('one-file#0',2,False)
    long=episode('other-file#0',102,True)
    unknown={'episode_id':'unknown','ply':0,'position':{'turn':'white'},'policy':[1.],'value':None}
    sampler=ReplaySampler(short+long+[unknown])
    assert len(sampler.episodes)==2 and len(sampler.policy)==105
    assert sampler.report()['draw_fraction_by_completed_episode']==.5
    assert sampler.report()['draw_fraction_by_labelled_row']==102/104
    batch=sampler.value_batch(20_000,random.Random(42))
    fraction=sum(r['value']==0 for r in batch)/len(batch)
    assert .48<fraction<.52 and all(r['value'] is not None for r in batch)
    row_fraction=sum(r['value']==0 for r in sampler.value_batch(20_000,random.Random(42),'row'))/20_000
    assert .97<row_fraction<1.
    empty=ReplaySampler([unknown])
    assert empty.value_batch(64,random.Random(1))==[]
    rng=random.Random(99)
    state=rng.getstate()
    first=sampler.value_batch(100,rng)
    restored=random.Random(); restored.setstate(state)
    assert first==sampler.value_batch(100,restored)
    # A partially evicted episode still has exactly one episode weight.
    assert ReplaySampler(short+long[70:]).report()['draw_fraction_by_completed_episode']==.5
    try: ReplaySampler(short+[dict(short[0])])
    except ValueError: pass
    else: raise AssertionError('Duplicate rows accepted')
    try: ReplaySampler(short+[dict(short[0],ply=3,value=0.)])
    except ValueError: pass
    else: raise AssertionError('Contradictory outcomes accepted')
    return {'two_vs_102_rows':'episode draw share ~50%, row draw share ~98%',
            'measured_episode_draw_fraction':fraction,'measured_row_draw_fraction':row_fraction,
            'source_identity_censoring_partial_fifo_duplicate_checks':'passed'}
