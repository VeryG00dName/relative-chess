//! No per-leaf JSON: native traversal -> owned padded arrays -> native backup.
//!
//! Every method that does real work (search, packing, export, JSON) runs it
//! inside `py.detach`, so the GIL is held only to move finished buffers into
//! numpy. A second Python thread can therefore drive GPU inference for another
//! game group while this session searches.
use crate::packing::{self, Layout};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList},
};
use relative_chess::{
    batched_search::{self, Session, Work},
    chess::Position,
};

fn error(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}


fn layout(
    max_batch: usize,
    policy_cells: usize,
    trunk_overhead_cells: usize,
    compact_policy: bool,
) -> PyResult<Layout> {
    if max_batch == 0 {
        return Err(error("max_batch must be positive"));
    }
    Ok(Layout {
        policy_cells,
        trunk_overhead_cells,
        compact_policy,
    })
}

#[pyclass]
pub struct SearchSession {
    inner: Session,
    outstanding: std::collections::VecDeque<(u64, Vec<usize>)>,
}

/// Worker ownership independent of game-tree ownership. Dropping sessions
/// closes their trees; keeping this owner reuses the same native threads.
#[pyclass(weakref)]
pub struct WorkerPool {
    pool: batched_search::WorkerPool,
    threads: usize,
}

#[pymethods]
impl WorkerPool {
    #[new]
    #[pyo3(signature=(threads, private_pool=false))]
    fn new(py: Python<'_>, threads: usize, private_pool: bool) -> PyResult<Self> {
        let pool = py.detach(|| if private_pool {
            batched_search::private_pool(threads)
        } else {
            batched_search::search_pool(threads)
        }).map_err(error)?;
        Ok(Self { pool, threads })
    }
    #[getter]
    fn threads(&self) -> usize { self.threads }
}

impl SearchSession {
    fn emit<'py>(
        &mut self,
        py: Python<'py>,
        w: Work,
        max_batch: usize,
        layout: Layout,
    ) -> PyResult<Bound<'py, PyDict>> {
        if w.needs_response {
            self.outstanding.push_back((w.ticket, w.action_counts.clone()));
        }
        // On the session's own search workers, which are idle until the next advance.
        let inner = &self.inner;
        let packed = py.detach(move || inner.install(move || packing::pack(w, max_batch, layout)));
        packing::packed_to_py(py, packed)
    }
}

#[pymethods]
impl SearchSession {
    #[new]
    #[allow(clippy::too_many_arguments)] // Python constructor exposes independent optional search controls.
    #[pyo3(signature=(starts,seed=42,verify_mate=false,lazy=true,max_depth=128,use_fpu=true,search_threads=1,private_pool=false,
                      moves_left_slope=0.,moves_left_max=0.05,moves_left_threshold=0.75,draw_score=0.,twofold_draw=false,cpuct=1.5,fpu_reduction=0.25,
                      fpu_root_reduction=0.10,gumbel=false,gumbel_considered=16,gumbel_c_visit=50.,gumbel_c_scale=1.,
                      gumbel_base_considered=16,gumbel_piece_extra=0,worker_pool=None,line_policy=false,keep_answers=false))]
    fn new(
        py: Python<'_>,
        starts: &str,
        seed: u64,
        verify_mate: bool,
        lazy: bool,
        max_depth: usize,
        use_fpu: bool,
        search_threads: usize,
        private_pool: bool,
        moves_left_slope: f64,
        moves_left_max: f64,
        moves_left_threshold: f64,
        draw_score: f64,
        twofold_draw: bool,
        cpuct: f64,
        fpu_reduction: f64,
        fpu_root_reduction: f64,
        gumbel: bool,
        gumbel_considered: usize,
        gumbel_c_visit: f64,
        gumbel_c_scale: f64,
        gumbel_base_considered: usize,
        gumbel_piece_extra: usize,
        worker_pool: Option<PyRef<'_, WorkerPool>>,
        line_policy: bool,
        keep_answers: bool,
    ) -> PyResult<Self> {
        if !(cpuct.is_finite()
            && cpuct > 0.
            && fpu_reduction.is_finite()
            && fpu_root_reduction.is_finite())
        {
            return Err(error("cpuct must be positive and FPU reductions finite"));
        }
        if !draw_score.is_finite() || !(-1. ..=1.).contains(&draw_score) {
            return Err(error("draw_score must be in [-1, 1]"));
        }
        let starts = starts.to_owned();
        let retained = if let Some(owner) = worker_pool {
            if owner.threads != search_threads {
                return Err(error("Worker pool thread count differs from search_threads"));
            }
            Some(owner.pool.clone())
        } else { None };
        let inner = py
            .detach(move || {
                let positions: Vec<Position> =
                    serde_json::from_str(&starts).map_err(|e| e.to_string())?;
                let config = batched_search::Config {
                        seed,
                        verify_mate,
                        lazy,
                        line_policy,
                        keep_answers,
                        max_depth,
                        use_fpu,
                        moves_left_slope,
                        moves_left_max,
                        moves_left_threshold,
                        draw_score,
                        twofold_draw,
                        cpuct,
                        fpu_reduction,
                        fpu_root_reduction,
                        gumbel,
                        gumbel_considered,
                        gumbel_base_considered,
                        gumbel_piece_extra,
                        gumbel_c_visit,
                        gumbel_c_scale,
                        ..Default::default()
                    };
                match retained {
                    Some(pool) => Session::new_with_worker_pool(positions, config, pool),
                    None => Session::new_with_pool(positions, config, search_threads, private_pool),
                }
            })
            .map_err(error)?;
        Ok(Self {
            inner,
            outstanding: Default::default(),
        })
    }
    #[pyo3(signature=(max_batch=64,policy_cells=1<<20,trunk_overhead_cells=1<<16,compact_policy=false))]
    fn prepare<'py>(
        &mut self,
        py: Python<'py>,
        max_batch: usize,
        policy_cells: usize,
        trunk_overhead_cells: usize,
        compact_policy: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let layout = layout(
            max_batch,
            policy_cells,
            trunk_overhead_cells,
            compact_policy,
        )?;
        let w = py.detach(|| self.inner.prepare()).map_err(error)?;
        self.emit(py, w, max_batch, layout)
    }
    #[pyo3(signature=(active,max_batch=64,policy_cells=1<<20,trunk_overhead_cells=1<<16,compact_policy=false))]
    fn prepare_active<'py>(
        &mut self,
        py: Python<'py>,
        active: Vec<bool>,
        max_batch: usize,
        policy_cells: usize,
        trunk_overhead_cells: usize,
        compact_policy: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let layout = layout(
            max_batch,
            policy_cells,
            trunk_overhead_cells,
            compact_policy,
        )?;
        let w = py
            .detach(|| self.inner.prepare_active(active))
            .map_err(error)?;
        self.emit(py, w, max_batch, layout)
    }
    fn begin_eval(&mut self, py: Python<'_>, visits: u64, active: Vec<bool>) -> PyResult<()> {
        py.detach(|| self.inner.begin_eval(visits, active))
            .map_err(error)
    }
    fn begin(&mut self, py: Python<'_>, visits: u64, priors: Vec<Vec<f64>>) -> PyResult<()> {
        py.detach(|| self.inner.begin(visits, priors))
            .map_err(error)
    }
    fn begin_active(
        &mut self,
        py: Python<'_>,
        visits: u64,
        priors: Vec<Vec<f64>>,
        active: Vec<bool>,
    ) -> PyResult<()> {
        py.detach(|| self.inner.begin_active(visits, priors, active))
            .map_err(error)
    }
    /// Per-game visit targets; `leaves` (default 1 each) batches that many
    /// descents of a game per wave with unscored virtual visits. `gumbel`
    /// (Gumbel sessions): per game, one Gumbel value per root action (None:
    /// no root sampling); the roots must be fresh and `priors` the network's.
    #[pyo3(signature=(targets, priors, active, leaves=None, gumbel=None))]
    fn begin_active_targets(
        &mut self,
        py: Python<'_>,
        targets: Vec<u64>,
        priors: Vec<Vec<f64>>,
        active: Vec<bool>,
        leaves: Option<Vec<u32>>,
        gumbel: Option<Vec<Option<Vec<f64>>>>,
    ) -> PyResult<()> {
        let leaves = leaves.unwrap_or_else(|| vec![1; targets.len()]);
        py.detach(|| match gumbel {
            Some(noise) => self
                .inner
                .begin_active_gumbel(targets, priors, active, leaves, noise),
            None => self
                .inner
                .begin_active_leaves(targets, priors, active, leaves),
        })
        .map_err(error)
    }
    fn root_visits(&self) -> Vec<u64> {
        self.inner.roots.iter().map(|n| n.n).collect()
    }
    /// `ahead` allows one wave to be selected while the previous one is still outstanding.
    #[pyo3(signature=(max_batch=64,policy_cells=1<<20,trunk_overhead_cells=1<<16,compact_policy=false,ahead=false))]
    fn advance<'py>(
        &mut self,
        py: Python<'py>,
        max_batch: usize,
        policy_cells: usize,
        trunk_overhead_cells: usize,
        compact_policy: bool,
        ahead: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let layout = layout(
            max_batch,
            policy_cells,
            trunk_overhead_cells,
            compact_policy,
        )?;
        // Encoding and packing in one trip to the session's workers: each hand-over costs a wake-up.
        let inner_workers = self.inner.workers();
        let inner = &mut self.inner;
        let mut work = move || {
            let w = if ahead { inner.advance_ahead() } else { inner.advance() }?;
            let ticket = w.needs_response.then(|| (w.ticket, w.action_counts.clone()));
            Ok::<_, String>((ticket, packing::pack(w, max_batch, layout)))
        };
        let (ticket, packed) = py
            .detach(move || match inner_workers {
                Some(pool) => pool.install(work),
                None => work(),
            })
            .map_err(error)?;
        self.outstanding.extend(ticket);
        packing::packed_to_py(py, packed)
    }
    /// End a started search before its visit targets; every wave must have been answered.
    fn halt(&mut self) -> PyResult<()> {
        self.inner.halt().map_err(error)
    }
    #[pyo3(signature=(moves,reuse=true))]
    fn accept_moves(&mut self, py: Python<'_>, moves: &str, reuse: bool) -> PyResult<String> {
        let moves = moves.to_owned();
        py.detach(|| -> Result<String, String> {
            let moves: Vec<Option<batched_search::PlayedMove>> =
                serde_json::from_str(&moves).map_err(|e| e.to_string())?;
            let result = self.inner.accept_moves(moves, reuse)?;
            serde_json::to_string(&result).map_err(|e| e.to_string())
        })
        .map_err(error)
    }
    /// Load new games into finished slots (rolling refill). Each entry is a
    /// start position or null to keep that slot; replaced slots get fresh trees.
    fn replace_roots(&mut self, py: Python<'_>, positions: &str) -> PyResult<()> {
        let positions = positions.to_owned();
        py.detach(|| -> Result<(), String> {
            let positions: Vec<Option<Position>> =
                serde_json::from_str(&positions).map_err(|e| e.to_string())?;
            self.inner.replace_roots(positions)
        })
        .map_err(error)
    }
    fn eval_results(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| -> Result<String, String> {
            serde_json::to_string(&self.inner.eval_results()?).map_err(|e| e.to_string())
        })
        .map_err(error)
    }
    #[pyo3(signature=(ticket, priors, values, moves_left=None, draws=None))]
    fn submit(
        &mut self,
        py: Python<'_>,
        ticket: u64,
        priors: PyReadonlyArray2<'_, f32>,
        values: PyReadonlyArray1<'_, f32>,
        moves_left: Option<PyReadonlyArray1<'_, f32>>,
        draws: Option<PyReadonlyArray1<'_, f32>>,
    ) -> PyResult<()> {
        let (expected, counts) = self
            .outstanding
            .front()
            .ok_or_else(|| error("No outstanding work"))?;
        if *expected != ticket {
            return Err(error("Stale ticket"));
        }
        if priors.shape()[0] != counts.len()
            || values.len() != counts.len()
            || moves_left.as_ref().is_some_and(|m| m.len() != counts.len())
            || draws.as_ref().is_some_and(|d| d.len() != counts.len())
            || counts.iter().any(|&a| a > priors.shape()[1])
        {
            return Err(error("Wrong prediction array shape"));
        }
        let p = priors.as_array();
        let v = values.as_slice()?;
        let m: Vec<f64> = match &moves_left {
            Some(m) => m.as_slice()?.iter().map(|&x| f64::from(x)).collect(),
            None => vec![0.; counts.len()],
        };
        let d: Vec<f64> = match &draws {
            Some(d) => d.as_slice()?.iter().map(|&x| f64::from(x)).collect(),
            None => vec![0.; counts.len()],
        };
        let predictions = counts
            .iter()
            .enumerate()
            .map(|(i, &a)| {
                (
                    (0..a).map(|j| f64::from(p[[i, j]])).collect(),
                    f64::from(v[i]),
                    m[i],
                    d[i],
                )
            })
            .collect();
        py.detach(|| self.inner.submit(ticket, predictions))
            .map_err(error)?;
        self.outstanding.pop_front();
        Ok(())
    }
    fn promote(&mut self, py: Python<'_>, indices: Vec<Option<usize>>) -> PyResult<()> {
        py.detach(|| self.inner.promote(indices)).map_err(error)
    }
    #[pyo3(signature=(tensors=false,active=None))]
    fn roots(&self, py: Python<'_>, tensors: bool, active: Option<Vec<bool>>) -> PyResult<String> {
        if active
            .as_ref()
            .is_some_and(|m| m.len() != self.inner.roots.len())
        {
            return Err(error("Root metadata mask length mismatch"));
        }
        py.detach(|| -> Result<String, String> {
            let result: Result<Vec<_>, String> = self.inner.roots.iter().enumerate().map(|(i, n)| {
                if active.as_ref().is_some_and(|m| !m[i]) {
                    return Ok(serde_json::Value::Null);
                }
                let mut record = serde_json::json!({"position":n.position,"status":n.status,
                    "actions":n.actions.as_slice(),"mate_in_one":n.mate,"value_only":!n.initialized,
                    "priors":n.priors.as_slice(),"estimate":n.estimate,"n":n.n,"w":n.w,
                    "counts":n.children.iter().map(|c|c.as_ref().map_or(0,|n|n.n)).collect::<Vec<_>>()});
                if tensors {
                    record["tensors"] = serde_json::to_value(self.inner.export(i)?.tensors)
                        .map_err(|e| e.to_string())?;
                }
                Ok(record)
            }).collect();
            serde_json::to_string(&result?).map_err(|e| e.to_string())
        })
        .map_err(error)
    }
    /// Compact per-root decision records (no tensors, no action JSON): exact
    /// position, status, visits, child visit counts and the action digest.
    #[pyo3(signature=(active=None))]
    fn root_records(&self, py: Python<'_>, active: Option<Vec<bool>>) -> PyResult<String> {
        if active
            .as_ref()
            .is_some_and(|m| m.len() != self.inner.roots.len())
        {
            return Err(error("Root record mask length mismatch"));
        }
        py.detach(|| {
            let records: Vec<_> = self
                .inner
                .roots
                .iter()
                .enumerate()
                .map(|(i, n)| {
                    if active.as_ref().is_some_and(|m| !m[i]) {
                        return serde_json::Value::Null;
                    }
                    let digest = n.action_digest;
                    // Values are for the root's side to move; a child's mean is
                    // negated to the parent's view (None when unvisited).
                    let mean = |w: f64, n: u64| (n > 0).then(|| w / n as f64);
                    // Gumbel searches: the improved policy (training target), the
                    // search's move and how many moves were sampled.
                    let gumbel = self.inner.gumbel_result(i).map(|(policy, action, considered)| {
                        serde_json::json!({"policy": policy, "action": action, "considered": considered})
                    });
                    serde_json::json!({"position": n.position, "status": n.status, "n": n.n, "gumbel": gumbel,
                        "counts": n.children.iter().map(|c| c.as_ref().map_or(0, |c| c.n)).collect::<Vec<_>>(),
                        "values": n.children.iter().map(|c| c.as_ref().and_then(|c| mean(-c.w, c.n))).collect::<Vec<_>>(),
                        // Each visited child's averaged draw probability (with `values`, its searched WDL).
                        "draws": n.children.iter().map(|c| c.as_ref().filter(|c| c.n > 0).map(|c| c.mean_draw())).collect::<Vec<_>>(),
                        "utilities": n.children.iter().map(|c| c.as_ref().filter(|c|c.n>0)
                            .map(|c|batched_search::utility(self.inner.config(),n,c))).collect::<Vec<_>>(),
                        "q": mean(n.w, n.n), "estimate": n.estimate, "draw": n.mean_draw(),
                        "action_digest": format!("{digest:016x}"), "action_count": n.actions.len(),
                        "moves_left": n.mean_moves_left()})
                })
                .collect();
            serde_json::to_string(&records)
        })
        .map_err(error)
    }

    /// Complete web inspection, separate from training's compact root records.
    /// Zero limits mean all available choices / searched continuation.
    #[pyo3(signature=(root=0,top=0,lines=3,pv_plies=24,line_mode="branches",line_offset=0))]
    fn inspect_search(
        &self,
        py: Python<'_>,
        root: usize,
        top: usize,
        lines: usize,
        pv_plies: usize,
        line_mode: &str,
        line_offset: usize,
    ) -> PyResult<String> {
        py.detach(|| -> Result<String, String> {
            let results = self.inner.eval_results()?;
            let n = self.inner.roots.get(root).ok_or("Invalid root")?;
            let chosen = results[root].mv.and_then(|mv| n.actions.iter().position(|a| a.mv == mv));
            let gumbel = self.inner.gumbel_result(root);
            let mut order: Vec<usize> = (0..n.actions.len()).collect();
            let count = |i: usize| n.children[i].as_ref().map_or(0, |c| c.n);
            let score = |i:usize| n.children[i].as_ref().filter(|c|c.n>0)
                .map_or(f64::NEG_INFINITY,|c|batched_search::utility(self.inner.config(),n,c));
            order.sort_by(|&a,&b| count(b).cmp(&count(a)).then(score(b).total_cmp(&score(a)))
                          .then(n.priors[b].total_cmp(&n.priors[a])).then(a.cmp(&b)));
            let candidates: Vec<_> = order.iter().take(if top == 0 {usize::MAX} else {top}).map(|&i| {
                let a = &n.actions[i];
                serde_json::json!({"id": i, "mv": a.mv, "piece_id": a.piece_id,
                    "gives_check": a.gives_check, "capture": a.capture, "visits": count(i),
                    "q": n.children[i].as_ref().filter(|c| c.n > 0).map(|c| -c.mean()),
                    "prior": n.priors[i], "improved": gumbel.as_ref().map(|g| g.0[i])})
            }).collect();
            let mut inspected = relative_chess::search_inspection::variations(
                n, self.inner.config(), chosen, line_mode, lines, pv_plies, line_offset)?;
            let tree = relative_chess::search_inspection::tree_stats(n);
            for (key, value) in tree.as_object().unwrap() { inspected[key] = value.clone(); }
            inspected["candidates"] = serde_json::json!(candidates);
            inspected["chosen_action"] = serde_json::json!(chosen);
            inspected["action_count"] = n.actions.len().into();
            inspected["root_expanded"] = order.iter().filter(|&&i| count(i)>0).count().into();
            inspected["candidate_limit"] = top.into();
            inspected["line_limit"] = lines.into();
            inspected["pv_plies_limit"] = pv_plies.into();
            inspected["depth_limit_plies"] = self.inner.config().max_depth.into();
            inspected["candidates_complete"] = (top==0 || top>=n.actions.len()).into();
            Ok(inspected.to_string())
        }).map_err(error)
    }
    /// The concrete move of the chosen action per root (None keeps the slot).
    fn root_moves(&self, indices: Vec<Option<usize>>) -> PyResult<String> {
        if indices.len() != self.inner.roots.len() {
            return Err(error("Root move index length mismatch"));
        }
        let moves: Result<Vec<_>, String> = self
            .inner
            .roots
            .iter()
            .zip(&indices)
            .map(|(n, index)| {
                index
                    .map(|i| {
                        n.actions
                            .get(i)
                            .map(|a| a.mv)
                            .ok_or("Action index out of range".to_string())
                    })
                    .transpose()
            })
            .collect();
        serde_json::to_string(&moves.map_err(error)?).map_err(error)
    }
    fn root_priors(&self) -> Vec<Vec<f64>> {
        self.inner.roots.iter().map(|n| n.priors.to_vec()).collect()
    }
    fn active_mask(&self) -> Vec<bool> {
        self.inner
            .roots
            .iter()
            .map(|n| n.status.state == "playing")
            .collect()
    }
    fn terminal_values(&self) -> Vec<Option<f64>> {
        self.inner
            .roots
            .iter()
            .map(|n| {
                if n.status.state == "playing" {
                    None
                } else {
                    Some(match &n.status.winner {
                        None => 0.0,
                        Some(w) => {
                            if *w == n.position.turn {
                                1.0
                            } else {
                                -1.0
                            }
                        }
                    })
                }
            })
            .collect()
    }
    fn debug_trees(&self) -> PyResult<String> {
        fn tree(n: &batched_search::Node) -> serde_json::Value {
            serde_json::json!({"n":n.n,"w":n.w,"estimate":n.estimate,
                "initialized":n.initialized,"priors":n.priors.as_slice(),
                "children":n.children.iter().enumerate().filter_map(|(i,n)|n.as_ref().map(|n|(i.to_string(),tree(n))))
                    .collect::<serde_json::Map<_,_>>()})
        }
        serde_json::to_string(&self.inner.roots.iter().map(|n| tree(n)).collect::<Vec<_>>())
            .map_err(error)
    }
    #[pyo3(signature=(active=None,full_policy=None))]
    fn root_items<'py>(
        &self,
        py: Python<'py>,
        active: Option<Vec<bool>>,
        full_policy: Option<Vec<bool>>,
    ) -> PyResult<Bound<'py, PyList>> {
        if active
            .as_ref()
            .is_some_and(|mask| mask.len() != self.inner.roots.len())
        {
            return Err(error("Root export mask length mismatch"));
        }
        if full_policy
            .as_ref()
            .is_some_and(|mask| mask.len() != self.inner.roots.len())
        {
            return Err(error("Policy export mask length mismatch"));
        }
        // Tensor export, metadata JSON and array building per root are the
        // expensive part; do them all without the GIL.
        let exported = py
            .detach(|| -> Result<Vec<_>, String> {
                self.inner
                    .roots
                    .iter()
                    .enumerate()
                    .map(|(index, node)| {
                        if active.as_ref().is_some_and(|mask| !mask[index]) {
                            return Ok(None);
                        }
                        let value_only = full_policy.as_ref().is_some_and(|mask| !mask[index]);
                        let item = if value_only {
                            self.inner.export_value(index)?
                        } else {
                            self.inner.export(index)?
                        };
                        let counts: Vec<u64> = node
                            .children
                            .iter()
                            .map(|c| c.as_ref().map_or(0, |n| n.n))
                            .collect();
                        Ok(Some((crate::encoded_parts(item), node.n, counts)))
                    })
                    .collect()
            })
            .map_err(error)?;
        let result = PyList::empty(py);
        for entry in exported {
            match entry {
                None => result.append(py.None())?,
                Some((parts, visits, counts)) => {
                    let (metadata, arrays) = crate::parts_to_py(py, parts)?;
                    result.append((metadata, arrays, visits, counts))?;
                }
            }
        }
        Ok(result)
    }
    fn stats(&self) -> PyResult<String> {
        let mut stats = serde_json::to_value(&self.inner.stats).map_err(error)?;
        stats["encodings"] = self.inner.encodings.into();
        stats["mate_checks"] = self.inner.mate_checks.into();
        stats["mate_witnesses"] = self.inner.mate_witnesses.into();
        stats["mate_check_seconds"] = self.inner.mate_check_seconds.into();
        (stats["reused_values"], stats["reused_policies"]) = {
            let (values, policies) = self.inner.answers_reused();
            (values.into(), policies.into())
        };
        serde_json::to_string(&stats).map_err(error)
    }
    fn finish_search(&mut self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.finish_search()).map_err(error)
    }
    fn close(&mut self) {
        self.inner.close();
        self.outstanding.clear();
    }
}
