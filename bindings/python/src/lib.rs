//! Owned numeric feature transport and a batched native PUCT session.
mod packing;
mod session;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList},
};
use relative_chess::{actions::ActionConfig, neural};

#[pyfunction]
fn encode<'py>(py: Python<'py>, requests: &str, seed: u64) -> PyResult<Bound<'py, PyList>> {
    let requests = requests.to_owned();
    let config = ActionConfig {
        seed,
        ..ActionConfig::default()
    };
    // Parsing, rules, encoding and array building all run without the GIL.
    let parts = py
        .detach(move || -> Result<Vec<_>, String> {
            let items: Vec<neural::Input> =
                serde_json::from_str(&requests).map_err(|e| e.to_string())?;
            Ok(neural::batch(items, config)?
                .into_iter()
                .map(encoded_parts)
                .collect())
        })
        .map_err(PyValueError::new_err)?;
    let result = PyList::empty(py);
    for part in parts {
        result.append(parts_to_py(py, part)?)?;
    }
    Ok(result)
}

fn line_row(
    position: &relative_chess::chess::Position,
    actions: &[relative_chess::actions::Action],
    from: &[usize],
    in_check: bool,
) -> Result<Vec<packing::Array>, String> {
    use packing::{Array, Buffer};
    use relative_chess::line_policy::{self, CONTACTS, GEOMETRY_DIM};
    let f = line_policy::encode(position, actions, from, in_check)?;
    let (a, r, n) = (actions.len(), f.records.len(), f.lift.len());
    let wide = |v: &[[u16; 4]]| Buffer::I64(v.iter().flatten().map(|&x| x as i64).collect());
    Ok(vec![
        Array { name: "records", shape: vec![r, 4], data: Buffer::I64(f.records.iter().flatten().map(|&x| x as i64).collect()) },
        Array { name: "lift", shape: vec![n, 4], data: wide(&f.lift) },
        Array { name: "lines", shape: vec![a, 4], data: wide(&f.lines) },
        Array { name: "capture", shape: vec![a], data: Buffer::I64(f.capture.iter().map(|&x| x as i64).collect()) },
        Array { name: "contacts", shape: vec![a, CONTACTS], data: Buffer::I64(f.contacts.iter().flatten().map(|&x| x as i64).collect()) },
        Array { name: "geometry", shape: vec![a, GEOMETRY_DIM], data: Buffer::F32(f.geometry.into_iter().flatten().collect()) },
    ])
}

/// Replay positions -> (action digest or None, action count, training arrays).
/// Relations stay raw int8 [.., 16]; collation scales them. Runs without the GIL.
#[pyfunction]
/// With `lines`, rows with moves also carry the line policy head's inputs (src/line_policy.rs).
#[pyo3(signature=(requests, seed, threads=1, lines=false))]
fn encode_rows<'py>(
    py: Python<'py>,
    requests: &str,
    seed: u64,
    threads: usize,
    lines: bool,
) -> PyResult<Bound<'py, PyList>> {
    use packing::{Array, Buffer};
    let requests = requests.to_owned();
    let config = ActionConfig {
        seed,
        describe: false,
        ..ActionConfig::default()
    };
    let rows = py
        .detach(move || -> Result<Vec<_>, String> {
            let items: Vec<neural::Input> =
                serde_json::from_str(&requests).map_err(|e| e.to_string())?;
            Ok(neural::encode_rows(items, config, threads)?
                .into_iter()
                .map(|item| {
                    let digest = (!item.value_only).then(|| {
                        format!(
                            "{:016x}",
                            neural::action_digest(item.actions.iter().map(|a| a.id.as_str()))
                        )
                    });
                    let t = item.tensors;
                    let line_arrays = if lines && !item.value_only {
                        line_row(&item.position, &item.actions, &t.from_indices, item.status.in_check)?
                    } else {
                        vec![]
                    };
                    let (n, a) = (t.pieces.len(), t.actions.len());
                    let rel = |rows: neural::Rows<[i8; neural::RELATIVE_DIM]>| -> Vec<i8> {
                        rows.into_flat().into_iter().flatten().collect()
                    };
                    let mut arrays = vec![
                        Array { name: "proximity", shape: vec![n,n], data: Buffer::F32(t.proximity.into_flat()) },
                        Array { name: "destination_approach", shape: vec![a,n,2],
                                data: Buffer::F32(t.destination_approach.into_flat().into_iter().flatten().collect()) },
                        Array {
                            name: "pieces",
                            shape: vec![n, neural::PIECE_DIM],
                            data: Buffer::F32(t.pieces.into_iter().flatten().collect()),
                        },
                        Array {
                            name: "relations",
                            shape: vec![n, n, neural::RELATIVE_DIM],
                            data: Buffer::I8(rel(t.relations)),
                        },
                        Array {
                            name: "global",
                            shape: vec![neural::GLOBAL_DIM],
                            data: Buffer::F32(t.global),
                        },
                        Array {
                            name: "actions",
                            shape: vec![a, relative_chess::features::ACTION_DIM],
                            data: Buffer::F32(t.actions.into_flat()),
                        },
                        Array {
                            name: "destinations",
                            shape: vec![a, n, 5],
                            data: Buffer::I8(
                                t.destinations
                                    .into_flat()
                                    .iter()
                                    .flat_map(packing::relation_packet)
                                    .collect(),
                            ),
                        },
                        Array {
                            name: "from_indices",
                            shape: vec![a],
                            data: Buffer::I64(
                                t.from_indices.into_iter().map(|i| i as i64).collect(),
                            ),
                        },
                    ];
                    arrays.extend(line_arrays);
                    Ok((digest, a, arrays))
                })
                .collect::<Result<Vec<_>, String>>()?)
        })
        .map_err(PyValueError::new_err)?;
    let result = PyList::empty(py);
    for (digest, count, arrays) in rows {
        result.append((digest, count, packing::arrays_to_py(py, arrays)?))?;
    }
    Ok(result)
}

/// The network changed: sessions with `keep_answers` drop what they kept before their next search.
#[pyfunction]
fn forget_answers() {
    relative_chess::batched_search::forget_answers()
}
/// (values queued for background freeing, values freed) since start; the
/// difference is memory still waiting to be released.
#[pyfunction]
fn deferred_drops() -> (u64, u64) {
    relative_chess::batched_search::deferred_drops()
}

/// (search nodes alive in every session, per-action policy slots, ~72 B each).
#[pyfunction]
fn live_tree() -> (i64, i64) {
    relative_chess::batched_search::live_tree()
}

#[pyfunction]
fn action_digest(ids: Vec<String>) -> String {
    format!(
        "{:016x}",
        neural::action_digest(ids.iter().map(String::as_str))
    )
}

/// Metadata JSON, tensor schema and owned arrays for one encoded position.
/// Pure Rust: callers run it inside `py.detach`.
pub(crate) struct EncodedParts {
    metadata: String,
    schema: u8,
    arrays: Vec<packing::Array>,
}

pub(crate) fn encoded_parts(item: neural::Encoded) -> EncodedParts {
    use packing::{Array, Buffer};
    let neural::Encoded {
        tensors,
        value_only,
        mate_in_one,
        mate_checks,
        mate_check_ms,
        position,
        status,
        actions,
        generation,
    } = item;
    let metadata = serde_json::json!({"value_only":value_only,
            "mate_in_one":mate_in_one,"mate_checks":mate_checks,"mate_check_ms":mate_check_ms,
            "position":position,"status":status,"actions":actions,"generation":generation})
    .to_string();
    let n = tensors.pieces.len();
    let a = tensors.actions.len();
    let flat = |rows: neural::Rows<[i8; neural::RELATIVE_DIM]>| -> Vec<f32> {
        rows.into_flat()
            .into_iter()
            .flatten()
            .map(f32::from)
            .collect()
    };
    let arrays = vec![
        Array { name: "proximity", shape: vec![n,n], data: Buffer::F32(tensors.proximity.into_flat()) },
        Array { name: "destination_approach", shape: vec![a,n,2],
                data: Buffer::F32(tensors.destination_approach.into_flat().into_iter().flatten().collect()) },
        Array {
            name: "pieces",
            shape: vec![n, neural::PIECE_DIM],
            data: Buffer::F32(tensors.pieces.into_iter().flatten().collect()),
        },
        Array {
            name: "relations",
            shape: vec![n, n, neural::RELATIVE_DIM],
            data: Buffer::F32(flat(tensors.relations)),
        },
        Array {
            name: "global",
            shape: vec![neural::GLOBAL_DIM],
            data: Buffer::F32(tensors.global),
        },
        Array {
            name: "actions",
            shape: vec![a, relative_chess::features::ACTION_DIM],
            data: Buffer::F32(tensors.actions.into_flat()),
        },
        Array {
            name: "destinations",
            shape: vec![a, n, neural::RELATIVE_DIM],
            data: Buffer::F32(flat(tensors.destinations)),
        },
        Array {
            name: "from_indices",
            shape: vec![a],
            data: Buffer::I64(tensors.from_indices.into_iter().map(|i| i as i64).collect()),
        },
    ];
    EncodedParts {
        metadata,
        schema: tensors.schema,
        arrays,
    }
}

pub(crate) fn parts_to_py<'py>(
    py: Python<'py>,
    parts: EncodedParts,
) -> PyResult<(String, Bound<'py, PyDict>)> {
    let data = packing::arrays_to_py(py, parts.arrays)?;
    data.set_item("schema", parts.schema)?;
    Ok((parts.metadata, data))
}

#[pymodule]
fn relative_chess_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<session::WorkerPool>()?;
    m.add("TRANSPORT_SCHEMA", 1)?;
    m.add("TENSOR_SCHEMA", relative_chess::neural::SCHEMA)?;
    m.add(
        "RESOLVER_VERSION",
        relative_chess::actions::RESOLVER_VERSION,
    )?;
    m.add("RULES_VERSION", relative_chess::material::RULES_VERSION)?;
    m.add_function(wrap_pyfunction!(encode, m)?)?;
    m.add_function(wrap_pyfunction!(encode_rows, m)?)?;
    m.add_function(wrap_pyfunction!(action_digest, m)?)?;
    m.add_function(wrap_pyfunction!(deferred_drops, m)?)?;
    m.add_function(wrap_pyfunction!(forget_answers, m)?)?;
    m.add_function(wrap_pyfunction!(live_tree, m)?)?;
    // Replay rows hold positions + action digests; tensors are re-encoded.
    m.add("REPLAY_SCHEMA", 2)?;
    m.add("SEARCH_SCHEMA", 1)?;
    m.add("EVAL_SEARCH_SCHEMA", 1)?;
    // Gumbel search (Sequential Halving at the root, improved-policy targets).
    // 2: several leaves per wave go to different sampled moves, one in flight per
    // move's subtree (trees as in the one-leaf search); 1 let leaves share subtrees.
    m.add("GUMBEL_SEARCH", 2)?;
    m.add("GUMBEL_PIECE_COVERAGE", 1)?;
    // 4: bucketed trunk/policy groups only (raw int8 relations); legacy layouts removed.
    m.add("INFERENCE_SCHEMA", 4)?;
    m.add("WEB_INSPECTION_SCHEMA", 1)?;
    m.add("COMPACT_POLICY_TRANSPORT", 2)?;
    m.add("LINE_POLICY", 1)?;
    m.add("KEEP_ANSWERS", 1)?;
    m.add("ADVANCE_AHEAD", 2)?; // 2: with halt()
    // Sessions expose replace_roots (slot refill) and release the GIL while packing.
    m.add("REFILL_SCHEMA", 1)?;
    m.add("TRAIN_SEARCH_SCHEMA", 1)?;
    m.add(
        "MAX_SEARCH_GAMES",
        relative_chess::batched_search::MAX_GAMES,
    )?;
    m.add(
        "MAX_SEARCH_THREADS",
        relative_chess::batched_search::MAX_SEARCH_THREADS,
    )?;
    m.add_class::<session::SearchSession>()?;
    Ok(())
}
