//! Pure-Rust packing of inference work into padded arrays.
//!
//! Everything here runs without the GIL (`py.detach`): only the final move of
//! the finished buffers into numpy arrays touches Python. That lets one Python
//! thread drive the GPU while another game group's native search and packing
//! proceed in parallel.
//!
//! One layout ("bucketed"): relation features travel as their raw int8 values
//! (the network divides by the same SCALE on the device) and the two padding
//! problems are decoupled: trunk groups are chunked by piece count, policy
//! groups by action count under a cell budget, so one 3,000-action position
//! no longer pads a whole chunk.
use numpy::{
    IntoPyArray,
    ndarray::{ArrayD, IxDyn},
};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList},
};
use relative_chess::rayon::{self, prelude::*};
use relative_chess::{
    batched_search::Work,
    features::ACTION_DIM,
    line_policy::{CONTACTS, FEATURE_DIM},
    neural,
};

const REL: usize = neural::RELATIVE_DIM;

pub enum Buffer {
    F32(Vec<f32>),
    I8(Vec<i8>),
    /// bfloat16 bit patterns (numpy has no such type).
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    Bool(Vec<bool>),
}
pub struct Array {
    pub name: &'static str,
    pub shape: Vec<usize>,
    pub data: Buffer,
}
pub struct Group {
    pub indices: Vec<usize>,
    /// Padded piece count for a bucketed policy group (its destination width).
    pub pieces: usize,
    pub arrays: Vec<Array>,
}
#[derive(Clone, Copy)]
pub struct Layout {
    pub policy_cells: usize,
    pub trunk_overhead_cells: usize,
    pub compact_policy: bool,
}
pub struct Packed {
    pub ticket: u64,
    pub done: bool,
    pub needs_response: bool,
    pub counts: Vec<usize>,
    pub has_work: bool,
    pub trunk_groups: Vec<Group>,
    pub policy_groups: Vec<Group>,
}

fn max_pieces(items: &[neural::Tensors], indices: &[usize]) -> usize {
    indices
        .iter()
        .map(|&i| items[i].pieces.len())
        .max()
        .unwrap_or(0)
}

#[inline]
fn put(buffer: &mut [i8], base: usize, rel: &[i8; REL]) {
    buffer[base..base + REL].copy_from_slice(rel);
}

pub fn relation_packet(r: &[i8; REL]) -> [i8; 5] {
    [
        r[8],
        r[9],
        r[12],
        r[13],
        // Bits 4-7 are the x-ray bits (bit 7 is the sign bit; decoders mask after an
        // arithmetic shift, so the packet stays lossless).
        r[7] | (r[10] << 1) | (r[14] << 2) | (r[15] << 3) | (r[16] << 4) | (r[17] << 5) | (r[18] << 6)
            | (r[19] << 7),
    ]
}

pub fn trunk_arrays(items: &[neural::Tensors], indices: &[usize]) -> (usize, Vec<Array>) {
    let b = indices.len();
    let n = max_pieces(items, indices);
    let mut pieces = vec![0.; b * n * neural::PIECE_DIM];
    let mut relations = vec![0i8; b * n * n * REL];
    let mut proximity = vec![0.; b * n * n];
    let mut global = vec![0.; b * neural::GLOBAL_DIM];
    let mut mask = vec![false; b * n];
    // One row's slices of every buffer; rows are disjoint, so they fill in parallel.
    type Row<'a> = (usize, ((((&'a mut [f32], &'a mut [i8]), &'a mut [f32]), &'a mut [f32]), &'a mut [bool]));
    let fill = |(row, ((((pieces, relations), proximity), global), mask)): Row| {
        let t = &items[indices[row]];
        global.copy_from_slice(&t.global);
        for (j, p) in t.pieces.iter().enumerate() {
            pieces[j * neural::PIECE_DIM..(j + 1) * neural::PIECE_DIM].copy_from_slice(p);
            mask[j] = true;
            for (k, rel) in t.relations[j].iter().enumerate() {
                put(relations, (j * n + k) * REL, rel);
                proximity[j * n + k] = t.proximity[j][k];
            }
        }
    };
    if n > 0 {
        if rayon::current_thread_index().is_some() {
            pieces.par_chunks_mut(n * neural::PIECE_DIM).zip(relations.par_chunks_mut(n * n * REL))
                .zip(proximity.par_chunks_mut(n * n)).zip(global.par_chunks_mut(neural::GLOBAL_DIM))
                .zip(mask.par_chunks_mut(n)).enumerate().for_each(fill);
        } else {
            pieces.chunks_mut(n * neural::PIECE_DIM).zip(relations.chunks_mut(n * n * REL))
                .zip(proximity.chunks_mut(n * n)).zip(global.chunks_mut(neural::GLOBAL_DIM))
                .zip(mask.chunks_mut(n)).enumerate().for_each(fill);
        }
    }
    let arrays = vec![
        Array { name: "proximity", shape: vec![b,n,n], data: Buffer::F32(proximity) },
        Array {
            name: "pieces",
            shape: vec![b, n, neural::PIECE_DIM],
            data: Buffer::F32(pieces),
        },
        Array {
            name: "relations",
            shape: vec![b, n, n, REL],
            data: Buffer::I8(relations),
        },
        Array {
            name: "global",
            shape: vec![b, neural::GLOBAL_DIM],
            data: Buffer::F32(global),
        },
        Array {
            name: "piece_mask",
            shape: vec![b, n],
            data: Buffer::Bool(mask),
        },
    ];
    (n, arrays)
}

pub fn policy_arrays(
    items: &[neural::Tensors],
    indices: &[usize],
    n: usize,
    compact: bool,
) -> Vec<Array> {
    let b = indices.len();
    let a = indices
        .iter()
        .map(|&i| items[i].actions.len())
        .max()
        .unwrap_or(0)
        .max(1);
    if compact {
        return compact_policy_arrays(items, indices, a, n);
    }
    let mut actions = vec![0.; b * a * ACTION_DIM];
    let mut destinations = vec![0i8; b * a * n * REL];
    let mut destination_approach = vec![0.; b * a * n * 2];
    let mut origins = vec![0i64; b * a];
    let mut mask = vec![false; b * a];
    for (row, &index) in indices.iter().enumerate() {
        let t = &items[index];
        for (j, features) in t.actions.iter().enumerate() {
            actions[(row * a + j) * ACTION_DIM..(row * a + j + 1) * ACTION_DIM]
                .copy_from_slice(features);
            mask[row * a + j] = true;
            origins[row * a + j] = t.from_indices[j] as i64;
            for (k, relation) in t.destinations[j].iter().enumerate() {
                put(&mut destinations, ((row * a + j) * n + k) * REL, relation);
                let base = ((row * a + j) * n + k) * 2;
                destination_approach[base..base+2].copy_from_slice(&t.destination_approach[j][k]);
            }
        }
    }
    vec![
        Array { name: "destination_approach", shape: vec![b,a,n,2], data: Buffer::F32(destination_approach) },
        Array {
            name: "actions",
            shape: vec![b, a, ACTION_DIM],
            data: Buffer::F32(actions),
        },
        Array {
            name: "destinations",
            shape: vec![b, a, n, REL],
            data: Buffer::I8(destinations),
        },
        Array {
            name: "from_indices",
            shape: vec![b, a],
            data: Buffer::I64(origins),
        },
        Array {
            name: "action_mask",
            shape: vec![b, a],
            data: Buffer::Bool(mask),
        },
    ]
}

fn compact_policy_arrays(
    items: &[neural::Tensors],
    indices: &[usize],
    max_actions: usize,
    max_pieces: usize,
) -> Vec<Array> {
    // Four clipped offsets and four flags reconstruct all 16 exact relation
    // features. Omit padding from the wire; GPU expansion restores the same
    // dense shapes, values and zero padding before any model operation.
    // Rows are laid out back to back (row_meta holds each row's action and pair offsets);
    // with the offsets known up front, each row fills its own slices, in parallel when
    // running in a search pool.
    let mut rows = Vec::with_capacity(indices.len() * 4);
    let (mut actions_len, mut pairs) = (0usize, 0usize);
    let mut spans = Vec::with_capacity(indices.len());
    for &i in indices {
        let t = &items[i];
        let row_pairs: usize = t.destinations.iter().map(|d| d.len()).sum();
        rows.extend_from_slice(&[
            t.actions.len() as i64,
            t.pieces.len() as i64,
            actions_len as i64,
            pairs as i64,
        ]);
        spans.push((i, t.actions.len(), row_pairs));
        actions_len += t.actions.len();
        pairs += row_pairs;
    }
    let mut actions = vec![0f32; actions_len * ACTION_DIM];
    let mut destinations = vec![0i8; pairs * 5];
    let mut destination_approach = vec![0f32; pairs * 2];
    let mut origins = vec![0i64; actions_len];
    let mut parts = Vec::with_capacity(spans.len());
    let (mut rest_a, mut rest_d) = (&mut actions[..], &mut destinations[..]);
    let (mut rest_p, mut rest_o) = (&mut destination_approach[..], &mut origins[..]);
    for &(i, a, p) in &spans {
        let (x, tail) = std::mem::take(&mut rest_a).split_at_mut(a * ACTION_DIM);
        rest_a = tail;
        let (d, tail) = std::mem::take(&mut rest_d).split_at_mut(p * 5);
        rest_d = tail;
        let (ap, tail) = std::mem::take(&mut rest_p).split_at_mut(p * 2);
        rest_p = tail;
        let (o, tail) = std::mem::take(&mut rest_o).split_at_mut(a);
        rest_o = tail;
        parts.push((i, x, d, ap, o));
    }
    let fill = |(i, x, d, ap, o): (usize, &mut [f32], &mut [i8], &mut [f32], &mut [i64])| {
        let t = &items[i];
        let mut q = 0;
        for (j, features) in t.actions.iter().enumerate() {
            x[j * ACTION_DIM..(j + 1) * ACTION_DIM].copy_from_slice(features);
            o[j] = t.from_indices[j] as i64;
            for (k, relation) in t.destinations[j].iter().enumerate() {
                d[q * 5..q * 5 + 5].copy_from_slice(&relation_packet(relation));
                ap[q * 2..q * 2 + 2].copy_from_slice(&t.destination_approach[j][k]);
                q += 1;
            }
        }
    };
    if rayon::current_thread_index().is_some() {
        parts.into_par_iter().for_each(fill);
    } else {
        parts.into_iter().for_each(fill);
    }
    vec![
        Array { name: "destination_approach", shape: vec![pairs,2], data: Buffer::F32(destination_approach) },
        Array {
            name: "actions",
            shape: vec![actions_len, ACTION_DIM],
            data: Buffer::F32(actions),
        },
        Array {
            name: "destinations",
            shape: vec![pairs, 5],
            data: Buffer::I8(destinations),
        },
        Array {
            name: "from_indices",
            shape: vec![actions_len],
            data: Buffer::I64(origins),
        },
        Array {
            name: "row_meta",
            shape: vec![indices.len(), 4],
            data: Buffer::I64(rows),
        },
        Array {
            name: "policy_shape",
            shape: vec![3],
            data: Buffer::I64(vec![
                indices.len() as i64,
                max_actions as i64,
                max_pieces as i64,
            ]),
        },
    ]
}

/// Rows kept per wave position in the device's piece-token buffer.
pub const WAVE_PIECES: usize = 64;
const LINE_ACTIONS: usize = 1 << 16;
pub const LINE_FEATURES: usize = FEATURE_DIM;
/// from, four lines, capture, contacts, row.
pub const LINE_LINKS: usize = 1 + 4 + 1 + CONTACTS + 1;

/// Round up to one of `steps` sizes per octave.
fn steps(n: usize, least: usize, steps: usize) -> usize {
    let n = n.max(least);
    let step = (n.next_power_of_two() / (2 * steps)).max(1);
    n.div_ceil(step) * step
}

/// Line policy inputs of a wave as flat lists: no padding between positions, since every
/// move is scored on its own. Links index the flat lists directly (row 0: nothing).
/// Lengths are rounded up to buckets, the tail zero, so a device graph can be replayed.
fn line_groups(items: &[neural::Tensors]) -> Vec<Group> {
    let mut groups: Vec<Vec<usize>> = vec![];
    let mut total = 0;
    for (i, t) in items.iter().enumerate().filter(|(_, t)| t.lines.is_some() && !t.from_indices.is_empty()) {
        assert!(t.pieces.len() <= WAVE_PIECES, "line policy waves hold {WAVE_PIECES} pieces per position");
        total += t.from_indices.len();
        if groups.is_empty() || total > LINE_ACTIONS {
            groups.push(vec![]);
            total = t.from_indices.len();
        }
        groups.last_mut().unwrap().push(i);
    }
    map_groups(groups, |indices| line_group(items, indices))
}

fn line_group(items: &[neural::Tensors], indices: Vec<usize>) -> Group {
    let sum = |f: &dyn Fn(&neural::Tensors) -> usize| indices.iter().map(|&i| f(&items[i])).sum::<usize>();
    // One shared empty row at index 0 of the pieces and of the records.
    // Coarse buckets: every combination of the three lengths is one device graph, and capturing
    // one costs more than the padding of many waves. Moves, the expensive list, are the finest.
    let p = steps(sum(&|t| t.pieces.len()), 128, 1) + 64;
    let r = steps(1 + sum(&|t| t.lines.as_ref().unwrap().records.len() - 1), 512, 1);
    let moves = sum(&|t| t.from_indices.len());
    let a = steps(moves, 512, if moves <= 8192 { 2 } else { 4 });
    let (mut pieces, mut lift, mut records) = (vec![0i32; p], vec![0i32; p * 4], vec![0i32; r * 4]);
    let (mut links, mut features) = (vec![0i32; a * LINE_LINKS], vec![0i16; a * LINE_FEATURES]);
    let mut parts = Vec::with_capacity(indices.len());
    let (mut rest_l, mut rest_f) = (&mut links[..], &mut features[..]);
    let (mut piece_base, mut record_base) = (0, 0);
    for (row, &i) in indices.iter().enumerate() {
        let t = &items[i];
        let f = t.lines.as_ref().unwrap();
        let piece = |id: u8| if id == 0 { 0 } else { piece_base + id as i32 };
        let record = |id: u16| if id == 0 { 0 } else { record_base + id as i32 };
        for j in 0..t.pieces.len() {
            let at = piece_base as usize + 1 + j;
            pieces[at] = (i * WAVE_PIECES + j) as i32;
            lift[at * 4..at * 4 + 4].copy_from_slice(&f.lift[j].map(record));
        }
        for (j, ids) in f.records.iter().enumerate().skip(1) {
            let at = (record_base as usize + j) * 4;
            records[at..at + 4].copy_from_slice(&ids.map(piece));
        }
        let n = t.from_indices.len();
        let (l, tail) = std::mem::take(&mut rest_l).split_at_mut(n * LINE_LINKS);
        rest_l = tail;
        let (x, tail) = std::mem::take(&mut rest_f).split_at_mut(n * LINE_FEATURES);
        rest_f = tail;
        parts.push((t, row, piece_base, record_base, l, x));
        piece_base += t.pieces.len() as i32;
        record_base += f.records.len() as i32 - 1;
    }
    // Unused links belong to a row past the last one, which the result ignores.
    rest_l.chunks_mut(LINE_LINKS).for_each(|l| l[LINE_LINKS - 1] = indices.len() as i32);
    type Part<'a> = (&'a neural::Tensors, usize, i32, i32, &'a mut [i32], &'a mut [i16]);
    let fill = |(t, row, piece_base, record_base, l, x): Part| {
        let f = t.lines.as_ref().unwrap();
        let piece = |id: u8| if id == 0 { 0 } else { piece_base + id as i32 };
        let record = |id: u16| if id == 0 { 0 } else { record_base + id as i32 };
        x.copy_from_slice(&f.half);
        for (j, l) in l.chunks_mut(LINE_LINKS).enumerate() {
            l[0] = piece_base + 1 + t.from_indices[j] as i32;
            l[1..5].copy_from_slice(&f.lines[j].map(record));
            l[5] = piece(f.capture[j]);
            l[6..6 + CONTACTS].copy_from_slice(&f.contacts[j].map(piece));
            l[LINE_LINKS - 1] = row as i32;
        }
    };
    if rayon::current_thread_index().is_some() {
        parts.into_par_iter().for_each(fill);
    } else {
        parts.into_iter().for_each(fill);
    }
    Group {
        indices,
        pieces: 0,
        arrays: vec![
            Array { name: "line_pieces", shape: vec![p], data: Buffer::I32(pieces) },
            Array { name: "lift", shape: vec![p, 4], data: Buffer::I32(lift) },
            Array { name: "records", shape: vec![r, 4], data: Buffer::I32(records) },
            Array { name: "links", shape: vec![a, LINE_LINKS], data: Buffer::I32(links) },
            Array { name: "features", shape: vec![a, LINE_FEATURES], data: Buffer::I16(features) },
        ],
    }
}

fn bucketed_groups(
    w: &Work,
    max_batch: usize,
    policy_cells: usize,
    trunk_overhead_cells: usize,
    compact_policy: bool,
) -> (Vec<Group>, Vec<Group>) {
    let items = &w.tensors;
    let pieces = |i: usize| items[i].pieces.len();
    let actions = |i: usize| items[i].from_indices.len();
    // Trunk: start from power-of-two piece buckets (4, 8, 16, 32, ...), then
    // merge neighbouring buckets whenever one padded call is cheaper than two,
    // with cost(call) = trunk_overhead_cells + rows * bucket^2 (relation pairs).
    // Large mixed waves split so 7-piece endgames are not padded to 32 pieces;
    // small ones stay a single call because each call has a fixed cost.
    // Buckets also match the CUDA-graph trunk keys.
    let bucket = |n: usize| n.max(4).next_power_of_two();
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&i| (pieces(i), i));
    let mut runs: Vec<(usize, usize, usize)> = vec![]; // (start, end, bucket)
    let mut start = 0;
    while start < order.len() {
        let b = bucket(pieces(order[start]));
        let mut end = start + 1;
        while end < order.len() && bucket(pieces(order[end])) == b {
            end += 1;
        }
        runs.push((start, end, b));
        start = end;
    }
    let cost = |rows: usize, b: usize| trunk_overhead_cells + rows * b * b;
    let mut merged: Vec<(usize, usize, usize)> = vec![];
    for run in runs {
        if let Some(last) = merged.last_mut() {
            let (rows_a, rows_b) = (last.1 - last.0, run.1 - run.0);
            if rows_a + rows_b <= max_batch
                && cost(rows_a + rows_b, run.2) <= cost(rows_a, last.2) + cost(rows_b, run.2)
            {
                *last = (last.0, run.1, run.2);
                continue;
            }
        }
        merged.push(run);
    }
    let mut chunks = vec![];
    for (start, end, _) in merged {
        chunks.extend(order[start..end].chunks(max_batch).map(|chunk| chunk.to_vec()));
    }
    let trunk = map_groups(chunks, |indices| {
        let (n, arrays) = trunk_arrays(items, &indices);
        Group {
            indices,
            pieces: n,
            arrays,
        }
    });
    if items.iter().any(|t| t.lines.is_some()) {
        return (trunk, line_groups(items));
    }
    // Policy: sort by action count and close a group when another row would
    // exceed the padded (rows x actions x pieces) cell budget or the row cap.
    let mut order: Vec<usize> = (0..items.len())
        .filter(|&i| !w.value_only[i] && actions(i) > 0)
        .collect();
    order.sort_by_key(|&i| (actions(i), pieces(i), i));
    let mut members = vec![];
    let mut current: Vec<usize> = vec![];
    let (mut a_max, mut n_max) = (0, 0);
    let mut flush = |current: &mut Vec<usize>, n_max: usize| {
        if !current.is_empty() {
            members.push((std::mem::take(current), n_max));
        }
    };
    for i in order {
        let a = a_max.max(actions(i));
        let n = n_max.max(pieces(i));
        if !current.is_empty()
            && (current.len() + 1 > max_batch || (current.len() + 1) * a * n > policy_cells)
        {
            flush(&mut current, n_max);
            a_max = 0;
            n_max = 0;
        }
        a_max = a_max.max(actions(i));
        n_max = n_max.max(pieces(i));
        current.push(i);
    }
    flush(&mut current, n_max);
    let policy = map_groups(members, |(indices, n_max)| {
        let arrays = policy_arrays(items, &indices, n_max, compact_policy);
        Group {
            indices,
            pieces: n_max,
            arrays,
        }
    });
    (trunk, policy)
}

/// Inside a session's search pool (`Session::install`) the groups are built in parallel on its
/// workers; elsewhere sequentially (no use of Rayon's global pool). Order is kept either way.
fn map_groups<T: Send, F: Fn(T) -> Group + Sync + Send>(items: Vec<T>, f: F) -> Vec<Group> {
    if rayon::current_thread_index().is_some() {
        items.into_par_iter().map(f).collect()
    } else {
        items.into_iter().map(f).collect()
    }
}

pub fn pack(w: Work, max_batch: usize, layout: Layout) -> Packed {
    let (trunk_groups, policy_groups) = bucketed_groups(
        &w,
        max_batch,
        layout.policy_cells.max(1),
        layout.trunk_overhead_cells,
        layout.compact_policy,
    );
    let packed = Packed {
        ticket: w.ticket,
        done: w.done,
        needs_response: w.needs_response,
        counts: w.action_counts.clone(),
        has_work: !w.tensors.is_empty(),
        trunk_groups,
        policy_groups,
    };
    // Per-leaf tensors are no longer needed; free them off the calling thread.
    relative_chess::batched_search::defer_drop(w.tensors);
    packed
}

fn array_to_py<'py>(py: Python<'py>, array: Array) -> PyResult<Bound<'py, PyAny>> {
    let shape = IxDyn(&array.shape);
    let error = |e: numpy::ndarray::ShapeError| PyValueError::new_err(e.to_string());
    Ok(match array.data {
        Buffer::F32(v) => ArrayD::from_shape_vec(shape, v)
            .map_err(error)?
            .into_pyarray(py)
            .into_any(),
        Buffer::I8(v) => ArrayD::from_shape_vec(shape, v)
            .map_err(error)?
            .into_pyarray(py)
            .into_any(),
        Buffer::I16(v) => ArrayD::from_shape_vec(shape, v)
            .map_err(error)?
            .into_pyarray(py)
            .into_any(),
        Buffer::I32(v) => ArrayD::from_shape_vec(shape, v)
            .map_err(error)?
            .into_pyarray(py)
            .into_any(),
        Buffer::I64(v) => ArrayD::from_shape_vec(shape, v)
            .map_err(error)?
            .into_pyarray(py)
            .into_any(),
        Buffer::Bool(v) => ArrayD::from_shape_vec(shape, v)
            .map_err(error)?
            .into_pyarray(py)
            .into_any(),
    })
}

pub fn arrays_to_py<'py>(py: Python<'py>, arrays: Vec<Array>) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for array in arrays {
        let name = array.name;
        dict.set_item(name, array_to_py(py, array)?)?;
    }
    Ok(dict)
}

fn groups_to_py<'py>(
    py: Python<'py>,
    groups: Vec<Group>,
    policy: bool,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for g in groups {
        let group = PyDict::new(py);
        // A ready int64 array saves building device index tensors from lists.
        let index: Vec<i64> = g.indices.iter().map(|&i| i as i64).collect();
        group.set_item("index", index.into_pyarray(py))?;
        group.set_item("indices", g.indices)?;
        if policy {
            group.set_item("pieces", g.pieces)?;
        }
        group.set_item("arrays", arrays_to_py(py, g.arrays)?)?;
        list.append(group)?;
    }
    Ok(list)
}

pub fn packed_to_py(py: Python<'_>, packed: Packed) -> PyResult<Bound<'_, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("ticket", packed.ticket)?;
    result.set_item("done", packed.done)?;
    result.set_item("counts", &packed.counts)?;
    result.set_item("needs_response", packed.needs_response)?;
    result.set_item("layout", "bucketed")?;
    result.set_item(
        "trunk_groups",
        groups_to_py(py, packed.trunk_groups, false)?,
    )?;
    result.set_item(
        "policy_groups",
        groups_to_py(py, packed.policy_groups, true)?,
    )?;
    // Empty prediction sets still require submit when terminal children are pending.
    result.set_item("has_work", packed.has_work)?;
    Ok(result)
}
