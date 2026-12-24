//! Read-only continuation export. No inference, expansion or backup takes place here.
use crate::{
    actions,
    batched_search::{Config, Node, utility},
};
use serde_json::{Value, json};
use std::{
    cmp::Ordering,
    collections::{BinaryHeap, HashSet},
};

fn ordered(node: &Node, config: &Config) -> Vec<usize> {
    let mut indices: Vec<_> = node.visited_children().map(|(i, _)| i).collect();
    indices.sort_by(|&a, &b| {
        let ca = node.children[a].as_ref().unwrap();
        let cb = node.children[b].as_ref().unwrap();
        cb.n.cmp(&ca.n)
            .then(utility(config, node, cb).total_cmp(&utility(config, node, ca)))
            .then(node.priors[b].total_cmp(&node.priors[a]))
            .then(a.cmp(&b))
    });
    indices
}

fn value(root: &Node, node: &Node) -> Value {
    let exact = node.terminal();
    let v = exact.unwrap_or_else(|| node.mean());
    json!({"value": if root.position.turn == node.position.turn {v} else {-v},
        "source": if exact.is_some() {"exact_terminal"} else if node.twofold {"twofold_heuristic"}
            else if node.n > 0 {"search_mean"} else {"network"},
        "perspective":"root", "side":root.position.turn})
}

fn line(root: &Node, node: &Node, path: &[usize], stop: &str, mass: f64) -> Value {
    let mut cursor = root;
    let mut moves = Vec::with_capacity(path.len());
    for &i in path {
        moves.push(cursor.actions[i].mv);
        if let Some(child) = cursor.children[i].as_deref() {
            cursor = child;
        }
    }
    let mut evaluation = value(root, node);
    let mut endpoint = json!({"terminal_state":node.status.state,"winner":node.status.winner,
                             "reason":node.status.reason});
    let mut terminal_scope = if node.terminal().is_some() {
        Some("displayed_sequence")
    } else {
        None
    };
    if stop == "verified_mate" {
        // The final mate witness need not have an allocated child. Recheck its
        // actual endpoint before presenting an exact result.
        let before = path[..path.len() - 1]
            .iter()
            .fold(root, |n, &i| n.children[i].as_deref().unwrap());
        let after = before.position.after(*moves.last().unwrap());
        let status = actions::status(&after);
        if status.state != "playing" && status.winner.is_some() {
            evaluation = json!({"value":if status.winner == Some(root.position.turn) {1.} else {-1.},
                "source":"verified_mate", "perspective":"root", "side":root.position.turn});
            endpoint = json!({"terminal_state":status.state,"winner":status.winner,"reason":status.reason});
            terminal_scope = Some("displayed_sequence");
        }
    }
    let root_action = path.first().copied();
    let root_q = root_action
        .and_then(|i| root.children[i].as_ref())
        .filter(|n| n.n > 0)
        .map(|n| -n.mean());
    json!({"root_action":root_action,"moves":moves,"stop":stop,"source":"visited_tree",
        "selection":"search_support","line_plies":moves.len(),"evaluation":evaluation,
        "endpoint":endpoint,"terminal_scope":terminal_scope,
        "forced_from_root":path.len()==1 && root.mate==root_action && terminal_scope.is_some(),
        "root_q":root_q,"support":{"path_mass":mass,"endpoint_visits":node.n}})
}

fn frontier(node: &Node, depth: usize, limit: usize) -> Option<&'static str> {
    if node.terminal().is_some() {
        Some("terminal")
    } else if limit != 0 && depth >= limit {
        Some("display_limit")
    } else if node.twofold {
        Some("search_cutoff")
    } else {
        None
    }
}

pub fn principal(root: &Node, config: &Config, first: usize, limit: usize) -> Value {
    let (mut node, mut path, mut next) = (root, vec![], Some(first));
    loop {
        if let Some(stop) = frontier(node, path.len(), limit) {
            return line(root, node, &path, stop, 1.);
        }
        let selected = next
            .take()
            .or(node.mate)
            .or_else(|| ordered(node, config).first().copied());
        let Some(i) = selected.filter(|&i| i < node.actions.len()) else {
            return line(root, node, &path, "unexpanded", 1.);
        };
        path.push(i);
        if node.mate == Some(i) {
            return line(root, node, &path, "verified_mate", 1.);
        }
        let Some(child) = node.children[i].as_deref() else {
            return line(root, node, &path, "unexpanded", 1.);
        };
        node = child;
    }
}

struct Entry<'a> {
    node: &'a Node,
    path: Vec<usize>,
    mass: f64,
    serial: usize,
}
impl PartialEq for Entry<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.serial == other.serial
    }
}
impl Eq for Entry<'_> {}
impl PartialOrd for Entry<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Entry<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.mass
            .total_cmp(&other.mass)
            .then_with(|| other.serial.cmp(&self.serial))
    }
}

/// Pages contain at most 256 lines. Zero requests all available, via next_offset.
pub fn variations(
    root: &Node,
    config: &Config,
    chosen: Option<usize>,
    mode: &str,
    count: usize,
    limit: usize,
    offset: usize,
) -> Result<Value, String> {
    if !["branches", "root_moves"].contains(&mode) {
        return Err("Unknown line mode".into());
    }
    let page_size = if count == 0 { 256 } else { count.min(256) };
    let mut output = vec![];
    let mut seen = HashSet::new();
    let mut found = 0usize;
    let mut more = false;
    let mut emit = |mut v: Value, principal: bool| {
        if v["moves"].as_array().is_none_or(|m| m.is_empty()) {
            return true;
        }
        let id = serde_json::to_string(&v["moves"]).unwrap();
        if !seen.insert(id.clone()) {
            return true;
        }
        v["id"] = id.into();
        v["principal"] = principal.into();
        found += 1;
        if found <= offset {
            return true;
        }
        if output.len() >= page_size {
            more = true;
            return false;
        }
        output.push(v);
        true
    };
    let main = chosen.map(|i| principal(root, config, i, limit));
    let principal_moves = main
        .as_ref()
        .map(|v| v["moves"].clone())
        .unwrap_or_else(|| json!([]));
    if let Some(v) = main {
        emit(v, true);
    }
    if mode == "root_moves" {
        for i in ordered(root, config) {
            if Some(i) != chosen && !emit(principal(root, config, i, limit), false) {
                break;
            }
        }
    } else {
        let mut heap = BinaryHeap::from([Entry {
            node: root,
            path: vec![],
            mass: 1.,
            serial: 0,
        }]);
        let mut serial = 0;
        while let Some(entry) = heap.pop() {
            let Entry {
                node,
                mut path,
                mass,
                ..
            } = entry;
            if let Some(stop) = frontier(node, path.len(), limit) {
                if !emit(line(root, node, &path, stop, mass), false) {
                    break;
                }
            } else if let Some(i) = node.mate {
                path.push(i);
                if !emit(line(root, node, &path, "verified_mate", mass), false) {
                    break;
                }
            } else {
                let indices = ordered(node, config);
                let total: u64 = indices
                    .iter()
                    .map(|&i| node.children[i].as_ref().unwrap().n)
                    .sum();
                if total == 0 {
                    if !emit(line(root, node, &path, "unexpanded", mass), false) {
                        break;
                    }
                } else {
                    for i in indices {
                        let child = node.children[i].as_deref().unwrap();
                        let mut next = path.clone();
                        next.push(i);
                        serial += 1;
                        heap.push(Entry {
                            node: child,
                            path: next,
                            mass: mass * child.n as f64 / total as f64,
                            serial,
                        });
                    }
                }
            }
        }
    }
    Ok(
        json!({"variations":output,"principal_variation":principal_moves,
        "next_offset":if more {Some(offset+page_size)} else {None},
        "lines_complete":!more,"line_mode":mode,"line_ranking":"principal_then_visited_path_support"}),
    )
}

pub fn tree_stats(root: &Node) -> Value {
    let (mut nodes, mut slots, mut depth, mut bytes) = (0usize, 0usize, 0usize, 0usize);
    let mut stack = vec![(root, 0)];
    while let Some((n, d)) = stack.pop() {
        nodes += 1;
        slots += n.actions.len();
        depth = depth.max(d);
        bytes += std::mem::size_of::<Node>()
            + serde_json::to_vec(&n.position).unwrap().len() * 2
            + n.actions.capacity() * std::mem::size_of::<crate::batched_search::SearchAction>()
            + n.priors.capacity() * 8
            + n.children.capacity() * std::mem::size_of::<Option<Box<Node>>>()
            + n.order.capacity() * std::mem::size_of::<usize>()
            + n.actions.len() * 16;
        stack.extend(n.visited_children().map(|(_, c)| (c, d + 1)));
    }
    json!({"tree_nodes":nodes,"tree_slots":slots,"tree_max_plies":depth,"estimated_tree_bytes":bytes})
}
