use relative_chess::{chess::*, endgame::*};

fn start(minor: Kind, at: Square) -> Position {
    Position { pieces: vec![
        Piece{id:0,color:Color::White,kind:Kind::K,at:Square::new(-8,8)},
        Piece{id:1,color:Color::White,kind:Kind::Q,at:Square::new(2,1)},
        Piece{id:2,color:Color::White,kind:Kind::R,at:Square::new(-1,-1)},
        Piece{id:3,color:Color::White,kind:minor,at},
        Piece{id:4,color:Color::Black,kind:Kind::K,at:Square::new(0,0)}],
        turn:Color::White,castling:String::new(),ep:None,halfmove:0,fullmove:1,
        rules:Rules::default(),history:vec![],history_squares:vec![] }
}
fn limits(depth:u16)->Limits {Limits {max_plies:depth,max_nodes:20_000,max_ms:2000,..Default::default()}}

#[test]
fn proves_minor_piece_mates_with_complete_king_evasions() {
    for (kind,at) in [(Kind::N,Square::new(-1,-3)),(Kind::B,Square::new(4,0))] {
        let p=start(kind,at);p.validate().unwrap();
        let r=solve(&p,limits(1)).unwrap();assert_eq!(r.status,"proven_win");
        let proof=r.certificate.unwrap();verify(&proof).unwrap();
        let root=&proof.nodes[proof.root];assert_eq!(root.plies_bound,1);
        assert_eq!(p.at(root.edges[0].mv.from).unwrap().kind,kind);
        let final_p=&proof.nodes[root.edges[0].child].position;
        assert!(final_p.in_check(Color::Black));assert!(king_replies(final_p).is_empty());
    }
}
#[test]
fn fifty_move_and_repetition_limits_do_not_become_win_labels() {
    let mut p=start(Kind::N,Square::new(-1,-3));p.halfmove=99;
    assert_eq!(solve(&p,limits(1)).unwrap().status,"proven_win"); // mate takes precedence
    p.halfmove=100;
    assert_eq!(solve(&p,limits(1)).unwrap().status,"terminal_draw");
    p.halfmove=0;p.history=vec![p.key(),p.key()];p.history_squares=vec![Square::new(3,3);2];
    assert_eq!(solve(&p,limits(1)).unwrap().status,"terminal_draw");
    p.history.clear();p.history_squares.clear();
    assert_eq!(solve(&p,limits(0)).unwrap().status,"unknown");
    let r=solve(&p,Limits{max_nodes:1,..limits(7)}).unwrap();assert_eq!(r.status,"unknown");
    assert!(r.stats.limit_reached);
}
#[test]
fn rejects_corrupted_move_rank_leaf_and_identity() {
    let p=start(Kind::B,Square::new(4,0));let c=solve(&p,limits(1)).unwrap().certificate.unwrap();
    let mut bad=c.clone();bad.rules_version="other".into();assert!(verify(&bad).is_err());
    let mut bad=c.clone();bad.nodes[c.root].plies_bound=0;assert!(verify(&bad).is_err());
    let mut bad=c.clone();bad.nodes[c.root].edges[0].mv.to=Square::new(99,99);assert!(verify(&bad).is_err());
    let mut bad=c.clone();bad.nodes[c.root].edges.clear();assert!(verify(&bad).is_err());
    let mut bad=c.clone();bad.nodes.push(c.nodes[c.root].clone());assert!(verify(&bad).is_err());
}
#[test]
fn rejects_out_of_scope_positions() {
    let mut p=start(Kind::N,Square::new(-1,-3));
    p.rules.bounds=Some(Bounds{min_x:-10,max_x:10,min_y:-10,max_y:10});
    assert!(solve(&p,limits(1)).is_err());
    p.rules.bounds=None;p.pieces[3].kind=Kind::P;
    assert!(solve(&p,limits(1)).is_err());
}

#[test]
fn rejects_certificate_missing_a_defenders_legal_reply() {
    let p:Position=serde_json::from_str(include_str!("fixtures/endgame-defender-root.json")).unwrap();
    let c=solve(&p,Limits{max_plies:4,max_nodes:200_000,max_ms:10_000,seed:20261027,..Default::default()})
        .unwrap().certificate.expect("Generated defensive root has a short complete proof");
    verify(&c).unwrap();
    assert_eq!(p.turn,Color::White);assert_eq!(c.attacker,Color::Black);
    assert!(c.nodes[c.root].edges.len()>1);
    let mut bad=c.clone();bad.nodes[c.root].edges.pop();
    let reason=verify(&bad).unwrap_err();
    assert!(reason.contains("defending king reply"),"{reason}");
}

#[test]
fn proof_number_search_keeps_complete_forced_mate_certificates() {
    let p:Position=serde_json::from_str(include_str!("fixtures/endgame-defender-root.json")).unwrap();
    let result=solve(&p,Limits{proof_number:true,max_plies:4,max_nodes:200_000,
        max_ms:10_000,seed:20261027,..Default::default()}).unwrap();
    let proof=result.certificate.expect("Proof-number search must solve the defensive root");
    verify(&proof).unwrap();
    assert_eq!(proof.nodes[proof.root].edges.len(),king_replies(&p).len());
    let mut bad=proof.clone();bad.nodes[proof.root].edges.pop();
    assert!(verify(&bad).is_err());
}

#[test]
fn proof_number_limits_and_draw_history_never_create_labels() {
    let mut p=start(Kind::N,Square::new(-1,-3));
    let tight=Limits{proof_number:true,max_nodes:1,..limits(7)};
    let result=solve(&p,tight).unwrap();
    assert_eq!(result.status,"unknown");assert!(result.certificate.is_none());
    assert!(result.stats.limit_reached);
    for clock in [0,99,100] {
        p.halfmove=clock;
        let result=solve(&p,Limits{proof_number:true,..limits(1)}).unwrap();
        assert_eq!(result.status,if clock==100 {"terminal_draw"} else {"proven_win"});
        if let Some(proof)=result.certificate {verify(&proof).unwrap();}
    }
    p.halfmove=0;p.history=vec![p.key(),p.key()];
    p.history_squares=vec![Square::new(3,3);2];
    let result=solve(&p,Limits{proof_number:true,..limits(7)}).unwrap();
    assert_eq!(result.status,"terminal_draw");assert!(result.certificate.is_none());
    let defender:Position=serde_json::from_str(include_str!("fixtures/endgame-defender-root.json")).unwrap();
    let replies=king_replies(&defender).len();assert!(replies>1);
    let result=solve(&defender,Limits{proof_number:true,max_nodes:replies as u64,
        max_plies:4,..Default::default()}).unwrap();
    assert_eq!(result.status,"unknown");assert!(result.certificate.is_none());
}
