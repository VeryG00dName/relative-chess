use relative_chess::batched_search::piece_coverage_candidates;

#[test]
fn preserves_top_sixteen_and_covers_missing_piece_identities_in_rounds() {
    let priors: Vec<_> = (1..=64).rev().map(|v| v as f64 / 2080.).collect();
    let noise = vec![0.; 64];
    let pieces: Vec<_> = (0..64).map(|i| if i<16 {0} else {1+(i-16)/8}).collect();
    let one = piece_coverage_candidates(&priors, &noise, &pieces, 16, 32, 1).unwrap();
    let two = piece_coverage_candidates(&priors, &noise, &pieces, 16, 32, 2).unwrap();
    assert_eq!(&one[..16], &(0..16).collect::<Vec<_>>());
    assert_eq!(one.len(), 22);
    assert_eq!(two.len(), 28);
    assert_eq!(&two[..22], &one);
    assert_eq!(piece_coverage_candidates(&priors, &noise, &vec![0;64],16,32,2).unwrap().len(),16);
}
#[test]
fn cap_never_removes_base_and_noise_controls_both_rankings() {
    let priors = vec![1./64.;64];
    let mut noise = vec![0.;64]; noise[63]=100.;
    let pieces: Vec<_> = (0..64).collect();
    let chosen=piece_coverage_candidates(&priors,&noise,&pieces,16,32,2).unwrap();
    assert_eq!(chosen.len(),32); assert_eq!(chosen[0],63);
    assert_eq!(chosen.iter().collect::<std::collections::HashSet<_>>().len(),32);
    assert!(piece_coverage_candidates(&priors,&noise,&pieces,32,16,2).is_err());
}
