use std::collections::HashMap;

pub const RRF_K: f64 = 60.0;

pub const FROZEN_GATE_THRESHOLD: f64 = 0.03;

pub fn rrf_merge(lanes: &[Vec<String>]) -> Vec<(String, f64)> {
    let mut scores: HashMap<&str, f64> = HashMap::new();
    let mut order: Vec<&str> = Vec::new();
    for lane in lanes {
        for (idx, path) in lane.iter().enumerate() {
            let rank = idx + 1;
            let contribution = 1.0 / (RRF_K + rank as f64);
            match scores.get_mut(path.as_str()) {
                Some(score) => *score += contribution,
                None => {
                    scores.insert(path.as_str(), contribution);
                    order.push(path.as_str());
                }
            }
        }
    }
    let mut merged: Vec<(String, f64)> = order
        .into_iter()
        .map(|path| (path.to_string(), scores[path]))
        .collect();
    merged.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    merged
}

pub fn gate_is_weak(base_fused: &[(String, f64)], threshold: Option<f64>) -> bool {
    let t = threshold.unwrap_or(FROZEN_GATE_THRESHOLD);
    match base_fused.first() {
        None => true,
        Some((_, score)) => *score < t,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rrf_k_is_60() {
        assert_eq!(RRF_K, 60.0);
    }

    #[test]
    fn same_document_across_lanes_collapses_to_one_summed_row() {
        let lane_a = vec!["shared.py".to_string(), "only_a.py".to_string()];
        let lane_b = vec!["shared.py".to_string(), "only_b.py".to_string()];
        let merged = rrf_merge(&[lane_a, lane_b]);

        let shared_rows: Vec<&(String, f64)> =
            merged.iter().filter(|(p, _)| p == "shared.py").collect();
        assert_eq!(shared_rows.len(), 1, "shared.py must appear exactly once");

        let expected = 1.0 / (RRF_K + 1.0) + 1.0 / (RRF_K + 1.0);
        assert!((shared_rows[0].1 - expected).abs() < 1e-12);
    }

    #[test]
    fn disjoint_lanes_concatenate_ranked_by_descending_fused_score() {
        let lane_a = vec!["a1.py".to_string(), "a2.py".to_string()];
        let lane_b = vec!["b1.py".to_string()];
        let merged = rrf_merge(&[lane_a, lane_b]);

        let scores: HashMap<&str, f64> = merged.iter().map(|(p, s)| (p.as_str(), *s)).collect();
        assert!((scores["a1.py"] - 1.0 / 61.0).abs() < 1e-12);
        assert!((scores["b1.py"] - 1.0 / 61.0).abs() < 1e-12);
        assert!((scores["a2.py"] - 1.0 / 62.0).abs() < 1e-12);
        assert!(scores["a1.py"] > scores["a2.py"]);
        assert_eq!(merged.len(), 3);
    }

    #[test]
    fn a_lane_that_omits_a_document_contributes_zero_for_it() {
        let lane_a = vec!["present_everywhere.py".to_string(), "only_a.py".to_string()];
        let lane_b = vec!["present_everywhere.py".to_string()];
        let lane_c: Vec<String> = Vec::new();
        let merged = rrf_merge(&[lane_a, lane_b, lane_c]);

        let scores: HashMap<&str, f64> = merged.iter().map(|(p, s)| (p.as_str(), *s)).collect();
        let expected_shared = 1.0 / (RRF_K + 1.0) + 1.0 / (RRF_K + 1.0);
        assert!((scores["present_everywhere.py"] - expected_shared).abs() < 1e-12);
        assert!((scores["only_a.py"] - 1.0 / (RRF_K + 2.0)).abs() < 1e-12);
    }

    #[test]
    fn gate_fires_on_a_weak_base_top_and_not_on_a_strong_one() {
        let weak_base = vec![("lone_hit.py".to_string(), 1.0 / (RRF_K + 1.0))];
        assert!(gate_is_weak(&weak_base, None));

        let strong_score = 1.0 / (RRF_K + 1.0) * 3.0;
        let strong_base = vec![("agreed_hit.py".to_string(), strong_score)];
        assert!(!gate_is_weak(&strong_base, None));
    }

    #[test]
    fn caller_supplied_threshold_overrides_the_frozen_default() {
        let base = vec![("hit.py".to_string(), 0.03)];
        assert!(!gate_is_weak(&base, None));
        assert!(gate_is_weak(&base, Some(0.05)));
        assert!(!gate_is_weak(&base, Some(0.01)));
    }

    #[test]
    fn empty_base_fusion_is_weak_by_construction() {
        assert!(gate_is_weak(&[], None));
    }

    #[test]
    fn frozen_gate_threshold_is_pinned() {
        assert_eq!(FROZEN_GATE_THRESHOLD, 0.03);
    }

    #[test]
    fn omitted_threshold_resolves_to_the_frozen_gate_value() {
        let base = vec![("hit.py".to_string(), 0.025)];
        assert!(gate_is_weak(&base, None));
    }
}
