use iai_mcp_graph_core::validate_csr;

fn triangle() -> ([i64; 4], [i64; 6]) {
    ([0, 2, 4, 6], [1, 2, 0, 2, 0, 1])
}

#[test]
fn accepts_well_formed_csr() {
    let (indptr, indices) = triangle();
    assert!(validate_csr(&indptr, &indices, 3).is_ok());
}

#[test]
fn accepts_empty_graph() {
    let indptr = [0i64];
    let indices: [i64; 0] = [];
    assert!(validate_csr(&indptr, &indices, 0).is_ok());
}

#[test]
fn rejects_wrong_indptr_length() {
    let (_, indices) = triangle();
    let indptr = [0i64, 2, 4];
    assert!(validate_csr(&indptr, &indices, 3).is_err());
}

#[test]
fn rejects_non_monotonic_indptr() {
    let (_, indices) = triangle();
    let indptr = [0i64, 4, 2, 6];
    assert!(validate_csr(&indptr, &indices, 3).is_err());
}

#[test]
fn rejects_tail_not_matching_indices_len() {
    let (_, indices) = triangle();
    let indptr = [0i64, 2, 4, 5];
    assert!(validate_csr(&indptr, &indices, 3).is_err());
}

#[test]
fn rejects_out_of_range_neighbor() {
    let (indptr, _) = triangle();
    let indices = [1i64, 9, 0, 2, 0, 1];
    assert!(validate_csr(&indptr, &indices, 3).is_err());
}

#[test]
fn rejects_negative_neighbor() {
    let (indptr, _) = triangle();
    let indices = [1i64, -1, 0, 2, 0, 1];
    assert!(validate_csr(&indptr, &indices, 3).is_err());
}
