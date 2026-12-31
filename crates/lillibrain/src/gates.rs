pub const INSERT_ROWS_PER_S_FLOOR: f64 = 1500.0;

pub const DOUBLING_TIME_RATIO_MAX: f64 = 2.2;

pub const READS_PER_INSERT_MAX: f64 = 64.0;

pub fn throughput_ok(measured_rows_per_s: f64) -> bool {
    measured_rows_per_s >= INSERT_ROWS_PER_S_FLOOR
}

pub fn doubling_ratio_ok(ratio: f64) -> bool {
    ratio <= DOUBLING_TIME_RATIO_MAX
}

pub fn reads_per_insert_ok(reads_per_insert: f64) -> bool {
    reads_per_insert <= READS_PER_INSERT_MAX
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn throughput_floor_direction() {
        assert!(throughput_ok(1510.0));
        assert!(throughput_ok(1500.0));
        assert!(!throughput_ok(28.0));
    }

    #[test]
    fn doubling_ratio_direction() {
        assert!(doubling_ratio_ok(2.01));
        assert!(doubling_ratio_ok(2.2));
        assert!(!doubling_ratio_ok(3.9));
    }

    #[test]
    fn reads_per_insert_direction() {
        assert!(reads_per_insert_ok(6.0));
        assert!(reads_per_insert_ok(64.0));
        assert!(!reads_per_insert_ok(5000.0));
    }
}
