//! Overflow-checked size arithmetic, port of `conversation_checked.hpp`.

/// `total += n`, refusing wraparound. On refusal `total` is unchanged.
pub fn add(total: &mut usize, n: usize) -> bool {
    match total.checked_add(n) {
        Some(sum) => {
            *total = sum;
            true
        }
        None => false,
    }
}

/// Product of all factors; `None` on overflow of `usize`. A zero factor makes
/// the result zero (it is checked left to right, exactly like the original).
pub fn product(factors: &[u64]) -> Option<usize> {
    let mut value = 1usize;
    for &factor in factors {
        let factor = usize::try_from(factor).ok()?;
        value = value.checked_mul(factor)?;
    }
    Some(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_refuses_wraparound_and_leaves_total_unchanged() {
        let mut total = usize::MAX - 3;
        assert!(add(&mut total, 3));
        assert_eq!(total, usize::MAX);
        assert!(!add(&mut total, 1));
        assert_eq!(total, usize::MAX);
        let mut zero = 0;
        assert!(add(&mut zero, 0));
        assert_eq!(zero, 0);
    }

    #[test]
    fn product_matches_checked_left_to_right_semantics() {
        assert_eq!(product(&[]), Some(1));
        assert_eq!(product(&[3, 4, 5]), Some(60));
        assert_eq!(product(&[0, u64::MAX]), Some(0));
        assert_eq!(product(&[u64::MAX, 2]), None);
        assert_eq!(product(&[1 << 32, 1 << 31]), Some(1 << 63));
        assert_eq!(product(&[1 << 32, 1 << 32]), None);
        assert_eq!(product(&[u64::MAX, 1]), Some(usize::MAX));
    }
}
