//! Cost calculation from per-million-token prices.

use crate::types::{Model, Usage, UsageCost};

/// Fill `usage.cost` from the model's prices (tiered pricing applies to the whole request).
pub fn calculate_cost(model: &Model, usage: &mut Usage) {
    let total_input =
        u128::from(usage.input) + u128::from(usage.cache_read) + u128::from(usage.cache_write);
    let mut rates = (
        model.cost.input,
        model.cost.output,
        model.cost.cache_read,
        model.cost.cache_write,
    );
    if let Some(tiers) = &model.cost.tiers {
        let mut best: Option<&crate::types::CostTier> = None;
        for t in tiers {
            if (total_input as f64) > t.input_tokens_above
                && best
                    .map(|b| t.input_tokens_above > b.input_tokens_above)
                    .unwrap_or(true)
            {
                best = Some(t);
            }
        }
        if let Some(t) = best {
            rates = (t.input, t.output, t.cache_read, t.cache_write);
        }
    }
    let m = 1_000_000.0;
    let c = UsageCost {
        input: usage.input as f64 * rates.0 / m,
        output: usage.output as f64 * rates.1 / m,
        cache_read: usage.cache_read as f64 * rates.2 / m,
        cache_write: usage.cache_write as f64 * rates.3 / m,
        total: 0.0,
    };
    usage.cost = UsageCost {
        total: c.input + c.output + c.cache_read + c.cache_write,
        ..c
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn batch_51_tier_uses_wide_input_total() {
        let mut m = Model::new("m", "faux", "faux", "");
        m.cost.tiers = Some(vec![crate::types::CostTier {
            input_tokens_above: 10.0,
            output: 2.0,
            ..Default::default()
        }]);
        let mut u = Usage {
            input: u64::MAX,
            cache_read: 2,
            cache_write: u64::MAX,
            output: 1_000_000,
            ..Default::default()
        };
        calculate_cost(&m, &mut u);
        assert_eq!(u.cost.output, 2.0);
    }

    #[test]
    fn simple_cost() {
        let mut m = Model::new("x", "faux", "faux", "");
        m.cost.input = 3.0;
        m.cost.output = 15.0;
        let mut u = Usage {
            input: 1_000_000,
            output: 100_000,
            ..Default::default()
        };
        calculate_cost(&m, &mut u);
        assert!((u.cost.total - 4.5).abs() < 1e-9);
    }
}
