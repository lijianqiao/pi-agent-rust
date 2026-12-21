//! Cost calculation from per-million-token prices.

use crate::types::{Model, Usage, UsageCost};

/// Fill `usage.cost` from the model's prices (tiered pricing applies to the whole request).
pub fn calculate_cost(model: &Model, usage: &mut Usage) {
    let total_input = usage.input + usage.cache_read + usage.cache_write;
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
