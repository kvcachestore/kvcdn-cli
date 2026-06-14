use anyhow::{Context, Result};
use plotters::prelude::*;
use plotters::style::FontStyle;
use std::fs;

use crate::output::resolve_output_path;

const FONT_DATA: &[u8] = include_bytes!("../assets/LiberationSans-Regular.ttf");

#[derive(Debug)]
pub struct BenchRow {
    pub tokens: usize,
    pub prefill_s: f64,
    pub kv_attn_s: f64,
}

const MAX_N: usize = 1000;

fn parse_csv(path: &std::path::Path) -> Result<Vec<BenchRow>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut rows = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if i == 0 || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() != 6 {
            anyhow::bail!("invalid CSV row {}: {}", i + 1, line);
        }
        rows.push(BenchRow {
            tokens: cols[0]
                .parse()
                .with_context(|| format!("tokens in row {}", i + 1))?,
            prefill_s: cols[1]
                .parse()
                .with_context(|| format!("prefill_s in row {}", i + 1))?,
            kv_attn_s: cols[2]
                .parse()
                .with_context(|| format!("kv_attn_s in row {}", i + 1))?,
        });
    }
    Ok(rows)
}

fn break_even(c_prefill: f64, c_load: f64) -> f64 {
    if c_prefill <= c_load {
        f64::INFINITY
    } else {
        c_prefill / (c_prefill - c_load)
    }
}

/// Plot amortized per-call cost vs reuse count N to a PNG.
///
/// Matches the cost model in kvstore/plot.py:
///   from-scratch: flat per-call cost = C_prefill
///   KV-reuse:     per-call cost = C_prefill / N + C_load
pub fn run(csv_path: Option<&str>, model_name: &str) -> Result<()> {
    plotters::style::register_font("sans-serif", FontStyle::Normal, FONT_DATA)
        .map_err(|_| anyhow::anyhow!("failed to register embedded Liberation Sans font"))?;

    let csv_path = resolve_output_path("plot", model_name, &csv_path.map(String::from), "csv")?;
    let rows = parse_csv(&csv_path)?;
    if rows.is_empty() {
        println!("No benchmark rows found in {}", csv_path.display());
        return Ok(());
    }

    let png_path = resolve_output_path("plot", model_name, &None, "png")?;
    if let Some(parent) = png_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let min_cost = rows
        .iter()
        .map(|r| r.kv_attn_s)
        .fold(f64::INFINITY, |a, b| a.min(b));
    let max_cost = rows
        .iter()
        .map(|r| r.prefill_s)
        .fold(0.0f64, |a, b| a.max(b));
    if !(min_cost > 0.0 && max_cost > 0.0) {
        anyhow::bail!("non-positive costs; cannot plot on log scale");
    }
    let y_low = min_cost * 0.8;
    let y_high = max_cost * 1.2;

    let root = BitMapBackend::new(&png_path, (840, 600)).into_drawing_area();
    root.fill(&WHITE)?;
    let root = root.margin(10, 10, 10, 10);

    let mut chart = ChartBuilder::on(&root)
        .caption(
            "Per-call cost vs reuse count: prefill-from-scratch vs KV-reuse",
            ("sans-serif", 20),
        )
        .x_label_area_size(50)
        .y_label_area_size(70)
        .build_cartesian_2d((1usize..MAX_N).log_scale(), (y_low..y_high).log_scale())?;

    chart
        .configure_mesh()
        .x_desc("reuse count N (number of agents / queries reading the doc)")
        .y_desc("amortized per-call cost (s)")
        .draw()?;

    let palette = [
        &RED, &BLUE, &GREEN, &MAGENTA, &CYAN, &BLACK, &YELLOW,
    ];

    println!(
        "{:>8}  {:>13}  {:>11}  {:>7}  {:>13}",
        "tokens", "C_prefill(s)", "C_load(s)", "N*", "saving@1000x"
    );

    for (idx, row) in rows.iter().enumerate() {
        let color = palette[idx % palette.len()];
        let ns: Vec<usize> = (1..=MAX_N).collect();
        let points: Vec<(usize, f64)> = ns
            .iter()
            .map(|&n| (n, row.prefill_s / n as f64 + row.kv_attn_s))
            .collect();
        chart
            .draw_series(LineSeries::new(points, color.clone()))?
            .label(format!("KV-reuse ({} tok)", row.tokens))
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], color.clone()));

        let ne = break_even(row.prefill_s, row.kv_attn_s);
        let saving = 1000.0 * row.prefill_s - (row.prefill_s + 1000.0 * row.kv_attn_s);
        println!(
            "{:>8}  {:>13.4}  {:>11.4}  {:>7.2}  {:>12.1}s",
            row.tokens, row.prefill_s, row.kv_attn_s, ne, saving
        );
    }

    let cp_long = rows.last().unwrap().prefill_s;
    chart
        .draw_series(std::iter::once(PathElement::new(
            vec![(1, cp_long), (MAX_N, cp_long)],
            &BLACK.mix(0.5),
        )))?
        .label(format!("from-scratch ({} tok)", rows.last().unwrap().tokens))
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], &BLACK.mix(0.5)));

    chart
        .configure_series_labels()
        .background_style(&WHITE.mix(0.8))
        .border_style(&BLACK)
        .draw()?;

    root.present()?;
    println!("\nplot PNG: {}", png_path.display());
    Ok(())
}
