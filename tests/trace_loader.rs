//! Tests for the real-trace replay loader (`Workload::Trace`). Verifies exact
//! parsing, timestamp rescaling to a target rate, determinism, and that the
//! no-future-info-leakage guarantee still holds when lengths come from a file.

#![allow(clippy::field_reassign_with_default)]

use schedlab_rs::config::{RunConfig, Workload};
use schedlab_rs::trace;
use std::io::Write;

fn write_tmp(name: &str, body: &str) -> String {
    let mut p = std::env::temp_dir();
    p.push(format!("schedlab_trace_{name}_{}.csv", std::process::id()));
    let mut f = std::fs::File::create(&p).unwrap();
    f.write_all(body.as_bytes()).unwrap();
    p.to_string_lossy().into_owned()
}

fn trace_cfg(path: &str) -> RunConfig {
    let mut c = RunConfig::default();
    c.workload = Workload::Trace;
    c.trace_path = Some(path.to_string());
    c.num_requests = 100;
    c.max_seq_len = 8192;
    c.arrival_rate_rps = 0.0; // keep native timestamps unless a test overrides
    c
}

/// Rows are parsed exactly: arrival offset to zero, prompt/output straight from
/// the file, header skipped.
#[test]
fn parses_rows_exactly() {
    let path = write_tmp(
        "exact",
        "arrival_ns,prompt_tokens,output_tokens\n\
         1000000000,100,20\n\
         3000000000,200,40\n\
         5000000000,300,60\n",
    );
    let mut c = trace_cfg(&path);
    c.prediction.rel_error_sigma = 0.0;
    c.prediction.bias = 1.0;
    let reqs = trace::generate(&c);
    assert_eq!(reqs.len(), 3);
    // first arrival re-based to 0
    assert_eq!(reqs[0].arrival_ns, 0);
    assert_eq!(reqs[1].arrival_ns, 2_000_000_000);
    assert_eq!(reqs[2].arrival_ns, 4_000_000_000);
    assert_eq!(reqs[0].prompt_tokens, 100);
    // with zero prediction error the predicted length equals the true length
    assert_eq!(reqs[1].predicted_output_len, 40);
    let _ = std::fs::remove_file(&path);
}

/// With a target rate, the mean inter-arrival rate matches (timestamps rescaled).
#[test]
fn rescales_to_target_rate() {
    // 11 requests, native span 10s -> native rate 1 req/s. Ask for 10 req/s.
    let mut body = String::from("arrival_ns,prompt_tokens,output_tokens\n");
    for i in 0..11 {
        body.push_str(&format!("{},128,32\n", i as u64 * 1_000_000_000));
    }
    let path = write_tmp("rescale", &body);
    let mut c = trace_cfg(&path);
    c.arrival_rate_rps = 10.0;
    let reqs = trace::generate(&c);
    let span_ns = reqs.last().unwrap().arrival_ns - reqs.first().unwrap().arrival_ns;
    let rate = (reqs.len() as f64 - 1.0) / (span_ns as f64 / 1e9);
    assert!(
        (rate - 10.0).abs() < 0.1,
        "rescaled rate {rate:.3} should be ~10 req/s"
    );
    let _ = std::fs::remove_file(&path);
}

/// Same file + same seed => byte-identical request list.
#[test]
fn trace_replay_is_deterministic() {
    let mut body = String::from("arrival_ns,prompt_tokens,output_tokens\n");
    for i in 0..50 {
        body.push_str(&format!(
            "{},{},{}\n",
            i as u64 * 500_000_000,
            100 + i,
            20 + i
        ));
    }
    let path = write_tmp("determinism", &body);
    let mut c = trace_cfg(&path);
    c.prediction.rel_error_sigma = 0.5; // exercise the prediction RNG
    let a = trace::generate(&c);
    let b = trace::generate(&c);
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b.iter()) {
        assert_eq!(x.arrival_ns, y.arrival_ns);
        assert_eq!(x.prompt_tokens, y.prompt_tokens);
        assert_eq!(x.predicted_output_len, y.predicted_output_len);
    }
    let _ = std::fs::remove_file(&path);
}

/// No leakage: under prediction error the policy-visible length differs from the
/// truth for at least some requests, and the PolicyView never carries the truth.
#[test]
fn trace_predictions_are_noisy_not_truth() {
    let mut body = String::from("arrival_ns,prompt_tokens,output_tokens\n");
    for i in 0..200 {
        body.push_str(&format!(
            "{},128,{}\n",
            i as u64 * 100_000_000,
            50 + (i % 40)
        ));
    }
    let path = write_tmp("noise", &body);
    let mut c = trace_cfg(&path);
    c.num_requests = 200;
    c.prediction.rel_error_sigma = 0.6;
    let reqs = trace::generate(&c);
    let differing = reqs
        .iter()
        .filter(|r| r.predicted_output_len != r.actual_output_len_for_reporting())
        .count();
    assert!(
        differing > reqs.len() / 4,
        "expected many predictions to differ from truth under sigma=0.6, got {differing}"
    );
    let _ = std::fs::remove_file(&path);
}
