//! CLI integration tests for `nuts` binary (`sample`, `grad-check`, `loo-check`, error exit codes).

use std::fs;
use std::process::Command;

#[test]
fn cli_sample_grad_check_and_error_exit() {
    let bin = env!("CARGO_BIN_EXE_nuts");
    let tmp_dir = std::env::temp_dir().join("nuts_cli_test");
    let _ = fs::create_dir_all(&tmp_dir);

    let workload_path = tmp_dir.join("glmm_test.json");
    let json_payload = r#"{
        "formula": "y ~ 1 + x + (1 | group)",
        "likelihood": "gaussian",
        "parameterization": "non_centered",
        "chains": 2,
        "warmup": 150,
        "samples": 150,
        "threads": 2,
        "pathfinder": true,
        "data": {
            "numeric": {
                "x": [-1.2, -0.8, -0.3, 0.2, 0.7, 1.3, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5],
                "y": [-0.4, 0.1, 0.6, 1.3, 1.8, 2.5, -0.6, -0.1, 0.5, 1.1, 1.7, 2.2]
            },
            "categorical": {
                "group": ["A", "A", "A", "A", "A", "A", "B", "B", "B", "B", "B", "B"]
            }
        }
    }"#;
    fs::write(&workload_path, json_payload).unwrap_or_else(|e| unreachable!("{e}"));

    let out_grad = Command::new(bin)
        .args(["--mode", "grad-check", "--input"])
        .arg(&workload_path)
        .output()
        .unwrap_or_else(|e| unreachable!("{e}"));
    assert!(
        out_grad.status.success(),
        "grad-check failed: {}",
        String::from_utf8_lossy(&out_grad.stderr)
    );
    let grad_stdout = String::from_utf8_lossy(&out_grad.stdout);
    assert!(grad_stdout.contains("\"max_abs_diff\""));

    let out_sample = Command::new(bin)
        .args(["--mode", "sample", "--sampler", "nuts", "--input"])
        .arg(&workload_path)
        .output()
        .unwrap_or_else(|e| unreachable!("{e}"));
    assert!(
        out_sample.status.success(),
        "sample failed: {}",
        String::from_utf8_lossy(&out_sample.stderr)
    );
    let sample_stdout = String::from_utf8_lossy(&out_sample.stdout);
    assert!(sample_stdout.contains("\"split_rhat\""));
    assert!(sample_stdout.contains("\"elpd_loo\""));

    let out_bad = Command::new(bin)
        .args(["--mode", "unknown"])
        .output()
        .unwrap_or_else(|e| unreachable!("{e}"));
    assert!(!out_bad.status.success());

    let _ = fs::remove_file(&workload_path);
    let _ = fs::remove_dir(&tmp_dir);
}
