use causalforest_core::JsonValue;
use std::fs;
use std::process::Command;

#[test]
fn test_cli_causal_cate_policy_and_ingest_end_to_end() {
    let bin = env!("CARGO_BIN_EXE_causalforest");
    let dir = std::env::temp_dir().join("causalforest_cli_test");
    let _ = fs::create_dir_all(&dir);

    // Build deterministic JSON payload
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut ws = Vec::new();
    for i in 0..120 {
        let x0 = ((i % 20) as f64 - 10.0) / 10.0;
        let x1 = ((i / 20) as f64 - 3.0) / 3.0;
        let wi = if i % 2 == 0 { 1.0 } else { 0.0 };
        let tau = 1.0 + 1.5 * x0;
        let yi = x1 + wi * tau;
        xs.push(format!("[{x0}, {x1}]"));
        ws.push(format!("{wi}"));
        ys.push(format!("{yi}"));
    }
    let json_payload = format!(
        "{{\"x\": [{}], \"y\": [{}], \"w\": [{}], \"n_trees\": 40, \"n_threads\": 2}}",
        xs.join(","),
        ys.join(","),
        ws.join(",")
    );
    let in_json = dir.join("input.json");
    fs::write(&in_json, json_payload).expect("write json");

    // 1. `causal` subcommand
    let out_causal = Command::new(bin)
        .args([
            "causal",
            "--input",
            in_json.to_str().expect("path"),
            "--variance",
        ])
        .output()
        .expect("run causal");
    assert!(
        out_causal.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_causal.stderr)
    );
    let parsed_c = JsonValue::parse(&String::from_utf8_lossy(&out_causal.stdout)).expect("json");
    let ate = parsed_c
        .get("ate")
        .and_then(JsonValue::as_f64)
        .expect("ate");
    assert!((ate - 1.0).abs() < 0.5);

    // 2. `cate` subcommand
    let out_cate = Command::new(bin)
        .args([
            "cate",
            "--input",
            in_json.to_str().expect("path"),
            "--method",
            "dr",
            "--folds",
            "3",
            "--gates",
            "3",
        ])
        .output()
        .expect("run cate");
    assert!(
        out_cate.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_cate.stderr)
    );
    let parsed_cate = JsonValue::parse(&String::from_utf8_lossy(&out_cate.stdout)).expect("json");
    assert!(parsed_cate
        .get("rate")
        .and_then(JsonValue::as_f64)
        .is_some());

    // 3. `policy-tree` subcommand
    let dr_json = dir.join("policy.json");
    fs::write(
        &dr_json,
        "{\"x\": [[-1.0, 0.0], [-0.2, 1.0], [0.4, -1.0], [1.0, 0.5]], \"dr_scores\": [-1.0, -0.5, 0.8, 1.5]}",
    )
    .expect("write policy json");
    let out_pol = Command::new(bin)
        .args([
            "policy-tree",
            "--input",
            dr_json.to_str().expect("path"),
            "--depth",
            "1",
        ])
        .output()
        .expect("run policy-tree");
    assert!(out_pol.status.success());
    let parsed_pol = JsonValue::parse(&String::from_utf8_lossy(&out_pol.stdout)).expect("json");
    let reward = parsed_pol
        .get("total_reward")
        .and_then(JsonValue::as_f64)
        .expect("reward");
    assert!((reward - 2.3).abs() < 1e-9);

    // 4. `ingest` CSV -> Arrow IPC roundtrip
    let csv_path = dir.join("data.csv");
    let arrow_path = dir.join("data.arrow");
    fs::write(&csv_path, "x0,y\n1.0,2.0\n3.0,4.0\n").expect("write csv");
    let out_ing = Command::new(bin)
        .args([
            "ingest",
            "--input",
            csv_path.to_str().expect("csv"),
            "--out-arrow",
            arrow_path.to_str().expect("arrow"),
        ])
        .output()
        .expect("run ingest");
    assert!(out_ing.status.success());
    let out_ing2 = Command::new(bin)
        .args(["ingest", "--input", arrow_path.to_str().expect("arrow")])
        .output()
        .expect("run ingest arrow");
    assert!(out_ing2.status.success());

    // 5. Empty matrix JSON returns clean non-zero error exit (no panic)
    let empty_json = dir.join("empty.json");
    fs::write(&empty_json, "{\"x\": [], \"y\": []}").expect("write empty");
    let empty_bench = Command::new(bin)
        .args(["bench", "--input", empty_json.to_str().expect("empty")])
        .output()
        .expect("run empty bench");
    assert!(!empty_bench.status.success());

    // 6. Error exit code check
    let bad = Command::new(bin)
        .args(["unknown-cmd"])
        .output()
        .expect("run bad");
    assert!(!bad.status.success());

    let _ = fs::remove_dir_all(&dir);
}
