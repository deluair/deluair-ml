use pdslasso_core::JsonValue;
use std::fs;
use std::process::Command;

fn cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pdslasso")
}

#[test]
fn test_cli_help_and_version() {
    let out = Command::new(cli_bin())
        .arg("--help")
        .output()
        .expect("run help");
    assert!(out.status.success());
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("rlasso"));
    assert!(s.contains("dsregress"));
    assert!(s.contains("ddml"));

    let v = Command::new(cli_bin())
        .arg("--version")
        .output()
        .expect("run version");
    assert!(v.status.success());
    assert!(String::from_utf8_lossy(&v.stdout).contains("pdslasso"));
}

#[test]
fn test_cli_csv_and_json_end_to_end() {
    let tmp = std::env::temp_dir().join("pdslasso_cli_test_data.csv");
    let mut csv = String::from("y,d,x1,x2,x3,x4,z1\n");
    for i in 0..80 {
        let fi = i as f64;
        let x1 = (fi * 0.31).sin();
        let x2 = (fi * 0.17).cos();
        let x3 = (fi * 0.73).sin();
        let x4 = (fi * 0.53).cos();
        let z1 = (fi * 0.41).sin();
        let d = 0.8 * z1 + 0.5 * x1 + 0.1 * ((i % 5) as f64 - 2.0);
        let y = 1.5 * d + 1.2 * x1 - 0.8 * x2 + 0.05 * ((i % 7) as f64 - 3.0);
        csv.push_str(&format!(
            "{y:.6},{d:.6},{x1:.6},{x2:.6},{x3:.6},{x4:.6},{z1:.6}\n"
        ));
    }
    fs::write(&tmp, csv).expect("write csv");

    let pds_out = Command::new(cli_bin())
        .args([
            "dsregress",
            "--input",
            tmp.to_str().expect("utf8 path"),
            "--y",
            "y",
            "--d",
            "d",
            "--x",
            "x1,x2,x3,x4",
            "--pretty",
        ])
        .output()
        .expect("run dsregress");
    assert!(
        pds_out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&pds_out.stderr)
    );
    let parsed = JsonValue::parse(&String::from_utf8_lossy(&pds_out.stdout)).expect("parse json");
    let coef = parsed
        .get("coef")
        .and_then(JsonValue::as_array)
        .expect("coef array");
    let est = coef[0].as_f64().expect("coef[0]");
    assert!((est - 1.5).abs() < 0.2, "cli dsregress est={est}");

    let iv_out = Command::new(cli_bin())
        .args([
            "ivlasso",
            "--input",
            tmp.to_str().expect("utf8 path"),
            "--y",
            "y",
            "--d",
            "d",
            "--z",
            "z1",
            "--x",
            "x1,x2,x3,x4",
        ])
        .output()
        .expect("run ivlasso");
    assert!(
        iv_out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&iv_out.stderr)
    );
    let iv_parsed =
        JsonValue::parse(&String::from_utf8_lossy(&iv_out.stdout)).expect("parse iv json");
    let iv_est = iv_parsed
        .get("coef")
        .and_then(JsonValue::as_array)
        .and_then(|a| a.first())
        .and_then(JsonValue::as_f64)
        .expect("iv coef");
    assert!((iv_est - 1.5).abs() < 0.25, "cli ivlasso est={iv_est}");

    let _ = fs::remove_file(&tmp);
}
