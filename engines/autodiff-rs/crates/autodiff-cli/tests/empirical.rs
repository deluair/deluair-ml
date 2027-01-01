use autodiff_cli::{Table, regression::fit};
use std::fs;
#[test]
fn missing_values_and_schema_errors() {
    let dir = std::env::temp_dir().join(format!("autodiff-data-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let names = ["x".to_string(), "y".to_string()];
    for (name, content) in [
        (
            "sample.csv",
            "date,x,y\n01,1,\"2\"\n02,NaN,1\n03,,3\n04,4,NA\n05,5,6\n",
        ),
        (
            "sample.json",
            r#"[{"x":1,"y":2},{"x":"NaN","y":1},{"x":null,"y":3},{"x":4},{"x":5,"y":6}]"#,
        ),
    ] {
        let path = dir.join(name);
        fs::write(&path, content).unwrap();
        let t = Table::read(path.to_str().unwrap(), &names).unwrap();
        assert_eq!(t.columns, [vec![1., 5.], vec![2., 6.]]);
        assert_eq!(t.dropped, 3);
        fs::remove_file(path).unwrap();
    }
    let path = dir.join("bad.csv");
    for bad in [
        "x,y\n1,inf",
        "x,y\n1,wrong",
        "x,y\n,",
        "x,y\n1",
        "x,x,y\n1,1,1",
    ] {
        fs::write(&path, bad).unwrap();
        assert!(Table::read(path.to_str().unwrap(), &names).is_err());
    }
    fs::remove_file(path).unwrap();
    fs::remove_dir(dir).unwrap();
}
#[test]
fn inference_guards_and_reproducible_resampling() {
    let mut t = Table {
        names: vec!["y".into(), "x".into()],
        columns: vec![vec![1., 2., 3., 4.], vec![0., 0., 0., 1.]],
        dropped: 0,
    };
    assert!(fit(&t, "HC3").is_err());
    assert!(fit(&t, "HAC:4").is_err());
    let a = fit(&t, "bootstrap:100").unwrap();
    assert_eq!(a, fit(&t, "bootstrap:100").unwrap());
    assert!(a["se"][1].as_f64().unwrap() > 0.);
    t.columns.push(vec![1., 1., 2., 2.]);
    assert!(fit(&t, "CRV2:g").is_err());
    t.columns[2].fill(1.);
    assert!(fit(&t, "CRV1:g").is_err());
}
