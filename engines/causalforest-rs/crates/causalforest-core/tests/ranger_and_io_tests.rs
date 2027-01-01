use causalforest_core::math::Rng;
use causalforest_core::ranger::weighted_km_na;
use causalforest_core::{
    CausalForestError, ClassificationForest, ColumnTable, ForestConfig, JsonValue, QuantileForest,
    RegressionForest, SurvivalForest, SurvivalSplitRule,
};

fn std_normal(rng: &mut Rng) -> f64 {
    let u1 = rng.next_f64().max(1e-12);
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[test]
fn test_regression_and_permutation_importance() {
    let mut rng = Rng::new(1122);
    let n = 800usize;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let row = vec![
            rng.next_f64(),
            rng.next_f64(),
            rng.next_f64(),
            rng.next_f64(),
            rng.next_f64(),
        ];
        // Friedman-like nonlinear signal on cols 0, 1, 2; cols 3, 4 are pure noise
        let yi = 3.0 * (std::f64::consts::PI * row[0] * row[1]).sin()
            + 2.0 * (row[2] - 0.5).powi(2)
            + 0.2 * std_normal(&mut rng);
        x.push(row);
        y.push(yi);
    }

    let cfg = ForestConfig {
        n_trees: 120,
        ..ForestConfig::default()
    };
    let rf = RegressionForest::fit(&x, &y, cfg, None).expect("rf fit");
    assert!(rf.oob_r2 > 0.72, "OOB R^2 too low: {}", rf.oob_r2);
    let imp = rf.permutation_importance(&x).expect("perm imp");
    assert!(
        imp[0] > imp[3] && imp[1] > imp[4],
        "noise ranked above signal: {imp:?}"
    );
}

#[test]
fn test_classification_and_probability_forest() {
    let mut rng = Rng::new(4455);
    let n = 600usize;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let r0 = 2.0 * rng.next_f64() - 1.0;
        let r1 = 2.0 * rng.next_f64() - 1.0;
        let cls = if r0 + r1 > 0.6 {
            2
        } else if r0 - r1 > 0.2 {
            1
        } else {
            0
        };
        x.push(vec![r0, r1, rng.next_f64(), rng.next_f64()]);
        y.push(cls);
    }
    let cfg = ForestConfig {
        n_trees: 100,
        honesty: false,
        ci_group_size: 1,
        ..ForestConfig::default()
    };
    let cf = ClassificationForest::fit(&x, &y, cfg).expect("cls fit");
    assert!(cf.oob_error < 0.15, "OOB error too high: {}", cf.oob_error);
    assert!(cf.oob_brier < 0.25);

    let (labels, probs) = cf.predict_probabilities(&x[..20]).expect("cls pred");
    assert_eq!(labels.len(), 20);
    for row in probs {
        let sum: f64 = row.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9, "probs don't sum to 1: {sum}");
    }
}

#[test]
fn test_quantile_forest_heteroskedastic_coverage() {
    let mut rng = Rng::new(6677);
    let n = 1000usize;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let row = vec![
            2.0 * rng.next_f64() - 1.0,
            2.0 * rng.next_f64() - 1.0,
            2.0 * rng.next_f64() - 1.0,
        ];
        let scale = 0.2 + 1.0 * row[1].abs();
        let yi = 2.0 * row[0] + scale * std_normal(&mut rng);
        x.push(row);
        y.push(yi);
    }
    let cfg = ForestConfig {
        n_trees: 150,
        ..ForestConfig::default()
    };
    let qf = QuantileForest::fit(&x, &y, &[0.1, 0.5, 0.9], false, cfg).expect("qf fit");
    let oob_q = qf.predict_oob(&x, &[0.1, 0.5, 0.9]).expect("qf oob");

    let mut covered = 0usize;
    for (i, qs) in oob_q.iter().enumerate() {
        assert!(qs[0] <= qs[1] + 1e-9 && qs[1] <= qs[2] + 1e-9);
        if y[i] >= qs[0] && y[i] <= qs[2] {
            covered += 1;
        }
    }
    let cov = covered as f64 / n as f64;
    assert!(
        (0.68..=0.90).contains(&cov),
        "expected ~80% nominal OOB quantile coverage, got {cov}"
    );
}

#[test]
fn test_survival_forest_logrank_score_and_cindex() {
    let mut rng = Rng::new(2468);
    let n = 600usize;
    let mut x = Vec::with_capacity(n);
    let mut time = Vec::with_capacity(n);
    let mut status = Vec::with_capacity(n);

    for _ in 0..n {
        let row = vec![
            2.0 * rng.next_f64() - 1.0,
            2.0 * rng.next_f64() - 1.0,
            2.0 * rng.next_f64() - 1.0,
            2.0 * rng.next_f64() - 1.0,
        ];
        let haz = (1.3 * row[0] - 0.9 * row[1]).exp();
        let t_ev = -(rng.next_f64().max(1e-6)).ln() / haz;
        let t_c = -(rng.next_f64().max(1e-6)).ln() / 0.4;
        time.push(t_ev.min(t_c));
        status.push(if t_ev <= t_c { 1 } else { 0 });
        x.push(row);
    }

    for rule in [
        SurvivalSplitRule::LogRank,
        SurvivalSplitRule::LogRankScore,
        SurvivalSplitRule::CIndex,
    ] {
        let cfg = ForestConfig {
            n_trees: 100,
            honesty: false,
            ci_group_size: 1,
            ..ForestConfig::default()
        };
        let sf = SurvivalForest::fit(&x, &time, &status, rule, cfg).expect("sf fit");
        assert!(
            sf.oob_c_index > 0.72,
            "SurvivalForest ({rule:?}) OOB C-index too low: {}",
            sf.oob_c_index
        );
        let pred = sf.predict(&x[..10]).expect("sf pred");
        for (surv, chf) in pred.survival.iter().zip(pred.chf.iter()) {
            for k in 1..surv.len() {
                assert!(surv[k] <= surv[k - 1] + 1e-12);
                assert!(chf[k] >= chf[k - 1] - 1e-12);
            }
        }
    }
}

#[test]
fn test_arrow_ipc_csv_and_parquet_roundtrip() {
    let tbl = ColumnTable::from_pairs(vec![
        ("x0".to_string(), vec![1.25, -2.5, 3.75, 0.0]),
        ("y".to_string(), vec![10.0, 20.5, -5.25, 42.125]),
    ])
    .expect("table");

    // 1. Arrow IPC round-trip
    let arrow_bytes = tbl.to_arrow_ipc().expect("to arrow");
    assert!(arrow_bytes.starts_with(b"ARROW1"));
    assert!(arrow_bytes.ends_with(b"ARROW1"));
    let decoded = ColumnTable::from_arrow_ipc(&arrow_bytes).expect("from arrow");
    assert_eq!(decoded, tbl);

    // 2. CSV parse with quotes & NA
    let csv = "a,\"b,c\"\n1.5,2.5\n3.0,NA\n";
    let csv_tbl = ColumnTable::from_csv_str(csv).expect("csv");
    assert_eq!(csv_tbl.n_rows, 2);
    assert_eq!(csv_tbl.column("a").expect("col a"), &[1.5, 3.0]);
    assert!(csv_tbl.column("b,c").expect("col b,c")[1].is_nan());

    // 3. Minimal Parquet PAR1 binary buffer (1 row group, 1 column DOUBLE PLAIN UNCOMPRESSED)
    let pq_bytes = build_minimal_parquet_double("val", &[1.5, -3.25, 9.0]);
    let pq_tbl = ColumnTable::from_parquet(&pq_bytes).expect("parquet");
    assert_eq!(pq_tbl.n_rows, 3);
    assert_eq!(pq_tbl.column("val").expect("val col"), &[1.5, -3.25, 9.0]);

    // 4. Parquet RLE_DICTIONARY + GZIP compression roundtrip
    let pq_gz = build_parquet_rle_dict_gzip("dict_col", &[10.5, -2.25, 42.0], &[0, 2, 1, 2, 0]);
    let pq_gz_tbl = ColumnTable::from_parquet(&pq_gz).expect("parquet rle+gzip");
    assert_eq!(pq_gz_tbl.n_rows, 5);
    assert_eq!(
        pq_gz_tbl.column("dict_col").expect("dict_col"),
        &[10.5, 42.0, -2.25, 42.0, 10.5]
    );
}

#[test]
fn test_early_censoring_and_ties_kaplan_meier_exact() {
    // Obs 0 censored at t=1.0 (before first event at t=2.0) -> risk set at t=2.0 is 5 (not 6!)
    // Obs 1,2 tied events at t=2.0 -> S(2.0) = 1 - 2/5 = 0.6
    // Obs 3 censored at t=3.0 -> leaves risk set before t=5.0 -> risk set at t=5.0 is 2
    // Obs 4 event at t=5.0 -> S(5.0) = 0.6 * (1 - 1/2) = 0.3
    let time = [1.0, 2.0, 2.0, 3.0, 5.0, 7.0];
    let status = [0u8, 1, 1, 0, 1, 0];
    let grid = [2.0, 5.0];
    let weights: Vec<(usize, f64)> = (0..6).map(|i| (i, 1.0)).collect();
    let (surv, chf) = weighted_km_na(&weights, &time, &status, &grid);
    assert!((surv[0] - 0.6).abs() < 1e-12, "S(2.0)={} != 0.6", surv[0]);
    assert!((surv[1] - 0.3).abs() < 1e-12, "S(5.0)={} != 0.3", surv[1]);
    assert!((chf[0] - 0.4).abs() < 1e-12, "H(2.0)={}", chf[0]);
    assert!((chf[1] - 0.9).abs() < 1e-12, "H(5.0)={}", chf[1]);
}

#[test]
fn test_malformed_arrow_parquet_json_and_nan_guards() {
    // 1. JSON invalid low surrogate "\uD800\u0041" must error without underflow panic
    let bad_json = JsonValue::parse(r#"{"s": "\uD800\u0041"}"#);
    assert!(matches!(
        bad_json,
        Err(CausalForestError::JsonParseError(_))
    ));

    // 2. QuantileForest rejects NaN/Inf in y
    let x_small = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
    let cfg = ForestConfig {
        n_trees: 10,
        ci_group_size: 1,
        ..ForestConfig::default()
    };
    assert!(QuantileForest::fit(
        &x_small,
        &[1.0, f64::NAN, 2.0, 3.0],
        &[0.5],
        false,
        cfg.clone()
    )
    .is_err());
    assert!(QuantileForest::fit(
        &x_small,
        &[1.0, f64::INFINITY, 2.0, 3.0],
        &[0.5],
        false,
        cfg
    )
    .is_err());

    // 3. Crafted ARROW1 with negative buffer offset / huge batch_len must return Err cleanly
    let valid_arrow = ColumnTable::from_pairs(vec![("a".to_string(), vec![1.0, 2.0])])
        .expect("tbl")
        .to_arrow_ipc()
        .expect("arrow");
    // Corrupt batch length in RecordBatch or craft truncated/bad ARROW1
    let mut bad_arrow = b"ARROW1\0\0".to_vec();
    bad_arrow.extend_from_slice(&(-1i32).to_le_bytes());
    bad_arrow.extend_from_slice(&(100i32).to_le_bytes());
    bad_arrow.extend_from_slice(b"ARROW1");
    assert!(ColumnTable::from_arrow_ipc(&bad_arrow).is_err());
    // Also flip sign of a buffer length in valid_arrow? Verify valid still succeeds and truncated fails
    assert!(ColumnTable::from_arrow_ipc(&valid_arrow[..valid_arrow.len() - 10]).is_err());

    // 4. Crafted PAR1 with bit_width > 32 and overflow headers must return Err cleanly
    let pq_bad_bw = build_parquet_rle_with_bad_bitwidth(65);
    assert!(ColumnTable::from_parquet(&pq_bad_bw).is_err());

    let mut pq_bad_footer = b"PAR1xxxx".to_vec();
    pq_bad_footer.extend_from_slice(&u32::MAX.to_le_bytes());
    pq_bad_footer.extend_from_slice(b"PAR1");
    assert!(ColumnTable::from_parquet(&pq_bad_footer).is_err());
}

fn wrap_gzip_stored(raw: &[u8]) -> Vec<u8> {
    let mut gz = vec![0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 255];
    // Single DEFLATE stored block (BFINAL=1, BTYPE=0)
    gz.push(0x01);
    let len = raw.len() as u16;
    gz.extend_from_slice(&len.to_le_bytes());
    gz.extend_from_slice(&(!len).to_le_bytes());
    gz.extend_from_slice(raw);
    // 8-byte CRC32 + ISIZE trailer (not checked by inflate_gzip, present for RFC1952 framing)
    gz.extend_from_slice(&0u32.to_le_bytes());
    gz.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    gz
}

fn build_parquet_rle_dict_gzip(col_name: &str, dict: &[f64], indices: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"PAR1");

    // 1. DictionaryPage (PLAIN DOUBLE, GZIP)
    let mut dict_raw = Vec::new();
    for &v in dict {
        dict_raw.extend_from_slice(&v.to_le_bytes());
    }
    let dict_gz = wrap_gzip_stored(&dict_raw);
    let dict_page_offset = out.len() as i64;
    let mut dph = Vec::new();
    dph.push((1 << 4) | 5); // fid 1 page_type = 2 (DICTIONARY_PAGE)
    push_zigzag_i32(&mut dph, 2);
    dph.push((1 << 4) | 5); // fid 2 uncomp_sz
    push_zigzag_i32(&mut dph, dict_raw.len() as i32);
    dph.push((1 << 4) | 5); // fid 3 comp_sz
    push_zigzag_i32(&mut dph, dict_gz.len() as i32);
    dph.push((4 << 4) | 12); // fid 7 DictionaryPageHeader
    dph.push((1 << 4) | 5); // fid 1 num_values
    push_zigzag_i32(&mut dph, dict.len() as i32);
    dph.push(0);
    dph.push(0);
    out.extend_from_slice(&dph);
    out.extend_from_slice(&dict_gz);

    // 2. DataPage (RLE_DICTIONARY encoding=8, bit_width=2, GZIP)
    let mut rle_raw = vec![2u8]; // bit_width = 2
                                 // bit-packed run of 1 group (=8 values): header = (1 << 1) | 1 = 3
    rle_raw.push(3u8);
    let mut packed = [0u8; 2]; // 8 * 2 bits = 16 bits = 2 bytes
    for (i, &idx) in indices.iter().enumerate() {
        let bit_off = i * 2;
        packed[bit_off / 8] |= (idx & 0x03) << (bit_off % 8);
    }
    rle_raw.extend_from_slice(&packed);
    let data_gz = wrap_gzip_stored(&rle_raw);
    let data_page_offset = out.len() as i64;
    let mut ph = Vec::new();
    ph.push((1 << 4) | 5); // fid 1 page_type = 0
    push_zigzag_i32(&mut ph, 0);
    ph.push((1 << 4) | 5); // fid 2 uncomp_sz
    push_zigzag_i32(&mut ph, rle_raw.len() as i32);
    ph.push((1 << 4) | 5); // fid 3 comp_sz
    push_zigzag_i32(&mut ph, data_gz.len() as i32);
    ph.push((2 << 4) | 12); // fid 5 DataPageHeader
    ph.push((1 << 4) | 5); // fid 1 num_values
    push_zigzag_i32(&mut ph, indices.len() as i32);
    ph.push((1 << 4) | 5); // fid 2 encoding = 8 (RLE_DICTIONARY)
    push_zigzag_i32(&mut ph, 8);
    ph.push(0);
    ph.push(0);
    out.extend_from_slice(&ph);
    out.extend_from_slice(&data_gz);

    let total_compressed = (out.len() - dict_page_offset as usize) as i64;

    // FileMetaData
    let mut fm = Vec::new();
    fm.push((1 << 4) | 5);
    push_zigzag_i32(&mut fm, 1);
    fm.push((1 << 4) | 9);
    fm.push((2 << 4) | 12);
    fm.push((4 << 4) | 8);
    push_varint(&mut fm, 6);
    fm.extend_from_slice(b"schema");
    fm.push((1 << 4) | 5);
    push_zigzag_i32(&mut fm, 1);
    fm.push(0);
    fm.push((1 << 4) | 5);
    push_zigzag_i32(&mut fm, 5); // DOUBLE
    fm.push((3 << 4) | 8);
    push_varint(&mut fm, col_name.len() as u64);
    fm.extend_from_slice(col_name.as_bytes());
    fm.push(0);
    fm.push((1 << 4) | 6);
    push_zigzag_i64(&mut fm, indices.len() as i64);
    fm.push((1 << 4) | 9);
    fm.push((1 << 4) | 12);
    fm.push((1 << 4) | 9);
    fm.push((1 << 4) | 12);
    fm.push((3 << 4) | 12);
    fm.push((1 << 4) | 5); // fid 1 phys_type = 5 (DOUBLE)
    push_zigzag_i32(&mut fm, 5);
    fm.push((3 << 4) | 5); // fid 4 codec = 2 (GZIP)
    push_zigzag_i32(&mut fm, 2);
    fm.push((1 << 4) | 6); // fid 5 num_values
    push_zigzag_i64(&mut fm, indices.len() as i64);
    fm.push((2 << 4) | 6); // fid 7 total_compressed_size
    push_zigzag_i64(&mut fm, total_compressed);
    fm.push((2 << 4) | 6); // fid 9 data_page_offset
    push_zigzag_i64(&mut fm, data_page_offset);
    fm.push((2 << 4) | 6); // fid 11 dictionary_page_offset
    push_zigzag_i64(&mut fm, dict_page_offset);
    fm.push(0);
    fm.push(0);
    fm.push(0);
    fm.push(0);
    let fm_len = fm.len() as u32;
    out.extend_from_slice(&fm);
    out.extend_from_slice(&fm_len.to_le_bytes());
    out.extend_from_slice(b"PAR1");
    out
}

fn build_parquet_rle_with_bad_bitwidth(bad_bw: u8) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"PAR1");
    let dict_raw = 1.0_f64.to_le_bytes();
    let dict_page_offset = out.len() as i64;
    let mut dph = Vec::new();
    dph.push((1 << 4) | 5);
    push_zigzag_i32(&mut dph, 2);
    dph.push((1 << 4) | 5);
    push_zigzag_i32(&mut dph, 8);
    dph.push((1 << 4) | 5);
    push_zigzag_i32(&mut dph, 8);
    dph.push((4 << 4) | 12);
    dph.push((1 << 4) | 5);
    push_zigzag_i32(&mut dph, 1);
    dph.push(0);
    dph.push(0);
    out.extend_from_slice(&dph);
    out.extend_from_slice(&dict_raw);

    let rle_raw = [bad_bw, 0u8, 0u8];
    let data_page_offset = out.len() as i64;
    let mut ph = Vec::new();
    ph.push((1 << 4) | 5);
    push_zigzag_i32(&mut ph, 0);
    ph.push((1 << 4) | 5);
    push_zigzag_i32(&mut ph, rle_raw.len() as i32);
    ph.push((1 << 4) | 5);
    push_zigzag_i32(&mut ph, rle_raw.len() as i32);
    ph.push((2 << 4) | 12);
    ph.push((1 << 4) | 5);
    push_zigzag_i32(&mut ph, 1);
    ph.push((1 << 4) | 5);
    push_zigzag_i32(&mut ph, 8);
    ph.push(0);
    ph.push(0);
    out.extend_from_slice(&ph);
    out.extend_from_slice(&rle_raw);
    let total_compressed = (out.len() - dict_page_offset as usize) as i64;

    let mut fm = Vec::new();
    fm.push((1 << 4) | 5);
    push_zigzag_i32(&mut fm, 1);
    fm.push((1 << 4) | 9);
    fm.push((2 << 4) | 12);
    fm.push((4 << 4) | 8);
    push_varint(&mut fm, 6);
    fm.extend_from_slice(b"schema");
    fm.push((1 << 4) | 5);
    push_zigzag_i32(&mut fm, 1);
    fm.push(0);
    fm.push((1 << 4) | 5);
    push_zigzag_i32(&mut fm, 5);
    fm.push((3 << 4) | 8);
    push_varint(&mut fm, 1);
    fm.extend_from_slice(b"v");
    fm.push(0);
    fm.push((1 << 4) | 6);
    push_zigzag_i64(&mut fm, 1);
    fm.push((1 << 4) | 9);
    fm.push((1 << 4) | 12);
    fm.push((1 << 4) | 9);
    fm.push((1 << 4) | 12);
    fm.push((3 << 4) | 12);
    fm.push((1 << 4) | 5);
    push_zigzag_i32(&mut fm, 5);
    fm.push((3 << 4) | 5);
    push_zigzag_i32(&mut fm, 0);
    fm.push((1 << 4) | 6);
    push_zigzag_i64(&mut fm, 1);
    fm.push((2 << 4) | 6);
    push_zigzag_i64(&mut fm, total_compressed);
    fm.push((2 << 4) | 6);
    push_zigzag_i64(&mut fm, data_page_offset);
    fm.push((2 << 4) | 6);
    push_zigzag_i64(&mut fm, dict_page_offset);
    fm.push(0);
    fm.push(0);
    fm.push(0);
    fm.push(0);
    let fm_len = fm.len() as u32;
    out.extend_from_slice(&fm);
    out.extend_from_slice(&fm_len.to_le_bytes());
    out.extend_from_slice(b"PAR1");
    out
}

fn push_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        if v & !0x7F == 0 {
            buf.push(v as u8);
            break;
        }
        buf.push(((v & 0x7F) | 0x80) as u8);
        v >>= 7;
    }
}

fn push_zigzag_i32(buf: &mut Vec<u8>, v: i32) {
    let zz = ((v << 1) ^ (v >> 31)) as u32;
    push_varint(buf, zz as u64);
}

fn push_zigzag_i64(buf: &mut Vec<u8>, v: i64) {
    let zz = ((v << 1) ^ (v >> 63)) as u64;
    push_varint(buf, zz);
}

fn build_minimal_parquet_double(col_name: &str, vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"PAR1");

    let mut payload = Vec::new();
    for &v in vals {
        payload.extend_from_slice(&v.to_le_bytes());
    }

    let data_page_offset = out.len() as i64;
    // Thrift Compact PageHeader:
    // field 1 (type: i32 = 0 DATA_PAGE), field 2 (uncomp_sz), field 3 (comp_sz), field 5 (DataPageHeader struct)
    let mut ph = Vec::new();
    ph.push((1 << 4) | 5); // fid=1 i32
    push_zigzag_i32(&mut ph, 0);
    ph.push((1 << 4) | 5); // fid=2 i32
    push_zigzag_i32(&mut ph, payload.len() as i32);
    ph.push((1 << 4) | 5); // fid=3 i32
    push_zigzag_i32(&mut ph, payload.len() as i32);
    ph.push((2 << 4) | 12); // fid=5 struct DataPageHeader
    ph.push((1 << 4) | 5); // fid=1 num_values
    push_zigzag_i32(&mut ph, vals.len() as i32);
    ph.push((1 << 4) | 5); // fid=2 encoding = 0 (PLAIN)
    push_zigzag_i32(&mut ph, 0);
    ph.push(0); // stop DataPageHeader
    ph.push(0); // stop PageHeader

    let total_compressed = (ph.len() + payload.len()) as i64;
    out.extend_from_slice(&ph);
    out.extend_from_slice(&payload);

    // FileMetaData (Thrift Compact):
    // field 1: version (1), field 2: schema list, field 3: num_rows, field 4: row_groups list
    let mut fm = Vec::new();
    fm.push((1 << 4) | 5);
    push_zigzag_i32(&mut fm, 1);

    // field 2: list<SchemaElement> of len 2 (root + 1 leaf)
    fm.push((1 << 4) | 9);
    fm.push((2 << 4) | 12); // len=2, type=STRUCT
                            // SchemaElement 0 (root): fid 4 name="schema", fid 5 num_children=1
    fm.push((4 << 4) | 8);
    push_varint(&mut fm, 6);
    fm.extend_from_slice(b"schema");
    fm.push((1 << 4) | 5);
    push_zigzag_i32(&mut fm, 1);
    fm.push(0);
    // SchemaElement 1 (leaf): fid 1 type=5 (DOUBLE), fid 4 name=col_name
    fm.push((1 << 4) | 5);
    push_zigzag_i32(&mut fm, 5);
    fm.push((3 << 4) | 8);
    push_varint(&mut fm, col_name.len() as u64);
    fm.extend_from_slice(col_name.as_bytes());
    fm.push(0);

    // field 3: num_rows (i64)
    fm.push((1 << 4) | 6);
    push_zigzag_i64(&mut fm, vals.len() as i64);

    // field 4: list<RowGroup> of len 1
    fm.push((1 << 4) | 9);
    fm.push((1 << 4) | 12);
    // RowGroup: fid 1 columns list<ColumnChunk> len 1
    fm.push((1 << 4) | 9);
    fm.push((1 << 4) | 12);
    // ColumnChunk: fid 3 meta_data struct ColumnMetaData
    fm.push((3 << 4) | 12);
    fm.push((1 << 4) | 5); // fid 1 phys_type = 5 (DOUBLE)
    push_zigzag_i32(&mut fm, 5);
    fm.push((3 << 4) | 5); // fid 4 codec = 0 (UNCOMPRESSED)
    push_zigzag_i32(&mut fm, 0);
    fm.push((1 << 4) | 6); // fid 5 num_values
    push_zigzag_i64(&mut fm, vals.len() as i64);
    fm.push((2 << 4) | 6); // fid 7 total_compressed_size
    push_zigzag_i64(&mut fm, total_compressed);
    fm.push((2 << 4) | 6); // fid 9 data_page_offset
    push_zigzag_i64(&mut fm, data_page_offset);
    fm.push(0); // stop ColumnMetaData
    fm.push(0); // stop ColumnChunk
    fm.push(0); // stop RowGroup
    fm.push(0); // stop FileMetaData

    let fm_len = fm.len() as u32;
    out.extend_from_slice(&fm);
    out.extend_from_slice(&fm_len.to_le_bytes());
    out.extend_from_slice(b"PAR1");
    out
}
