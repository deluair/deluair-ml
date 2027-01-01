use fmincon_core::{budget_kkt, Isotonic};
use std::{fs, hint::black_box, io::Write, time::Instant};

fn measure(name: &str, size: usize, mut run: impl FnMut(&mut [f64])) {
    let mut out = vec![0.; size];
    for _ in 0..10 {
        let start = Instant::now();
        run(black_box(&mut out));
        black_box(&out);
        println!("{name} {}", start.elapsed().as_secs_f64() * 1000.);
    }
    let mut file =
        std::io::BufWriter::new(fs::File::create(format!("target/rust-{name}.bin")).unwrap());
    for x in out {
        file.write_all(&x.to_ne_bytes()).unwrap();
    }
    file.flush().unwrap();
}

fn main() {
    let mut yields = Vec::new();
    let mut offsets = vec![0];
    let names: Vec<_> = (1..=30).map(|i| format!("SVENY{i:02}")).collect();
    fmincon_cli::read_rows("data/gsw.csv.gz", &names, |row| {
        yields.extend(row.iter().flatten().copied());
        if yields.len() > *offsets.last().unwrap() {
            offsets.push(yields.len());
        }
    })
    .unwrap();
    let mut work = Isotonic::default();
    measure("curves", yields.len(), |out| {
        for w in offsets.windows(2) {
            assert!(work.project(&yields[w[0]..w[1]], &mut out[w[0]..w[1]]));
        }
    });
    const N: usize = 8;
    let bytes = fs::read("target/kkt.bin").unwrap();
    assert_eq!(bytes.len() % (8 * N * N), 0);
    let matrices: Vec<_> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|x| f64::from_ne_bytes(*x))
        .collect();
    measure("kkt", matrices.len() / N, |out| {
        assert!(budget_kkt::<N>(&matrices, out));
    });
}
