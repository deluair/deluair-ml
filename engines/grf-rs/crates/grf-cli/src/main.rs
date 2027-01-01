mod table;
use memmap2::Mmap;
use std::{
    env,
    fs::File,
    io::{self, Write},
    process::ExitCode,
};
fn map(path: &str) -> Result<Mmap, String> {
    let f = File::open(path).map_err(|e| e.to_string())?;
    // Users must keep input files immutable until the command exits.
    unsafe { Mmap::map(&f) }.map_err(|e| e.to_string())
}
fn doubles(data: &[u8]) -> Result<&[f64], String> {
    // All bit patterns are valid doubles. Reject partial elements.
    let (head, body, tail) = unsafe { data.align_to::<f64>() };
    if !head.is_empty() || !tail.is_empty() {
        return Err("expected native doubles".into());
    }
    Ok(body)
}
fn run() -> Result<(), String> {
    let a: Vec<_> = env::args().skip(1).collect();
    if a.first().is_some_and(|s| s == "analyze") {
        return table::run(&a);
    }
    if !(11..=12).contains(&a.len()) {
        return Err(
            "usage: grf OP N P ARG TREES SEED CLUSTERED SE MIN_LEAF OUTPUT_COUNT TRAIN [QUERY]"
                .into(),
        );
    }
    let spec = a[..9]
        .iter()
        .map(|s| s.parse::<f64>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| "invalid numeric parameter")?;
    let train = map(&a[10])?;
    let query = a.get(11).map(|s| map(s)).transpose()?;
    let mut out = vec![0.; a[9].parse().map_err(|_| "invalid output count")?];
    grf_core::ffi::run(
        &spec,
        doubles(&train)?,
        doubles(query.as_deref().unwrap_or_default())?,
        &mut out,
    )?;
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    for v in out {
        writeln!(stdout, "{v}").map_err(|e| e.to_string())?
    }
    stdout.flush().map_err(|e| e.to_string())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
