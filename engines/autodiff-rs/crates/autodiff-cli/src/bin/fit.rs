use autodiff_cli::{Result, Table, regression::fit};
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: fit FILE METHOD Y X ...")?;
    let method = args.next().ok_or("missing method")?;
    let mut names: Vec<_> = args.collect();
    if names.len() < 2 {
        return Err("expected response and predictors".into());
    }
    if method.starts_with("CRV") {
        names.push(
            method
                .split_once(':')
                .ok_or("specify CRV1:group, CRV2:group or CRV3:group")?
                .1
                .to_owned(),
        );
    }
    println!("{}", fit(&Table::read(&path, &names)?, &method)?);
    Ok(())
}
