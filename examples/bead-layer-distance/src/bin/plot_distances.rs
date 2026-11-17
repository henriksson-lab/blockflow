use blockflow_bead_layer_distance::distribution::{plot, PlotConfig};
use clap::Parser;
fn main() {
    let config = PlotConfig::parse();
    match plot(&config) {
        Ok(n) => println!(
            "Plotted {n} datasets in {}; summary: {}",
            config.out.display(),
            config.out.with_extension("csv").display()
        ),
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    }
}
