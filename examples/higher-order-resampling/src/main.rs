use blockflow::{Error, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    Prepare {
        #[arg(long)]
        out: PathBuf,
    },
    Run {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
}
fn main() -> Result<()> {
    if cfg!(debug_assertions) {
        return Err(Error::invalid("use cargo run --release"));
    }
    match Cli::parse().command {
        Command::Prepare { out } => blockflow_higher_order_resampling::prepare(&out),
        Command::Run { config, out } => {
            let cfg = blockflow_example_support::read_json(&config)?;
            println!("{}", blockflow_higher_order_resampling::run(&cfg, &out)?);
            Ok(())
        }
    }
}
