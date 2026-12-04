use anyhow::Result;
use clap::{Parser, Subcommand};
use drifting_distillation::train::{self, TrainArgs};

#[derive(Parser)]
#[command(
    version,
    about = "Standalone Rust/LibTorch translation of Dataset Distillation via Drifting"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    /// Distill independent ImageFolder classes using a verified frozen encoder.
    Train(TrainArgs),
}
fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Train(args) => {
            let report = train::run(&args)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    }
    Ok(())
}
