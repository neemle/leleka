mod cli;
mod serve;

#[tokio::main]
async fn main() -> Result<(), strata_control::BoxError> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    cli::run(&args).await
}
