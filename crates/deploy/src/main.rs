#[tokio::main(flavor = "current_thread")]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = leleka_deploy::app::main_with(args).await;
    std::process::exit(code);
}
