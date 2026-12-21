//! `pi` binary entry point.

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = pi_coding_agent::app::run(args, pi_coding_agent::app::Env::current()).await;
    std::process::exit(code);
}
