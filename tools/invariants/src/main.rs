//! `mrl-invariants`: checks the database named by `MRL_DATABASE__URL` (else `DATABASE_URL`).
//! Prints one line when every invariant holds (exit 0), else one line per broken rule
//! (exit 1). Exit 2 when the database can't be read.

use mrl_server::config::Overrides;
use mrl_server::{Config, Db};
use std::process::ExitCode;

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(broken) if broken.is_empty() => {
            println!("All invariants hold.");
            ExitCode::SUCCESS
        }
        Ok(broken) => {
            for line in &broken {
                println!("{line}");
            }
            ExitCode::from(1)
        }
        Err(e) => {
            eprintln!("The invariants could not be checked: {e}");
            ExitCode::from(2)
        }
    }
}

async fn run() -> Result<Vec<String>, String> {
    let mut env: Vec<(String, String)> = std::env::vars().collect();
    if !env.iter().any(|(k, _)| k == "MRL_DATABASE__URL") {
        if let Ok(url) = std::env::var("DATABASE_URL") {
            env.push(("MRL_DATABASE__URL".into(), url));
        }
    }
    let config = Config::load(None, env, &Overrides::default()).map_err(|e| e.explain())?;
    let url = config
        .database
        .url
        .clone()
        .ok_or("set MRL_DATABASE__URL or DATABASE_URL")?;
    let db = Db::connect_lazy(
        &config.database,
        url.parse().map_err(|_| "the database URL can't be read")?,
    );
    mrl_invariants::check(&db)
        .await
        .map_err(|e| format!("the database did not answer: {e}"))
}
