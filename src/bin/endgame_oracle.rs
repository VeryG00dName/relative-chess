use relative_chess::{chess::Position, endgame::{self, Certificate, Limits}};
use serde::Deserialize;
use serde_json::json;
use std::io::{self, BufRead, Write};

#[derive(Deserialize)]
struct Request {
    #[serde(default)] op: String,
    position: Option<Position>,
    #[serde(default)] limits: Limits,
    certificate: Option<Certificate>,
}
fn main() {
    let mut output = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let result = (|| -> Result<serde_json::Value, String> {
            let line = line.map_err(|e| e.to_string())?;
            let r: Request = serde_json::from_str(&line).map_err(|e| e.to_string())?;
            if r.op == "identity" {
                Ok(json!({"format":endgame::FORMAT,
                    "algorithms":["depth_first","proof_number","proof_number_widening"],
                    "rules_version":relative_chess::material::RULES_VERSION,
                    "resolver_version":relative_chess::actions::RESOLVER_VERSION}))
            } else if r.op == "verify" {
                endgame::verify(&r.certificate.ok_or("Missing certificate")?)?;
                Ok(json!({"verified":true}))
            } else if r.op.is_empty() || r.op == "solve" {
                serde_json::to_value(endgame::solve(&r.position.ok_or("Missing position")?, r.limits)?).map_err(|e| e.to_string())
            } else { Err("Unknown oracle operation".into()) }
        })();
        let value = result.unwrap_or_else(|error| json!({"error":error}));
        writeln!(output, "{value}").unwrap(); output.flush().unwrap();
    }
}
