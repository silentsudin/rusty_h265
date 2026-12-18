//! HEVC encoder front end: `rusty_h265_enc <in.yuv> <out.hevc> --width W --height H [options]`.
//! The same encoder is available as `rusty_h265 encode ...` / `rusty_h265 --encode ...`.

#[allow(dead_code)]
#[path = "shared/enc_cli.rs"]
mod enc_cli;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    enc_cli::run_enc(&args, "rusty_h265_enc");
}
