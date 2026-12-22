//! Raw-YUV -> HEVC command line for `rusty_h265 encode` / `--encode` and the
//! `rusty_h265_enc` alias. Shared by both binaries through `#[path]`.

use std::io::Write;

fn usage(prog: &str) {
    eprintln!("usage: {prog} <in.yuv> <out.hevc> --width W --height H [options]");
    eprintln!("       (or: {prog} encode <in.yuv> <out.hevc> --width W --height H [options])");
    eprintln!("options:");
    eprintln!("  --width W, --height H     coded picture size in luma samples (required)");
    eprintln!("  --qp Q                    quantisation parameter 0..=51 (default 26)");
    eprintln!("  --fps N[/D]               frame rate for the SPS timing info (default 30)");
    eprintln!("  --input-format F          yuv420p (default), yuv420p10le, yuv420p12le, yuv422p,");
    eprintln!("                            yuv422p10le, yuv422p12le, yuv444p, yuv444p10le, yuv444p12le,");
    eprintln!("                            gray, gray10le, gray12le");
    eprintln!("  --bit-depth B             must match the input format's bit depth (8/10/12)");
    eprintln!("  --threads N|auto          encoder worker count (default auto: available CPUs up to 64; output deterministic)");
    eprintln!("  --intra-period N          IDR interval in frames (default 1 = all-intra; >1 enables P/B inter)");
    eprintln!("  --b-frames N              B pictures between anchors (requires --intra-period >= N+2)");
    eprintln!("  --bitrate K               target bitrate in kbit/s (ABR feedback; default 0 = constant QP)");
    eprintln!("  --refs N                  references per list, 1..=4 (default 1)");
    eprintln!("  --[no-]weights            explicit weighted prediction (default off; experimental)");
    eprintln!("  --[no-]tmvp               temporal motion vector prediction (default on)");
    eprintln!("  --[no-]loop-filter        encoder deblocking filter (default on)");
    eprintln!("  --[no-]sao                encoder sample-adaptive offset (default on)");
    eprintln!("  --[no-]adaptive-qp        finer quantiser for blocks later pictures reuse (default on)");
    eprintln!("  --tiles N                 tile columns, N=1 off (default 1); with --threads N tiles encode in parallel");
    eprintln!("  --tile-rows N             tile rows (default 0 = same as --tiles, a square grid)");
    eprintln!("  --wpp                     wavefront row substreams (requires --tiles 1)");
    eprintln!("  --two-pass                two-pass rate-control analysis (requires --bitrate)");
    eprintln!("  --cbr                     CBR/VBV rate control (requires --bitrate)");
    eprintln!("  --help                    this text");
}

/// Default worker count: every available CPU, capped at the encoder's
/// supported maximum (64). Output is bit-identical for every thread count.
fn auto_threads() -> u32 {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(64) as u32)
}

fn parse_usize(flag: &str, v: Option<&String>) -> usize {
    match v.map(|s| s.parse::<usize>()) {
        Some(Ok(n)) => n,
        _ => {
            eprintln!("{flag}: expected a non-negative integer");
            std::process::exit(2);
        }
    }
}

/// If `args` select encode mode, run it and exit. Returns false for decode.
pub fn maybe_encode(args: &[String], prog: &str) -> bool {
    let mut mode = false;
    if args.iter().skip(1).any(|a| a == "--encode" || a == "-e" || a == "encode") {
        mode = true;
    }
    if args.iter().skip(1).any(|a| a == "--help" || a == "-h") && mode {
        usage(prog);
        std::process::exit(0);
    }
    if !mode {
        return false;
    }
    run(args, prog, true);
    true
}

/// Entry point for the `rusty_h265_enc` alias: always encode mode.
pub fn run_enc(args: &[String], prog: &str) {
    let mut a: Vec<String> = vec![args.first().cloned().unwrap_or_default()];
    a.extend_from_slice(&args[1..]);
    if !a.iter().skip(1).any(|x| x == "--help" || x == "-h") {
        a.push("--encode".to_string());
    }
    run(&a, prog, false);
}

/// Parse and run encode mode; exits the process.
fn run(args: &[String], prog: &str, invoke_mode: bool) {
    let mut positional: Vec<String> = Vec::new();
    let mut width: Option<usize> = None;
    let mut height: Option<usize> = None;
    let mut qp: i32 = 26;
    let mut fps_num: u32 = 30;
    let mut fps_den: u32 = 1;
    let mut fmt = String::from("yuv420p");
    let mut bit_depth: Option<u8> = None;
    let mut intra_period: u32 = 1;
    let mut b_frames: u32 = 0;
    let mut bitrate_kbps: u32 = 0;
    let mut threads: u32 = auto_threads();
    let mut refs: u32 = 1;
    let mut weighted_pred = false;
    let mut temporal_mvp = true;
    let mut loop_filter = true;
    let mut sao = true;
    let mut tiles: u32 = 1;
    let mut tile_rows: u32 = 0;
    let mut wpp = false;
    let mut two_pass = false;
    let mut cbr = false;
    let mut adaptive_qp = true;
    let mut help = false;
    let mut i = 1usize;
    // Skip the mode word / flag at position 1.
    if args.get(1).is_some_and(|x| x == "encode" || x == "--encode" || x == "-e") {
        i = 2;
    }
    let take_value = |i: &mut usize, inline: Option<&str>| -> Option<String> {
        if let Some(v) = inline {
            return Some(v.to_string());
        }
        *i += 1;
        args.get(*i).cloned()
    };
    while i < args.len() {
        let a = &args[i];
        let (flag, inline) = match a.split_once('=') {
            Some((k, v)) if k.starts_with('-') => (k, Some(v)),
            _ => (a.as_str(), None),
        };
        match flag {
            "--help" | "-h" => help = true,
            "--encode" | "-e" | "encode" => {}
            "--width" | "-w" => width = Some(parse_usize("--width", take_value(&mut i, inline).as_ref())),
            "--height" => height = Some(parse_usize("--height", take_value(&mut i, inline).as_ref())),
            "--qp" | "-q" => {
                qp = match take_value(&mut i, inline).and_then(|s| s.parse::<i32>().ok()) {
                    Some(n) => n,
                    None => {
                        eprintln!("--qp: expected an integer 0..=51");
                        std::process::exit(2);
                    }
                }
            }
            "--fps" => {
                let v = take_value(&mut i, inline).unwrap_or_default();
                let (n, d) = match v.split_once('/') {
                    Some((n, d)) => (n.parse::<u32>().ok(), d.parse::<u32>().ok()),
                    None => (v.parse::<u32>().ok(), Some(1)),
                };
                match (n, d) {
                    (Some(n), Some(d)) if n > 0 && d > 0 => {
                        fps_num = n;
                        fps_den = d;
                    }
                    _ => {
                        eprintln!("--fps: expected N or N/D, got {v:?}");
                        std::process::exit(2);
                    }
                }
            }
            "--input-format" | "--pix-fmt" | "--format" => fmt = take_value(&mut i, inline).unwrap_or_default(),
            "--bit-depth" => {
                bit_depth = Some(match take_value(&mut i, inline).and_then(|s| s.parse::<u8>().ok()) {
                    Some(b @ (8 | 10 | 12)) => b,
                    _ => {
                        eprintln!("--bit-depth: expected 8, 10 or 12");
                        std::process::exit(2);
                    }
                });
            }
            "--threads" | "-t" => {
                let v = take_value(&mut i, inline).unwrap_or_default();
                if v == "auto" {
                    threads = auto_threads();
                } else {
                    match v.parse::<u32>() {
                        Ok(n) => threads = n.max(1),
                        Err(_) => {
                            eprintln!("--threads: expected a positive integer or auto");
                            std::process::exit(2);
                        }
                    }
                }
            }
            "--intra-period" | "--gop" | "--keyint" => {
                intra_period = match take_value(&mut i, inline).and_then(|s| s.parse::<u32>().ok()) {
                    Some(n) if n >= 1 => n,
                    _ => {
                        eprintln!("--intra-period: expected a positive integer");
                        std::process::exit(2);
                    }
                };
            }
            "--b-frames" | "--bframes" => {
                b_frames = match take_value(&mut i, inline).and_then(|s| s.parse::<u32>().ok()) {
                    Some(n) => n,
                    None => {
                        eprintln!("--b-frames: expected a non-negative integer");
                        std::process::exit(2);
                    }
                };
            }
            "--bitrate" | "--bitrate-kbps" => {
                bitrate_kbps = match take_value(&mut i, inline).and_then(|s| s.parse::<u32>().ok()) {
                    Some(n) => n,
                    None => {
                        eprintln!("--bitrate: expected a target bitrate in kbit/s");
                        std::process::exit(2);
                    }
                };
            }
            "--refs" => {
                refs = match take_value(&mut i, inline).and_then(|s| s.parse::<u32>().ok()) {
                    Some(n) => n,
                    None => {
                        eprintln!("--refs: expected an integer 1..=4");
                        std::process::exit(2);
                    }
                };
            }
            "--weights" => weighted_pred = true,
            "--no-weights" => weighted_pred = false,
            "--tmvp" => temporal_mvp = true,
            "--no-tmvp" => temporal_mvp = false,
            "--loop-filter" => loop_filter = true,
            "--no-loop-filter" => loop_filter = false,
            "--sao" => sao = true,
            "--no-sao" => sao = false,
            "--tiles" => {
                tiles = match take_value(&mut i, inline).and_then(|s| s.parse::<u32>().ok()) {
                    Some(n) => n,
                    None => {
                        eprintln!("--tiles: expected an integer 1..=8");
                        std::process::exit(2);
                    }
                };
            }
            "--tile-rows" => {
                tile_rows = match take_value(&mut i, inline).and_then(|s| s.parse::<u32>().ok()) {
                    Some(n) => n,
                    None => {
                        eprintln!("--tile-rows: expected an integer 0..=8");
                        std::process::exit(2);
                    }
                };
            }
            "--wpp" => wpp = true,
            "--two-pass" => two_pass = true,
            "--cbr" => cbr = true,
            "--adaptive-qp" => adaptive_qp = true,
            "--no-adaptive-qp" => adaptive_qp = false,
            "--isa" => {
                let _ = take_value(&mut i, inline);
            }
            _ if a.starts_with('-') && a != "-" => {
                eprintln!("{prog}: unknown option {a:?}");
                usage(prog);
                std::process::exit(2);
            }
            _ => positional.push(a.clone()),
        }
        i += 1;
    }
    let _ = invoke_mode;
    if help || positional.len() < 2 {
        usage(prog);
        std::process::exit(if help { 0 } else { 2 });
    }
    let (Some(width), Some(height)) = (width, height) else {
        eprintln!("{prog}: --width and --height are required");
        usage(prog);
        std::process::exit(2);
    };
    let (chroma_format_idc, fmt_depth): (u8, u8) = match fmt.as_str() {
        "yuv420p" | "yuv420" | "420" => (1, 8),
        "yuv420p10le" | "yuv420p10" => (1, 10),
        "yuv420p12le" | "yuv420p12" => (1, 12),
        "yuv422p" | "yuv422" | "422" => (2, 8),
        "yuv422p10le" | "yuv422p10" => (2, 10),
        "yuv422p12le" | "yuv422p12" => (2, 12),
        "yuv444p" | "yuv444" | "444" => (3, 8),
        "yuv444p10le" | "yuv444p10" => (3, 10),
        "yuv444p12le" | "yuv444p12" => (3, 12),
        "gray" | "yuv400p" | "400" => (0, 8),
        "gray10le" | "gray10" | "yuv400p10le" => (0, 10),
        "gray12le" | "gray12" | "yuv400p12le" => (0, 12),
        other => {
            eprintln!("--input-format: unsupported format {other:?}");
            std::process::exit(2);
        }
    };
    let bit_depth = bit_depth.unwrap_or(fmt_depth);
    // A --bit-depth override keeps the chroma family but changes the sample
    // width; reject mismatches between a 10/12-bit format tag and an 8-bit
    // override only when it would silently reinterpret bytes.
    if bit_depth != fmt_depth {
        eprintln!("--bit-depth {bit_depth} conflicts with --input-format {fmt:?}");
        std::process::exit(2);
    }
    let cfg = rusty_h265::encoder::EncoderConfig {
        width,
        height,
        chroma_format_idc,
        bit_depth_luma: bit_depth,
        bit_depth_chroma: bit_depth,
        qp,
        fps_num,
        fps_den,
        intra_period,
        b_frames,
        bitrate_kbps,
        threads,
        refs,
        weighted_pred,
        temporal_mvp,
        loop_filter,
        sao,
        tiles,
        tile_rows,
        wpp,
        two_pass,
        cbr,
        adaptive_qp,
    };
    if let Err(e) = cfg.validate() {
        eprintln!("{prog}: {e}");
        std::process::exit(2);
    }
    let cfg_for_size = cfg;
    let data = match std::fs::read(&positional[0]) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("read {}: {e}", positional[0]);
            std::process::exit(2);
        }
    };
    let bytes_per = if bit_depth > 8 { 2 } else { 1 };
    let samples_luma = width * height;
    let samples_chroma = match chroma_format_idc {
        0 => 0,
        1 => (width / 2) * (height / 2),
        2 => (width / 2) * height,
        _ => width * height,
    };
    let frame_bytes = (samples_luma + 2 * samples_chroma) * bytes_per;
    if data.is_empty() || frame_bytes == 0 || data.len() % frame_bytes != 0 {
        eprintln!("{prog}: input is {} bytes, not a whole number of {width}x{height} {fmt} frames ({frame_bytes} bytes each)", data.len());
        std::process::exit(2);
    }
    let frames: Vec<&[u8]> = data.chunks_exact(frame_bytes).collect();
    let t0 = std::time::Instant::now();
    let stream = match rusty_h265::encoder::encode_slices(&cfg_for_size, &frames) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{prog}: encode failed: {e}");
            std::process::exit(1);
        }
    };
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    if positional[1] != "-" {
        let mut f = match std::fs::File::create(&positional[1]) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("create {}: {e}", positional[1]);
                std::process::exit(2);
            }
        };
        if let Err(e) = f.write_all(&stream) {
            eprintln!("write {}: {e}", positional[1]);
            std::process::exit(1);
        }
    }
    println!(
        "encoded frames={} bytes={} width={} height={} qp={} bit_depth={} chroma_format_idc={} fps={}/{} intra_period={} b_frames={} bitrate_kbps={} threads={} encode_ms={:.1}",
        frames.len(),
        stream.len(),
        width,
        height,
        qp,
        bit_depth,
        chroma_format_idc,
        fps_num,
        fps_den,
        intra_period,
        b_frames,
        bitrate_kbps,
        threads,
        ms
    );
}
