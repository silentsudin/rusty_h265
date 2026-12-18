use std::sync::Arc;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let threads: usize = args[2].parse().unwrap();
    let reps: usize = args.get(3).map_or(20, |s| s.parse().unwrap());
    let data = Arc::new(std::fs::read(path).unwrap());
    let start = Instant::now();
    let mut handles = Vec::new();
    for _ in 0..threads {
        let d = data.clone();
        handles.push(std::thread::spawn(move || {
            let mut frames = 0usize;
            for _ in 0..reps {
                let mut dec = rusty_h265::Decoder::new();
                dec.push_annexb(&d, None).unwrap();
                dec.flush();
                while dec.next_frame().is_ok() {
                    frames += 1;
                }
            }
            frames
        }));
    }
    let frames: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
    let el = start.elapsed().as_secs_f64();
    println!(
        "threads={threads} reps={reps} frames={frames} wall={el:.3}s fps={:.1} per_thread_fps={:.1}",
        frames as f64 / el,
        frames as f64 / el / threads as f64
    );
}
