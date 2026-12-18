use std::time::Instant;

fn decode(data: &[u8], threads: usize) -> (Vec<(i32, Vec<u8>)>, u64, usize, u64) {
    let mut dec = rusty_h265::Decoder::with_threads(threads);
    dec.verify_sei = true;
    dec.push_annexb(data, None).unwrap();
    dec.flush();
    let mut frames = Vec::new();
    while let Ok(f) = dec.next_frame() {
        let mut b = Vec::new();
        f.write_yuv(&mut b);
        frames.push((f.poc, b));
    }
    let s = dec.stats;
    let n = frames.len();
    (frames, s.errors, n, s.pictures)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let data = std::fs::read(path).unwrap();
    let reps: usize = args.get(2).map_or(3, |s| s.parse().unwrap());
    let mut base = None;
    for t in [1usize, 2, 3, 4, 6, 8, 12, 16] {
        let mut best = u64::MAX;
        let mut out = None;
        for _ in 0..reps {
            let t0 = Instant::now();
            let r = decode(&data, t);
            let ms = t0.elapsed().as_millis() as u64;
            best = best.min(ms);
            out = Some(r);
        }
        let (frames, errors, n, pics) = out.unwrap();
        if t == 1 {
            base = Some(frames.clone());
        } else {
            assert_eq!(base.as_ref().unwrap(), &frames, "threads={t} output differs");
        }
        println!("threads={t:>2} best_ms={best:>5} frames={n} pictures={pics} errors={errors} ptr={:p}", frames.as_ptr());
    }
}
