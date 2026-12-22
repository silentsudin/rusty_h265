# Encoder compression against stock x265

BD-rate of `rusty_h265` against x265 4.3+115 `-preset medium` with its default
settings (CRF, adaptive quantisation, cu-tree, psycho-visual options). Negative
means smaller files at equal quality.

| Clip | PSNR-Y | PSNR-C | SSIM | VMAF |
|---|---:|---:|---:|---:|
| pedestrian_area, 1080p, 96 frames | -24.1% | -35.5% | -26.0% | -26.1% |
| shields, 720p, 120 | -22.4% | -8.6% | -19.0% | -31.1% |
| sintel trailer (cuts and fades), 720p, 120 | -13.9% | -22.7% | -16.8% | -13.2% |
| old_town_cross, 720p, 120 | -34.5% | -14.4% | -38.6% | -40.7% |
| in_to_tree, 720p, 120 | -37.8% | -20.5% | -35.5% | -48.2% |
| vidyo, 720p, 120 | -21.3% | -29.3% | -18.2% | -27.5% |
| deinterlaced DVD 1, 1024x576, 150 | -29.2% | -36.2% | -24.1% | -31.4% |
| deinterlaced DVD 2 | -18.5% | -27.7% | -15.6% | -23.4% |
| deinterlaced DVD 3 | -20.9% | -23.5% | -21.9% | -25.6% |
| deinterlaced DVD 4 | -17.4% | -22.6% | -14.2% | -21.7% |
| **Mean** | **-24.0%** | **-24.1%** | **-23.0%** | **-28.9%** |

Against x265 with `-tune psnr` the means are -17.7%, -15.7%, -22.6% and -25.6%.
Before this work the encoder was at +268%, +292%, +256% and +244%.

## Method

All clips are 10-bit 4:2:0, coded as one GOP. x265: CRF 19/24/29/34, keyint 250.
`rusty_h265`: `--qp 23/26/31/36/41 --intra-period 250 --b-frames 7 --refs 3`
(`--refs 2` at 1080p, where the level's DPB is six pictures). Metrics are
libvmaf's per-frame means; curves are compared with piecewise cubic
interpolation over their common quality range. `tools/bench/encoder-rd.py`
runs it.

The tuning used these same clips, so expect somewhat less on unseen content.
The gain is not only better coding of each block: x265 medium uses at most four B
pictures, where the pyramid here has seven.

## What each step gave

Mean BD-rate (PSNR-Y / SSIM) after each step:

| Step | PSNR-Y | SSIM |
|---|---:|---:|
| Before | +268% | +256% |
| Rate-distortion decisions, RDOQ, 10-bit lambda | +1.6% | +8.8% |
| B pyramid (7) | -13.4% | -7.1% |
| Lookahead QP per block | -22.0% | -19.4% |
| Lambda, offsets, bounded early exits | -24.0% | -23.0% |

The first two rows use `--b-frames 2`. The first step also scales lambda and
thresholds for 10-bit input, which the old code did not; its share was not
measured separately.

## Cost

600 frames of 1024x576 on an EPYC 7532 (32 cores, 64 threads) at `--qp 27`: 60 fps
and 337 CPU-seconds, against 46 fps and 85 CPU-seconds for x265 medium. It is
faster only because it uses more of the machine.

### Shortcuts added for HD

The figures above predate these. Measured on seven clips (four 1432x1070, three
1024x576, 10-bit) at QP 22, 26, 30 and 35, two threads each: 2.2 times less CPU time
for 1.3% more bits at equal PSNR (0.8% by SSIM, 1.2% by VMAF). The worst clip lost 3.8%.

- Kernels sized at compile time, early exit from transformed-difference sums, and leaf
  bits counted once. No effect on the stream.
- Sub-pel search looks at a diagonal only next to a better horizontal or vertical one.
- Blocks below 32x32 start their integer search at a step of 8.
- 8x8 blocks are tried only when the 16x16 block is expensive, with a much higher bar in B
  pictures. Applying the high bar to P and I pictures as well saves another 13% of the CPU
  time but costs up to 2.3% on a clip, because other pictures predict from them.
- Pictures nothing refers to use one reference per list for motion search, two fully coded
  inter candidates and a stricter intra gate, and never use 8x8 blocks.
- Intra coding is dropped early when four likely modes are far off or the luma error alone
  costs more than the inter block.

1000 frames of 1432x1070 at `--qp 23` and 64 threads went from 13.4 to 27.9 fps. Raising
the limit on buffered GOPs from three to five or more gave nothing on 64 threads.
