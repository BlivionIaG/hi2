# H.264 decoder test data

The tests in `src/media/h264.zig` embed these files. Every `.md5` file holds a
`W H N` line and then one line per frame in display order with the md5 of the
Y, U and V planes (cropped, yuv420p). The md5s come from FFmpeg 8 (libavcodec):

    ffmpeg -i clip.264 -fps_mode passthrough -f rawvideo -pix_fmt yuv420p ref.yuv

## libx264 clips

All were made with FFmpeg + libx264 from lavfi sources:

    enc() { name=$1; src=$2; n=$3; vf=$4; shift 4
      ffmpeg -y -f lavfi -i "$src" -vf "$vf" -frames:v $n -pix_fmt yuv420p -c:v libx264 "$@" -f h264 $name.264; }
    N1="noise=alls=10:allf=t"
    enc baseline_cavlc    "testsrc2=size=176x144:rate=25"  12 "$N1" -profile:v baseline -crf 26
    enc main_cabac_b      "mandelbrot=size=320x240:rate=25" 20 format=yuv420p -profile:v main -bf 3 -weightp 2 -x264-params weightb=1:b-pyramid=normal -crf 30
    enc high_cqm_jvt      "testsrc2=size=192x128:rate=25"  15 "$N1" -profile:v high -bf 2 -x264-params cqm=jvt:8x8dct=1 -crf 28
    enc high_cqm_custom   "mandelbrot=size=192x128:rate=25" 15 format=yuv420p -profile:v high -bf 2 -x264-params "8x8dct=1:cqm4iy=...:cqm8p=..." -crf 26
    enc slices4           "testsrc2=size=176x144:rate=25"  16 "$N1" -profile:v high -bf 2 -x264-params slices=4:keyint=6:min-keyint=6 -crf 28
    enc refs5             "testsrc2=size=160x96:rate=25"   16 "$N1,rotate=a=t*0.5" -profile:v main -bf 0 -refs 5 -crf 26
    enc odd_crop          "mandelbrot=size=322x242:rate=25" 10 format=yuv420p -profile:v high -bf 2 -crf 32
    enc constrained_intra "testsrc2=size=176x144:rate=25"  12 "$N1" -profile:v main -bf 1 -x264-params constrained-intra=1 -crf 26
    enc deblock_off       "testsrc2=size=176x144:rate=25"  10 "$N1" -profile:v high -bf 2 -x264-params no-deblock=1 -crf 30
    enc deblock_offsets   "testsrc2=size=176x144:rate=25"  10 "$N1" -profile:v high -bf 2 -x264-params deblock=3,-2 -crf 34
    enc temporal_direct   "mandelbrot=size=192x128:rate=25" 18 format=yuv420p -profile:v high -bf 3 -x264-params direct=temporal:b-pyramid=strict:weightb=1 -crf 28
    enc cavlc_b_8x8       "testsrc2=size=176x144:rate=25"  14 "$N1" -profile:v high -coder 0 -bf 2 -x264-params 8x8dct=1:direct=spatial -crf 26
    enc weightp_refs      "testsrc2=size=176x144:rate=25"  14 "$N1,eq=brightness=0.02*t*25" -profile:v high -bf 0 -refs 3 -weightp 2 -crf 26
    enc fade_bi           "testsrc2=size=176x144:rate=25"  14 "fade=in:0:12" -profile:v high -bf 3 -weightp 2 -x264-params weightb=1:b-pyramid=none:direct=auto -crf 26
    enc intra_only        "rgbtestsrc=size=128x96:rate=25" 4 "$N1" -profile:v high -x264-params keyint=1:8x8dct=1 -crf 20
    enc interlaced        "testsrc2=size=176x144:rate=25"  6 "$N1" -profile:v high -flags +ildct+ilme -x264-params tff=1 -crf 28

`high_cqm_custom` uses non-flat custom 4x4 and 8x8 intra/inter matrices for
luma and chroma (the full lists are long; any non-flat set exercises the same
code). `interlaced.264` has no md5: the decoder must return `error.Unsupported`.

## avcC sample

`avcc.bin` comes from an MP4 (`mandelbrot=size=160x96`, 12 frames, High, `-bf 2`,
`-crf 30`). Layout, big-endian: `u32 len, avcC payload, u32 sample count`,
then for each sample `u32 len, sample bytes` (4-byte length-prefixed NAL units).

## Crafted clips

- `pcm_cavlc.264` (Baseline), `pcm_cabac.264` (Main): 48x32 streams written
  by a small Python bit writer and CABAC encoder. Frame 0 is an IDR with only
  I_PCM macroblocks; frame 1 is a P slice (QP 40) that mixes P_Skip and I_PCM.
- `poc1.264`: a 160x96 libx264 stream with no B-frames (x264 writes
  `pic_order_cnt_type = 2` then) whose SPS is rewritten to `pic_order_cnt_type
  = 1` (`delta_pic_order_always_zero_flag = 1`, `offset_for_non_ref_pic = 1`,
  `offset_for_top_to_bottom_field = 0`, one cycle entry of 2). The slice
  headers need no change.
