#!/usr/bin/env bash
# Makes the small streams behind testdata/hevc with the FFmpeg and libx265 of the dev VPS, then
# packs them with hevc_pack. Run on the VPS from the oracle checkout: hevc_encode.sh OUTDIR
set -euo pipefail
out="$1"; mkdir -p "$out"
enc() { # NAME SIZE FRAMES PIX X265-PARAMS [filter]
    ffmpeg -v error -y -f lavfi -i "testsrc2=size=$2:rate=5${6:-}" -frames:v "$3" -pix_fmt "$4" \
        -c:v libx265 -x265-params "log-level=error:info=0:pools=1:frame-threads=1:$5" -f hevc "$out/$1.hevc"
}
noise=",noise=alls=30:allf=t+u:all_seed=7"
enc bframes 128x96 8 yuv420p "bframes=3:b-adapt=0:amp=1:rect=1:weightp=1:weightb=1:ref=3:ctu=32:min-cu-size=8"
enc ten 96x64 6 yuv420p10le "bframes=3:b-adapt=0:amp=1:rect=1:ctu=64:qp=22:tu-intra-depth=3:tu-inter-depth=3" "$noise"
enc slices 130x98 6 yuv420p "slices=3:wpp=1:ctu=16:min-cu-size=8:qp=30:cbqpoffs=2:crqpoffs=-3:deblock=2,-1:range=full:colormatrix=bt709"
enc lossless 64x64 4 yuv420p "cu-lossless=1:tskip=1:qp=8:ctu=32:max-tu-size=16" "$noise"
enc lists 96x64 5 yuv420p "scaling-list=default:constrained-intra=1:ctu=32:qp=18:signhide=0:no-sao=1:aq-mode=3:bframes=2" "$noise"
enc fades 96x64 10 yuv420p10le "weightp=1:weightb=1:bframes=4:ref=4:rd=4:keyint=5:min-keyint=5:open-gop=1:scenecut=0" ",fade=out:0:9"
enc intra 64x64 3 yuv420p "keyint=1:tskip=1:qp=4:ctu=16:max-tu-size=16:no-deblock=1" "$noise"
enc full 64x48 3 yuv444p "keyint=1"
