# Keyframes by overlap and parallax

`sight grab <video|dir> --select parallax --out <dir>` splits footage into continuous shots and chooses keyframes inside each one.

```sh
sight grab flight.mp4 --select parallax --out shots
sight grab trim.mp4 --select parallax --offset 58 --start 64 --end 84 --out shots
sight grab flight.mp4 --select parallax --target 'tower=12,800,300,320,500;tank=40,200,400,300,300' --out shots
sight grab flight.mp4 --select parallax --spec capture.json --out shots
sight auto --input shots/flight-s01 --out recon
```

Without `--select`, or with `--select time`, `sight grab` keeps its timestamp behavior.

## How keyframes are chosen

Sight tracks corners through frames sampled every 0.25 s. A break in tracking starts a new shot. Inside a shot, a sparse solve of the tracks measures parallax. When that solve fails, two-view fits stand in and the shot's notes say so.

One step is the target parallax or the allowed loss of overlap, whichever comes first. Keyframes are spaced evenly over the accumulated steps, so a hovering camera adds none. Near each position the sharpest frame wins. When the samples are too sparse for the spacing and `--every` was not given, Sight samples that span again more densely.

## Options

Times accept seconds, `MM:SS` or `HH:MM:SS`. Rectangles are `X,Y,W,H` in pixels of the source frame. Separate several targets or masks with `;`.

| Flag | Spec setting | Default | Meaning |
|---|---|---|---|
| `--out DIR` | | required | Output directory |
| `--offset S` | `offsetS` | 0 | Time in the original video at the start of this file. All other times use that clock |
| `--start`, `--end` | top-level `from`, `to` | whole file | Window to analyse |
| `--every S` | `everyS` | 0.25 for movies, every still | Seconds between analysed frames |
| `--parallax DEG` | `parallaxDeg` | 2 | Parallax between neighbouring keyframes |
| `--overlap F` | `minOverlap` | 0.8 | Overlap kept between neighbouring keyframes |
| `--min-frames N` | `minFrames` | 8 | Fewest keyframes in a moving shot |
| `--max-frames N` | `maxFrames` | 60 | Most keyframes in a shot. Pinned times are all kept, even beyond this |
| `--focal PX` | `focalPx` | estimated | Focal length used to measure parallax |
| `--at T1,T2` | `keep` | | Times that must be keyframes |
| `--review T1,T2` | top-level `review` | | Times held out for review |
| `--target '[ID=]T,X,Y,W,H'` | `targets` | whole frame | Regions to choose keyframes for |
| `--mask 'X,Y,W,H'` | top-level `masks` | | Regions to ignore, such as captions |
| `--res` | | native | Height of the written frames |
| `--prefix` | | file name or capture id | Prefix of shot and frame ids |
| `--spec FILE` | | | Capture spec, described below |

A shot with less than half a step of change yields one keyframe. Flags override spec values, and add to its lists of times, targets and masks.

## Targets

Each target is followed through its shot while at least half of its region stays in frame. Overlap is the share of the target's area kept in view. Parallax and arc are measured inside the region, and each target gets its own entry and packet. Shots without a target are left out.

## Capture spec

`--spec` reads a JSON object with optional `id`, `from`, `to`, `keyframes`, `review`, `route` and `masks`. An explicit `keyframes` list is kept as given, and Sight only measures the steps between those frames. `route` forces `multi-view` or `few-view`. Selection options go under `settings`:

```json
{
  "id": "pad-north",
  "from": 60,
  "to": 90,
  "review": [70],
  "masks": [[0, 980, 1920, 100]],
  "settings": {
    "size": [1920, 1080],
    "offsetS": 58,
    "parallaxDeg": 2,
    "minFrames": 20,
    "targets": [{"id": "s:tower", "at": 65, "rect": [800, 200, 300, 600]}]
  }
}
```

`size` names the frame that pixel values refer to. A target may carry its own `size`. Other fields are ignored.

## Frame directories

A directory of images works in place of a movie. Times and ids come from its `inputs.json` when every frame has `timestampS`. Otherwise each frame's position stands in for seconds. Images are copied unchanged unless `--res` is given.

## Output

Each shot gets `<out>/<shot>/inputs.json` with `id`, `timestampS` and `take` per frame, images in `frames/`, and held-out images in `review/`. Masks and the estimated focal length guide selection only and are not written to the packet. Running again into the same directory replaces what the earlier run wrote.

`<out>/keyframes.json` holds `source`, `offsetS`, `from`, `to`, `sampled`, `spacing`, `warnings`, `capture` when a spec gave an id, and `shots`:

| Field | Meaning |
|---|---|
| `id`, `packet` | Shot name and its directory |
| `target` | Target id, when given |
| `from`, `to` | First and last sampled time of the shot |
| `route` | `multi-view` from 30° of arc, otherwise `few-view` |
| `frames`, `review` | `{id, at, width, height, file, sharpness}` |
| `arcDeg` | Angle swept around the content or target |
| `parallax` | Median parallax between keyframes as a share of frame width |
| `steps` | Per keyframe: `frame`, `reason` (`start`, `parallax`, `overlap`, `pinned`), `overlap`, `parallaxDeg` and the target `region` in pixels |
| `focal` | `{px, size, source}`, where `source` is `supplied`, `estimated` or `assumed` |
| `notes` | How parallax was measured and whether bounds changed the count |

Movie frame ids have the form `<prefix>-t<milliseconds>`, so they survive a different trim of the same video.

## One lens per take

Without supplied intrinsics, `sight auto` self-calibrates one lens per `take` and raster size. Put frames from several shots in one packet to reconstruct them together with separate lenses. A supplied calibration stays shared across takes. The per-frame drift check runs only when one lens is registered.

## Limits

Angles scale with focal length, and a narrow arc leaves focal length poorly determined. Supply `--focal` when it is known. Zoom inside a shot is not split off, and a cross-dissolve between similar views can pass as one shot. Fast motion or textureless frames can split one shot in two.

## MCP and library

`sight_grab` accepts `select`, `offset`, `parallax`, `overlap`, `minFrames`, `focal`, `review`, `target`, `mask` and `spec` beside its existing fields. Rust callers use `sight::ingest::keyframes::choose`.
