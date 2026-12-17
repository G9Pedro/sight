# Sight release policy experiment

Run these commands from the Sight project root with the Fulcrum CLI available.

```sh
fulcrum policy check bench/fulcrum/sight.ful
fulcrum policy run bench/fulcrum/sight.ful bench/fulcrum/sight-input.json
fulcrum policy run bench/fulcrum/sight.ful bench/fulcrum/positive-control.json
```

The policy checks all 512 Boolean combinations. The first input records the
December 2026 qualification experiment and returns false. Faster execution
and exact PNG results passed. JPEG accuracy, long-GOP timestamps and video
format coverage failed. Independent dimensional truth for the GoPro clip
was unavailable. The second input is a synthetic all-pass control.

These inputs are examples. They do not update automatically or certify a
later build. See [native qualification](../../docs/native-media.md) for the
measurement procedure. Fulcrum is optional and stays outside the CLI.
