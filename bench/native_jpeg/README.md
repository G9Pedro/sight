# Single-thread JPEG comparison

Run from the project root in PowerShell 7. Set `$registry` to the directory containing
the two cached legacy crates and `$jpeg` to an absolute JPEG path. This benchmark
uses the old RGB8-to-float conversion and Sight’s unrounded float Y. It does not
change the application’s dependencies. Run both targets with the same file.
Each invocation reports medians of 49 in-memory decodes per implementation in
ABBA order after one warm-up per implementation. Disk reads are outside the timer.

```powershell
$dir = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ("jpeg-" + [guid]::NewGuid()))
Copy-Item src/image.rs,src/scheduler.rs,src/codec.rs,bench/native_jpeg/perf.rs $dir
Copy-Item src/codec $dir -Recurse
$priorThreads = $env:SIGHT_THREADS
Push-Location $dir
try {
    $env:SIGHT_THREADS = "1"
    rustc -V
    Get-FileHash $jpeg
    foreach ($cpu in 'generic','native') {
        $flags = @('--edition=2021','-O','-Ccodegen-units=1')
        if ($cpu -eq 'native') { $flags += '-Ctarget-cpu=native' }
        rustc @flags --crate-type=rlib --crate-name zune_core --cfg 'feature="std"' "$registry/zune-core-0.5.4/src/lib.rs" -o libzune_core.rlib
        if ($LASTEXITCODE) { throw "core build failed" }
        rustc @flags --crate-type=rlib --crate-name zune_jpeg --cfg 'feature="std"' --cfg 'feature="neon"' --cfg 'feature="x86"' --cfg 'feature="default"' --extern zune_core=libzune_core.rlib "$registry/zune-jpeg-0.5.15/src/lib.rs" -o libzune_jpeg.rlib
        if ($LASTEXITCODE) { throw "legacy decoder build failed" }
        rustc @flags -Clto=thin -L dependency=. --extern zune_core=libzune_core.rlib --extern zune_jpeg=libzune_jpeg.rlib perf.rs -o perf.exe
        if ($LASTEXITCODE) { throw "benchmark build failed" }
        Write-Output $cpu
        1..3 | ForEach-Object { .\perf.exe $jpeg }
    }
} finally {
    $env:SIGHT_THREADS = $priorThreads
    Pop-Location
}
```

## PNG comparison

Use the same scratch directory and source copies, plus `png_perf.rs`. Supply
`$deps` pointing to the matched legacy release dependency directory and `$png`
pointing to its png 0.18.1 rlib. The benchmark accepts RGB8 PNG paths and
requires exact RGB and normalized luma before timing. Run with a one-worker
budget and again with two workers to show the cost of the extra thread.

```powershell
rustc --edition=2021 -O -Ccodegen-units=1 -Clto=thin -L dependency=$deps --extern "png=$png" png_perf.rs -o png_perf.exe
$priorThreads = $env:SIGHT_THREADS
try {
    foreach ($n in 1,2,1,2,1,2) {
        $env:SIGHT_THREADS = $n
        .\png_perf.exe $rgbPng
    }
} finally {
    $env:SIGHT_THREADS = $priorThreads
}
```
