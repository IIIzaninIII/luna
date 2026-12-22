<#
.SYNOPSIS
  Downloads what Luna needs (models and ONNX Runtime) and builds the engine.

    powershell -ExecutionPolicy Bypass -File install.ps1
    powershell -ExecutionPolicy Bypass -File install.ps1 -Model cohere-nano-int8

  Everything stays in this folder. Each file is pinned to a version and checked against its SHA-256. Run it again
  to continue an interrupted download. Files that a luna-wakeword, luna-vad or luna-stt checkout next to this
  folder already has are not downloaded: the engine finds them there.

.PARAMETER Model
  Speech to text: cohere-2b-int8 (3.1 GB, 3.8 GB of RAM, the most accurate), cohere-nano-int8 (0.7 GB, 0.9 GB of
  RAM, about twice the errors) or none (no --texto).
#>
param(
    [ValidateSet("cohere-2b-int8", "cohere-nano-int8", "none")]
    [string]$Model = "cohere-2b-int8"
)

$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
# the release package brings the exe; a clone has to build it
$build = Test-Path "$here\engine\Cargo.toml"

if ($build -and -not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "Rust is missing. Install it from https://rustup.rs (with the Visual C++ build tools it asks for) and run this again."
}

function Test-Hash($path, $hash) {
    (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash -eq $hash
}

function Get-Checked($path, $url, $hash) {
    $part = "$path.part"
    New-Item -ItemType Directory -Force (Split-Path $path) | Out-Null
    if (-not ((Test-Path $part) -and (Test-Hash $part $hash))) {
        curl.exe --location --fail --retry 3 --continue-at - --progress-bar --output $part $url
        if ($LASTEXITCODE -ne 0) { throw "download failed ($LASTEXITCODE): $url" }
        if (-not (Test-Hash $part $hash)) {
            Remove-Item $part
            throw "wrong SHA-256, file discarded: $url"
        }
    }
    Move-Item $part $path
}

$github = "https://raw.githubusercontent.com/IIIzaninIII"
$wakeword = "$github/luna-wakeword/a02c7fdedc29d11bda00e90eb8547c0770c44f33"
$vad = "$github/luna-vad/9219f9a031f4554ee756b74d6c097481dd579bd1"
$parakeetRs = "https://huggingface.co/altunenes/parakeet-rs/resolve/6dc29320cd91b7f89552bd27cf2042faebc65f70"

# file here, the same file in a checkout next to this folder, address, SHA-256
$files = @(
    , @("models\ei_luna_r2.onnx", "luna-wakeword\models\ei_luna_r2.onnx", "$wakeword/models/ei_luna_r2.onnx",
        "4fa51c6ec9110d9610e42844534b94d50fa1233cef77166cf268d34c64f0917c")
    , @("models\silero_vad_16k_op15.onnx", "luna-vad\models\silero_vad_16k_op15.onnx", "$vad/models/silero_vad_16k_op15.onnx",
        "59892301a48e373121ff29ef512598b4e5ff7ebba1a461e05d490fb3c21b354b")
    , @("models\smart-turn-v3.2-cpu.onnx", "luna-vad\models\smart-turn-v3.2-cpu.onnx", "$vad/models/smart-turn-v3.2-cpu.onnx",
        "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f")
    , @("licenses\silero-vad-MIT.txt", "luna-vad\LICENSES\silero-vad-MIT.txt", "$vad/LICENSES/silero-vad-MIT.txt",
        "2e63e9a38b6e8fc0c7bc37ce174caca1862870856c6daf5697cfb785e925520b")
    , @("licenses\smart-turn-BSD-2-Clause.txt", "luna-vad\LICENSES\smart-turn-BSD-2-Clause.txt", "$vad/LICENSES/smart-turn-BSD-2-Clause.txt",
        "0d66364067f678c08586ebb60a16a2aed4fa081ec11057df35585759ce0e774f")
)
$speech = @{
    "cohere-2b-int8" = @("cohere-transcribe-2.0", [ordered]@{
        "encoder_model_quantized.onnx" = "17f172ba1be8be8bb6f28a0ec892fdcd0c12703eef9fc73a7928cde8aca21150"
        "encoder_model_quantized.onnx.data" = "86ce9cd8d0f5231742d51d7254aa4d9b4e33b5374fca2b02d4c52cdf23d00c84"
        "decoder_model_merged_quantized.onnx" = "94c77d1c3bca56389ce1fa54ae6fc0e794cd18029f1f3e6fdcda6c5e68745bec"
        "decoder_model_merged_quantized.onnx.data" = "ec729deef273e55bc3d3876f3c8cafd2c2d56859a2860450f43655a32f434095"
        "tokenizer.json" = "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"
    })
    "cohere-nano-int8" = @("cohere-transcribe-2.0-nano", [ordered]@{
        "encoder_model_quantized.onnx" = "818eae6e5d52019a98c537c68150d796d3b5a725307c52e7a9f2e988a317b654"
        "encoder_model_quantized.onnx.data" = "b2e99e5d39c41d1d6868a8d7cab7f7533538eb72f05e5fd7fe86d12ec02a6272"
        "decoder_model_merged_quantized.onnx" = "6dc858824f42bb568564b9f235d0bdcccd6eb1ba86de68be03847599a7e26737"
        "decoder_model_merged_quantized.onnx.data" = "41ef98c07d8549598ab5c7cf16699a4673d45f1f0071f8ad0a59cbbb9d1fdab8"
        "tokenizer.json" = "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"
    })
}
if ($Model -ne "none") {
    $folder, $parts = $speech[$Model]
    foreach ($name in $parts.Keys) {
        $files += , @("models\$Model\$name", "luna-stt\stt_bench\models\$Model\$name", "$parakeetRs/$folder/$name", $parts[$name])
    }
}

foreach ($f in $files) {
    $file, $beside, $url, $hash = $f
    # the engine only looks at the checkouts next to a clone, not next to the release package
    if (Test-Path "$here\$file") { Write-Host "ok        $file" }
    elseif ($build -and (Test-Path "$here\..\$beside")) { Write-Host "ok        ..\$beside" }
    else {
        Write-Host "download  $file"
        Get-Checked "$here\$file" $url $hash
    }
}

if (Test-Path "$here\onnxruntime.dll") { Write-Host "ok        onnxruntime.dll" }
else {
    Write-Host "download  onnxruntime.dll"
    $ort = "onnxruntime-win-x64-1.31.1"
    $zip = "$here\models\$ort.zip"
    Get-Checked $zip "https://github.com/microsoft/onnxruntime/releases/download/v1.31.1/$ort.zip" "5869e26bb25314375f2d5ef1877e3ea06b1543d6c710e6e4a1ec2f7177ab4b2c"
    $temp = "$here\models\$ort"
    Expand-Archive -Force $zip "$here\models"
    New-Item -ItemType Directory -Force "$here\licenses" | Out-Null
    Move-Item -Force "$temp\LICENSE" "$here\licenses\onnxruntime-LICENSE.txt"
    Move-Item -Force "$temp\ThirdPartyNotices.txt" "$here\licenses\onnxruntime-ThirdPartyNotices.txt"
    Move-Item "$temp\lib\onnxruntime.dll" "$here\onnxruntime.dll"
    Remove-Item -Recurse $temp
    Remove-Item $zip
}

$exe = "luna_engine.exe"
if ($build) {
    Push-Location "$here\engine"
    try { cargo build --release --locked } finally { Pop-Location }
    if ($LASTEXITCODE -ne 0) { throw "the build failed ($LASTEXITCODE)" }
    $exe = "engine\target\release\luna_engine.exe"
}
$options = switch ($Model) {
    "cohere-2b-int8" { "--texto" }
    "none" { "--comando" }
    default { "--texto --stt-model $Model" }
}
Write-Host "`nReady. Say `"ei luna`" and a command:`n  .\$exe --mic $options"
