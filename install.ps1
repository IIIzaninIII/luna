<#
.SYNOPSIS
  Downloads what Luna needs (the speech model and ONNX Runtime) and builds the programs. Only for a clone of the
  repository: the release package brings the programs ready, and Luna.exe downloads the models. Those of
  language are only there, in a clone too.

    powershell -ExecutionPolicy Bypass -File install.ps1
    powershell -ExecutionPolicy Bypass -File install.ps1 -Model cohere-nano-int8

  Everything stays in this folder. Each file is pinned to a version and checked against its SHA-256. Run it again
  to continue an interrupted download, or after an update: the files already here are checked too (3.1 GB take a few
  seconds), and only what is missing or wrong is downloaded. Nothing here is replaced before all the downloads are
  done and right. The small models ("ei luna", voice activity, end of turn) already come along.

.PARAMETER Model
  Speech to text: cohere-2b-int8 (3.1 GB, 3.8 GB of RAM, the most accurate), cohere-nano-int8 (0.7 GB, 0.9 GB of
  RAM, about twice the errors) or none (no --text).
#>
param(
    [ValidateSet("cohere-2b-int8", "cohere-nano-int8", "none")]
    [string]$Model = "cohere-2b-int8"
)

$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
# the release package brings the exe; a clone has to build it
$build = Test-Path -LiteralPath "$here\engine\Cargo.toml"

if ($build -and -not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "Rust is missing. Install it from https://rustup.rs (with the Visual C++ build tools it asks for) and run this again."
}

# Runs a program that writes its progress to stderr. With the output redirected (*> log.txt), Windows PowerShell 5.1
# makes an error of that, and "Stop" would end the script. Who calls this looks at $LASTEXITCODE.
function Invoke-Native($command) {
    $ErrorActionPreference = "Continue"
    & $command
}

# True when the file is here and is the right one.
function Test-Hash($path, $hash) {
    (Test-Path -LiteralPath $path) -and (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash -eq $hash
}

# The same, saying so. A wrong one (an older version, a damaged copy) stays until the right one takes its place.
function Test-Installed($file, $hash) {
    if (-not (Test-Path -LiteralPath "$here\$file")) { return $false }
    Write-Host -NoNewline "check     $file ... "
    $right = Test-Hash "$here\$file" $hash
    Write-Host $(if ($right) { "ok" } else { "wrong SHA-256" })
    return $right
}

# Leaves the file in "$path.part", whole and checked.
function Get-Checked($path, $url, $hash) {
    $part = "$path.part"
    if (Test-Hash $part $hash) { return }
    Write-Host "download  $($path.Substring($here.Length + 1))"
    [IO.Directory]::CreateDirectory((Split-Path $path)) | Out-Null
    $resumed = Test-Path -LiteralPath $part
    Invoke-Native { curl.exe --location --fail --retry 3 --continue-at - --progress-bar --output $part $url }
    if ($LASTEXITCODE -ne 0) { throw "download failed ($LASTEXITCODE): $url" }
    if (Test-Hash $part $hash) { return }
    Remove-Item -LiteralPath $part
    # the piece an old download left may be of another version: once more, from the start
    if ($resumed) { return Get-Checked $path $url $hash }
    throw "wrong SHA-256, file discarded: $url"
}

$parakeetRs = "https://huggingface.co/altunenes/parakeet-rs/resolve/6dc29320cd91b7f89552bd27cf2042faebc65f70"

# file here, address, SHA-256
$files = @()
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
        $files += , @("models\$Model\$name", "$parakeetRs/$folder/$name", $parts[$name])
    }
}

$new = @()
foreach ($f in $files) {
    $file, $url, $hash = $f
    if (-not (Test-Installed $file $hash)) {
        Get-Checked "$here\$file" $url $hash
        $new += $file
    }
}

# the hash of the DLL inside the zip below
$dll = "cb2fa518b18356617f6f9f460c012501da2819ec7e5c1d80bd8f5de20492db0c"
if (-not (Test-Installed "onnxruntime.dll" $dll)) {
    if (-not (Test-Hash "$here\onnxruntime.dll.part" $dll)) {
        $ort = "onnxruntime-win-x64-1.31.1"
        $zip = "$here\models\$ort.zip"
        Get-Checked $zip "https://github.com/microsoft/onnxruntime/releases/download/v1.31.1/$ort.zip" "5869e26bb25314375f2d5ef1877e3ea06b1543d6c710e6e4a1ec2f7177ab4b2c"
        [IO.Directory]::CreateDirectory("$here\licenses") | Out-Null
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $archive = [IO.Compression.ZipFile]::OpenRead("$zip.part")
        try {
            foreach ($f in @("LICENSE", "licenses\onnxruntime-LICENSE.txt"),
                           @("ThirdPartyNotices.txt", "licenses\onnxruntime-ThirdPartyNotices.txt"),
                           @("lib/onnxruntime.dll", "onnxruntime.dll.part")) {
                [IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry("$ort/$($f[0])"), "$here\$($f[1])", $true)
            }
        } finally { $archive.Dispose() }
        if (-not (Test-Hash "$here\onnxruntime.dll.part" $dll)) { throw "wrong SHA-256: onnxruntime.dll inside $zip.part" }
        Remove-Item -LiteralPath "$zip.part"
    }
    # it goes first: of all the files, it is the one that an open engine does not let go of
    $new = @("onnxruntime.dll") + $new
}

foreach ($file in $new) {
    try { Move-Item -Force -LiteralPath "$here\$file.part" "$here\$file" }
    catch { throw "$file cannot be replaced; close Luna if it is open and run this again: $_" }
}

$folder = ""
if ($build) {
    Push-Location -LiteralPath $here
    try { Invoke-Native { cargo build --release --locked --package luna_engine --package luna_brain --package luna } } finally { Pop-Location }
    if ($LASTEXITCODE -ne 0) { throw "the build failed ($LASTEXITCODE)" }
    $folder = "target\release\"
}

# Both the engine and ONNX Runtime 1.31.1 (built with 14.44) need it, and without it the engine may end saying nothing
$old = "msvcp140", "msvcp140_1", "vcruntime140", "vcruntime140_1" | Where-Object {
    $file = Get-Item -LiteralPath "$env:windir\System32\$_.dll" -ErrorAction SilentlyContinue
    -not $file -or $file.VersionInfo.FileVersionRaw -lt [version]"14.44"
}
if ($old) {
    Write-Warning ("The Visual C++ Redistributable (x64) is missing or older than 14.44 ($($old -join ', ')), and " +
        "luna_engine may not open. Get it at https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist")
}

$options = switch ($Model) {
    "cohere-2b-int8" { "--text" }
    "none" { "--command" }
    default { "--text --stt-model $Model" }
}
Write-Host "`nReady. Open Luna's window:`n  .\${folder}Luna.exe`nor, with no window, say `"ei luna`" and a command to:`n  .\${folder}luna_engine.exe --mic $options"
