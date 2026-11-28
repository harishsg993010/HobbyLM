# Chat with HobbyLM-1B-Instruct (Q8_0 GGUF) on the hobby-rs CPU engine.
# Each turn is single-shot (the model is weak at multi-turn); the model reloads per turn (~5 s).
$here  = Split-Path -Parent $MyInvocation.MyCommand.Path
$exe   = Join-Path $here "..\hobby-rs\target\release\hobby-rs.exe"
$model = Join-Path $here "hobbylm-1b-sft-3450-Q8_0.gguf"

Write-Host "HobbyLM-1B-Instruct on hobby-rs. Type a message; empty line or 'exit' quits." -ForegroundColor Cyan
while ($true) {
    $msg = Read-Host "`nyou"
    if ([string]::IsNullOrWhiteSpace($msg) -or $msg -eq "exit") { break }
    $prompt = "<|user|>`n$msg`n<|assistant|>`n"
    Write-Host "hobbylm-1b:" -ForegroundColor Green
    & $exe --model $model --prompt $prompt --n 256 --temp 0 --rep-penalty 1.2 2>&1 |
        Where-Object { $_ -notmatch '^<\|(user|assistant)\|>$' -and $_ -ne $msg -and $_ -notmatch '^loaded ' } |
        ForEach-Object { "$_" }
}
