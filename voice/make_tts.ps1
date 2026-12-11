# Synthesize every query in voice/queries.csv with each installed Windows (SAPI) voice.
# Output: voice/audio/tts/<voice>/<id>.wav, 16 kHz, 16-bit, mono.
# Usage (from the repo root):  powershell -ExecutionPolicy Bypass -File voice/make_tts.ps1
Add-Type -AssemblyName System.Speech
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$queries = Import-Csv (Join-Path $root "queries.csv")
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
foreach ($v in $synth.GetInstalledVoices()) {
    $name = $v.VoiceInfo.Name
    $short = ($name -replace "Microsoft ", "" -replace " Desktop", "").ToLower()
    $dir = Join-Path $root "audio/tts/$short"
    New-Item -ItemType Directory -Force $dir | Out-Null
    $synth.SelectVoice($name)
    foreach ($q in $queries) {
        $synth.SetOutputToWaveFile((Join-Path $dir "$($q.id).wav"), $fmt)
        $synth.Speak($q.query)
    }
    $synth.SetOutputToNull()
    Write-Output "$short : $($queries.Count) clips -> $dir"
}
