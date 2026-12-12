# Start Qwen4-35B-FP8 with MTP drafts — the checkpoint's built-in speculative decoding, TensorFold's
# default. Thin wrapper around start.ps1: it forces -DraftMode mtp, which overrides .env's DRAFTS/DFLASH
# for this one call (the entry wipe in config.ps1 would clear a DFLASH set in the environment, so the
# mode is passed as a parameter instead). Everything else passes straight through, e.g.:
#   .\start-mtp.ps1                                  # start with MTP drafts
#   .\start-mtp.ps1 restart                          # stop, then start again
#   .\start-mtp.ps1 restart --parallel 2             # extra serve flags after 'restart' win
# To follow .env instead (whatever DRAFTS/DFLASH say there), run .\start.ps1 with no -DraftMode.
param(
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)
& (Join-Path $PSScriptRoot 'start.ps1') -DraftMode mtp @Rest
exit $LASTEXITCODE