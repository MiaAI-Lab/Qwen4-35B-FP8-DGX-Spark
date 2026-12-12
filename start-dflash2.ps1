# Start Qwen4-35B-FP8 with the external DFlash2 drafter — replaces MTP (the engine refuses --mtp-confidence
# together with --drafter, so the two modes are mutually exclusive). Thin wrapper around start.ps1: it forces
# -DraftMode dflash2, which overrides .env's DRAFTS/DFLASH for this one call (the entry wipe in config.ps1
# would clear a DFLASH set in the environment, so the mode is passed as a parameter instead). The drafter
# checkpoint comes from DFLASH_DIR in .env; the serve command taps layer 6 and switches the decode graph off,
# exactly like the Linux recipe's DFLASH=1. Everything else passes straight through, e.g.:
#   .\start-dflash2.ps1                              # start with the DFlash2 drafter
#   .\start-dflash2.ps1 restart                      # stop, then start again
#   .\start-dflash2.ps1 restart --parallel 2         # extra serve flags after 'restart' win
# To follow .env instead (whatever DRAFTS/DFLASH say there), run .\start.ps1 with no -DraftMode.
param(
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)
& (Join-Path $PSScriptRoot 'start.ps1') -DraftMode dflash2 @Rest
exit $LASTEXITCODE