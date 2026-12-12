# The start.ps1 banner: QWEN4 in block letters, with MIA AI LAB under it. Dot-sourced by start.ps1, which sets M, D and R.
function Banner {
    $m = if ($M) { $M } else { '' }
    $d = if ($D) { $D } else { '' }
    $r = if ($R) { $R } else { '' }
    Write-Host $m -NoNewline
    Write-Host @'
  ██████╗ ██╗██╗    ██╗███████╗███╗   ██╗ ██╗
 ██╔═══██╗██║██║    ██║██╔════╝████╗  ██║███║
 ██║   ██║██║██║ █╗ ██║█████╗  ██╔██╗ ██║╚██║
 ██║   ██║██║██║███╗██║██╔══╝  ██║╚██╗██║ ██║
 ╚██████╔╝██║╚███╔███╔╝███████╗██║ ╚████║ ██║
  ╚═════╝ ╚═╝ ╚══╝╚══╝ ╚══════╝╚═╝  ╚═══╝ ╚═╝
'@
    Write-Host "$d  Qwen4-35B-FP8 · TensorFold · RTX Spark · Windows$r"
    Write-Host "$m  M I A   A I   L A B$r"
}
