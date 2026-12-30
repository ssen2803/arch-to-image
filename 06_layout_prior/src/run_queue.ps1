# תור אימונים רציף. כל שורה ב-runs/queue.txt היא ריצה. אפשר להוסיף שורות תוך כדי ריצה.
# אחרי הפעלה מחדש של המחשב: אותה פקודה. ריצה שנקטעה ממשיכה מהמצב השמור. לעצירה אחרי הריצה הנוכחית: ליצור runs/STOP
$ErrorActionPreference = 'Continue'
Set-Location (Resolve-Path "$PSScriptRoot\..\..")
$r = '06_layout_prior\runs'; $py = '.venv\Scripts\python.exe'
$mutex = [Threading.Mutex]::new($false, 'arch_train_queue'); if (-not $mutex.WaitOne(0)) { exit }
function Write-QueueLog($s) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $s" | Add-Content -Encoding utf8 "$r\queue.log" }
Write-QueueLog 'queue start'
$v = '06_layout_prior\results\period_v1'
while ((Get-Content "$v\pid.txt" -ErrorAction Ignore) -and (Get-Process -Id (Get-Content "$v\pid.txt") -ErrorAction Ignore | Where-Object ProcessName -eq 'pwsh')) { Start-Sleep 20 }
if (-not (Test-Path "$v\verdict.json")) { Write-QueueLog 'period_v1 resume'; & pwsh -NoProfile -ExecutionPolicy Bypass -File "$v\run_night.ps1" }
$idle = $false
while (-not (Test-Path "$r\STOP")) {
  $done = @(Get-Content "$r\queue.done" -ErrorAction Ignore)
  $job = Get-Content "$r\queue.txt" | Where-Object { $_.Trim() -and $_ -notin $done } | Select-Object -First 1
  if (-not $job) { if (-not $idle) { Write-QueueLog 'queue empty'; $idle = $true }; Start-Sleep 30; continue }
  $idle = $false; Write-QueueLog "start $job"
  & $py -W ignore -X utf8 @($job -split ' ') 2>> "$r\queue.stderr.log" | Out-Null
  Write-QueueLog "exit $LASTEXITCODE $job"
  if ($LASTEXITCODE -ne 0) { Write-QueueLog "retry $job"; & $py -W ignore -X utf8 @($job -split ' ') 2>> "$r\queue.stderr.log" | Out-Null; Write-QueueLog "exit $LASTEXITCODE $job" }
  $job | Add-Content -Encoding utf8 "$r\queue.done"
}
Write-QueueLog 'stopped'
