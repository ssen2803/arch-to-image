# שתי הריצות ואחריהן הפסיקה. להמשך אחרי עצירה: אותה פקודה בדיוק.
$ErrorActionPreference = 'Continue'
Set-Location (Resolve-Path "$PSScriptRoot\..\..\..")
$py = '.venv\Scripts\python.exe'; $log = "$PSScriptRoot\runner.log"
foreach ($arm in 'period', 'generic') {
  if (Test-Path "$PSScriptRoot\$arm\results.json") { continue }
  & $py -W ignore -X utf8 06_layout_prior\src\train_period.py --arm $arm --minutes 150 --resume 2>> "$PSScriptRoot\$arm.stderr.log" | Out-Null
  "$(Get-Date -Format HH:mm:ss) $arm exit $LASTEXITCODE" | Add-Content -Encoding utf8 $log
}
& $py -W ignore -X utf8 06_layout_prior\src\period_verdict.py | Out-Null
"$(Get-Date -Format HH:mm:ss) verdict exit $LASTEXITCODE" | Add-Content -Encoding utf8 $log
