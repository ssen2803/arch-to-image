# Runs the main run and then the control, one after the other (see criteria.md).
# Both use --resume: launching the script again continues each run from its own snapshot.
$ErrorActionPreference = "Continue"
$root = (git rev-parse --show-toplevel)
Set-Location $root
$py = "$root\.venv\Scripts\python.exe"
$common = @('-X', 'utf8', '06_layout_prior/src/diffusion_v2.py', '--cw-rare-only', '--minutes', '120', '--eval-at', '30,60,90',
    '--init-state', '06_layout_prior/runs/diffusion_v2_long_ema.pt.state.pt', '--diverse-n', '3000',
    '--unk-ref', '06_layout_prior/results/diffusion_v2_long/val_curve.json', '--resume')

$main = "$root\06_layout_prior\results\diffusion_v2_unk"
if (-not (Test-Path "$main\results.json")) {
    & $py @common --p-diverse 0.25 --out 06_layout_prior/results/diffusion_v2_unk `
        --ckpt 06_layout_prior/runs/diffusion_v2_unk_ema.pt 1> "$main\run_stdout.log" 2> "$main\run_stderr.log"
    "main exit $LASTEXITCODE" | Out-File -Append "$main\runner.log"
}

$ctrl = "$root\06_layout_prior\results\diffusion_v2_unk_ctrl"
New-Item -ItemType Directory -Force $ctrl | Out-Null
if (-not (Test-Path "$ctrl\results.json")) {
    & $py @common --p-diverse 0 --skip-test --out 06_layout_prior/results/diffusion_v2_unk_ctrl `
        --ckpt 06_layout_prior/runs/diffusion_v2_unk_ctrl_ema.pt 1> "$ctrl\run_stdout.log" 2> "$ctrl\run_stderr.log"
    "ctrl exit $LASTEXITCODE" | Out-File -Append "$main\runner.log"
}
