param([string]$FirstRun)
$ErrorActionPreference = 'Stop'

if ($FirstRun) {
  $log = node "$PSScriptRoot/../../apps/desktop/scripts/first-run.js" "$FirstRun/MasterRL.exe" 2>&1 | Out-String
  @{ code = $LASTEXITCODE; log = $log } | ConvertTo-Json | Set-Content "$FirstRun.tmp"
  Move-Item "$FirstRun.tmp" "$FirstRun.json"
  return
}

$installer = Get-Item apps/desktop/release/candidate/*.exe
$dir = Join-Path $env:RUNNER_TEMP "MasterRL-$([IO.Path]::GetRandomFileName())"
if ((Start-Process $installer.FullName -ArgumentList "/S /D=$dir" -PassThru -Wait).ExitCode -ne 0) {
  throw 'NSIS installation failed.'
}
# Hosted Windows runs elevated. PostgreSQL refuses to start with administrator rights.
$command = '"{0}\pwsh.exe" -NoProfile -NonInteractive -File "{1}" -FirstRun "{2}"' -f $PSHOME, $PSCommandPath, $dir
runas.exe /trustlevel:0x20000 $command
if ($LASTEXITCODE -ne 0) { throw 'Could not start the desktop smoke test as a standard user.' }

# runas returns before its child. Read the log and exit code together after the atomic rename.
$deadline = [DateTime]::UtcNow.AddMinutes(8)
while (-not (Test-Path "$dir.json")) {
  if ([DateTime]::UtcNow -ge $deadline) { throw 'Timed out waiting for the first-run result.' }
  Start-Sleep -Seconds 1
}
$result = Get-Content -Raw "$dir.json" | ConvertFrom-Json
Remove-Item "$dir.json"
$result.log
if ($result.code -ne 0) { throw 'First run failed.' }
$uninstaller = Get-Item "$dir/Uninstall*.exe"
if ((Start-Process $uninstaller.FullName -ArgumentList '/S' -PassThru -Wait).ExitCode -ne 0) {
  throw 'Uninstallation failed.'
}
if (Test-Path "$dir/MasterRL.exe") { throw 'Uninstall left the program installed.' }
