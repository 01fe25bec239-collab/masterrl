$ErrorActionPreference = 'Stop'
$installer = Get-Item apps/desktop/release/candidate/*.exe
$dir = Join-Path $env:RUNNER_TEMP 'MasterRL'
if ((Start-Process $installer.FullName -ArgumentList "/S /D=$dir" -PassThru -Wait).ExitCode -ne 0) {
  throw 'NSIS installation failed.'
}
node apps/desktop/scripts/first-run.js "$dir/MasterRL.exe"
if ($LASTEXITCODE -ne 0) { throw 'First run failed.' }
$uninstaller = Get-Item "$dir/Uninstall*.exe"
if ((Start-Process $uninstaller.FullName -ArgumentList '/S' -PassThru -Wait).ExitCode -ne 0) {
  throw 'Uninstallation failed.'
}
if (Test-Path "$dir/MasterRL.exe") { throw 'Uninstall left the program installed.' }
