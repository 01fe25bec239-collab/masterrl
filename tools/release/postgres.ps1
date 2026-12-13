$ErrorActionPreference = 'Stop'
# The Rust cache restores target/, which can include an earlier build. Always rebuild.
foreach ($old in 'target/postgres', 'target/pgsql') {
  if (Test-Path $old) { Remove-Item -Recurse -Force $old }
}
$archive = Join-Path $PWD 'target/pg.zip'
Invoke-WebRequest 'https://get.enterprisedb.com/postgresql/postgresql-17.10-1-windows-x64-binaries.zip' -OutFile $archive
if ((Get-FileHash -Algorithm SHA256 $archive).Hash -ne 'f9aafca58e7026a1ef2caeee711acf761671e57904d430adc85f468374f5a821') {
  throw 'The PostgreSQL download did not match its checksum.'
}
tar -xf $archive -C target pgsql/bin pgsql/lib pgsql/share pgsql/server_license.txt pgsql/commandlinetools_3rd_party_licenses.txt
if ($LASTEXITCODE -ne 0) { throw 'Could not extract PostgreSQL.' }
Move-Item target/pgsql target/postgres
