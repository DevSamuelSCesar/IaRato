<#
.SYNOPSIS
  Gera o instalador do Hamster no Labirinto (e assina, se houver certificado).

.DESCRIPTION
  1. PyInstaller -> dist\RatoNoLabirinto\  (pule com -SkipBuild)
  2. Assina RatoNoLabirinto.exe            (só com -CertThumbprint ou -TrustedSigningMetadata)
  3. Inno Setup  -> dist\instalador\HamsterNoLabirinto-Instalador-<versão>.exe
     (com certificado, o instalador e o desinstalador também são assinados)

.EXAMPLE
  # sem assinatura
  powershell -ExecutionPolicy Bypass -File installer\build_installer.ps1

.EXAMPLE
  # certificado OV/EV já importado no Windows (veja a impressão digital com:
  #   Get-ChildItem Cert:\CurrentUser\My -CodeSigningCert)
  powershell -ExecutionPolicy Bypass -File installer\build_installer.ps1 -CertThumbprint 0123ABCD...

.EXAMPLE
  # Azure Trusted Signing (Artifact Signing): metadata.json + Azure.CodeSigning.Dlib.dll
  powershell -ExecutionPolicy Bypass -File installer\build_installer.ps1 `
     -TrustedSigningMetadata C:\assinatura\metadata.json -TrustedSigningDlib C:\assinatura\Azure.CodeSigning.Dlib.dll
#>
param(
    [string]$Version = "1.0.0",
    [string]$CertThumbprint = "",
    [string]$TrustedSigningMetadata = "",
    [string]$TrustedSigningDlib = "",
    [string]$TimestampUrl = "",  # padrão: DigiCert para certificado; Microsoft para Trusted Signing
    [switch]$SkipBuild
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Find-Tool([string]$name, [string[]]$globs) {
    $cmd = Get-Command $name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($g in $globs) {
        $hit = Get-ChildItem $g -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1
        if ($hit) { return $hit.FullName }
    }
    throw "Não encontrei $name. Instale e tente de novo."
}

$iscc = Find-Tool "ISCC.exe" @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe")

# ---- modo de assinatura
$signArgs = $null
if ($CertThumbprint) {
    if (-not $TimestampUrl) { $TimestampUrl = "http://timestamp.digicert.com" }
    $signArgs = "/fd sha256 /tr `"$TimestampUrl`" /td sha256 /sha1 $CertThumbprint"
} elseif ($TrustedSigningMetadata) {
    if (-not $TrustedSigningDlib) { throw "Com -TrustedSigningMetadata informe também -TrustedSigningDlib" }
    if (-not $TimestampUrl) { $TimestampUrl = "http://timestamp.acs.microsoft.com" }
    $signArgs = "/fd sha256 /tr `"$TimestampUrl`" /td sha256 /dlib `"$TrustedSigningDlib`" /dmdf `"$TrustedSigningMetadata`""
}
$signtool = $null
if ($signArgs) {
    $signtool = Find-Tool "signtool.exe" @("${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\signtool.exe")
    Write-Host "Assinatura ativada ($signtool)" -ForegroundColor Cyan
} else {
    Write-Host "Sem certificado: o instalador sai SEM assinatura (o Windows vai mostrar 'editor desconhecido')." -ForegroundColor Yellow
}

# ---- 1. PyInstaller
if (-not $SkipBuild) {
    Write-Host "1/3 Gerando o app com PyInstaller..." -ForegroundColor Cyan
    & "$root\.venv\Scripts\python.exe" "$root\scripts\make_icon.py"
    & "$root\.venv\Scripts\pyinstaller.exe" --noconfirm "$root\ratmaze.spec"
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller falhou" }
}
$exe = "$root\dist\RatoNoLabirinto\RatoNoLabirinto.exe"
if (-not (Test-Path $exe)) { throw "Não achei $exe (rode sem -SkipBuild)" }

# ---- 2. assina o executável do app
if ($signArgs) {
    Write-Host "2/3 Assinando RatoNoLabirinto.exe..." -ForegroundColor Cyan
    Start-Process -FilePath $signtool -ArgumentList "sign $signArgs `"$exe`"" -NoNewWindow -Wait
    & $signtool verify /pa "$exe"
    if ($LASTEXITCODE -ne 0) { throw "A assinatura do app não foi validada" }
} else {
    Write-Host "2/3 (assinatura pulada)" -ForegroundColor DarkGray
}

# ---- 3. Inno Setup
Write-Host "3/3 Montando o instalador (compressão máxima, pode levar alguns minutos)..." -ForegroundColor Cyan
$isccArgs = @("/DAppVersion=$Version", "$root\installer\HamsterNoLabirinto.iss")
if ($signArgs) {
    $isccArgs = @("/DSIGN", "/Ssigntool=`"$signtool`" sign $signArgs `$f") + $isccArgs
}
& $iscc @isccArgs
if ($LASTEXITCODE -ne 0) { throw "Inno Setup falhou" }

$setup = Get-ChildItem "$root\dist\instalador\HamsterNoLabirinto-Instalador-$Version.exe"
$hash = (Get-FileHash $setup.FullName -Algorithm SHA256).Hash
Write-Host ""
Write-Host ("Instalador: {0}  ({1:N0} MB)" -f $setup.FullName, ($setup.Length / 1MB)) -ForegroundColor Green
Write-Host "SHA-256:    $hash"
if ($signArgs) { & $signtool verify /pa $setup.FullName }
