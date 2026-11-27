# Installation de BestPics (Windows 10/11).
# 1. Python 3.10+ (installé avec winget s'il manque)
# 2. Environnement Python privé dans .venv (rien n'est installé ailleurs)
# 3. Bibliothèques (~1 Go, version CPU : aucune carte graphique nécessaire)
# 4. Téléchargement des modèles d'IA (~200 Mo)
# 5. Raccourci « BestPics » sur le Bureau (on peut y glisser un dossier de photos)
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
Set-Location $here

function Write-Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }

function Find-Python {
    $candidates = @()
    if (Get-Command py -ErrorAction SilentlyContinue) { $candidates += , @('py', '-3') }
    if (Get-Command python -ErrorAction SilentlyContinue) { $candidates += , @('python') }
    foreach ($c in $candidates) {
        try {
            $exe = $c[0]; $extra = @($c | Select-Object -Skip 1)
            $out = & $exe @extra -c "import sys; print(sys.version_info >= (3,10), sys.executable)" 2>$null
            if ($out -match '^True (.+)$') { return $Matches[1].Trim() }
        } catch {}
    }
    return $null
}

Write-Step "Recherche de Python"
$py = Find-Python
if (-not $py) {
    Write-Host "Python n'est pas installé, installation avec winget..."
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        Write-Host "winget est introuvable. Installez Python depuis https://www.python.org/downloads/ (cocher 'Add python.exe to PATH') puis relancez install.bat." -ForegroundColor Red
        exit 1
    }
    winget install -e --id Python.Python.3.13 --scope user --accept-package-agreements --accept-source-agreements
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'User') + ';' + [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $py = Find-Python
    if (-not $py) { Write-Host "Python installé mais introuvable : fermez cette fenêtre et relancez install.bat." -ForegroundColor Red; exit 1 }
}
Write-Host "Python : $py"

Write-Step "Création de l'environnement (.venv)"
if (-not (Test-Path "$here\.venv\Scripts\python.exe")) { & $py -m venv "$here\.venv" }
$vpy = "$here\.venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip --quiet

Write-Step "Installation des bibliothèques (environ 1 Go, quelques minutes)"
& $vpy -m pip install -r "$here\requirements.txt"
if ($LASTEXITCODE -ne 0) { Write-Host "L'installation des bibliothèques a échoué." -ForegroundColor Red; exit 1 }

Write-Step "Téléchargement des modèles d'IA"
& $vpy "$here\bestpics.py" --download-models
if ($LASTEXITCODE -ne 0) { Write-Host "Le téléchargement des modèles a échoué (connexion ?)." -ForegroundColor Red; exit 1 }

Write-Step "Raccourci sur le Bureau"
$desktop = [Environment]::GetFolderPath('Desktop')
$ws = New-Object -ComObject WScript.Shell
$lnk = $ws.CreateShortcut("$desktop\BestPics.lnk")
$lnk.TargetPath = "$here\BestPics.bat"
$lnk.WorkingDirectory = $here
$lnk.Description = "Glissez un dossier de photos d'oiseaux sur cette icône"
if (Test-Path "$here\bestpics.ico") { $lnk.IconLocation = "$here\bestpics.ico" }
$lnk.Save()

Write-Host "`nBestPics est installé." -ForegroundColor Green
Write-Host "Glissez un dossier de photos sur l'icône BestPics du Bureau, ou double-cliquez dessus pour choisir le dossier."
