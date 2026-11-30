# Installation de BestBirdPics (Windows 10/11) / BestBirdPics setup.
# 1. Python 3.10+ (installé avec winget s'il manque)
# 2. Environnement Python privé dans .venv (rien n'est installé ailleurs)
# 3. Bibliothèques (~1 Go, version CPU : aucune carte graphique nécessaire)
# 4. Téléchargement des modèles d'IA (~1,7 Go)
# 5. Raccourci « BestBirdPics » sur le Bureau
# Messages en français si Windows est en français, sinon en anglais.
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
Set-Location $here
$fr = (Get-UICulture).TwoLetterISOLanguageName -eq 'fr'

function Get-Msg($french, $english) { if ($fr) { $french } else { $english } }
function Write-Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Stop-Install($msg) { Write-Host $msg -ForegroundColor Red; exit 1 }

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

Write-Step (Get-Msg "Recherche de Python" "Looking for Python")
$py = Find-Python
if (-not $py) {
    Write-Host (Get-Msg "Python n'est pas installé, installation avec winget..." "Python is not installed, installing it with winget...")
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        Stop-Install (Get-Msg "winget est introuvable. Installez Python depuis https://www.python.org/downloads/ (cocher 'Add python.exe to PATH') puis relancez install.bat." `
                              "winget was not found. Install Python from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), then run install.bat again.")
    }
    winget install -e --id Python.Python.3.13 --scope user --accept-package-agreements --accept-source-agreements
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'User') + ';' + [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $py = Find-Python
    if (-not $py) {
        Stop-Install (Get-Msg "Python installé mais introuvable : fermez cette fenêtre et relancez install.bat." `
                              "Python was installed but cannot be found: close this window and run install.bat again.")
    }
}
Write-Host "Python : $py"

Write-Step (Get-Msg "Création de l'environnement (.venv)" "Creating the environment (.venv)")
if (-not (Test-Path "$here\.venv\Scripts\python.exe")) { & $py -m venv "$here\.venv" }
$vpy = "$here\.venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip --quiet

Write-Step (Get-Msg "Installation des bibliothèques (environ 1 Go, quelques minutes)" "Installing the libraries (about 1 GB, a few minutes)")
& $vpy -m pip install -r "$here\requirements.txt"
if ($LASTEXITCODE -ne 0) { Stop-Install (Get-Msg "L'installation des bibliothèques a échoué." "Installing the libraries failed.") }

Write-Step (Get-Msg "Téléchargement des modèles d'IA" "Downloading the AI models")
& $vpy "$here\bestbirdpics.py" --download-models
if ($LASTEXITCODE -ne 0) { Stop-Install (Get-Msg "Le téléchargement des modèles a échoué (connexion ?)." "Downloading the models failed (connection?).") }

Write-Step (Get-Msg "Raccourci sur le Bureau" "Desktop shortcut")
$desktop = [Environment]::GetFolderPath('Desktop')
$ws = New-Object -ComObject WScript.Shell
# Ancien nom du programme (avant BestBirdPics) : on retire son raccourci
if (Test-Path "$desktop\BestPics.lnk") { Remove-Item "$desktop\BestPics.lnk" -Force }
$lnk = $ws.CreateShortcut("$desktop\BestBirdPics.lnk")
$lnk.TargetPath = "$here\BestBirdPics.bat"
$lnk.WorkingDirectory = $here
$lnk.Description = Get-Msg "Choisir un dossier de photos d'oiseaux et garder les meilleures" "Pick a folder of bird photos and keep the best ones"
if (Test-Path "$here\bestbirdpics.ico") { $lnk.IconLocation = "$here\bestbirdpics.ico" }
$lnk.Save()

Write-Host (Get-Msg "`nBestBirdPics est installé." "`nBestBirdPics is installed.") -ForegroundColor Green
Write-Host (Get-Msg "Double-cliquez sur l'icône BestBirdPics du Bureau et choisissez le dossier de votre sortie photo." `
                    "Double-click the BestBirdPics icon on your desktop and pick the folder of your photo outing.")
