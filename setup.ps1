$ErrorActionPreference = "Stop"

$repoRoot = $PSScriptRoot
$venvPath = Join-Path $repoRoot ".venv"
$venvPython = Join-Path $venvPath "Scripts\python.exe"
$drivingRequirements = Join-Path $repoRoot "CARLA\EdgeNodeCar\CAR\requirements.txt"
$nodeRequirements = Join-Path $repoRoot "CARLA\EdgeServerNavigation\requirements.txt"

foreach ($requirementsFile in @($drivingRequirements, $nodeRequirements)) {
    if (-not (Test-Path $requirementsFile -PathType Leaf)) {
        throw "Required dependency file not found: $requirementsFile"
    }
}

if (Test-Path $venvPython -PathType Leaf) {
    $pythonVersion = (& $venvPython -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')").Trim()
    if ($LASTEXITCODE -ne 0) {
        throw "Could not read the Python version from $venvPython."
    }
    if ($pythonVersion -ne "3.12") {
        throw "The existing .venv uses Python $pythonVersion. Install Python 3.12, remove only the .venv folder, and run setup.ps1 again."
    }
} else {
    $pythonLauncher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($null -ne $pythonLauncher) {
        & $pythonLauncher.Source -3.12 --version
        if ($LASTEXITCODE -ne 0) {
            throw "Python 3.12 was not found. Install Python 3.12 and run setup.ps1 again."
        }
        & $pythonLauncher.Source -3.12 -m venv $venvPath
    } else {
        $pythonCommand = Get-Command python.exe -ErrorAction SilentlyContinue
        if ($null -eq $pythonCommand) {
            throw "Python 3.12 was not found. Install Python 3.12 and run setup.ps1 again."
        }
        $pythonVersion = (& $pythonCommand.Source -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')").Trim()
        if ($LASTEXITCODE -ne 0 -or $pythonVersion -ne "3.12") {
            throw "Python 3.12 is required. Install it or make it available as python.exe, then run setup.ps1 again."
        }
        & $pythonCommand.Source -m venv $venvPath
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create the project virtual environment."
    }
}

Write-Host "Installing dependencies for EdgeNodeCar and EdgeServerNavigation..."
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "Could not upgrade pip."
}

& $venvPython -m pip install -r $drivingRequirements -r $nodeRequirements
if ($LASTEXITCODE -ne 0) {
    throw "Dependency installation failed."
}

& $venvPython -m pip check
if ($LASTEXITCODE -ne 0) {
    throw "The installed Python packages have dependency conflicts."
}

& $venvPython -c "import cv2, fastapi, networkx, numpy, scipy, torch, torchvision, ultralytics, uvicorn"
if ($LASTEXITCODE -ne 0) {
    throw "A required project package could not be imported after installation."
}

Write-Host "Project environment is ready: $venvPath"
Write-Host "Launch the menu with: .\.venv\Scripts\python.exe run.py"

& $venvPython -c "import carla" *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Warning "CARLA PythonAPI was not detected. To run the driving client, install the PythonAPI wheel matching your CARLA server version and Python 3.12 into this .venv."
}
