# framework/cpp_backend/build_cmake.ps1
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Building C++ Backend with CMake" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

# Create build directory
if (-not (Test-Path "build")) {
    New-Item -ItemType Directory -Force -Path "build" | Out-Null
}
Set-Location "build"

# Run CMake configuration
Write-Host "`nConfiguring with CMake..." -ForegroundColor Yellow
cmake ..
if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ CMake configuration failed!" -ForegroundColor Red
    exit 1
}

# Run Build
Write-Host "`nBuilding..." -ForegroundColor Yellow
cmake --build . --config Release
if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ Build failed!" -ForegroundColor Red
    exit 1
}

# Copy artifact
Set-Location $scriptDir
$builtFile = Get-ChildItem -Path "build" -Recurse -Filter "cpp_backend.pyd" | Select-Object -First 1

if ($builtFile) {
    Copy-Item $builtFile.FullName "..\..\" -Force
    Write-Host "`n✅ SUCCESS! C++ backend built and copied to project root." -ForegroundColor Green
    
    # Verification
     # Get MinGW path from g++ if available (for PATH setup in checking)
    $gpp = Get-Command g++ -ErrorAction SilentlyContinue
    if ($gpp) {
        $mingwBin = Split-Path $gpp.Source -Parent
        $env:PATH = "$mingwBin;" + $env:PATH
    }

    Write-Host "`nTesting import..." -ForegroundColor Yellow
    python -c "import sys; sys.path.insert(0, '../../'); import cpp_backend; print(f'✅ Imported {cpp_backend.__file__}')"
} else {
    Write-Host "❌ Could not find compiled cpp_backend.pyd" -ForegroundColor Red
    exit 1
}
