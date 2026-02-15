# framework/cpp_backend/build.ps1 - CORRECTED VERSION
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Building C++ Backend for Windows" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# Check if g++ exists
$gppCheck = Get-Command g++ -ErrorAction SilentlyContinue
if (-not $gppCheck) {
    Write-Host "`n❌ ERROR: g++ not found!" -ForegroundColor Red
    Write-Host "Please install MinGW:" -ForegroundColor Yellow
    Write-Host "1. Open PowerShell as Administrator" -ForegroundColor Yellow
    Write-Host "2. Run: choco install mingw -y" -ForegroundColor Yellow
    Write-Host "   (or install MSYS2 manually)" -ForegroundColor Yellow
    exit 1
}

# Get Python paths dynamically
Write-Host "Detecting Python paths..." -ForegroundColor Yellow
$pythonPaths = python -c "import sysconfig; import sys; import os; print(sysconfig.get_path('include')); print(os.path.join(sys.base_prefix, 'libs'))"
$pythonInclude = $pythonPaths[0]
$pythonLibs = $pythonPaths[1]

# Get Python version for library name (e.g. python310)
$pythonVersion = python -c "import sys; print(f'{sys.version_info.major}{sys.version_info.minor}')"

# Get pybind11 path
Write-Host "`nChecking pybind11..." -ForegroundColor Yellow
$pybind11 = python -c "import pybind11; print(pybind11.get_include().replace('\\', '/'))" 2>$null
if (-not $pybind11) {
    Write-Host "Installing pybind11..." -ForegroundColor Yellow
    pip install pybind11
    $pybind11 = python -c "import pybind11; print(pybind11.get_include().replace('\\', '/'))"
}

Write-Host "`nPaths:" -ForegroundColor Green
Write-Host "  Python: $python"
Write-Host "  Include: $pythonInclude"
Write-Host "  Libs: $pythonLibs"
Write-Host "  PyBind11: $pybind11"
Write-Host "  Python Version: $pythonVersion"

# Change to source directory
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

# Build the compile command with static linking to avoid DLL dependencies
$compileCmd = "g++ -O3 -shared -std=c++17 -fPIC -static-libgcc -static-libstdc++ -I`"$pythonInclude`" -I`"$pybind11`" -I. operations.cpp pybind_module.cpp -L`"$pythonLibs`" -lpython$pythonVersion -o cpp_backend.pyd"

Write-Host "`nCompiling with g++..." -ForegroundColor Yellow
Write-Host $compileCmd -ForegroundColor Gray

# Run compilation
Invoke-Expression $compileCmd

if ($LASTEXITCODE -eq 0 -and (Test-Path "cpp_backend.pyd")) {
    Write-Host "`n✅ SUCCESS! C++ backend built successfully!" -ForegroundColor Green
    Write-Host "   File: $scriptDir\cpp_backend.pyd" -ForegroundColor Green
    
    # Copy to parent directories
    Copy-Item "cpp_backend.pyd" "..\..\" -Force -ErrorAction SilentlyContinue
    Write-Host "   ✅ Copied to project root" -ForegroundColor Green
    
    # Get MinGW path from g++
    $gppPath = (Get-Command g++).Source
    $mingwBin = Split-Path $gppPath -Parent
    
    # Test import
    Write-Host "`nTesting import..." -ForegroundColor Yellow
    $testCode = @"
import sys
import os
sys.path.insert(0, '$scriptDir')
os.add_dll_directory(r'$mingwBin') if hasattr(os, 'add_dll_directory') else None
os.environ['PATH'] = r'$mingwBin' + os.pathsep + os.environ['PATH']
try:
    import cpp_backend
    print('✅ C++ module imports successfully!')
    print(f'   Module location: {cpp_backend.__file__}')
except ImportError as e:
    print(f'❌ Import failed: {e}')
"@
    python -c $testCode
} else {
    Write-Host "`n❌ COMPILATION FAILED!" -ForegroundColor Red
    Write-Host "Error code: $LASTEXITCODE" -ForegroundColor Red
    exit 1
}

Write-Host "`n========================================" -ForegroundColor Cyan
Set-Location $scriptDir\..\..