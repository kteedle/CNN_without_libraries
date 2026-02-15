import os
import subprocess
import sys
from pathlib import Path

def build_cpp_backend():
    """Build C++ backend"""
    cpp_dir = Path(__file__).parent / "framework" / "cpp_backend"
    
    print("Building C++ backend...")
    
    # Create build directory
    build_dir = cpp_dir / "build"
    build_dir.mkdir(exist_ok=True)
    
    try:
        # Configure
        result = subprocess.run([
            "cmake", "..",
            f"-DPYTHON_EXECUTABLE={sys.executable}",
            "-DCMAKE_BUILD_TYPE=Release"
        ], cwd=build_dir, capture_output=True, text=True)
        
        if result.returncode != 0:
            print("CMake configuration failed:")
            print(result.stderr)
            return False
        
        # Build
        result = subprocess.run(
            ["make", "-j4"], 
            cwd=build_dir, 
            capture_output=True, 
            text=True
        )
        
        if result.returncode != 0:
            print("Build failed:")
            print(result.stderr)
            return False
        
        print("C++ backend built successfully!")
        return True
        
    except Exception as e:
        print(f"Error: {e}")
        return False

def main():
    print("GNR 638 Assignment 1 - Setup")
    print("=" * 60)
    
    # Check Python version
    if sys.version_info < (3, 12):
        print("Warning: Python 3.12 or higher recommended")
    
    # Try to build C++ backend
    success = build_cpp_backend()
    
    if success:
        print("\n✅ Setup completed successfully!")
        print("\nTo test the framework:")
        print("  python scripts/benchmark.py")
    else:
        print("\n⚠️  C++ backend build failed.")
        print("The framework will use Python fallback implementation.")
        print("Performance may be slower.")

if __name__ == "__main__":
    main()