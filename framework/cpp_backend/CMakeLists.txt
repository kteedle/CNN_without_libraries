cmake_minimum_required(VERSION 3.10)
project(cpp_backend)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optimization flags
if(MSVC)
    add_compile_options(/O2)
else()
    add_compile_options(-O3 -fPIC)
endif()

# Find Python
find_package(Python 3.10 COMPONENTS Interpreter Development REQUIRED)

# Find pybind11
# We try to find it via Python if not found via find_package
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import pybind11; print(pybind11.get_include())"
    OUTPUT_VARIABLE PYBIND11_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE PYBIND11_FOUND_EXIT_CODE
)

if(NOT "${PYBIND11_FOUND_EXIT_CODE}" EQUAL "0")
    message(FATAL_ERROR "pybind11 not found. Please install it via 'pip install pybind11'")
endif()

include_directories(${PYBIND11_INCLUDE_DIR})
include_directories(${Python_INCLUDE_DIRS})
include_directories(.)

# Define the extension module manually to avoid dependency on pybind11 cmake config if missing
add_library(cpp_backend SHARED operations.cpp pybind_module.cpp)

# Link Python libraries
target_link_libraries(cpp_backend PRIVATE ${Python_LIBRARIES})

# Set proper suffix for Python extensions (.pyd on Windows, .so on Linux)
if(WIN32)
    set_target_properties(cpp_backend PROPERTIES SUFFIX ".pyd")
else()
    set_target_properties(cpp_backend PROPERTIES SUFFIX ".so")
    set_target_properties(cpp_backend PROPERTIES PREFIX "")
endif()

# Static linking for MinGW/GCC on Windows to avoid DLL issues
if(WIN32 AND CMAKE_CXX_COMPILER_ID MATCHES "GNU")
    target_link_options(cpp_backend PRIVATE -static-libgcc -static-libstdc++)
endif()