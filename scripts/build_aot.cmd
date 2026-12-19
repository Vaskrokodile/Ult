@echo off
call E:\VS2022BuildTools\VC\Auxiliary\Build\vcvars64.bat >nul
set "PATH=E:\CUDA\v13.3\bin;C:\Program Files\CMake\bin;C:\Users\kovax\AppData\Roaming\Python\Python313\Scripts;%PATH%"
cmake --build E:\polynomial-for-AI\build %*
