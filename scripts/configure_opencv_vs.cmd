@echo off
setlocal

set ROOT=%~dp0..
cd /d "%ROOT%"

if defined CUDA_PATH_V12_6 (
  set "CUDAROOT=%CUDA_PATH_V12_6%"
) else (
  set "CUDAROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
)
set "OPENCV_BUILD=%ROOT%\..\third_party\opencv\extract\opencv\build"
set "VCVARS="
for %%V in (
  "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
  "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
  "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
  "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat"
  "C:\Program Files (x86)\Microsoft Visual Studio\2019\Professional\VC\Auxiliary\Build\vcvars64.bat"
  "C:\Program Files (x86)\Microsoft Visual Studio\2019\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
) do (
  if not defined VCVARS if exist "%%~V" set "VCVARS=%%~V"
)

if not defined VCVARS (
  echo Visual Studio vcvars64.bat not found.
  exit /b 1
)
if not exist "%CUDAROOT%\bin\nvcc.exe" (
  echo CUDA nvcc not found: %CUDAROOT%\bin\nvcc.exe
  exit /b 1
)
if not exist "%CUDAROOT%\include\nppi.h" (
  echo CUDA NPP headers not found: %CUDAROOT%\include\nppi.h
  exit /b 1
)
if not exist "%CUDAROOT%\lib\x64\nppig.lib" (
  echo CUDA NPP image geometry lib not found: %CUDAROOT%\lib\x64\nppig.lib
  exit /b 1
)
if not exist "%OPENCV_BUILD%\include\opencv2" (
  echo OpenCV include directory not found: %OPENCV_BUILD%\include\opencv2
  exit /b 1
)
if not exist "%OPENCV_BUILD%\x64\vc16\lib\opencv_world4100.lib" (
  echo OpenCV world lib not found: %OPENCV_BUILD%\x64\vc16\lib\opencv_world4100.lib
  exit /b 1
)

if not exist build\manual mkdir build\manual
if not exist build\Release mkdir build\Release

call "%VCVARS%"

cl /nologo /O2 /Ob2 /Oi /Ot /arch:AVX2 /EHsc /std:c++17 /openmp ^
  /DHPSC_HAVE_CUDA=1 /DHPSC_HAVE_OPENMP=1 /DHPSC_HAVE_OPENCV=1 /DHPSC_HAVE_OPENCV_CUDA=0 /DHPSC_HAVE_NPP=1 ^
  /Isrc /I"%OPENCV_BUILD%\include" ^
  /c src\main.cpp /Fo:"build\manual\main.obj"
if errorlevel 1 exit /b %errorlevel%

"%CUDAROOT%\bin\nvcc.exe" -std=c++17 -O3 -arch=sm_89 -Xcompiler "/EHsc /O2" ^
  -DHPSC_HAVE_NPP=1 -Isrc -c src\cuda_resize.cu -o "build\manual\cuda_resize.obj"
if errorlevel 1 exit /b %errorlevel%

cl /nologo /EHsc "build\manual\main.obj" "build\manual\cuda_resize.obj" ^
  /Fe:"build\Release\resize_benchmark.exe" ^
  /link /LIBPATH:"%CUDAROOT%\lib\x64" cudart.lib nppig.lib nppc.lib ^
  /LIBPATH:"%OPENCV_BUILD%\x64\vc16\lib" "%OPENCV_BUILD%\x64\vc16\lib\opencv_world4100.lib"
if errorlevel 1 exit /b %errorlevel%

echo Built build\Release\resize_benchmark.exe with OpenCV.
endlocal
