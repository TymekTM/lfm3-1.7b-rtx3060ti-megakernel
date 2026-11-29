@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
echo Compiling lfm3_server.exe (LAN OpenAI/llama.cpp Server + 128K+ Paged Q8_0 KV + Tensor-Core Prefill)...
nvcc -O3 -std=c++17 -arch=sm_86 --use_fast_math -Isrc src\lfm3_server.cu -o lfm3_server.exe -lcublas -lws2_32
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
echo Build succeeded: lfm3_server.exe
