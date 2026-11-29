@echo off
title LFM3-1.7B Custom CUDA LAN Server
echo Starting LFM3-1.7B LAN Server on http://0.0.0.0:8080 (auto VRAM guard, chunk=4096)...
lfm3_server.exe --host 0.0.0.0 --port 8080 --kv-mb 0 --pp-chunk 4096
pause
