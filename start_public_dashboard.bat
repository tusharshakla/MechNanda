@echo off
title SmartLean AI - Streamlit + Public Tunnel
cd /d "%~dp0"

echo Starting Streamlit Dashboard on http://localhost:8501 ...
start "MechNanda Streamlit" cmd /k "C:\Users\ASUS\AppData\Local\Programs\Python\Python310\python.exe -m streamlit run dashboard/app.py --server.headless true --server.port 8501"

timeout /t 4 /nobreak >nul

echo Starting Cloudflare Quick Tunnel (copy the https://*.trycloudflare.com URL shown below)...
"C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://127.0.0.1:8501 --protocol http2 --no-autoupdate
pause
