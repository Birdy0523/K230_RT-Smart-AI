@echo off
chcp 65001 >nul
title K230 Face Recognition - PC Management Console

echo ========================================
echo   K230 人脸识别系统 - PC管理控制台
echo ========================================
echo.

cd /d "%~dp0"

echo [1/2] 启动 Flask Web 服务 (端口 5000)...
start "K230-Flask-Server" C:\Python314\python.exe app.py

timeout /t 3 /nobreak >nul

echo [2/2] 启动数据采集脚本 (演示模式)...
start "K230-Data-Collector" C:\Python314\python.exe data_collector.py --demo

timeout /t 2 /nobreak >nul

echo.
echo ========================================
echo   服务已启动!
echo   请在浏览器打开: http://localhost:5000
echo ========================================
echo.
echo 关闭窗口将停止所有服务.
echo.

start "" http://localhost:5000

pause
