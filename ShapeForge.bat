@echo off
rem Double-click launcher. The script hands itself over to pythonw and the
rem console closes, so only the ShapeForge window stays on screen.
python "%~dp0ShapeForge.pyw" %*
