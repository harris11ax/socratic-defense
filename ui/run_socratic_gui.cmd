@echo off
rem run_socratic_gui.cmd — launcher shim for the standalone Socratic Defense GUI.
rem Add the ..\ui directory to PATH to run as `run_socratic_gui`; or double-click.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_socratic_gui.ps1" %*
