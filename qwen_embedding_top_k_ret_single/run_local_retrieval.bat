@echo off
REM Local Qwen Text Retrieval Runner (Windows)
REM
REM Runs the local retrieval evaluation against the best_model.pt checkpoint.
REM First run caches the Qwen model (~3.4GB download, takes 5-15 min).
REM
REM Usage:
REM   run_local_retrieval.bat

setlocal enabledelayedexpansion

REM Detect Python
set PYTHON_BIN=python3
where /q python3
if errorlevel 1 (
    set PYTHON_BIN=python
    where /q python
    if errorlevel 1 (
        echo [ERROR] Python not found in PATH
        exit /b 1
    )
)

echo [INFO] Using Python: !PYTHON_BIN!
!PYTHON_BIN! --version

echo.
echo [STEP 1/2] Pre-caching Qwen model (first time only)...
echo [INFO] This will download ~3.4GB and take 5-15 minutes.
echo [INFO] Press Ctrl+C to cancel and retry later.
echo.

!PYTHON_BIN! cache_model.py
if errorlevel 1 (
    if errorlevel 130 (
        echo [INFO] Download cancelled. You can retry later.
    ) else (
        echo [ERROR] Model caching failed
    )
    pause
    exit /b 1
)

echo.
echo [STEP 2/2] Running local Qwen text retrieval evaluation...
echo.

!PYTHON_BIN! run_local_retrieval.py ^
    --checkpoint_file ./best_model.pt ^
    --model_name Qwen/Qwen3-1.7B ^
    --output_dir ./local_retrieval_output ^
    --n_samples 100 ^
    --batch_size 16 ^
    --embed_batch_size 16

if errorlevel 1 (
    echo [ERROR] Evaluation failed
    exit /b 1
)

echo.
echo [SUCCESS] Evaluation complete. Check ./local_retrieval_output/
pause
