set LIB_NAME=moonshine-voice-windows-x86_64
if "%PROCESSOR_ARCHITECTURE%"=="ARM64" set LIB_NAME=moonshine-voice-windows-arm64
curl -L https://github.com/moonshine-ai/moonshine/releases/latest/download/%LIB_NAME%.tar.gz -o %LIB_NAME%.tar.gz
if errorlevel 1 exit /b 1
if exist %LIB_NAME% rmdir /s /q %LIB_NAME%
tar -xzf %LIB_NAME%.tar.gz
if errorlevel 1 exit /b 1
del /q %LIB_NAME%.tar.gz
