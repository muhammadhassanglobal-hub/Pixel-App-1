#!/usr/bin/env bash
set -e
echo "=== Building Pulvixo v3.0 Standalone Desktop Binary ==="
pip install -r ../requirements.txt pillow pyinstaller
cd ..
pyinstaller --noconfirm --noconsole --onefile --name Pulvixo_v3_Desktop desktop_live_app.py
echo "SUCCESS! Binary created at dist/Pulvixo_v3_Desktop"
