#!/usr/bin/env bash
set -euo pipefail
# Requires an activated Python environment with Torch, torchvision and Streamlit.
# By default the app is localhost-only; use SSH port forwarding for remote access.
cd "$(dirname "$0")"
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
