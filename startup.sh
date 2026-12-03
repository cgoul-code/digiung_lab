#!/bin/bash

if [ ! -d "antenv" ]; then
    python3 -m venv antenv
    source antenv/bin/activate
    pip install --no-cache-dir -r requirements.txt
else
    source antenv/bin/activate
fi

hypercorn query_server:app --bind 0.0.0.0:8000 --workers 1
