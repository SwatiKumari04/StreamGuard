#!/usr/bin/env python3
"""Launcher.
"""

import os

import uvicorn

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    print(f"StreamGuard starting on http://{host}:{port}  (Ctrl+C to stop)")
    uvicorn.run("streamguard.api.main:app", host=host, port=port)
