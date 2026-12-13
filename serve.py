"""Start the DNR PPO-MoE web server.

Usage:
    python serve.py                     # default port 8000
    python serve.py --port 8080         # custom port
    python serve.py --checkpoint A3_full.pt   # pre-load checkpoint
"""
import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

def main():
    p = argparse.ArgumentParser(description="DNR PPO-MoE web server")
    p.add_argument("--host",       default="0.0.0.0")
    p.add_argument("--port",       type=int, default=8000)
    p.add_argument("--reload",     action="store_true",
                   help="Auto-reload on code changes (development only)")
    p.add_argument("--checkpoint", default="",
                   help="Default checkpoint name inside checkpoints/")
    args = p.parse_args()

    import uvicorn
    from dnr.service.app import app

    # print the accessible URLs before blocking
    print()
    print("=" * 55)
    print("  DNR PPO-MoE  —  Distribution Network Reconfiguration")
    print("=" * 55)
    print(f"  Local:   http://127.0.0.1:{args.port}")
    print(f"  Network: http://0.0.0.0:{args.port}")
    print()
    print("  Open the Local URL in your browser to use the UI.")
    print("  Upload bus.csv, branch.csv, config.csv from:")
    print(f"    {ROOT / 'data' / 'ieee33'}")
    if args.checkpoint:
        ckpt = ROOT / "checkpoints" / args.checkpoint
        if ckpt.exists():
            print(f"  Checkpoint: {ckpt}")
        else:
            print(f"  WARNING: checkpoint not found: {ckpt}")
    print()
    print("  Press Ctrl+C to stop.")
    print("=" * 55)
    print()

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )

if __name__ == "__main__":
    main()
