"""Direct entry point, usable from any working directory."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from TLFD.cli import main
if __name__=='__main__':raise SystemExit(main())
