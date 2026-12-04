"""Use the independent interpreter with -I -B; default is a zero-update check."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from d1.runtime import main
if __name__ == '__main__':
    main()
