"""Forward native scoring to the pinned environment and verified task contract."""
import json
import os
from pathlib import Path
import runpy
import sys

case = Path(__file__).resolve().parent
scorer = Path(json.loads((case / "connection.json").read_text())["scorer"])
os.environ["SAB_RUN_DIR"] = str(case)
sys.path.insert(0, str(scorer.parent))
runpy.run_path(str(scorer), run_name="__main__")
