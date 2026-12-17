"""Print diversity / allocation trace from a run json."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / ".gemini" / "skills" / "evo-engine"))

import json, sys
r = json.loads(Path(sys.argv[1]).read_text())
print(f"{r['problem']} {r['method']} seed={r['seed']} final_error={r['final_error']:.4e}")
print("gen   fes     best        div    n_e n_x  prop acc ins  controller")
for g in r["gen_log"][:: max(1, len(r["gen_log"]) // 25)]:
    print(f"{g['gen']:4d} {g['fes']:6d} {g['best']:11.4e} {g.get('diversity', float('nan')):6.3f} {g.get('n_e','-'):>3} {g.get('n_x','-'):>3} "
          f"{g.get('proposed','-'):>5} {g.get('accepted','-'):>3} {g.get('inserted','-'):>3}  {g.get('controller','')}")
