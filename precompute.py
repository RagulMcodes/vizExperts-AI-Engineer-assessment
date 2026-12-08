"""Re-generate the results the web app shows instantly for the bundled test cases.

    python precompute.py
"""
import time

import webapp_core as core

for case_id in core.CASES:
    t = time.time()
    inp = core.load_case_inputs(case_id)
    res = core.analyse(inp["part_map"], inp["mask"], inp["cad"], inp["photos"], inp["reference"],
                       core.DEFAULT_PARAMS, progress=lambda m: print("  ", m))
    core.save(case_id, res)
    for ph in res["photos"]:
        bad = [p["name"] for p in ph["parts"] if p["status"] in ("ABSENT", "CHANGED")]
        print(f"{case_id} {ph['name']}: {ph['summary']}  flagged: {bad}")
    print(f"{case_id} done in {time.time() - t:.0f}s")
