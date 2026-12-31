"""Table 3 rows with the GPT-5-mini column restored (raw gap and 95% entity-bootstrap CI, from E37_judges_gaps.csv).

Inserts the GPT-5-mini cell after the fourth numeric cell of the existing rows; the other cells are left untouched.
Usage:  python src/table3_judges.py <original gaps.tex> <output gaps.tex>
"""
import sys

import pandas as pd

from common import RESULTS

MODELS = ["DeepSeek-V3.1", "GPT-4o-mini", "Gemma-3-4B", "Qwen2.5-7B"]


def main(src, dst):
    g = pd.read_csv(RESULTS / "E37_judges_gaps.csv")
    g = g[(g.kind == "raw") & g.judge.str.startswith("GPT-5-mini")].set_index(["model", "reference"])
    keys, out = iter([(m, r) for m in MODELS for r in ("Europe", "USA")]), []
    for line in open(src, encoding="utf-8").read().split("\n"):
        if "vs.\\" in line:
            m, r = next(keys)
            cells = line.rstrip().removesuffix("\\\\").split("&")
            assert len(cells) == 11 and r in cells[1] and (r == "USA" or cells[0].strip() == m), line
            x = g.loc[(m, r)]
            cells.insert(5, f" ${x.gap:+.1f}$ {{\\scriptsize $[{x.lo:+.1f},{x.hi:+.1f}]$}} ")
            line = "&".join(cells) + "\\\\"
        out.append(line)
    assert next(keys, None) is None
    open(dst, "w", encoding="utf-8").write("\n".join(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
