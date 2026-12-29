"""Optional offline check against two hash-pinned files from TabRepo, commit 3785b6f."""
import argparse
import hashlib
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from design import SOURCE_SEEDS,SOURCE_CODES,N_VAL,CENTER,read,move
from learner import profile

SELECTOR="609cc39c33293396626cb49a0a006cedc401394e61536f7ab2015eaf3aff35a9"
TEST="7df21da9098701d0aee90768e5cf19cf014d1fa28a4c5f716dc814ca627dd6c0"


def checked_source(path,expected):
    raw=path.read_text(encoding="utf8")
    if hashlib.sha256(raw.encode()).hexdigest()!=expected:
        raise ValueError(f"Not the pinned source: {path.name}")
    return raw


def check(selector,test,table):
    """Use original selector and original test function, no package-wide imports."""
    import types
    import platform
    import numpy as np
    import pandas as pd
    if not __debug__:
        raise RuntimeError("The author test requires enabled assertions")
    select_code=checked_source(selector,SELECTOR)
    test_code=checked_source(test,TEST)
    name="tabrepo.portfolio.zeroshot_selection"
    lib=types.ModuleType(name)
    exec(compile(select_code,str(selector),"exec"),vars(lib))
    sys.modules[name]=lib
    scope={"__name__":"tabrepo_one_test"}
    try:
        exec(compile(test_code,str(test),"exec"),scope)
        scope["test_zeroshot_configs"]()
    finally:
        del sys.modules[name]
    def choose(errors):
        return list(map(int,lib.zeroshot_configs(np.array(errors),len(errors[0]))))
    reverse=choose([[.3,.2,.1]])
    if reverse!=[2,0] or choose([[.1,.2,.3]])!=[0]:
        raise AssertionError("Unexpected tied-rank behavior")
    results=dict(selector_lf_sha256=SELECTOR,author_test_lf_sha256=TEST,
                 versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__),
                 author_test="passed",reverse_example=reverse,order=SOURCE_CODES,real_sources={})
    for model in ["cnn","mlp"]:
        counts=[{c:round(N_VAL*table[f"{s}/{model}/{c}"]["curve"][-1]["val_acc"])
                 for c in SOURCE_CODES} for s in SOURCE_SEEDS]
        errors=[[N_VAL-v for v in row.values()] for row in counts]
        ours=profile(model,counts)["priority"]
        to_code={move(CENTER,c):c for c in SOURCE_CODES[1:]}
        results["real_sources"][model]=dict(errors=errors,
           original_selector=[SOURCE_CODES[i] for i in choose(errors)],
           v4_after_center=[to_code[action] for action in ours])
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("selector",type=Path)
    p.add_argument("test",type=Path)
    args=p.parse_args()
    report=check(args.selector,args.test,read(ROOT/"run"/"table.json"))
    print(json.dumps(report,indent=2))
    expected=read(ROOT/"evidence"/"upstream_real.json")
    if any(v!=expected[k] for k,v in report.items() if k!="versions"):
        raise ValueError("The upstream behavior changed")
