"""Evaluación genérica de un conjunto de descriptores con un clasificador y un regresor de edad.
Uso como librería (ver fase1_descriptores.py) o:
  python experimentos/fase1_eval.py "cl:hogG_224_32_3_c,cl:hogK_48_32_8_c" svm '{"C":1}' ridge '{"alpha":10}'
"""
import sys
import json

import numpy as np
from sklearn.metrics import mean_absolute_error

sys.path.insert(0, "experimentos")
from fase1_lib import (build, targets, make_clf, make_reg, with_sex, sex_col, macro_f1, per_class_f1,  # noqa: E402
                       save_preds, AGE_MU, AGE_SD, Timer)
from registro import age_to_stage, log_result  # noqa: E402

_cache = {}


def get_X(descs, split):
    key = (tuple(descs), split)
    if key not in _cache:
        _cache.clear() if len(_cache) > 6 else None
        _cache[key] = build(descs, split, sex_w=0)
    return _cache[key]


def evaluate(descs, clf=("svm", {}), reg=("ridge", {}), exp=None, log=True, save=None, test=False):
    ytr, atr, str_ = targets("train")
    yva, ava, sva = targets("valid")
    Xtr, Xva = get_X(descs, "train"), get_X(descs, "valid")
    s_tr, s_va = sex_col("train"), sex_col("valid")
    out = {"descs": "+".join(descs), "dim": Xtr.shape[1]}
    Xte = get_X(descs, "test") if test else None
    s_te = sex_col("test") if test else None
    if clf:
        kind, hp = clf
        with Timer() as t:
            m = make_clf(kind, **hp)
            m.fit(with_sex(Xtr, s_tr), ytr)
            p = m.predict(with_sex(Xva, s_va))
        out.update(f1_cls=macro_f1(yva, p), f1c_cls=per_class_f1(yva, p), t_cls=t.s)
        if log:
            log_result(exp or f"desc[{out['descs']}]-{kind}", f"{out['descs']} | {kind}", hp, yva, p, t.s)
        if save:
            pv = m.predict_proba(with_sex(Xva, s_va)) if hasattr(m, "predict_proba") else None
            save_preds(f"{save}_cls", "valid", proba=pv)
            if test:
                save_preds(f"{save}_cls", "test", proba=m.predict_proba(with_sex(Xte, s_te)))
        out["clf_model"] = m
    if reg:
        kind, hp = reg
        with Timer() as t:
            r = make_reg(kind, **hp)
            r.fit(with_sex(Xtr, s_tr), (atr - AGE_MU) / AGE_SD)
            age_va = r.predict(with_sex(Xva, s_va)) * AGE_SD + AGE_MU
        p = age_to_stage(age_va, sva)
        out.update(f1_age=macro_f1(yva, p), f1c_age=per_class_f1(yva, p), mae=mean_absolute_error(ava, age_va), t_reg=t.s)
        if log:
            log_result((exp or f"desc[{out['descs']}]") + f"-{kind}->umbral", f"{out['descs']} | {kind} edad + umbrales",
                       hp, yva, p, t.s, notas=f"MAE={out['mae']:.1f} meses")
        if save:
            save_preds(f"{save}_reg", "valid", age=age_va)
            if test:
                save_preds(f"{save}_reg", "test", age=r.predict(with_sex(Xte, s_te)) * AGE_SD + AGE_MU)
        out["reg_model"] = r
    return out


if __name__ == "__main__":
    descs = sys.argv[1].split(",")
    clf = (sys.argv[2], json.loads(sys.argv[3])) if sys.argv[2] != "none" else None
    reg = (sys.argv[4], json.loads(sys.argv[5])) if len(sys.argv) > 4 and sys.argv[4] != "none" else None
    o = evaluate(descs, clf, reg)
    print({k: v for k, v in o.items() if not k.endswith("model")})
