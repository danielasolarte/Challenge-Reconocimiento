"""Modelo de la fase 1 con predicciones OOF en train (5 folds) para ajustar la regla de decisión sin tocar valid.
python experimentos/fase1_final.py "desc1,desc2" etiqueta '{"svm": {...}}' '{"svr": {...}}'
Guarda experimentos/preds/fase1_<etiqueta>_{train_oof,valid,test}.npz con proba y age.
"""
import sys
import json
import time

import numpy as np

sys.path.insert(0, "experimentos")
from fase1_lib import build, targets, sex_col, make_clf, make_reg, with_sex, oof_folds, AGE_MU, AGE_SD, PRED  # noqa: E402
from registro import log_result  # noqa: E402
import decision as D  # noqa: E402


def fit_predict(Xtr, s_tr, ytr, atr, Xev_list, clf, reg):
    m = make_clf(clf[0], **dict(clf[1], proba=True)) if clf[0] == "svm" else make_clf(clf[0], **clf[1])
    m.fit(with_sex(Xtr, s_tr), ytr)
    r = make_reg(reg[0], **reg[1])
    r.fit(with_sex(Xtr, s_tr), (atr - AGE_MU) / AGE_SD)
    return [(m.predict_proba(with_sex(X, s)), r.predict(with_sex(X, s)) * AGE_SD + AGE_MU) for X, s in Xev_list]


if __name__ == "__main__":
    descs, tag = sys.argv[1].split(","), sys.argv[2]
    clf = list(json.loads(sys.argv[3]).items())[0]
    reg = list(json.loads(sys.argv[4]).items())[0]
    t0 = time.time()
    X = {sp: build(descs, sp, sex_w=0) for sp in ["train", "valid", "test"]}
    S = {sp: sex_col(sp) for sp in X}
    ytr, atr, sxtr = targets("train")
    yva, ava, sxva = targets("valid")
    _, _, sxte = targets("test")

    # OOF en train
    P_oof, a_oof = np.zeros((len(ytr), 5)), np.zeros(len(ytr))
    for k, (tr, te) in enumerate(oof_folds(ytr)):
        [(p, a)] = fit_predict(X["train"][tr], S["train"][tr], ytr[tr], atr[tr], [(X["train"][te], S["train"][te])], clf, reg)
        P_oof[te], a_oof[te] = p, a
        print(f"fold {k} listo {time.time() - t0:.0f}s", flush=True)
    # modelo completo en train -> valid, test
    (P_va, a_va), (P_te, a_te) = fit_predict(X["train"], S["train"], ytr, atr,
                                             [(X["valid"], S["valid"]), (X["test"], S["test"])], clf, reg)
    np.savez(f"{PRED}/fase1_{tag}_train_oof.npz", proba=P_oof, age=a_oof)
    np.savez(f"{PRED}/fase1_{tag}_valid.npz", proba=P_va, age=a_va)
    np.savez(f"{PRED}/fase1_{tag}_test.npz", proba=P_te, age=a_te)

    rules_oof = D.cv_within(P_oof, a_oof, sxtr, ytr)  # estimación interna (OOF con CV de la regla)
    rules_va = D.all_rules(P_oof, a_oof, sxtr, ytr, P_va, a_va, sxva)
    print(f"MAE OOF {np.abs(a_oof - atr).mean():.1f} | MAE valid {np.abs(a_va - ava).mean():.1f}")
    for name, p in rules_va.items():
        print(f"  regla {name:22s}: F1 OOF(train, CV) {rules_oof.get(name, float('nan')):.4f} | F1 valid {D.f1m(yva, p):.4f}")
        log_result(f"fase1:{tag}:{name}", f"{'+'.join(descs)} | {clf[0]} + {reg[0]} -> {name}",
                   {"clf": clf, "reg": reg}, yva, p, time.time() - t0, notas=f"regla ajustada en OOF de train")
