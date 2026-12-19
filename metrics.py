import numpy as np


def safe_div(num, den):
    num_a = np.asarray(num, dtype=np.float64)
    den_a = np.asarray(den, dtype=np.float64)
    out = np.zeros(np.broadcast_shapes(num_a.shape, den_a.shape), dtype=np.float64)
    np.divide(num_a, den_a, out=out, where=(den_a != 0.0))
    return float(out) if out.ndim == 0 else out


def _encode_closed(labels):
    arr = np.full(len(labels), -1, dtype=np.int8)
    for i, x in enumerate(labels):
        if x == "Yes":
            arr[i] = 1
        elif x == "No":
            arr[i] = 0
    return arr


def _closed_counts(gold, pred):
    g = _encode_closed(gold)
    p = _encode_closed(pred)
    g_yes, g_no = (g == 1), (g == 0)
    p_yes, p_no, p_unk = (p == 1), (p == 0), (p == -1)

    yy = float(np.sum(g_yes & p_yes))
    yn = float(np.sum(g_yes & p_no))
    yu = float(np.sum(g_yes & p_unk))
    ny = float(np.sum(g_no & p_yes))
    nn = float(np.sum(g_no & p_no))
    nu = float(np.sum(g_no & p_unk))
    return yy, yn, yu, ny, nn, nu


def closed_precision(yy, yn, yu, ny, nn, nu):
    p_yes = safe_div(yy, yy + ny)
    p_no = safe_div(nn, nn + yn)
    return 0.5 * (p_yes + p_no)


def closed_recall(yy, yn, yu, ny, nn, nu):
    r_yes = safe_div(yy, yy + yn + yu)
    r_no = safe_div(nn, nn + ny + nu)
    return 0.5 * (r_yes + r_no)


def closed_f1(yy, yn, yu, ny, nn, nu):
    correct = yy + nn
    parsed = yy + yn + ny + nn
    total = parsed + yu + nu
    return safe_div(2.0 * correct, parsed + total)


def closed_metrics(gold, pred):
    counts = _closed_counts(gold, pred)
    return {
        "f1": round(closed_f1(*counts), 4),
        "precision": round(closed_precision(*counts), 4),
        "recall": round(closed_recall(*counts), 4),
    }


def _open_counts(gold, pred):
    gs = [set(x) for x in gold]
    ps = [set(x) for x in pred]
    vocab = sorted(set().union(*gs, *ps)) if (gs or ps) else []
    n, l = len(gs), len(vocab)
    if n == 0 or l == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z, z, z

    idx = {lab: j for j, lab in enumerate(vocab)}
    G = np.zeros((n, l), dtype=np.bool_)
    P = np.zeros((n, l), dtype=np.bool_)
    for i, s in enumerate(gs):
        for lab in s:
            G[i, idx[lab]] = True
    for i, s in enumerate(ps):
        for lab in s:
            P[i, idx[lab]] = True

    tp_l = np.sum(G & P, axis=0, dtype=np.float64)
    fp_l = np.sum((~G) & P, axis=0, dtype=np.float64)
    fn_l = np.sum(G & (~P), axis=0, dtype=np.float64)
    sup_l = np.sum(G, axis=0, dtype=np.float64)
    return tp_l, fp_l, fn_l, sup_l


def open_precision(tp_l, fp_l, fn_l, sup_l):
    if len(tp_l) == 0:
        return 0.0
    p_l = safe_div(tp_l, tp_l + fp_l)
    return safe_div(np.sum(p_l * sup_l), np.sum(sup_l))


def open_recall(tp_l, fp_l, fn_l, sup_l):
    if len(tp_l) == 0:
        return 0.0
    r_l = safe_div(tp_l, tp_l + fn_l)
    return safe_div(np.sum(r_l * sup_l), np.sum(sup_l))


def open_f1(tp_l, fp_l, fn_l, sup_l):
    if len(tp_l) == 0:
        return 0.0
    tp_s = float(np.sum(tp_l))
    fp_s = float(np.sum(fp_l))
    fn_s = float(np.sum(fn_l))
    return safe_div(2.0 * tp_s, 2.0 * tp_s + fp_s + fn_s)


def open_metrics(gold, pred):
    counts = _open_counts(gold, pred)
    return {
        "f1": round(open_f1(*counts), 4),
        "precision": round(open_precision(*counts), 4),
        "recall": round(open_recall(*counts), 4),
    }


def score_all(labels):
    """{(source, kind): (gold, pred)} -> {'<source>_<kind>': {'f1', 'precision', 'recall'}}."""
    out = {}
    for (src, kind), (g, p) in sorted(labels.items()):
        fn = closed_metrics if kind == "closed" else open_metrics
        out[f"{src}_{kind}"] = fn(g, p)
    return out
