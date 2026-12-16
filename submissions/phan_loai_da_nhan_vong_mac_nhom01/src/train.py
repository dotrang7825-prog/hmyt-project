"""Huấn luyện + đánh giá kiểm định chéo K-fold ở mức bệnh nhân.

  python train.py --config configs/e6_proposed_full.yaml
  python train.py --config configs/e6_proposed_full.yaml --folds 0 --set train.epochs=2 data.limit=64   # chạy thử
  python train.py --config configs/s_aux.yaml --folds 0 --set eval.val_only=true train.aux_weight=0.6    # dò thông số

Quy tắc chống "học vẹt tập test":
  - chọn epoch tốt nhất  -> trên VAL (điểm Final chính thức ODIR)
  - chọn ngưỡng theo lớp -> trên VAL
  - dò siêu tham số      -> chỉ fold 0, chỉ nhìn VAL (eval.val_only=true), KHÔNG mở tập test
  - tập test của mỗi fold chỉ dùng MỘT lần ở cuối.
"""
import argparse
import math
import os
import time

import numpy as np
import pandas as pd
import torch

from src.annotations import clinical_stats, train_val_test
from src.engine import autocast, make_loader, predict, prepare_df, to_dev
from src.labels import CLASSES
from src.losses import TotalLoss, build_loss
from src.metrics import full_report, odir_score, tune_thresholds
from src.models import build_model, param_breakdown
from src.utils import get_device, load_config, save_json, seed_everything


def build_optimizer(model, t):
    """Học suất phân tầng: backbone đã tiền huấn luyện -> lr nhỏ; phần mới khởi tạo -> lr lớn hơn."""
    bb = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    other = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    groups = [{"params": other, "lr": t["lr_head"]}]
    if bb:
        groups.append({"params": bb, "lr": t["lr_backbone"]})
    return torch.optim.AdamW(groups, weight_decay=t["weight_decay"])


def cosine_warmup(opt, total, warmup):
    def f(s):
        if s < warmup:
            return (s + 1) / max(1, warmup)
        return 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def save_preds(r, path, fold, ths=None):
    d = pd.DataFrame(r["p"], columns=[f"p_{c}" for c in CLASSES]); d.insert(0, "pid", r["pid"])
    for j, c in enumerate(CLASSES):
        d[f"y_{c}"] = r["y"][:, j]
    if "pL" in r:
        for j, c in enumerate(CLASSES):
            d[f"pL_{c}"] = r["pL"][:, j]; d[f"pR_{c}"] = r["pR"][:, j]
    if ths is not None:
        for j, c in enumerate(CLASSES):
            d[f"th_{c}"] = ths[j]
    d["fold"] = fold
    d.to_csv(path, index=False)


def run_fold(cfg, df, fold, out_dir, dev):
    t, ev = cfg["train"], cfg["eval"]
    tr, va, te = train_val_test(df, fold, cfg["data"].get("val_frac", 0.1), cfg["seed"])
    assert set(tr["pid"]).isdisjoint(set(va["pid"])), "Rò rỉ bệnh nhân giữa Train và Val!"
    assert set(tr["pid"]).isdisjoint(set(te["pid"])), "Rò rỉ bệnh nhân giữa Train và Test!"
    stats = clinical_stats(tr)
    print(f"\n===== FOLD {fold}: train={len(tr)} val={len(va)} test={len(te)} bệnh nhân =====")
    dl_tr, dl_va = make_loader(cfg, tr, True, stats), make_loader(cfg, va, False, stats)

    model = build_model(cfg).to(dev)
    pb = param_breakdown(model)
    print("Tham số (triệu):", pb)
    save_json(pb, os.path.join(out_dir, "params.json"))

    pos_weight = None
    if t.get("pos_weight", False):
        p = tr[CLASSES].values.mean(0)
        pos_weight = torch.tensor(np.clip((1 - p) / p, 1, 20), dtype=torch.float32, device=dev)
    crit = TotalLoss(build_loss(cfg, pos_weight).to(dev), t.get("aux_weight", 0.0))
    opt = build_optimizer(model, t)
    accum = t.get("accum_steps", 1)
    steps = t["epochs"] * math.ceil(len(dl_tr) / accum)
    sch = cosine_warmup(opt, steps, int(t.get("warmup_epochs", 1) * len(dl_tr) / accum))
    amp = dev.type == "cuda" and t.get("amp", True)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=amp)

    best, best_ep, patience = -1.0, -1, t.get("patience", 6)
    ckpt = os.path.join(out_dir, f"fold{fold}_best.pt")
    log = []
    for ep in range(t["epochs"]):
        model.train(); t0 = time.time(); run, nb, skipped = 0.0, 0, 0
        opt.zero_grad(set_to_none=True)
        for i, b in enumerate(dl_tr):
            b = to_dev(b, dev)
            with autocast(dev, amp):
                out = model(b["left"], b["right"], b["clin"])
            out = {k: v.float() for k, v in out.items()}
            loss, _ = crit(out, b)
            if not torch.isfinite(loss):  # an toàn: bỏ batch lỗi số thay vì làm hỏng cả mô hình
                skipped += 1; opt.zero_grad(set_to_none=True); continue
            scaler.scale(loss / accum).backward()
            if (i + 1) % accum == 0 or i + 1 == len(dl_tr):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), t.get("clip_grad", 5.0))
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sch.step()
            run += loss.item(); nb += 1
        rv = predict(model, dl_va, dev, amp)
        s = odir_score(rv["y"], rv["p"])
        log.append({"epoch": ep, "loss": run / max(1, nb), "skipped_batches": skipped,
                    **{f"val_{k}": v for k, v in s.items()}})
        print(f"ep {ep:02d} loss {run/max(1,nb):.4f} | val K {s['kappa']:.3f} F1 {s['f1']:.3f} "
              f"AUC {s['auc']:.3f} Final {s['final']:.4f} | {time.time()-t0:.0f}s" + (f" | bỏ {skipped} batch" if skipped else ""))
        if s["final"] > best:
            best, best_ep = s["final"], ep
            torch.save({"model": model.state_dict(), "cfg": cfg, "clin_stats": stats}, ckpt)
        elif ep - best_ep >= patience:
            print(f"Dừng sớm tại epoch {ep} (tốt nhất: epoch {best_ep})"); break
    pd.DataFrame(log).to_csv(os.path.join(out_dir, f"fold{fold}_log.csv"), index=False)

    model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)["model"])
    rv = predict(model, dl_va, dev, amp)
    ths = tune_thresholds(rv["y"], rv["p"]) if ev.get("tune_thresholds", False) else None
    vrep = full_report(rv["y"], rv["p"], ths); vrep.update({"fold": fold, "best_epoch": best_ep})
    save_json(vrep, os.path.join(out_dir, f"fold{fold}_val_metrics.json"))
    if ev.get("val_only", False):  # chế độ dò thông số: KHÔNG chạm vào tập test
        print(f"[VAL fold {fold}] Final {vrep['odir_final']:.4f} macroAUC {vrep['macro_auc']:.4f} (val_only)")
        os.remove(ckpt) if ev.get("delete_ckpt", True) else None
        return vrep

    rt = predict(model, make_loader(cfg, te, False, stats), dev, amp)
    rep = full_report(rt["y"], rt["p"], ths)
    rep.update({"fold": fold, "best_epoch": best_ep, "thresholds": None if ths is None else ths.tolist()})
    save_json(rep, os.path.join(out_dir, f"fold{fold}_test_metrics.json"))
    save_preds(rt, os.path.join(out_dir, f"fold{fold}_test_pred.csv"), fold, ths)
    print(f"[TEST fold {fold}] Kappa {rep['odir_kappa']:.4f} F1 {rep['odir_f1']:.4f} AUC {rep['odir_auc']:.4f} "
          f"Final {rep['odir_final']:.4f} | macroAUC {rep['macro_auc']:.4f} macroF1 {rep['macro_f1']:.4f} mAP {rep['mAP']:.4f}")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--folds", default="all", help='"all" hoặc "0,1"')
    ap.add_argument("--set", nargs="*", default=[], help="ghi đè cấu hình, vd train.epochs=2")
    ap.add_argument("--name", default=None, help="đổi tên thư mục kết quả (dùng khi dò thông số)")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    if a.name:
        cfg["name"] = a.name
    seed_everything(cfg["seed"])
    dev = get_device()
    out_dir = os.path.join(cfg.get("output_root", "runs"), cfg["name"])
    os.makedirs(out_dir, exist_ok=True)
    save_json(cfg, os.path.join(out_dir, "config.json"))
    print(f"Thiết bị: {dev} | Thí nghiệm: {cfg['name']}")

    df = prepare_df(cfg)
    folds = range(cfg["data"]["n_folds"]) if a.folds == "all" else [int(x) for x in a.folds.split(",")]
    reps = [run_fold(cfg, df, f, out_dir, dev) for f in folds]
    keys = ["odir_kappa", "odir_f1", "odir_auc", "odir_final", "macro_f1", "macro_auc", "mAP", "brier", "ece"]
    if reps[0].get("odirTh_final") is not None:
        keys += ["odirTh_kappa", "odirTh_f1", "odirTh_final"]
    summ = {k: {"mean": float(np.mean([r[k] for r in reps])), "std": float(np.std([r[k] for r in reps]))} for k in keys}
    save_json(summ, os.path.join(out_dir, "summary.json" if not cfg["eval"].get("val_only") else "summary_val.json"))
    print("\n===== TRUNG BÌNH CÁC FOLD =====")
    for k, v in summ.items():
        print(f"{k:14s} {v['mean']:.4f} ± {v['std']:.4f}")


if __name__ == "__main__":
    main()
