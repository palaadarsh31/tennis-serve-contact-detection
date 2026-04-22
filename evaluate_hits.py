from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


@dataclass
class Metrics:
    tp: int
    fp: int
    fn: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    @property
    def accuracy(self) -> float:
        denom = self.tp + self.fp + self.fn
        return self.tp / denom if denom > 0 else 0.0


def _video_key(df: pd.DataFrame) -> pd.Series:
    if "video_name" in df.columns:
        return df["video_name"].astype(str)
    if "video_path" in df.columns:
        return df["video_path"].astype(str).map(lambda p: Path(p).name)
    raise ValueError("CSV must contain 'video_name' or 'video_path'")


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    if "hit_frame" not in df.columns:
        raise ValueError("CSV must contain 'hit_frame' column")
    out = df.copy()
    out["video_name"] = _video_key(out)
    out["hit_frame"] = out["hit_frame"].astype(int)
    return out[["video_name", "hit_frame"]].drop_duplicates()


def _match(gt: List[int], pred: List[int], tol: int) -> Tuple[int, int, int]:
    unmatched = set(gt)
    tp = 0
    for pf in pred:
        cands = [gf for gf in unmatched if abs(gf - pf) <= tol]
        if not cands:
            continue
        best = min(cands, key=lambda gf: (abs(gf - pf), gf))
        unmatched.remove(best)
        tp += 1
    return tp, len(pred) - tp, len(gt) - tp


def evaluate(gt_csv: str, pred_csv: str, tol: int) -> pd.DataFrame:
    gt = _prepare(pd.read_csv(gt_csv))
    pred = _prepare(pd.read_csv(pred_csv))
    videos = sorted(set(gt["video_name"]) | set(pred["video_name"]))
    rows: List[Dict] = []
    total = Metrics(0, 0, 0)
    for v in videos:
        gf = sorted(gt.loc[gt["video_name"] == v, "hit_frame"].tolist())
        pf = sorted(pred.loc[pred["video_name"] == v, "hit_frame"].tolist())
        tp, fp, fn = _match(gf, pf, tol)
        m = Metrics(tp, fp, fn)
        total.tp += tp; total.fp += fp; total.fn += fn
        rows.append({
            "video_name": v, "gt_hits": len(gf), "pred_hits": len(pf),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(m.precision, 4), "recall": round(m.recall, 4),
            "f1": round(m.f1, 4), "accuracy": round(m.accuracy, 4),
        })
    rows.append({
        "video_name": "OVERALL",
        "gt_hits": sum(r["gt_hits"] for r in rows),
        "pred_hits": sum(r["pred_hits"] for r in rows),
        "tp": total.tp, "fp": total.fp, "fn": total.fn,
        "precision": round(total.precision, 4), "recall": round(total.recall, 4),
        "f1": round(total.f1, 4), "accuracy": round(total.accuracy, 4),
    })
    return pd.DataFrame(rows)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate hit detection")
    p.add_argument("--ground-truth", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--tolerance", type=int, default=3)
    p.add_argument("--out-csv", default="outputs/evaluation_metrics.csv")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    df = evaluate(args.ground_truth, args.predictions, args.tolerance)
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved to: {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
