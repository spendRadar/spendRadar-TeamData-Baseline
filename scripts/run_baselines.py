"""Baseline 4종 × 직접·재귀(샘플 경로) 예측 + 검증 → results/
CPU로 1분 정도. 사용법: python scripts/run_baselines.py [--data data/team_monthly_long.csv] [--out results]

저장 파일
  ALL_metrics_baseline.csv     사용자 × 시계열(카테고리 6 + 전체) × 모델 지표, 카테고리 '종합' = 카테고리 6개 기준 사용자 종합
  ALL_forecast_baseline.csv    향후 6개월 예측 (중앙값 · 10% · 90%)
  ALL_validation_baseline.csv  검증 구간 실제 vs 예측
  predictions/pred_<모델>_<방식>.csv   분위수 9개 전체 (검증 test / 향후 future)
  metrics_overall.csv          모델별 사용자 종합 (MAE 합계 · MASE 평균 · WQL 평균)
"""
import argparse, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
import spendradar_team as st

ap = argparse.ArgumentParser(description="Baseline 4종 예측·검증")
ap.add_argument("--data", default=str(ROOT / "data" / "team_monthly_long.csv"))
ap.add_argument("--out", default=str(ROOT / "results"))
args = ap.parse_args()
OUT = Path(args.out); (OUT / "predictions").mkdir(parents=True, exist_ok=True)

people = st.load_team(args.data)
label = lambda m, s: f"{m}({'재귀' if s == 'recursive' else '직접'})"
ALL_M, ALL_F, ALL_V, PQ = [], [], [], {}
for uid, d in people.items():
    for m, pred in st.BASELINES.items():
        for s in ["direct", "recursive"]:
            t = time.time()
            met, fc, val, P, F = st.evaluate(pred, d, s)
            lab = label(m, s)
            for df, acc in [(met.reset_index(), ALL_M), (fc, ALL_F), (val, ALL_V)]:
                df = df.copy(); df.insert(0, "모델", lab); df.insert(1, "사용자", uid); acc.append(df)
            # 분위수 9개 전체 저장 (검증 test · 향후 future)
            t0 = pd.Period(d["test_start"], "M"); f0 = pd.Period(d["end"], "M") + 1
            for split, A, start in [("test", P, t0), ("future", F, f0)]:
                for i, c in enumerate(st.SERIES):
                    for h in range(st.HORIZON):
                        PQ.setdefault(lab, []).append({"unique_id": f"team_{uid}_{c}", "ds": str(start + h) + "-01", "split": split,
                                                       **{f"q{q}": round(float(A[q][i, h]), 1) for q in st.Q}})
            r = met.loc["종합"]
            print(f"{uid} · {lab:12s} MAE {r['MAE(원/월)']:>11,.0f}  MASE {r['MASE']:.3f}  WQL {r['WQL']:.3f}  ({time.time() - t:.2f}초)")

ALL_M, ALL_F, ALL_V = (pd.concat(x, ignore_index=True) for x in (ALL_M, ALL_F, ALL_V))
ALL_M.to_csv(OUT / "ALL_metrics_baseline.csv", index=False, encoding="utf-8-sig")
ALL_F.to_csv(OUT / "ALL_forecast_baseline.csv", index=False, encoding="utf-8-sig")
ALL_V.to_csv(OUT / "ALL_validation_baseline.csv", index=False, encoding="utf-8-sig")
for lab, rows in PQ.items():
    name = lab.replace("(재귀)", "_recursive").replace("(직접)", "_direct")
    pd.DataFrame(rows).to_csv(OUT / "predictions" / f"pred_{name}.csv", index=False, encoding="utf-8-sig")
tot = ALL_M[ALL_M.카테고리 == "종합"]
ov = tot.groupby("모델").agg(**{"MAE 합계(원/월)": ("MAE(원/월)", "sum"), "MASE 평균": ("MASE", "mean"),
                              "WQL 평균": ("WQL", "mean"), "예상범위 적중률": ("예상범위 적중률", "mean")}).sort_values("MAE 합계(원/월)")
ov.round(4).to_csv(OUT / "metrics_overall.csv", encoding="utf-8-sig")
print("\n", ov.round(3).to_string())
print("\n저장:", OUT)
