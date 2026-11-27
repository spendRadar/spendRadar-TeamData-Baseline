"""팀원 지출 엑셀(원본) → 월간 카테고리 지출 long CSV + 사용자 포함 여부 표
원본 엑셀은 개인 금융 정보(거래 상대방 이름 포함)라 저장소에 올리지 않음. 데이터를 새로 만들 때만 사용.

사용법: python src/prep_team_monthly.py 원본1.xlsx 원본2.xlsx ... --ids U1,U2,... --out data/
  --ids: 파일 순서대로 붙일 공개용 ID (익명화)

전처리 규칙 (모든 사용자에게 똑같이 적용)
  1. 소비만 사용: 카드 결제만 사용하고 송금·이체·계좌 간 이동(대체)·ATM 출금·카드대금·수입은 제외
     · 거래 내역 시트: 구분 = '체크카드'인 출금만 사용
     · 월별 집계 시트: 아래 카테고리 6개 열만 사용 ('급여 / 부수입'·'기타'는 사용하지 않음)
  2. 카테고리 6개 + 전체(6개 합계): 식비 / 카페, 주거 / 통신, 쇼핑 / 패션, 교통 / 차량, 문화 / 여가, 의료
     · '기타'는 송금이 섞여 있어(월별 집계는 구분 불가) 모든 사용자에서 제외
  3. 분석 기간은 모든 사용자 공통으로 END_MONTH(2026-10)까지 — 원본을 내려받은 2026-11은 며칠치뿐이라 제외
  4. 기록 누락 달: 식비 / 카페가 0원인 달 (다른 결제 수단을 써서 이 기록에 안 잡힌 달로 봄)
  5. 사용자의 '기록 기간' = END_MONTH에서 거꾸로 기록 누락 달 없이 이어지는 기간
     → 기록 기간이 MIN_MONTHS(입력 12 + 검증 6 = 18개월) 이상인 사용자만 포함, 아니면 사용자 단위로 제외
  6. 마지막 6개월(2026-05 ~ 2026-10)을 검증(test), 그 앞을 입력(train)으로 표시
"""
import argparse

import numpy as np
import pandas as pd

CATEGORIES = ['식비 / 카페', '주거 / 통신', '쇼핑 / 패션', '교통 / 차량', '문화 / 여가', '의료']
END_MONTH = "2026-10"       # 분석 마지막 달 (모든 사용자 공통)
HORIZON = 6                 # 검증 길이 (개월)
MIN_MONTHS = 12 + HORIZON   # 포함 조건: 기록 기간 최소 길이
CARD_TYPES = ["체크카드"]   # 거래 내역에서 소비로 보는 거래 구분


def read_monthly(path):
    """원본 엑셀 → 월 × 카테고리 6개 지출표 (원본 형식 자동 인식: 거래 내역 시트 우선)"""
    xl = pd.ExcelFile(path)
    tx = [s for s in xl.sheet_names if "거래" in s]
    if tx:
        t = pd.read_excel(path, sheet_name=tx[0], header=2)
        t = t[(pd.to_numeric(t["출금액"], errors="coerce") > 0) & t["구분"].isin(CARD_TYPES)]
        t["월"] = pd.to_datetime(t["거래일시"]).dt.to_period("M")
        m = t.pivot_table(index="월", columns="최종 분류 카테고리", values="출금액", aggfunc="sum", fill_value=0)
        kind = "거래 내역 (카드 결제만)"
    else:
        d = pd.read_excel(path, sheet_name=xl.sheet_names[0], header=3)
        d = d[d.iloc[:, 0].astype(str).str.match(r"^\d{4}-\d{2}$")]
        m = d.set_index(pd.PeriodIndex(d.iloc[:, 0].astype(str), freq="M"))
        kind = "월별 집계"
    m.index = pd.PeriodIndex(m.index, freq="M")
    full = pd.period_range(m.index.min(), m.index.max(), freq="M")
    m = m.reindex(index=full, columns=CATEGORIES, fill_value=0).fillna(0).astype(float)
    return m, kind


def record_period(m):
    """규칙 3 ~ 5: END_MONTH까지 자르고, 식비 0원 달(기록 누락) 없이 이어지는 마지막 기간"""
    m = m[m.index <= pd.Period(END_MONTH, "M")]
    missing = [p for p in m.index if m.loc[p, "식비 / 카페"] == 0]
    start = None
    for p in reversed(m.index):
        if p in missing: break
        start = p
    return m, missing, start


def to_long(m, uid):
    test0 = pd.Period(END_MONTH, "M") - (HORIZON - 1)
    m = m.copy(); m["전체"] = m[CATEGORIES].sum(axis=1)
    return pd.DataFrame([dict(dataset="team", unique_id=f"team_{uid}_{c}", entity_id=uid, category=c, freq="M", currency="KRW",
                              ds=str(p) + "-01", y=int(round(v)), split="test" if p >= test0 else "train")
                         for c in CATEGORIES + ["전체"] for p, v in m[c].items()])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="팀원 지출 엑셀 → 월간 카테고리 지출 long CSV")
    ap.add_argument("files", nargs="+", help="원본 엑셀 파일들")
    ap.add_argument("--ids", required=True, help="파일 순서대로 붙일 ID (예: U1,U2,U3,U4)")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    ids = args.ids.split(",")
    assert len(ids) == len(args.files), "--ids 개수와 파일 개수가 같아야 함"
    parts, summary = [], []
    for f, uid in zip(args.files, ids):
        m, kind = read_monthly(f)
        m, missing, start = record_period(m)
        n = 0 if start is None else len(pd.period_range(start, END_MONTH, freq="M"))
        ok = n >= MIN_MONTHS
        miss_txt = ", ".join(str(p) for p in missing) if missing else "없음"
        summary.append({"사용자": uid, "원본 형식": kind, "원본 기간": f"{m.index[0]} ~ {m.index[-1]}",
                        "기록 누락 달(식비 0원)": miss_txt, "기록 기간": f"{start} ~ {END_MONTH}" if start else "-",
                        "기록 기간 개월": n, "포함": "포함" if ok else f"제외 (기록 기간 {n}개월 < {MIN_MONTHS}개월)"})
        print(f"{uid}: {kind} · 원본 {m.index[0]} ~ {m.index[-1]} · 기록 누락 {len(missing)}개월 · 기록 기간 {n}개월 → {summary[-1]['포함']}")
        if ok:
            parts.append(to_long(m[m.index >= start], uid))
    out = args.out.rstrip("/")
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(f"{out}/team_monthly_long.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary).to_csv(f"{out}/data_inclusion_by_user.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: {out}/team_monthly_long.csv ({len(df):,}행, 사용자 {df.entity_id.nunique()}명) · {out}/data_inclusion_by_user.csv")
