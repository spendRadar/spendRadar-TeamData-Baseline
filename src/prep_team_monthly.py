"""팀원 지출 엑셀(원본) → 월간 카테고리 지출 long CSV (data/team_monthly_long.csv)
원본 엑셀은 개인 금융 정보(거래 상대방 이름 포함)라 저장소에 올리지 않음. 데이터를 새로 만들 때만 사용.

사용법: python src/prep_team_monthly.py 원본1.xlsx 원본2.xlsx ... --ids 홍길동=U1,김철수=U2 --out data/
  --ids: 이름 → 공개용 ID (익명화). 생략하면 U1, U2 … 를 파일 순서대로 붙임

엑셀 형식 (시트 이름으로 자동 인식)
  · '거래'가 들어간 시트: 거래 내역 (거래일시, 구분, 적요, 출금액, 입금액, 잔액, 거래점, 카테고리) → 거래 단위로 집계
  · '집계'가 들어간 시트: 월별 카테고리 합계 (4번째 줄이 머리글, 첫 열이 YYYY-MM)
Colab 노트북이 예전에 엑셀을 직접 읽을 때 쓰던 전처리와 같은 코드임.
"""
import argparse, re
import numpy as np, pandas as pd

EXCLUDE_MEMO = ["하나머니충전"]            # 소비가 아닌 거래(적요). 본인 이름은 자동 추가
EXCLUDE_CAT  = ["급여 / 부수입"]
MERGE_CAT    = {"의료": "의료 및 기타", "기타": "의료 및 기타"}
CATEGORIES   = ['식비 / 카페', '주거 / 통신', '쇼핑 / 패션', '의료 및 기타', '교통 / 차량', '문화 / 여가']
HORIZON = 6                                 # 마지막 6개월 = 검증(test) 구간
NAME_OVERRIDE = {}                          # 이름 자동 인식이 틀릴 때만: {"파일이름.xlsx": "홍길동"}

def prep(FILE):
    """엑셀 한 개 → 사용자 이름·카테고리별 월 지출 (거래 내역/월별 집계 시트 자동 인식)"""
    USER_NAME = NAME_OVERRIDE.get(FILE, "auto")
    START_MONTH = END_MONTH = TEST_START = "auto"

    xls = pd.ExcelFile(FILE)
    tx_sheet  = next((s for s in xls.sheet_names if "거래" in s), None)
    agg_sheet = next((s for s in xls.sheet_names if "집계" in s), None)

    # 이름 자동 인식: 집계 시트 제목(예: '홍길동 월별 소비 집계')의 첫 단어가 한글 이름이면 사용
    if USER_NAME == "auto":
        USER_NAME = "사용자"
        if agg_sheet:
            title = str(pd.read_excel(FILE, sheet_name=agg_sheet, header=None, nrows=1).iloc[0, 0])
            mt = re.match(r"^\s*([가-힣]{2,4})\s", title)
            if mt: USER_NAME = mt.group(1)
        if USER_NAME == "사용자" and tx_sheet:
            # 거래 내역에서 추정: 이체·송금으로 '보내기'와 '받기'가 모두 가장 많은 적요 = 본인 계좌
            _r = pd.read_excel(FILE, sheet_name=tx_sheet, header=2)
            _r.columns = ["거래일시", "구분", "적요", "출금액", "입금액", "잔액", "거래점", "카테고리"]
            _t = _r[_r["구분"].astype(str).str.contains("이체|송금") & _r["적요"].astype(str).str.fullmatch(r"[가-힣]{2,4}")]
            _c = _t.groupby("적요").agg(out=("출금액", lambda v: (v > 0).sum()), inn=("입금액", lambda v: (v > 0).sum()))
            _c = _c[(_c.out >= 5) & (_c.inn >= 5)]
            if len(_c):
                USER_NAME = (_c.out + _c.inn).idxmax()
                print(f"ℹ 거래 내역에서 본인 이름을 '{USER_NAME}'(으)로 추정 — 틀리면 NAME_OVERRIDE에 직접 입력")
        if USER_NAME == "사용자":
            print("⚠ 이름을 찾지 못했습니다. NAME_OVERRIDE에 직접 입력하세요 (본인 계좌 이체 제외에 필요).")
    print("사용자:", USER_NAME)

    if tx_sheet:   # ── A. 거래 내역 시트: 거래 단위로 정밀 집계 (본인 이체 등 제외 가능) ──
        raw = pd.read_excel(FILE, sheet_name=tx_sheet, header=2)
        raw.columns = ["거래일시", "구분", "적요", "출금액", "입금액", "잔액", "거래점", "카테고리"]
        raw["month"] = pd.to_datetime(raw["거래일시"]).dt.to_period("M")
        excl = set(EXCLUDE_MEMO) | {USER_NAME}
        tx = raw[(raw["출금액"] > 0) & (~raw["카테고리"].isin(EXCLUDE_CAT)) & (~raw["적요"].isin(excl))].copy()
        tx["카테고리"] = tx["카테고리"].replace(MERGE_CAT)
        print(f"[거래 내역 시트] 전체 {len(raw):,}건 중 소비 거래 {len(tx):,}건 사용 "
              f"(제외된 출금 {raw.loc[raw['출금액'] > 0, '출금액'].sum() - tx['출금액'].sum():,.0f}원: 본인 이체·{', '.join(EXCLUDE_MEMO)})")
        wide = tx.pivot_table(index="month", columns="카테고리", values="출금액", aggfunc="sum")
        last_day = pd.to_datetime(raw["거래일시"]).max()
    else:          # ── B. 월별 집계 시트만 있음 ──
        agg = pd.read_excel(FILE, sheet_name=agg_sheet, header=3)
        agg = agg[agg.iloc[:, 0].astype(str).str.match(r"^\d{4}-\d{2}$")]
        agg.index = pd.PeriodIndex(agg.iloc[:, 0].astype(str), freq="M")
        agg = agg.iloc[:, 1:].drop(columns=[c for c in agg.columns if "총" in str(c)], errors="ignore")
        agg = agg.drop(columns=[c for c in EXCLUDE_CAT if c in agg.columns]).apply(pd.to_numeric, errors="coerce")
        wide = agg.T.groupby(lambda c: MERGE_CAT.get(c, c)).sum().T
        last_day = None
        print(f"[월별 집계 시트] {len(agg)}개월 · ⚠ 거래 내역이 없어 본인 계좌 이체 등은 제외할 수 없습니다 "
              f"(기타에 섞여 있으면 '의료 및 기타'가 부풀 수 있음)")

    unknown = sorted(set(wide.columns) - set(CATEGORIES))
    if unknown:
        print("⚠ CATEGORIES에 없는 카테고리(합계에서 빠짐):", unknown)
    full = pd.period_range(wide.index.min(), wide.index.max(), freq="M")
    wide = wide.reindex(index=full, columns=CATEGORIES).fillna(0)
    total = wide.sum(axis=1)

    # 마지막 달 자동: 일부만 있는 달 제외
    if END_MONTH == "auto":
        end = full[-1]
        ref = total.iloc[-13:-1].median()
        partial_tx = last_day is not None and last_day.day < 25
        if partial_tx or total.iloc[-1] < 0.3 * ref:
            end = full[-2]; print(f"ℹ {full[-1]}은 일부만 있어 제외")
        END_MONTH = str(end)
    # 시작 달 자동: 지출이 평소의 10% 미만인 달이 앞쪽에 이어지면 그 뒤부터
    if START_MONTH == "auto":
        t = total[:END_MONTH]; low = t < 0.1 * t.median()
        START_MONTH = str(t.index[0])
        if low.any():
            # 마지막 '거의 0원 구간'(2개월 이상 연속)이 끝난 다음 달
            runs, cur = [], []
            for p in t.index:
                if low[p]: cur.append(p)
                else:
                    if len(cur) >= 2: runs.append(cur)
                    cur = []
            if runs and runs[-1][-1] < t.index[-1] - 6:
                START_MONTH = str(runs[-1][-1] + 1)
                print(f"ℹ {runs[-1][0]}~{runs[-1][-1]}은 지출이 거의 0원이라 제외")
    if TEST_START == "auto":
        TEST_START = str(pd.Period(END_MONTH, "M") - HORIZON + 1)

    months = pd.period_range(START_MONTH, END_MONTH, freq="M")
    monthly = wide.loc[months]
    CATS = CATEGORIES
    series = {c: monthly[c].astype("float32") for c in CATS}
    print(f"사용 기간: {START_MONTH} ~ {END_MONTH} ({len(months)}개월) · 검증: {TEST_START}부터 {HORIZON}개월 · "
          f"예측: {pd.Period(END_MONTH, 'M') + 1}부터 {HORIZON}개월")
    for c in CATS:
        if monthly[c].sum() == 0:
            print(f"ℹ '{c}' 는 거래가 없어 0원으로 예측합니다")

    return dict(user=USER_NAME, monthly=monthly, series=series, end=END_MONTH, test_start=TEST_START)


def to_long(d, uid):
    """prep() 결과 → long 형식 (Baseline·FM 레포 공통 형식)"""
    test0 = pd.Period(d["test_start"], "M")
    rows = [dict(dataset="team", unique_id=f"team_{uid}_{c}", entity_id=uid, category=c, freq="M", currency="KRW",
                 ds=str(m) + "-01", y=int(round(float(v))), split="test" if m >= test0 else "train")
            for c in CATEGORIES for m, v in d["monthly"][c].items()]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="팀원 지출 엑셀 → 월간 카테고리 지출 long CSV")
    ap.add_argument("files", nargs="+", help="원본 엑셀 파일들")
    ap.add_argument("--ids", default="", help="이름=ID 목록 (예: 홍길동=U1,김철수=U2)")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    ids = dict(x.split("=") for x in args.ids.split(",") if x)
    parts = []
    for k, f in enumerate(args.files, 1):
        print(f"\n── {f}")
        d = prep(f)
        uid = ids.get(d["user"], f"U{k}")
        parts.append(to_long(d, uid))
    df = pd.concat(parts, ignore_index=True).sort_values(["entity_id", "category", "ds"], key=lambda s: s.map(
        {c: i for i, c in enumerate(CATEGORIES)}) if s.name == "category" else s)
    out = f"{args.out.rstrip('/')}/team_monthly_long.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n저장: {out} ({len(df):,}행, 사용자 {df.entity_id.nunique()}명)")
