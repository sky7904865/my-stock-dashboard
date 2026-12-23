import os
import json
import zipfile
import io
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import yfinance as yf
from dotenv import load_dotenv

# .env 파일에서 API 키 불러오기
load_dotenv()
OPENDART_API_KEY = os.getenv("OPENDART_API_KEY", "").strip()

WATCHLIST_FILE = "watchlist.json"
DEFAULT_WATCHLIST = {
    "삼성전자 (005930)": "005930",
    "삼성전자우 (005935)": "005935",
    "대한광통신 (010170)": "010170",
}

st.set_page_config(page_title="주식 모니터링 대시보드", layout="wide")
st.title("개인용 주식 & 공시 하이브리드 대시보드")
st.caption("주가: Yahoo Finance (yfinance) 일봉 | 전 종목 스캔: 네이버 금융 | 공시: OpenDART 실시간 연동")

# --- 관심종목 파일 저장/불러오기 ---
def load_watchlist() -> dict:
    if os.path.exists(WATCHLIST_FILE):
        try:
            with open(WATCHLIST_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict) and data:
                    return data
        except Exception:
            pass
    return DEFAULT_WATCHLIST.copy()

def save_watchlist(wl: dict):
    with open(WATCHLIST_FILE, "w", encoding="utf-8") as f:
        json.dump(wl, f, ensure_ascii=False, indent=2)

# --- OpenDART 기업 정보 (종목코드 + 종목명 매핑) ---
@st.cache_data(ttl=86400)
def load_corp_info(api_key: str) -> tuple[dict, dict]:
    code_to_corp = {}
    name_to_code = {
        "삼성전자": "005930",
        "삼성전자우": "005935",
        "대한광통신": "010170",
        "현대차우": "005385",
        "현대차2우B": "005387",
        "LG전자우": "066575",
        "SK하이닉스": "000660",
    }
    if not api_key:
        return code_to_corp, name_to_code

    url = "https://opendart.fss.or.kr/api/corpCode.xml"
    try:
        res = requests.get(url, params={"crtfc_key": api_key}, timeout=30)
        res.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
            xml_data = zf.read(zf.namelist()[0])
        root = ET.fromstring(xml_data)
        for item in root.findall("list"):
            stock_code = (item.findtext("stock_code") or "").strip()
            corp_code = (item.findtext("corp_code") or "").strip()
            corp_name = (item.findtext("corp_name") or "").strip()
            if stock_code and corp_code:
                code_to_corp[stock_code] = corp_code
                if corp_name:
                    name_to_code[corp_name] = stock_code
    except Exception:
        # 해외 서버(Streamlit Cloud)에서 OpenDART 접속 지연 시 앱이 멈추지 않도록 방지
        pass
    return code_to_corp, name_to_code
def resolve_stock_query(query: str, name_to_code: dict) -> tuple[str, str]:
    q = query.strip()
    if not q:
        return "", ""
    if q.isdigit() and len(q) == 6:
        rev_name = next((n for n, c in name_to_code.items() if c == q), "")
        label = f"{rev_name} ({q})" if rev_name else f"종목코드 {q}"
        return q, label
    if q in name_to_code:
        code = name_to_code[q]
        return code, f"{q} ({code})"
    matches = [(n, c) for n, c in name_to_code.items() if q.lower() in n.lower()]
    if matches:
        matches.sort(key=lambda x: len(x[0]))
        best_name, best_code = matches[0]
        return best_code, f"{best_name} ({best_code})"
    return "", ""

@st.cache_data(ttl=300)
def fetch_disclosures(api_key: str, corp_code: str, days: int = 90, page_count: int = 15) -> pd.DataFrame:
    bgn_de = (datetime.today() - timedelta(days=days)).strftime("%Y%m%d")
    end_de = datetime.today().strftime("%Y%m%d")
    url = "https://opendart.fss.or.kr/api/list.json"
    params = {
        "crtfc_key": api_key,
        "corp_code": corp_code,
        "bgn_de": bgn_de,
        "end_de": end_de,
        "page_count": page_count,
    }
    res = requests.get(url, params=params, timeout=10)
    data = res.json()
    if data.get("status") != "000":
        return pd.DataFrame({"안내": [f"공시 조회 결과: {data.get('message', '알 수 없음')}"]})
    rows = []
    for item in data.get("list", []):
        rcept_no = item.get("rcept_no", "")
        rows.append({
            "접수일자": f"{item.get('rcept_dt','')[:4]}-{item.get('rcept_dt','')[4:6]}-{item.get('rcept_dt','')[6:]}",
            "보고서명": item.get("report_nm", ""),
            "제출인": item.get("flr_nm", ""),
            "원문링크": f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={rcept_no}",
        })
    return pd.DataFrame(rows)

# --- 보조지표 계산 (이동평균선, RSI 14, MACD) ---
@st.cache_data(ttl=300)
def fetch_stock_history(code: str, period: str = "6mo") -> tuple[pd.DataFrame, str]:
    for suffix in [".KS", ".KQ"]:
        ticker = f"{code}{suffix}"
        try:
            df = yf.Ticker(ticker).history(period=period)
        except Exception:
            continue
        if df is not None and not df.empty:
            df = df.dropna(subset=["Close"]).reset_index()

            # 이동평균선
            df["MA5"] = df["Close"].rolling(window=5).mean()
            df["MA20"] = df["Close"].rolling(window=20).mean()
            df["MA60"] = df["Close"].rolling(window=60).mean()

            # RSI (14일)
            delta = df["Close"].diff()
            gain = delta.clip(lower=0)
            loss = -delta.clip(upper=0)
            avg_gain = gain.ewm(com=13, min_periods=14).mean()
            avg_loss = loss.ewm(com=13, min_periods=14).mean()
            rs = avg_gain / avg_loss.replace(0, float("nan"))
            df["RSI"] = 100 - (100 / (1 + rs))

            # MACD (12, 26, 9)
            ema12 = df["Close"].ewm(span=12, adjust=False).mean()
            ema26 = df["Close"].ewm(span=26, adjust=False).mean()
            df["MACD"] = ema12 - ema26
            df["MACD_SIGNAL"] = df["MACD"].ewm(span=9, adjust=False).mean()
            df["MACD_HIST"] = df["MACD"] - df["MACD_SIGNAL"]

            return df, ticker
    return pd.DataFrame(), ""

# --- 지지선 / 저항선 자동 계산 함수 ---
def find_support_resistance(df: pd.DataFrame, window: int = 5) -> tuple[float | None, float | None]:
    if df is None or len(df) < window * 2 + 1:
        return None, None
    highs = df["High"].values
    lows = df["Low"].values

    pivot_highs = []
    pivot_lows = []
    for i in range(window, len(df) - window):
        if highs[i] == max(highs[i - window : i + window + 1]):
            pivot_highs.append(float(highs[i]))
        if lows[i] == min(lows[i - window : i + window + 1]):
            pivot_lows.append(float(lows[i]))

    resistance = pivot_highs[-1] if pivot_highs else float(df["High"].max())
    support = pivot_lows[-1] if pivot_lows else float(df["Low"].min())
    return support, resistance

# --- 통합 차트 그리기 ---
def render_full_chart(
    df: pd.DataFrame,
    title: str,
    show_sr: bool = True,
    height: int = 860,
):
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.045,
        row_heights=[0.46, 0.16, 0.19, 0.19],
        subplot_titles=(title, "거래량", "RSI (14) — 70 과매수 / 30 과매도", "MACD (12, 26, 9)"),
    )

    fig.add_trace(
        go.Candlestick(
            x=df["Date"], open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
            name="일봉", increasing_line_color="#ef4444", decreasing_line_color="#3b82f6",
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=df["Date"], y=df["MA5"], mode="lines", name="MA5", line=dict(color="#10b981", width=1.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["Date"], y=df["MA20"], mode="lines", name="MA20", line=dict(color="#f59e0b", width=1.3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["Date"], y=df["MA60"], mode="lines", name="MA60", line=dict(color="#8b5cf6", width=1.3)), row=1, col=1)

    if show_sr:
        support, resistance = find_support_resistance(df)
        if support is not None:
            fig.add_hline(
                y=support, line_dash="dash", line_color="#22c55e", line_width=1.3,
                annotation_text=f"지지선 {support:,.0f}원", annotation_position="bottom right",
                annotation_font_color="#22c55e", row=1, col=1,
            )
        if resistance is not None:
            fig.add_hline(
                y=resistance, line_dash="dash", line_color="#f97316", line_width=1.3,
                annotation_text=f"저항선 {resistance:,.0f}원", annotation_position="top right",
                annotation_font_color="#f97316", row=1, col=1,
            )

    vol_colors = ["#ef4444" if c >= o else "#3b82f6" for o, c in zip(df["Open"], df["Close"])]
    fig.add_trace(go.Bar(x=df["Date"], y=df["Volume"], name="거래량", marker_color=vol_colors, opacity=0.75), row=2, col=1)

    fig.add_trace(go.Scatter(x=df["Date"], y=df["RSI"], mode="lines", name="RSI(14)", line=dict(color="#38bdf8", width=1.6)), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="#ef4444", line_width=1, row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#22c55e", line_width=1, row=3, col=1)
    fig.update_yaxes(range=[0, 100], row=3, col=1)

    hist_colors = ["#ef4444" if v >= 0 else "#3b82f6" for v in df["MACD_HIST"].fillna(0)]
    fig.add_trace(go.Bar(x=df["Date"], y=df["MACD_HIST"], name="MACD 히스토그램", marker_color=hist_colors, opacity=0.65), row=4, col=1)
    fig.add_trace(go.Scatter(x=df["Date"], y=df["MACD"], mode="lines", name="MACD", line=dict(color="#f59e0b", width=1.4)), row=4, col=1)
    fig.add_trace(go.Scatter(x=df["Date"], y=df["MACD_SIGNAL"], mode="lines", name="시그널", line=dict(color="#a855f7", width=1.4)), row=4, col=1)
    fig.add_hline(y=0, line_color="rgba(148, 163, 184, 0.5)", line_width=1, row=4, col=1)

    fig.update_layout(
        xaxis_rangeslider_visible=False,
        height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    fig.update_yaxes(title_text="주가(원)", row=1, col=1)
    fig.update_yaxes(title_text="거래량", row=2, col=1)
    fig.update_yaxes(title_text="RSI", row=3, col=1)
    fig.update_yaxes(title_text="MACD", row=4, col=1)
    return fig

def render_disclosure_table(target_code: str, code_to_corp: dict, page_count: int = 15):
    naver_news_url = f"https://finance.naver.com/item/news.naver?code={target_code}"
    dart_search_url = "https://dart.fss.or.kr/dsab007/main.do"

    if not OPENDART_API_KEY:
        st.warning("OpenDART API 키가 설정되지 않았습니다.")
        c1, c2 = st.columns(2)
        c1.link_button("네이버 금융(Npay 증권) 바로가기", naver_news_url, width="stretch")
        c2.link_button("DART 전자공시시스템 열기", dart_search_url, width="stretch")
        return

    lookup_code = "005930" if target_code == "005935" else target_code
    corp_code = code_to_corp.get(lookup_code)

    if not corp_code:
        st.info("해외 서버(Streamlit Cloud) 환경에서 OpenDART 기업 목록 접속이 지연되어 실시간 표를 불러오지 못했습니다. 아래 버튼으로 바로 확인하실 수 있습니다.")
        c1, c2 = st.columns(2)
        c1.link_button("네이버 금융(Npay 증권) 바로가기", naver_news_url, width="stretch")
        c2.link_button("DART 전자공시시스템 열기", dart_search_url, width="stretch")
        return

    try:
        disc_df = fetch_disclosures(OPENDART_API_KEY, corp_code, page_count=page_count)
        st.dataframe(
            disc_df,
            width="stretch",
            hide_index=True,
            column_config={
                "원문링크": st.column_config.LinkColumn("원문링크", display_text="공시 보기")
            } if "원문링크" in disc_df.columns else None,
        )
    except Exception:
        st.info("OpenDART 공시 조회가 지연되었습니다. 아래 버튼으로 바로 확인하실 수 있습니다.")
        c1, c2 = st.columns(2)
        c1.link_button("네이버 금융(Npay 증권) 바로가기", naver_news_url, width="stretch")
        c2.link_button("DART 전자공시시스템 열기", dart_search_url, width="stretch")

# --- 네이버 금융 JSON API 기반 후보 종목 수집 ---
def get_krx_candidates(market: str, mode: str, min_value_eok: float, min_change_pct: float, top_n: int) -> tuple[str, pd.DataFrame]:
    headers = {"User-Agent": "Mozilla/5.0"}
    markets = ["KOSPI", "KOSDAQ"] if market == "전체(KOSPI+KOSDAQ)" else [market]

    endpoint = "up" if mode == "일반 상승 조건 (돌파·골든크로스·RSI·MACD)" else "marketValue"

    rows = []
    for m_name in markets:
        url = f"https://m.stock.naver.com/api/stocks/{endpoint}/{m_name}?page=1&pageSize=100"
        try:
            res = requests.get(url, headers=headers, timeout=10)
            if res.status_code != 200:
                continue
            data = res.json()
            for item in data.get("stocks", []):
                code = str(item.get("itemCode", "")).strip()
                name = str(item.get("stockName", "")).strip()
                if not code or not name:
                    continue

                def to_float(val):
                    if val is None:
                        return 0.0
                    s = str(val).replace(",", "").replace("%", "").replace("+", "").strip()
                    try:
                        return float(s)
                    except Exception:
                        return 0.0

                close_p = to_float(item.get("closePrice"))
                chg_pct = to_float(item.get("fluctuationsRatio"))
                val_raw = item.get("accumulatedTradingValue") or 0
                val_eok = to_float(val_raw) / 100.0 if isinstance(val_raw, (int, float)) or str(val_raw).replace(",", "").isdigit() else 0.0

                rows.append({
                    "시장": m_name,
                    "종목코드": code,
                    "종목명": name,
                    "종가": close_p,
                    "등락률": chg_pct,
                    "거래대금_억": val_eok,
                })
        except Exception:
            continue

    if not rows:
        return "", pd.DataFrame()

    merged = pd.DataFrame(rows).drop_duplicates(subset=["종목코드"])

    if mode != "일반 상승 조건 (돌파·골든크로스·RSI·MACD)":
        filtered = merged.head(top_n).copy()
    else:
        if merged["거래대금_억"].max() > 0:
            filtered = merged[
                (merged["거래대금_억"] >= min_value_eok) &
                (merged["등락률"] >= min_change_pct)
            ].copy()
            filtered = filtered.sort_values(by="거래대금_억", ascending=False).head(top_n)
        else:
            filtered = merged[merged["등락률"] >= min_change_pct].copy()
            filtered = filtered.sort_values(by="등락률", ascending=False).head(top_n)

    used_date = datetime.today().strftime("%Y-%m-%d (네이버 금융 기준)")
    return used_date, filtered

# --- 2차 정밀 분석 (상승 조건 시그널) ---
def analyze_signals(df: pd.DataFrame, vol_mult: float = 1.5) -> tuple[list[str], float, float]:
    signals = []
    if df is None or len(df) < 25:
        return signals, float("nan"), float("nan")

    curr_close = float(df["Close"].iloc[-1])
    curr_vol = float(df["Volume"].iloc[-1])
    avg_vol20 = float(df["Volume"].iloc[-21:-1].mean()) if len(df) >= 21 else float(df["Volume"].mean())
    vol_ratio = (curr_vol / avg_vol20) if avg_vol20 > 0 else 0.0

    if vol_ratio >= vol_mult:
        signals.append(f"거래량 급증({vol_ratio:.1f}배)")

    recent_high20 = float(df["High"].iloc[-21:-1].max())
    if curr_close >= recent_high20:
        signals.append("20일 저항선 돌파")

    if pd.notna(df["MA5"].iloc[-1]) and pd.notna(df["MA20"].iloc[-1]):
        if df["MA5"].iloc[-2] <= df["MA20"].iloc[-2] and df["MA5"].iloc[-1] > df["MA20"].iloc[-1]:
            signals.append("골든크로스(5/20)")
        elif pd.notna(df["MA60"].iloc[-1]) and df["MA5"].iloc[-1] > df["MA20"].iloc[-1] > df["MA60"].iloc[-1]:
            signals.append("이평선 정배열")

    curr_rsi = float(df["RSI"].iloc[-1]) if pd.notna(df["RSI"].iloc[-1]) else float("nan")
    prev_rsi = float(df["RSI"].iloc[-2]) if pd.notna(df["RSI"].iloc[-2]) else float("nan")
    if pd.notna(curr_rsi) and pd.notna(prev_rsi) and prev_rsi <= 35 and curr_rsi > prev_rsi:
        signals.append("RSI 과매도 반등")

    if pd.notna(df["MACD"].iloc[-1]) and pd.notna(df["MACD_SIGNAL"].iloc[-1]):
        if df["MACD"].iloc[-2] <= df["MACD_SIGNAL"].iloc[-2] and df["MACD"].iloc[-1] > df["MACD_SIGNAL"].iloc[-1]:
            signals.append("MACD 상향돌파")

    return signals, vol_ratio, curr_rsi

# --- 2차 정밀 분석 (거래량 증가 + 횡보/매집 패턴) ---
def analyze_sideways_accumulation(
    df: pd.DataFrame,
    lookback_days: int = 5,
    vol_mult: float = 1.3,
    max_range_pct: float = 7.0,
) -> tuple[bool, float, float, float, float]:
    if df is None or len(df) < lookback_days + 21:
        return False, float("nan"), float("nan"), float("nan"), float("nan")

    recent = df.iloc[-lookback_days:]
    prev_20 = df.iloc[-(lookback_days + 20):-lookback_days]

    recent_vol = float(recent["Volume"].mean())
    base_vol = float(prev_20["Volume"].mean())
    vol_ratio = (recent_vol / base_vol) if base_vol > 0 else 0.0

    high_p = float(recent["High"].max())
    low_p = float(recent["Low"].min())
    range_pct = ((high_p - low_p) / low_p * 100.0) if low_p > 0 else 999.0

    start_close = float(recent["Close"].iloc[0])
    end_close = float(recent["Close"].iloc[-1])
    period_chg_pct = ((end_close - start_close) / start_close * 100.0) if start_close > 0 else 0.0

    curr_rsi = float(df["RSI"].iloc[-1]) if pd.notna(df["RSI"].iloc[-1]) else float("nan")

    is_match = (vol_ratio >= vol_mult) and (range_pct <= max_range_pct)
    return is_match, vol_ratio, range_pct, period_chg_pct, curr_rsi

# --- 2차 정밀 분석 (상승 패턴 + 캔들 매수세 + RSI 상승 다이버전스) ---
def analyze_chart_patterns(df: pd.DataFrame, vol_mult: float = 1.3) -> tuple[list[str], float, float]:
    patterns = []
    if df is None or len(df) < 62:
        return patterns, float("nan"), float("nan")

    curr_open = float(df["Open"].iloc[-1])
    curr_high = float(df["High"].iloc[-1])
    curr_low = float(df["Low"].iloc[-1])
    curr_close = float(df["Close"].iloc[-1])
    prev_open = float(df["Open"].iloc[-2])
    prev_close = float(df["Close"].iloc[-2])

    curr_vol = float(df["Volume"].iloc[-1])
    avg_vol20 = float(df["Volume"].iloc[-21:-1].mean()) if len(df) >= 21 else float(df["Volume"].mean())
    vol_ratio = (curr_vol / avg_vol20) if avg_vol20 > 0 else 0.0
    curr_rsi = float(df["RSI"].iloc[-1]) if pd.notna(df["RSI"].iloc[-1]) else float("nan")
    prev_rsi = float(df["RSI"].iloc[-2]) if pd.notna(df["RSI"].iloc[-2]) else float("nan")

    # 1) 박스권 돌파
    box = df.iloc[-16:-1]
    box_high = float(box["High"].max())
    box_low = float(box["Low"].min())
    box_range_pct = ((box_high - box_low) / box_low * 100.0) if box_low > 0 else 999.0
    if box_range_pct <= 12.0 and curr_close > box_high and vol_ratio >= vol_mult:
        patterns.append("박스권 돌파")

    # 2) 쌍바닥(W자) 후보
    w_df = df.iloc[-40:]
    low1 = float(w_df.iloc[:20]["Low"].min())
    low2 = float(w_df.iloc[20:]["Low"].min())
    mid_high = float(w_df.iloc[10:30]["High"].max())
    low_diff_pct = (abs(low1 - low2) / min(low1, low2) * 100.0) if min(low1, low2) > 0 else 999.0
    if (
        low_diff_pct <= 5.0
        and mid_high > max(low1, low2) * 1.04
        and curr_close > curr_open
        and curr_close >= low2 * 1.02
        and pd.notna(curr_rsi) and pd.notna(prev_rsi) and curr_rsi > prev_rsi
    ):
        patterns.append("쌍바닥(W자) 후보")

    # 3) 20일선 눌림목 반등
    ma20 = df["MA20"].iloc[-1]
    ma60 = df["MA60"].iloc[-1]
    if pd.notna(ma20) and pd.notna(ma60) and float(ma20) > float(ma60):
        near_ma20 = abs(curr_low - float(ma20)) / float(ma20) * 100.0 <= 3.0 or abs(curr_close - float(ma20)) / float(ma20) * 100.0 <= 3.0
        if near_ma20 and curr_close >= float(ma20) * 0.99 and curr_close > curr_open:
            patterns.append("20일선 눌림목 반등")

    # 4) 아래꼬리 반등 캔들 (망치형)
    candle_range = curr_high - curr_low
    body = abs(curr_close - curr_open)
    lower_wick = min(curr_open, curr_close) - curr_low
    if candle_range > 0 and lower_wick >= max(body * 2.0, candle_range * 0.45) and (curr_close - curr_low) / candle_range >= 0.6:
        patterns.append("아래꼬리 반등")

    # 5) 상승 장악형 캔들
    if (
        prev_close < prev_open
        and curr_close > curr_open
        and curr_open <= prev_close
        and curr_close >= prev_open
        and body > abs(prev_close - prev_open)
    ):
        patterns.append("상승 장악형")

    # 6) RSI 상승 다이버전스 (최근 30일 기준: 주가 저점 하락 + RSI 저점 상승)
    div_df = df.iloc[-30:].dropna(subset=["RSI"])
    if len(div_df) >= 20:
        mid = len(div_df) // 2
        first_half = div_df.iloc[:mid]
        second_half = div_df.iloc[mid:]
        p_low1, p_low2 = float(first_half["Low"].min()), float(second_half["Low"].min())
        r_low1, r_low2 = float(first_half["RSI"].min()), float(second_half["RSI"].min())
        if p_low2 < p_low1 and r_low2 > r_low1 and pd.notna(curr_rsi) and curr_rsi <= 55:
            patterns.append("RSI 상승 다이버전스")

    return patterns, vol_ratio, curr_rsi

# --- 데이터 및 관심종목 로드 ---
code_to_corp, name_to_code = load_corp_info(OPENDART_API_KEY)
watchlist = load_watchlist()

# --- 사이드바 ---
st.sidebar.header("설정")
selected = st.sidebar.radio("관심 종목 리스트", list(watchlist.keys()))

period_label = st.sidebar.selectbox("차트 기간", ["1개월", "3개월", "6개월", "1년"], index=2)
period_map = {"1개월": "1mo", "3개월": "3mo", "6개월": "6mo", "1년": "1y"}
selected_period = period_map[period_label]

show_sr = st.sidebar.checkbox("지지선 / 저항선 표시", value=True)

st.sidebar.divider()
st.sidebar.subheader("종목 이름 / 코드 검색")
search_input = st.sidebar.text_input("종목명 또는 6자리 코드 입력", placeholder="예: SK하이닉스, 카카오, 000660")

if search_input.strip():
    found_code, found_label = resolve_stock_query(search_input, name_to_code)
    if found_code:
        target_code = found_code
        target_label = found_label
        st.sidebar.success(f"검색됨: {found_label}")
    else:
        target_code = ""
        target_label = search_input.strip()
        st.sidebar.warning(f"'{search_input}'에 해당하는 종목을 찾지 못했습니다.")
else:
    target_code = watchlist[selected]
    target_label = selected

# --- 관심종목 고정 리스트 편집 ---
st.sidebar.divider()
with st.sidebar.expander("관심종목 리스트 편집 (추가/삭제)"):
    new_query = st.text_input("추가할 종목명 또는 코드", placeholder="예: 네이버 또는 035420", key="add_wl_input")
    if st.button("관심종목에 추가", width="stretch"):
        add_code, add_label = resolve_stock_query(new_query, name_to_code)
        if add_code:
            watchlist[add_label] = add_code
            save_watchlist(watchlist)
            st.success(f"추가됨: {add_label}")
            st.rerun()
        else:
            st.error("종목명을 찾지 못했습니다. 정확한 이름이나 6자리 코드를 입력해 주세요.")

    if len(watchlist) > 1:
        del_target = st.selectbox("삭제할 종목 선택", list(watchlist.keys()), key="del_wl_select")
        if st.button("선택 종목 삭제", width="stretch"):
            del watchlist[del_target]
            save_watchlist(watchlist)
            st.warning(f"삭제됨: {del_target}")
            st.rerun()
    else:
        st.caption("최소 1개 종목은 유지되어야 합니다.")

# --- 상단 탭 구성 ---
tab1, tab2, tab3 = st.tabs([
    "종목 상세 분석 (이평선·RSI·MACD)",
    "코어 vs 위성 한눈에 비교",
    "전 종목 상승/매집 스캐너",
])

with tab1:
    if not target_code:
        st.info("왼쪽 검색창에 정확한 종목명이나 6자리 코드를 입력해 주세요.")
    else:
        with st.spinner("실제 주가 데이터를 불러오는 중..."):
            df, used_ticker = fetch_stock_history(target_code, period=selected_period)

        if df.empty or len(df) < 2:
            st.error(f"`{target_label}`의 주가 데이터를 찾지 못했습니다.")
        else:
            curr = float(df["Close"].iloc[-1])
            prev = float(df["Close"].iloc[-2])
            diff = curr - prev
            pct = (diff / prev) * 100
            curr_rsi = df["RSI"].dropna().iloc[-1] if not df["RSI"].dropna().empty else None

            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("최근 종가/현재가", f"{curr:,.0f}원", f"{diff:+,.0f}원 ({pct:+.2f}%)")
            col2.metric(f"{period_label} 최고가", f"{float(df['High'].max()):,.0f}원")
            col3.metric(f"{period_label} 최저가", f"{float(df['Low'].min()):,.0f}원")
            col4.metric("현재 RSI (14)", f"{curr_rsi:.1f}" if curr_rsi is not None else "-")
            col5.metric("OpenDART 연동", "연결됨" if OPENDART_API_KEY else "키 없음")

            fig = render_full_chart(
                df,
                title=f"{target_label} ({used_ticker}) — {period_label} 일봉",
                show_sr=show_sr,
                height=860,
            )
            st.plotly_chart(fig, width="stretch")

        st.subheader(f"{target_label} 최근 90일 실제 공시 (OpenDART)")
        render_disclosure_table(target_code, code_to_corp, page_count=15)

with tab2:
    st.subheader("코어(삼성전자) vs 위성(대한광통신) 동시 비교")
    left_col, right_col = st.columns(2)
    compare_targets = [
        (left_col, "코어: 삼성전자 (005930)", "005930"),
        (right_col, "위성: 대한광통신 (010170)", "010170"),
    ]
    for col, label, code in compare_targets:
        with col:
            st.markdown(f"### {label}")
            cdf, c_ticker = fetch_stock_history(code, period=selected_period)
            if cdf.empty or len(cdf) < 2:
                st.error(f"{label} 주가 데이터를 불러오지 못했습니다.")
            else:
                c_curr = float(cdf["Close"].iloc[-1])
                c_prev = float(cdf["Close"].iloc[-2])
                c_diff = c_curr - c_prev
                c_pct = (c_diff / c_prev) * 100
                c_rsi = cdf["RSI"].dropna().iloc[-1] if not cdf["RSI"].dropna().empty else None

                m1, m2, m3 = st.columns(3)
                m1.metric("최근 종가", f"{c_curr:,.0f}원", f"{c_diff:+,.0f}원 ({c_pct:+.2f}%)")
                m2.metric(f"{period_label} 고가 / 저가", f"{float(cdf['High'].max()):,.0f} / {float(cdf['Low'].min()):,.0f}")
                m3.metric("RSI (14)", f"{c_rsi:.1f}" if c_rsi is not None else "-")

                c_fig = render_full_chart(
                    cdf,
                    title=f"{label} ({c_ticker})",
                    show_sr=show_sr,
                    height=740,
                )
                st.plotly_chart(c_fig, width="stretch")

            st.markdown("#### 최근 공시 (최대 5건)")
            render_disclosure_table(code, code_to_corp, page_count=5)

with tab3:
    st.subheader("코스피·코스닥 전 종목 상승 / 매집 / 차트 패턴 스캐너")
    scan_mode = st.radio(
        "스캔 모드 선택",
        [
            "상승 패턴 (돌파·쌍바닥·눌림목·캔들·RSI다이버전스)",
            "거래량 증가 + 횡보(매집)",
            "일반 상승 조건 (돌파·골든크로스·RSI·MACD)",
        ],
        horizontal=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    scan_market = c1.selectbox("시장 선택", ["전체(KOSPI+KOSDAQ)", "KOSPI", "KOSDAQ"], index=0)
    top_n = c4.slider("정밀 분석할 상위 종목 수", min_value=10, max_value=50, value=30, step=5)

    if scan_mode == "상승 패턴 (돌파·쌍바닥·눌림목·캔들·RSI다이버전스)":
        vol_mult = c2.slider("박스권 돌파 거래량 배수", min_value=1.0, max_value=4.0, value=1.3, step=0.1)
        c3.caption("박스권 돌파 / 쌍바닥 / 20일선 눌림목 / 아래꼬리 반등 / 상승 장악형 / RSI 상승 다이버전스")
        min_value_eok, min_change_pct = 0.0, -30.0
    elif scan_mode == "거래량 증가 + 횡보(매집)":
        lookback_days = c2.slider("최근 횡보 기간 (영업일)", min_value=3, max_value=10, value=5, step=1)
        max_range_pct = c3.slider("최대 주가 변동폭 (% 이내)", min_value=3.0, max_value=15.0, value=8.0, step=0.5)
        vol_mult = st.slider("거래량 증가 배수 (직전 20일 평균 대비)", min_value=1.1, max_value=5.0, value=1.3, step=0.1)
        min_value_eok, min_change_pct = 0.0, -30.0
    else:
        min_value_eok = c2.number_input("최소 거래대금 (억 원)", min_value=10.0, max_value=5000.0, value=100.0, step=10.0)
        min_change_pct = c3.number_input("최소 당일 등락률 (%)", min_value=-30.0, max_value=30.0, value=2.0, step=0.5)
        vol_mult = st.slider("거래량 급증 기준 (20일 평균 대비 배수)", min_value=1.1, max_value=5.0, value=1.5, step=0.1)

    if st.button("스캔 시작", type="primary", width="stretch"):
        with st.spinner("1단계: 네이버 금융에서 후보 종목 시세를 불러오는 중..."):
            used_date, candidates = get_krx_candidates(scan_market, scan_mode, min_value_eok, min_change_pct, top_n)

        if candidates.empty:
            st.warning("후보 종목을 불러오지 못했습니다. 기준을 완화해서 다시 시도해 보세요.")
        else:
            st.info(f"기준: **{used_date}** | 1차 후보: **{len(candidates)}개 종목** — 2차 일봉 정밀 분석을 시작합니다.")
            progress_bar = st.progress(0)
            results = []

            rows = list(candidates.itertuples(index=False))
            for idx, row in enumerate(rows):
                code = str(row.종목코드).zfill(6)
                name = str(row.종목명)

                fetch_p = "6mo" if scan_mode.startswith("상승 패턴") else "3mo"
                sdf, _ = fetch_stock_history(code, period=fetch_p)

                if scan_mode.startswith("상승 패턴"):
                    pats, vol_ratio, curr_rsi = analyze_chart_patterns(sdf, vol_mult=vol_mult)
                    if pats:
                        results.append({
                            "시장": row.시장,
                            "종목코드": code,
                            "종목명": name,
                            "현재가(원)": f"{int(row.종가):,}",
                            "등락률(%)": round(float(row.등락률), 2),
                            "거래량배수": round(vol_ratio, 2) if pd.notna(vol_ratio) else 0.0,
                            "RSI(14)": round(curr_rsi, 1) if pd.notna(curr_rsi) else None,
                            "포착 패턴 개수": len(pats),
                            "포착 패턴": " · ".join(pats),
                        })
                elif scan_mode == "거래량 증가 + 횡보(매집)":
                    is_match, vol_ratio, range_pct, period_chg, curr_rsi = analyze_sideways_accumulation(
                        sdf, lookback_days=lookback_days, vol_mult=vol_mult, max_range_pct=max_range_pct
                    )
                    if is_match:
                        results.append({
                            "시장": row.시장,
                            "종목코드": code,
                            "종목명": name,
                            "현재가(원)": f"{int(row.종가):,}",
                            f"{lookback_days}일 거래량배수": round(vol_ratio, 2),
                            f"{lookback_days}일 변동폭(%)": round(range_pct, 2),
                            f"{lookback_days}일 등락률(%)": round(period_chg, 2),
                            "RSI(14)": round(curr_rsi, 1) if pd.notna(curr_rsi) else None,
                        })
                else:
                    signals, vol_ratio, curr_rsi = analyze_signals(sdf, vol_mult=vol_mult)
                    if signals:
                        results.append({
                            "시장": row.시장,
                            "종목코드": code,
                            "종목명": name,
                            "종가(원)": f"{int(row.종가):,}",
                            "등락률(%)": round(float(row.등락률), 2),
                            "거래량배수": round(vol_ratio, 2) if pd.notna(vol_ratio) else 0.0,
                            "RSI(14)": round(curr_rsi, 1) if pd.notna(curr_rsi) else None,
                            "포착 신호 개수": len(signals),
                            "포착 신호": " · ".join(signals),
                        })

                progress_bar.progress((idx + 1) / len(rows))

            progress_bar.empty()

            if results:
                res_df = pd.DataFrame(results)
                if scan_mode.startswith("상승 패턴"):
                    res_df = res_df.sort_values(by=["포착 패턴 개수", "거래량배수"], ascending=[False, False])
                elif scan_mode == "거래량 증가 + 횡보(매집)":
                    res_df = res_df.sort_values(by=f"{lookback_days}일 거래량배수", ascending=False)
                else:
                    res_df = res_df.sort_values(by=["포착 신호 개수", "거래량배수"], ascending=[False, False])
                st.success(f"총 **{len(res_df)}개 종목**이 조건에 포착되었습니다!")
                st.dataframe(res_df, width="stretch", hide_index=True)
                st.caption("원하는 종목명 또는 코드를 왼쪽 검색창에 입력하시면 전체 차트와 공시를 바로 확인할 수 있습니다.")
            else:
                st.warning("현재 설정한 조건을 만족하는 종목이 없습니다. 거래량 배수를 낮추거나 분석 종목 수를 늘려보세요!")
