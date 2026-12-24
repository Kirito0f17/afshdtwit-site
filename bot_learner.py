#!/usr/bin/env python3
"""
Headless 24/7 M1 Trading Learner for GitHub Actions.
Zero external dependencies (Python 3 stdlib only).
Fetches real M1 candles from Binance Public API for 6 pairs, evaluates all 10
lesson strategies, performs loss diagnosis + cross-learning, and updates
bot_memory.json consumed by index.html on GitHub Pages.
"""
import json
import math
import os
import urllib.request
from datetime import datetime, timezone

MEMORY_FILE = "bot_memory.json"

PAIRS = {
    "BTCUSDT": {"digits": 2, "payout": 0.82},
    "ETHUSDT": {"digits": 2, "payout": 0.82},
    "SOLUSDT": {"digits": 3, "payout": 0.81},
    "EURUSDT": {"digits": 4, "payout": 0.85},
    "BNBUSDT": {"digits": 2, "payout": 0.80},
    "XRPUSDT": {"digits": 4, "payout": 0.80},
}

STRATEGIES = [
    "basics", "sr_bounce", "ema_cross", "bb_rsi", "patterns",
    "breakout", "divergence", "engulfing", "macd_flip", "bb_squeeze",
]

DEFAULT_BET = 10.0


def default_memory():
    return {
        "learnedTrades": 0,
        "weights": {s: 1.0 for s in STRATEGIES},
        "stats": {s: {"wins": 0, "losses": 0} for s in STRATEGIES},
        "pairStats": {p: {"wins": 0, "losses": 0, "pnl": 0.0} for p in PAIRS},
        "lastCandleTs": {p: 0 for p in PAIRS},
        "bestStrategy": None,
        "lastUpdated": "",
    }


def load_memory():
    if not os.path.exists(MEMORY_FILE):
        return default_memory()
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        base = default_memory()
        base["learnedTrades"] = int(data.get("learnedTrades", 0))
        base["weights"].update(data.get("weights", {}))
        for k, v in data.get("stats", {}).items():
            base["stats"][k] = {"wins": int(v.get("wins", 0)), "losses": int(v.get("losses", 0))}
        for k, v in data.get("pairStats", {}).items():
            base["pairStats"][k] = {
                "wins": int(v.get("wins", 0)),
                "losses": int(v.get("losses", 0)),
                "pnl": round(float(v.get("pnl", 0.0)), 2),
            }
        base["lastCandleTs"].update(data.get("lastCandleTs", {}))
        return base
    except Exception:
        return default_memory()


def fetch_klines(symbol, limit=80):
    url = f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval=1m&limit={limit}"
    req = urllib.request.Request(url, headers={"User-Agent": "PocketM1Learner/1.0"})
    with urllib.request.urlopen(req, timeout=12) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    return [
        {"t": int(k[0]), "o": float(k[1]), "h": float(k[2]), "l": float(k[3]), "c": float(k[4])}
        for k in raw
    ]


def calc_ema(closes, period):
    out = [None] * len(closes)
    if len(closes) < period:
        return out
    k = 2.0 / (period + 1)
    prev = sum(closes[:period]) / period
    out[period - 1] = prev
    for i in range(period, len(closes)):
        prev = closes[i] * k + prev * (1 - k)
        out[i] = prev
    return out


def calc_bb(closes, period=20, mult=2.0):
    upper = [None] * len(closes)
    lower = [None] * len(closes)
    for i in range(period - 1, len(closes)):
        w = closes[i - period + 1 : i + 1]
        mean = sum(w) / period
        var = sum((x - mean) ** 2 for x in w) / period
        std = math.sqrt(var)
        upper[i] = mean + mult * std
        lower[i] = mean - mult * std
    return upper, lower


def calc_rsi(closes, period=14):
    out = [None] * len(closes)
    if len(closes) <= period:
        return out
    gains = losses = 0.0
    for i in range(1, period + 1):
        d = closes[i] - closes[i - 1]
        if d >= 0:
            gains += d
        else:
            losses -= d
    avg_g = gains / period
    avg_l = losses / period
    out[period] = 100.0 if avg_l == 0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    for i in range(period + 1, len(closes)):
        d = closes[i] - closes[i - 1]
        avg_g = (avg_g * (period - 1) + (d if d > 0 else 0.0)) / period
        avg_l = (avg_l * (period - 1) + (-d if d < 0 else 0.0)) / period
        out[i] = 100.0 if avg_l == 0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    return out


def detect_signals(candles):
    if len(candles) < 32:
        return []
    closes = [c["c"] for c in candles]
    ema9 = calc_ema(closes, 9)
    ema21 = calc_ema(closes, 21)
    ema12 = calc_ema(closes, 12)
    ema26 = calc_ema(closes, 26)
    upper, lower = calc_bb(closes, 20, 2.0)
    rsi = calc_rsi(closes, 14)

    i = len(candles) - 1
    last = candles[i]
    prev = candles[i - 1]
    e9, e21 = ema9[i], ema21[i]
    pe9, pe21 = ema9[i - 1], ema21[i - 1]
    r = rsi[i] if rsi[i] is not None else 50.0
    r_prev = rsi[i - 3] if rsi[i - 3] is not None else 50.0
    up, lo = upper[i], lower[i]
    if any(v is None for v in (e9, e21, pe9, pe21, up, lo)):
        return []

    look = candles[-48:]
    lows = sorted(c["l"] for c in look)
    highs = sorted((c["h"] for c in look), reverse=True)
    sup = lows[min(2, len(lows) - 1)]
    res = highs[min(2, len(highs) - 1)]
    sr_pos = (last["c"] - sup) / max(res - sup, 1e-9)
    bb_pos = (last["c"] - lo) / max(up - lo, 1e-9)
    unit = max((up - lo) / 4.0, 1e-8)

    body = abs(last["c"] - last["o"])
    up_wick = last["h"] - max(last["c"], last["o"])
    dn_wick = min(last["c"], last["o"]) - last["l"]
    p_body = abs(prev["c"] - prev["o"])

    sigs = []
    if sr_pos < 0.20 and e9 >= e21:
        sigs.append(("basics", "LONG", 60))
    elif sr_pos > 0.80 and e9 <= e21:
        sigs.append(("basics", "SHORT", 60))

    if sr_pos < 0.16 and r < 48:
        sigs.append(("sr_bounce", "LONG", 65))
    elif sr_pos > 0.84 and r > 52:
        sigs.append(("sr_bounce", "SHORT", 65))

    if pe9 <= pe21 and e9 > e21:
        sigs.append(("ema_cross", "LONG", 66))
    elif pe9 >= pe21 and e9 < e21:
        sigs.append(("ema_cross", "SHORT", 66))

    if bb_pos < 0.15 and r < 35:
        sigs.append(("bb_rsi", "LONG", 68))
    elif bb_pos > 0.85 and r > 65:
        sigs.append(("bb_rsi", "SHORT", 68))

    if dn_wick > body * 1.8 and dn_wick > unit * 0.35:
        sigs.append(("patterns", "LONG", 64))
    elif up_wick > body * 1.8 and up_wick > unit * 0.35:
        sigs.append(("patterns", "SHORT", 64))

    if last["c"] > res * 0.999 and prev["c"] < res:
        sigs.append(("breakout", "LONG", 63))
    elif last["c"] < sup * 1.001 and prev["c"] > sup:
        sigs.append(("breakout", "SHORT", 63))

    if last["c"] < prev["c"] and r > r_prev + 3 and r < 45:
        sigs.append(("divergence", "LONG", 67))
    elif last["c"] > prev["c"] and r < r_prev - 3 and r > 55:
        sigs.append(("divergence", "SHORT", 67))

    if prev["c"] < prev["o"] and last["c"] > last["o"] and body > p_body * 1.4 and last["c"] >= prev["o"] and last["o"] <= prev["c"]:
        sigs.append(("engulfing", "LONG", 66))
    elif prev["c"] > prev["o"] and last["c"] < last["o"] and body > p_body * 1.4 and last["c"] <= prev["o"] and last["o"] >= prev["c"]:
        sigs.append(("engulfing", "SHORT", 66))

    if ema12[i] is not None and ema26[i] is not None and ema12[i - 1] is not None and ema26[i - 1] is not None:
        m_now = ema12[i] - ema26[i]
        m_prev = ema12[i - 1] - ema26[i - 1]
        if m_prev <= 0 < m_now:
            sigs.append(("macd_flip", "LONG", 65))
        elif m_prev >= 0 > m_now:
            sigs.append(("macd_flip", "SHORT", 65))

    if i >= 8 and upper[i - 8] is not None and lower[i - 8] is not None:
        w_now = up - lo
        w_old = upper[i - 8] - lower[i - 8]
        if w_old > 0 and w_now < w_old * 0.72:
            if last["c"] > up * 0.9999 and last["c"] > last["o"]:
                sigs.append(("bb_squeeze", "LONG", 67))
            elif last["c"] < lo * 1.0001 and last["c"] < last["o"]:
                sigs.append(("bb_squeeze", "SHORT", 67))

    return sigs


def main():
    mem = load_memory()
    updated = 0

    for pair, cfg in PAIRS.items():
        try:
            candles = fetch_klines(pair, limit=80)
        except Exception as exc:
            print(f"[{pair}] fetch skipped: {exc}")
            continue

        if len(candles) < 40:
            continue

        min_step = 10 ** (-cfg["digits"])
        eval_idx = len(candles) - 3
        c_ts = candles[eval_idx]["t"]
        if mem["lastCandleTs"].get(pair, 0) >= c_ts:
            continue
        mem["lastCandleTs"][pair] = c_ts

        sigs = detect_signals(candles[: eval_idx + 1])
        if not sigs:
            continue

        # Pick highest weighted strategy
        sigs_ranked = sorted(sigs, key=lambda x: x[2] * mem["weights"].get(x[0], 1.0), reverse=True)
        strat_id, direction, _ = sigs_ranked[0]

        entry = candles[eval_idx]["c"]
        exit_p = candles[eval_idx + 2]["c"]
        diff = exit_p - entry
        if abs(diff) < min_step:
            continue

        win = (direction == "LONG" and diff > 0) or (direction == "SHORT" and diff < 0)
        win_dir = "LONG" if diff > 0 else "SHORT"

        st = mem["stats"].setdefault(strat_id, {"wins": 0, "losses": 0})
        ps = mem["pairStats"].setdefault(pair, {"wins": 0, "losses": 0, "pnl": 0.0})

        if win:
            st["wins"] += 1
            ps["wins"] += 1
            ps["pnl"] = round(ps["pnl"] + DEFAULT_BET * cfg["payout"], 2)
            mem["weights"][strat_id] = round(min(1.55, mem["weights"].get(strat_id, 1.0) + 0.05), 2)
        else:
            st["losses"] += 1
            ps["losses"] += 1
            ps["pnl"] = round(ps["pnl"] - DEFAULT_BET, 2)
            mem["weights"][strat_id] = round(max(0.55, mem["weights"].get(strat_id, 1.0) - 0.06), 2)
            # Cross-learning: slightly reward strategies that matched the winning direction
            for alt_id, alt_dir, _ in sigs:
                if alt_dir == win_dir:
                    mem["weights"][alt_id] = round(min(1.55, mem["weights"].get(alt_id, 1.0) + 0.04), 2)

        mem["learnedTrades"] += 1
        updated += 1
        print(f"[{pair}] {strat_id} {direction} -> {'WIN' if win else 'LOSS'} (Δ={diff:.{cfg['digits']}f})")

    # Compute best strategy overall
    best_id, best_score = None, -1.0
    for s_id, st in mem["stats"].items():
        tot = st["wins"] + st["losses"]
        if tot == 0:
            continue
        wr = st["wins"] / tot
        if wr > best_score:
            best_score = wr
            best_id = s_id
    mem["bestStrategy"] = best_id
    mem["lastUpdated"] = datetime.now(timezone.utc).isoformat()

    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(mem, f, ensure_ascii=False, indent=2)

    print(f"Done. Updated {updated} trades. Total learned: {mem['learnedTrades']}. Best: {best_id}")


if __name__ == "__main__":
    main()
