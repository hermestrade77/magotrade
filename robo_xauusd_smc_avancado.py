from __future__ import annotations

import csv
import logging
import os
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import MetaTrader5 as mt5
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD

try:
    from transformers import pipeline
except Exception:  # pragma: no cover - ambiente sem transformers
    pipeline = None


# =========================
# CONFIGURACAO
# =========================


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "sim", "yes", "y", "on"}


def env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    return float(value.replace(",", "."))


def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    return int(value)


@dataclass(frozen=True)
class Config:
    symbol: str = os.getenv("MT5_SYMBOL", "XAUUSD.pro")
    yf_ticker: str = os.getenv("YF_TICKER", "GC=F")
    markets: str = os.getenv("MARKETS", "")
    lot: float = env_float("LOT", 0.01)
    magic: int = env_int("MAGIC", 999999)
    use_risk_lot: bool = env_bool("USE_RISK_LOT", False)
    risk_percent: float = env_float("RISK_PERCENT", 1.0)
    reward_risk_ratio: float = env_float("REWARD_RISK_RATIO", 2.0)
    max_daily_loss_percent: float = env_float("MAX_DAILY_LOSS_PERCENT", 3.0)
    max_trades_per_day: int = env_int("MAX_TRADES_PER_DAY", 5)
    max_open_positions: int = env_int("MAX_OPEN_POSITIONS", 1)

    loop_seconds: int = env_int("LOOP_SECONDS", 60)
    dry_run: bool = env_bool("DRY_RUN", True)
    test_order: str = os.getenv("TEST_ORDER", "").strip().upper()

    spread_limit_points: float = env_float("SPREAD_LIMIT_POINTS", 150)
    sl_points: float = env_float("SL_POINTS", 1000)
    tp_points: float = env_float("TP_POINTS", 2000)
    stop_buffer_points: float = env_float("STOP_BUFFER_POINTS", 20)

    break_even_trigger_points: float = env_float("BREAK_EVEN_TRIGGER_POINTS", 500)
    break_even_offset_points: float = env_float("BREAK_EVEN_OFFSET_POINTS", 50)
    trailing_trigger_points: float = env_float("TRAILING_TRIGGER_POINTS", 1000)
    trailing_distance_points: float = env_float("TRAILING_DISTANCE_POINTS", 500)

    rsi_buy_max: float = env_float("RSI_BUY_MAX", 75)
    rsi_sell_min: float = env_float("RSI_SELL_MIN", 25)
    min_trend_strength_points: float = env_float("MIN_TREND_STRENGTH_POINTS", 50)

    block_news: bool = env_bool("BLOCK_NEWS", True)
    news_feed_url: str = os.getenv(
        "NEWS_FEED_URL",
        "https://nfs.faireconomy.media/ff_calendar_thisweek.xml",
    )
    news_currencies: str = os.getenv("NEWS_CURRENCIES", "USD")
    news_block_before_minutes: int = env_int("NEWS_BLOCK_BEFORE_MINUTES", 90)
    news_block_after_minutes: int = env_int("NEWS_BLOCK_AFTER_MINUTES", 60)
    use_ai_sentiment: bool = env_bool("USE_AI_SENTIMENT", True)
    sentiment_model: str = os.getenv(
        "SENTIMENT_MODEL",
        "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    )
    sentiment_min_score: float = env_float("SENTIMENT_MIN_SCORE", 0.60)

    telegram_token: str = os.getenv("TELEGRAM_TOKEN", "")
    telegram_chat_id: str = os.getenv("TELEGRAM_CHAT_ID", "")
    save_reports: bool = env_bool("SAVE_REPORTS", True)
    reports_dir: str = os.getenv("REPORTS_DIR", "relatorios")
    trade_log_file: str = os.getenv("TRADE_LOG_FILE", "operacoes.csv")
    daily_report_file: str = os.getenv("DAILY_REPORT_FILE", "resumo_diario.csv")


@dataclass(frozen=True)
class MarketConfig:
    symbol: str
    yf_ticker: str
    spread_limit_points: float


CONFIG = Config()
NEWS_WARNING_SHOWN = False
LAST_NEWS_STATUS = {
    "status": "NAO VERIFICADO",
    "source": "NENHUM",
    "summary": "Filtro de noticias ainda nao rodou.",
}
BOT_START_TIME = datetime.now()
LAST_REPORTED_DEAL_TICKET = 0
TEST_ORDER_DONE = False

TRADE_LOG_FIELDS = [
    "event_id",
    "event_type",
    "date",
    "time",
    "symbol",
    "ticket",
    "direction",
    "status",
    "reason",
    "volume",
    "entry_price",
    "exit_price",
    "sl",
    "tp",
    "pips",
    "profit",
    "profit_percent",
    "balance",
    "risk_money",
    "target_money",
    "rr",
    "win_rate_min",
    "score_tecnico",
    "ia",
    "noticias",
    "motivo_tecnico",
    "mode",
]

DAILY_REPORT_FIELDS = [
    "date",
    "symbol",
    "trades",
    "wins",
    "losses",
    "breakeven",
    "gross_profit",
    "gross_loss",
    "net_profit",
    "pips",
    "win_rate",
    "profit_factor",
    "balance_last",
    "updated_at",
]


# =========================
# LOG
# =========================


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("robo_xauusd_smc")


# =========================
# TELEGRAM
# =========================


def enviar_telegram(msg: str) -> None:
    if not CONFIG.telegram_token or not CONFIG.telegram_chat_id:
        log.debug("Telegram nao configurado.")
        return

    url = f"https://api.telegram.org/bot{CONFIG.telegram_token}/sendMessage"
    payload = {"chat_id": CONFIG.telegram_chat_id, "text": msg}

    try:
        response = requests.post(url, data=payload, timeout=10)
        response.raise_for_status()
        log.info("Telegram enviado.")
    except Exception as erro:
        log.warning("Erro ao enviar Telegram: %s", erro)


def direcao_pt(signal: str) -> str:
    return "COMPRA" if signal == "BUY" else "VENDA"


def formatar_horario(dt: datetime | None = None) -> str:
    return (dt or datetime.now()).strftime("%d/%m/%Y %H:%M:%S")


def formatar_dinheiro(valor: float) -> str:
    sinal = "+" if valor > 0 else ""
    return f"{sinal}{valor:.2f}"


def telegram_section(title: str, lines: list[str]) -> list[str]:
    return [f"[{title}]", *lines, ""]


def reports_path(file_name: str) -> Path:
    return Path(CONFIG.reports_dir) / file_name


def valor_float(valor: Any, default: float = 0.0) -> float:
    try:
        if valor in (None, ""):
            return default
        return float(str(valor).replace(",", "."))
    except ValueError:
        return default


def escrever_csv_linha(path: Path, fields: list[str], row: dict[str, Any]) -> None:
    if not CONFIG.save_reports:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    existe = path.exists()

    with path.open("a", newline="", encoding="utf-8-sig") as arquivo:
        writer = csv.DictWriter(arquivo, fieldnames=fields, extrasaction="ignore")
        if not existe:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in fields})


def ler_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as arquivo:
        return list(csv.DictReader(arquivo))


def evento_ja_registrado(event_id: str) -> bool:
    if not CONFIG.save_reports:
        return False
    path = reports_path(CONFIG.trade_log_file)
    return any(row.get("event_id") == event_id for row in ler_csv(path))


def atualizar_resumo_diario() -> None:
    if not CONFIG.save_reports:
        return

    rows = ler_csv(reports_path(CONFIG.trade_log_file))
    resumo: dict[tuple[str, str], dict[str, Any]] = {}

    for row in rows:
        if row.get("event_type") != "CLOSE":
            continue

        key = (row.get("date", ""), row.get("symbol", ""))
        item = resumo.setdefault(
            key,
            {
                "date": key[0],
                "symbol": key[1],
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "breakeven": 0,
                "gross_profit": 0.0,
                "gross_loss": 0.0,
                "net_profit": 0.0,
                "pips": 0.0,
                "balance_last": "",
            },
        )

        profit = valor_float(row.get("profit"))
        pips = valor_float(row.get("pips"))
        item["trades"] += 1
        item["net_profit"] += profit
        item["pips"] += pips
        item["balance_last"] = row.get("balance", item["balance_last"])

        if profit > 0:
            item["wins"] += 1
            item["gross_profit"] += profit
        elif profit < 0:
            item["losses"] += 1
            item["gross_loss"] += profit
        else:
            item["breakeven"] += 1

    output_rows = []
    for item in sorted(resumo.values(), key=lambda row: (row["date"], row["symbol"])):
        trades = int(item["trades"])
        wins = int(item["wins"])
        gross_profit = float(item["gross_profit"])
        gross_loss_abs = abs(float(item["gross_loss"]))

        output_rows.append(
            {
                "date": item["date"],
                "symbol": item["symbol"],
                "trades": trades,
                "wins": wins,
                "losses": item["losses"],
                "breakeven": item["breakeven"],
                "gross_profit": f"{gross_profit:.2f}",
                "gross_loss": f"{float(item['gross_loss']):.2f}",
                "net_profit": f"{float(item['net_profit']):.2f}",
                "pips": f"{float(item['pips']):.1f}",
                "win_rate": f"{(wins / trades * 100.0) if trades else 0.0:.1f}%",
                "profit_factor": f"{(gross_profit / gross_loss_abs) if gross_loss_abs else 0.0:.2f}",
                "balance_last": item["balance_last"],
                "updated_at": formatar_horario(),
            }
        )

    path = reports_path(CONFIG.daily_report_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as arquivo:
        writer = csv.DictWriter(arquivo, fieldnames=DAILY_REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(output_rows)


def registrar_operacao(row: dict[str, Any]) -> None:
    if not CONFIG.save_reports:
        return

    event_id = str(row.get("event_id", ""))
    if event_id and evento_ja_registrado(event_id):
        return

    escrever_csv_linha(reports_path(CONFIG.trade_log_file), TRADE_LOG_FIELDS, row)
    atualizar_resumo_diario()


def inicializar_relatorios() -> None:
    if not CONFIG.save_reports:
        return

    for file_name, fields in (
        (CONFIG.trade_log_file, TRADE_LOG_FIELDS),
        (CONFIG.daily_report_file, DAILY_REPORT_FIELDS),
    ):
        path = reports_path(file_name)
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8-sig") as arquivo:
            csv.DictWriter(arquivo, fieldnames=fields).writeheader()


def motivo_fechamento(deal: Any) -> str:
    reason = getattr(deal, "reason", None)
    if reason == getattr(mt5, "DEAL_REASON_SL", object()):
        return "PERDEU STOP"
    if reason == getattr(mt5, "DEAL_REASON_TP", object()):
        return "WIN"
    if reason == getattr(mt5, "DEAL_REASON_CLIENT", object()):
        return "Fechado manualmente"
    if reason == getattr(mt5, "DEAL_REASON_MOBILE", object()):
        return "Fechado pelo app"
    if reason == getattr(mt5, "DEAL_REASON_WEB", object()):
        return "Fechado pela web"
    return "Fechamento registrado"


def atualizar_status_noticia(status: str, summary: str, source: str) -> None:
    LAST_NEWS_STATUS["status"] = status
    LAST_NEWS_STATUS["summary"] = summary
    LAST_NEWS_STATUS["source"] = source


def mercados_configurados() -> list[MarketConfig]:
    if not CONFIG.markets.strip():
        return [MarketConfig(CONFIG.symbol, CONFIG.yf_ticker, CONFIG.spread_limit_points)]

    mercados: list[MarketConfig] = []
    for item in CONFIG.markets.split(";"):
        item = item.strip()
        if not item:
            continue

        partes = [parte.strip() for parte in item.split(":")]
        if len(partes) < 2:
            log.warning("Mercado ignorado em MARKETS: use MT5:YFINANCE[:SPREAD] -> %s", item)
            continue

        spread = CONFIG.spread_limit_points
        if len(partes) >= 3 and partes[2]:
            try:
                spread = float(partes[2].replace(",", "."))
            except ValueError:
                log.warning("Spread invalido em MARKETS para %s; usando padrao.", partes[0])

        mercados.append(MarketConfig(partes[0], partes[1], spread))

    if not mercados:
        return [MarketConfig(CONFIG.symbol, CONFIG.yf_ticker, CONFIG.spread_limit_points)]
    return mercados


# =========================
# MT5 HELPERS
# =========================


def conectar_mt5() -> bool:
    if mt5.initialize():
        return True

    log.error("Erro ao conectar MT5: %s", mt5.last_error())
    return False


def selecionar_simbolo(symbol: str) -> Any | None:
    info = mt5.symbol_info(symbol)
    if info is None:
        log.error("Simbolo nao encontrado no MT5: %s", symbol)
        return None

    if not info.visible and not mt5.symbol_select(symbol, True):
        log.error("Nao consegui selecionar o simbolo: %s", symbol)
        return None

    return mt5.symbol_info(symbol)


def arredondar_preco(price: float, digits: int) -> float:
    return round(float(price), int(digits))


def normalizar_volume(volume: float, info: Any) -> float:
    min_volume = float(info.volume_min)
    max_volume = float(info.volume_max)
    step = float(info.volume_step)

    volume = max(min_volume, min(volume, max_volume))
    steps = round((volume - min_volume) / step)
    return round(min_volume + steps * step, 8)


def breakeven_win_rate(reward_risk_ratio: float) -> float:
    if reward_risk_ratio <= 0:
        return 100.0
    return 100.0 / (1.0 + reward_risk_ratio)


def lucro_hoje_do_robo(symbol: str | None = None) -> tuple[float, int]:
    inicio = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    deals = mt5.history_deals_get(inicio, datetime.now())
    if not deals:
        return 0.0, 0

    lucro = 0.0
    entradas = 0
    for deal in deals:
        if int(deal.magic) != CONFIG.magic:
            continue
        if symbol is not None and deal.symbol != symbol:
            continue
        if deal.entry == mt5.DEAL_ENTRY_IN:
            entradas += 1
        elif deal.entry == mt5.DEAL_ENTRY_OUT:
            lucro += float(deal.profit) + float(getattr(deal, "swap", 0.0)) + float(getattr(deal, "commission", 0.0))

    return lucro, entradas


def risco_diario_bloqueado(symbol: str | None = None) -> bool:
    account = mt5.account_info()
    if account is None:
        return False

    lucro_hoje, trades_hoje = lucro_hoje_do_robo(symbol)
    limite_perda = float(account.balance) * CONFIG.max_daily_loss_percent / 100.0
    label_symbol = symbol or "TODOS OS ATIVOS"

    if lucro_hoje <= -limite_perda:
        enviar_telegram(
            "\n".join(
                [
                    "ROBO PAUSADO - LIMITE DIARIO",
                    f"Hora: {formatar_horario()}",
                    f"Ativo: {label_symbol}",
                    f"Resultado hoje: {formatar_dinheiro(lucro_hoje)}",
                    f"Limite de perda: -{limite_perda:.2f} ({CONFIG.max_daily_loss_percent:.2f}%)",
                ]
            )
        )
        return True

    if trades_hoje >= CONFIG.max_trades_per_day:
        log.info("Limite de trades por dia atingido: %s", trades_hoje)
        return True

    return False


def calcular_volume_por_risco(symbol: str, signal: str, price_order: float, sl: float, info: Any) -> tuple[float, float]:
    account = mt5.account_info()
    if account is None or not CONFIG.use_risk_lot:
        return normalizar_volume(CONFIG.lot, info), 0.0

    risco_dinheiro = float(account.balance) * CONFIG.risk_percent / 100.0
    order_type = mt5.ORDER_TYPE_BUY if signal == "BUY" else mt5.ORDER_TYPE_SELL
    perda_1_lote = mt5.order_calc_profit(order_type, symbol, 1.0, price_order, sl)

    if perda_1_lote is None or perda_1_lote >= 0:
        log.warning("Nao consegui calcular lote por risco; usando lote fixo.")
        return normalizar_volume(CONFIG.lot, info), risco_dinheiro

    volume = risco_dinheiro / abs(float(perda_1_lote))
    return normalizar_volume(volume, info), risco_dinheiro


def posicoes_do_robo(symbol: str) -> list[Any]:
    positions = mt5.positions_get(symbol=symbol)
    if not positions:
        return []
    return [pos for pos in positions if int(pos.magic) == CONFIG.magic]


def pontos_lucro(pos: Any, tick: Any, point: float) -> float:
    if pos.type == mt5.POSITION_TYPE_BUY:
        return (tick.bid - pos.price_open) / point
    return (pos.price_open - tick.ask) / point


def modificar_sl_tp(pos: Any, novo_sl: float, novo_tp: float) -> bool:
    request = {
        "action": mt5.TRADE_ACTION_SLTP,
        "position": pos.ticket,
        "symbol": pos.symbol,
        "sl": novo_sl,
        "tp": novo_tp,
        "magic": CONFIG.magic,
        "comment": "SMC manage",
    }

    if CONFIG.dry_run:
        log.info("[DRY_RUN] Modificar SL/TP: %s", request)
        return True

    result = mt5.order_send(request)
    log.info("Resultado modificacao SL/TP: %s", result)
    return bool(result and result.retcode == mt5.TRADE_RETCODE_DONE)


def gerenciar_posicoes_abertas(symbol: str, info: Any) -> None:
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        log.warning("Sem tick para gerenciar posicoes.")
        return

    point = float(info.point)
    digits = int(info.digits)

    for pos in posicoes_do_robo(symbol):
        lucro_pts = pontos_lucro(pos, tick, point)
        sl_atual = float(pos.sl or 0)
        tp_atual = float(pos.tp or 0)
        novo_sl = sl_atual

        if pos.type == mt5.POSITION_TYPE_BUY:
            be_sl = pos.price_open + CONFIG.break_even_offset_points * point
            trail_sl = tick.bid - CONFIG.trailing_distance_points * point

            if lucro_pts >= CONFIG.break_even_trigger_points and (sl_atual == 0 or sl_atual < be_sl):
                novo_sl = be_sl
            if lucro_pts >= CONFIG.trailing_trigger_points and trail_sl > novo_sl:
                novo_sl = trail_sl

        else:
            be_sl = pos.price_open - CONFIG.break_even_offset_points * point
            trail_sl = tick.ask + CONFIG.trailing_distance_points * point

            if lucro_pts >= CONFIG.break_even_trigger_points and (sl_atual == 0 or sl_atual > be_sl):
                novo_sl = be_sl
            if lucro_pts >= CONFIG.trailing_trigger_points and (novo_sl == 0 or trail_sl < novo_sl):
                novo_sl = trail_sl

        novo_sl = arredondar_preco(novo_sl, digits) if novo_sl else 0
        if novo_sl and novo_sl != sl_atual:
            acao = "BREAK-EVEN" if abs(novo_sl - pos.price_open) <= CONFIG.break_even_offset_points * point else "TRAILING STOP"
            log.info(
                "Gerenciando posicao %s | lucro %.1f pts | SL %.5f -> %.5f",
                pos.ticket,
                lucro_pts,
                sl_atual,
                novo_sl,
            )
            if modificar_sl_tp(pos, novo_sl, arredondar_preco(tp_atual, digits) if tp_atual else 0):
                enviar_telegram(
                    "\n".join(
                        [
                            f"RELATORIO DE GESTAO - {acao}",
                            f"Gerado em: {formatar_horario()}",
                            "",
                            "[POSICAO]",
                            f"Ativo: {symbol}",
                            f"Ticket: {pos.ticket}",
                            f"Direcao: {direcao_pt('BUY' if pos.type == mt5.POSITION_TYPE_BUY else 'SELL')}",
                            f"Lucro atual: {lucro_pts:.1f} pips",
                            "",
                            "[AJUSTE]",
                            f"SL antigo: {sl_atual:.5f}",
                            f"SL novo: {novo_sl:.5f}",
                        ]
                    )
                )


def verificar_resultados_fechados(symbol: str, info: Any) -> None:
    global LAST_REPORTED_DEAL_TICKET

    inicio_historico = BOT_START_TIME - timedelta(days=7)
    deals = mt5.history_deals_get(inicio_historico, datetime.now())
    if not deals:
        return

    entradas: dict[int, Any] = {}
    saidas: list[Any] = []

    for deal in deals:
        if deal.symbol != symbol or int(deal.magic) != CONFIG.magic:
            continue
        if deal.entry == mt5.DEAL_ENTRY_IN:
            entradas[int(deal.position_id)] = deal
        elif deal.entry == mt5.DEAL_ENTRY_OUT and datetime.fromtimestamp(deal.time) >= BOT_START_TIME:
            saidas.append(deal)

    for saida in sorted(saidas, key=lambda item: int(item.ticket)):
        ticket = int(saida.ticket)
        event_id = f"CLOSE-{ticket}"
        if ticket <= LAST_REPORTED_DEAL_TICKET or evento_ja_registrado(event_id):
            continue

        entrada = entradas.get(int(saida.position_id))
        direcao = "DESCONHECIDA"
        pips_texto = "Pips: indisponivel"
        pontos = 0.0
        preco_entrada = ""

        if entrada is not None:
            preco_entrada = f"{float(entrada.price):.{int(info.digits)}f}"
            if entrada.type == mt5.DEAL_TYPE_BUY:
                direcao = "COMPRA"
                pontos = (float(saida.price) - float(entrada.price)) / float(info.point)
            else:
                direcao = "VENDA"
                pontos = (float(entrada.price) - float(saida.price)) / float(info.point)
            pips_texto = f"Pips: {pontos:+.1f}"

        lucro = float(saida.profit) + float(getattr(saida, "swap", 0.0)) + float(getattr(saida, "commission", 0.0))
        motivo = motivo_fechamento(saida)
        account = mt5.account_info()
        lucro_percentual = (lucro / float(account.balance) * 100.0) if account and account.balance else 0.0
        balance = float(account.balance) if account else 0.0
        if motivo == "WIN":
            status = "WIN"
        elif motivo == "PERDEU STOP":
            status = "LOSS"
        else:
            status = "WIN" if lucro > 0 else "LOSS" if lucro < 0 else "ZERO A ZERO"

        data_saida = datetime.fromtimestamp(saida.time)
        registrar_operacao(
            {
                "event_id": event_id,
                "event_type": "CLOSE",
                "date": data_saida.strftime("%Y-%m-%d"),
                "time": data_saida.strftime("%H:%M:%S"),
                "symbol": symbol,
                "ticket": saida.position_id,
                "direction": direcao,
                "status": status,
                "reason": motivo,
                "volume": float(saida.volume),
                "entry_price": preco_entrada,
                "exit_price": f"{float(saida.price):.{int(info.digits)}f}",
                "pips": f"{pontos:.1f}",
                "profit": f"{lucro:.2f}",
                "profit_percent": f"{lucro_percentual:.2f}",
                "balance": f"{balance:.2f}" if balance else "",
                "mode": "REAL",
            }
        )

        enviar_telegram(
            "\n".join(
                [
                    f"RELATORIO DE FECHAMENTO - {status}",
                    f"Gerado em: {formatar_horario(data_saida)}",
                    "",
                    "[RESULTADO]",
                    f"Status: {status}",
                    f"Motivo: {motivo}",
                    f"Lucro financeiro: {formatar_dinheiro(lucro)}",
                    f"Percentual conta: {lucro_percentual:+.2f}%",
                    pips_texto,
                    "",
                    "[OPERACAO]",
                    f"Ativo: {symbol}",
                    f"Direcao: {direcao}",
                    f"Entrada: {preco_entrada or 'indisponivel'}",
                    f"Saida: {float(saida.price):.{int(info.digits)}f}",
                    f"Ticket: {saida.position_id}",
                    "",
                    "[RELATORIOS]",
                    f"Operacoes: {reports_path(CONFIG.trade_log_file)}",
                    f"Resumo diario: {reports_path(CONFIG.daily_report_file)}",
                ]
            )
        )
        LAST_REPORTED_DEAL_TICKET = ticket


# =========================
# NOTICIAS E SENTIMENTO
# =========================


def verificar_noticias_fortes() -> bool:
    global NEWS_WARNING_SHOWN

    if not CONFIG.block_news:
        atualizar_status_noticia("DESLIGADO", "Filtro de noticias desligado.", "CONFIG")
        return False

    palavras_perigosas = {
        "non-farm",
        "nfp",
        "fomc",
        "cpi",
        "powell",
        "interest rate",
        "fed",
        "inflation",
        "unemployment",
        "pce",
    }

    def lista_config(valor: str) -> set[str]:
        return {item.strip().upper() for item in valor.split(",") if item.strip()}

    def texto_evento(evento: ET.Element, campo: str) -> str:
        return (evento.findtext(campo) or "").strip()

    def parse_data_hora(data: str, hora: str) -> datetime | None:
        hora_limpa = hora.strip().lower().replace(" ", "")
        if not hora_limpa or hora_limpa in {"allday", "tentative"}:
            return None

        for data_fmt in ("%m-%d-%Y", "%m/%d/%Y", "%Y-%m-%d"):
            for hora_fmt in ("%I:%M%p", "%I%p", "%H:%M"):
                try:
                    return datetime.strptime(f"{data} {hora_limpa}", f"{data_fmt} {hora_fmt}")
                except ValueError:
                    continue
        return None

    def evento_perigoso_xml(evento: ET.Element) -> tuple[bool, str]:
        titulo = texto_evento(evento, "title")
        moeda = texto_evento(evento, "country").upper()
        impacto = texto_evento(evento, "impact").lower()
        data = texto_evento(evento, "date")
        hora = texto_evento(evento, "time")

        if moeda not in lista_config(CONFIG.news_currencies):
            return False, ""
        if "high" not in impacto:
            return False, ""

        texto = f"{titulo} {moeda} {impacto}".lower()
        if not any(palavra in texto for palavra in palavras_perigosas):
            return False, ""

        agora = datetime.now()
        data_hora = parse_data_hora(data, hora)
        if data_hora is None:
            for data_fmt in ("%m-%d-%Y", "%m/%d/%Y", "%Y-%m-%d"):
                try:
                    if datetime.strptime(data, data_fmt).date() == agora.date():
                        return True, f"{moeda} {titulo} ({impacto}, horario {hora or 'indefinido'})"
                except ValueError:
                    continue
            return False, ""

        inicio = data_hora - timedelta(minutes=CONFIG.news_block_before_minutes)
        fim = data_hora + timedelta(minutes=CONFIG.news_block_after_minutes)
        if inicio <= agora <= fim:
            return True, f"{moeda} {titulo} ({impacto}, {hora})"

        return False, ""

    try:
        response = requests.get(CONFIG.news_feed_url, timeout=10)
        response.raise_for_status()
        root = ET.fromstring(response.content)

        for evento in root.findall(".//event"):
            perigoso, descricao = evento_perigoso_xml(evento)
            if perigoso:
                atualizar_status_noticia("BLOQUEADO", descricao, "FOREXFACTORY_XML")
                log.warning("Noticia forte detectada: %s", descricao)
                enviar_telegram(
                    "\n".join(
                        [
                            "MERCADO BLOQUEADO POR NOTICIA",
                            f"Hora: {formatar_horario()}",
                            f"Evento: {descricao}",
                            f"Moedas filtradas: {CONFIG.news_currencies}",
                        ]
                    )
                )
                return True

        atualizar_status_noticia("OK", "Sem noticia forte no periodo bloqueado.", "FOREXFACTORY_XML")
        return False
    except Exception as erro_xml:
        atualizar_status_noticia("FALHA_XML", str(erro_xml), "FOREXFACTORY_XML")
        if not NEWS_WARNING_SHOWN:
            log.warning("Feed XML de noticias indisponivel: %s", erro_xml)

    try:
        response = requests.get(
            "https://www.forexfactory.com/calendar",
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/125.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9,pt-BR;q=0.8,pt;q=0.7",
                "Referer": "https://www.forexfactory.com/",
            },
            timeout=10,
        )
        response.raise_for_status()
        texto = BeautifulSoup(response.text, "html.parser").get_text(" ").lower()
        if any(palavra in texto for palavra in palavras_perigosas):
            atualizar_status_noticia("BLOQUEADO", "Palavra de risco encontrada no calendario web.", "FOREXFACTORY_WEB")
            return True
        atualizar_status_noticia("OK", "Sem palavra de risco no calendario web.", "FOREXFACTORY_WEB")
        return False
    except Exception as erro:
        atualizar_status_noticia("INDISPONIVEL", str(erro), "FOREXFACTORY_WEB")
        if not NEWS_WARNING_SHOWN:
            log.warning("Filtro web de noticias indisponivel neste momento: %s", erro)
            log.warning("Para esconder este aviso, rode: $env:BLOCK_NEWS=\"false\"")
            NEWS_WARNING_SHOWN = True
        return False


def buscar_manchetes(yf_ticker: str | None = None) -> list[str]:
    try:
        ticker = yf.Ticker(yf_ticker or CONFIG.yf_ticker)
        noticias = ticker.news or []
    except Exception as erro:
        log.warning("Erro ao buscar manchetes no yfinance: %s", erro)
        return []

    manchetes: list[str] = []
    for item in noticias[:8]:
        titulo = item.get("title")
        if titulo:
            manchetes.append(str(titulo))

    log.debug("buscar_manchetes: encontrou %d manchetes para %s", len(manchetes), yf_ticker or CONFIG.yf_ticker)
    return manchetes

def carregar_sentiment_pipeline() -> Any | None:
    if not CONFIG.use_ai_sentiment:
        return None

    log.info("USE_AI_SENTIMENT=True solicitado; tentando carregar pipeline de sentimento")

    if pipeline is None:
        log.warning("Transformers nao esta disponivel na execucao; sentimento desativado.")
        return None

    try:
        log.info("Carregando IA de sentimento (modelo=%s)...", CONFIG.sentiment_model)
        sent_pipeline = pipeline("sentiment-analysis", model=CONFIG.sentiment_model)
        log.info("Pipeline de sentimento carregado com sucesso.")
        return sent_pipeline
    except Exception as erro:
        log.warning("Falha ao carregar modelo de sentimento: %s", erro)
        log.debug("Stacktrace ao carregar sentimento", exc_info=True)
        return None

def analisar_sentimento(sentiment_model: Any | None, yf_ticker: str | None = None) -> dict[str, Any] | None:
    if sentiment_model is None:
        log.debug("analisar_sentimento: sentiment_model is None -> ignorando IA")
        return None

    manchetes = buscar_manchetes(yf_ticker)
    if not manchetes:
        log.info("Sem manchetes reais; tentando fallback simples para IA.")
        # fallback: tente obter manchetes do ticker padrao ou de outros tickers conhecidos
        if yf_ticker and yf_ticker != CONFIG.yf_ticker:
            manchetes = buscar_manchetes(CONFIG.yf_ticker)
        if not manchetes:
            log.info("Ainda sem manchetes apos fallback; filtro IA ignorado neste ciclo.")
            return None

    texto = " ".join(manchetes)[:1500]
    log.debug("analisar_sentimento: texto enviado ao modelo (%d chars)", len(texto))
    try:
        resultado = sentiment_model(texto)
        if resultado:
            log.info("IA de sentimento retornou resultado: %s", resultado[0])
            return resultado[0]
    except Exception as erro:
        log.warning("Erro na IA de sentimento: %s", erro)
        log.debug("Stacktrace IA sentimento", exc_info=True)

    return None

def baixar_dados(yf_ticker: str | None = None) -> Any | None:
    ticker = yf_ticker or CONFIG.yf_ticker
    try:
        df = yf.download(
            ticker,
            period="5d",
            interval="5m",
            progress=False,
            auto_adjust=False,
        )
    except Exception as erro:
        log.warning("Erro ao baixar dados de %s: %s", ticker, erro)
        return None

    if df is None or df.empty:
        log.warning("Dados vazios.")
        return None

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return df.dropna()


def calcular_indicadores(df: Any) -> Any:
    close = df["Close"].squeeze()

    df["RSI"] = RSIIndicator(close=close, window=14).rsi()
    df["EMA20"] = EMAIndicator(close=close, window=20).ema_indicator()
    df["EMA50"] = EMAIndicator(close=close, window=50).ema_indicator()

    macd = MACD(close)
    df["MACD"] = macd.macd()
    df["MACD_SIGNAL"] = macd.macd_signal()
    df["TREND_STRENGTH"] = (df["EMA20"] - df["EMA50"]).abs()

    return df.dropna()


def gerar_sinal(df: Any, point: float, resultado_ia: dict[str, Any] | None) -> tuple[str | None, dict[str, Any]]:
    close = df["Close"].squeeze()
    high = df["High"].squeeze()
    low = df["Low"].squeeze()

    if len(df) < 60:
        return None, {"motivo": "poucos_dados"}

    last = df.iloc[-1]
    prev = df.iloc[-2]

    price = float(last["Close"])
    rsi = float(last["RSI"])
    ema20 = float(last["EMA20"])
    ema50 = float(last["EMA50"])
    macd_value = float(last["MACD"])
    macd_signal = float(last["MACD_SIGNAL"])
    trend_strength = float(last["TREND_STRENGTH"])
    trend_strength_points = trend_strength / point

    maximo_anterior = float(high.iloc[-11:-1].max())
    minimo_anterior = float(low.iloc[-11:-1].min())
    suporte = float(low.rolling(20).min().iloc[-1])
    resistencia = float(high.rolling(20).max().iloc[-1])

    bos_buy = price > maximo_anterior
    bos_sell = price < minimo_anterior

    liquidity_sweep_buy = float(high.iloc[-2]) > float(high.iloc[-3]) and float(prev["Close"]) < float(high.iloc[-3])
    liquidity_sweep_sell = float(low.iloc[-2]) < float(low.iloc[-3]) and float(prev["Close"]) > float(low.iloc[-3])

    signal: str | None = None
    motivos_tecnicos: list[str] = []
    ia_resumo = "IA: sem manchetes/sentimento neste ciclo."
    ia_bloqueio = ""

    if (
        bos_buy
        and liquidity_sweep_sell
        and ema20 > ema50
        and macd_value > macd_signal
        and trend_strength_points >= CONFIG.min_trend_strength_points
        and rsi <= CONFIG.rsi_buy_max
    ):
        signal = "BUY"
        motivos_tecnicos = [
            "BOS de compra: preco rompeu maxima dos ultimos candles.",
            "Sweep vendedor: houve varredura de fundo/liquidez antes da compra.",
            "Tendencia: EMA20 acima da EMA50.",
            "Momentum: MACD acima do sinal.",
            f"RSI controlado para compra: {rsi:.2f}.",
        ]

    elif (
        bos_sell
        and liquidity_sweep_buy
        and ema20 < ema50
        and macd_value < macd_signal
        and trend_strength_points >= CONFIG.min_trend_strength_points
        and rsi >= CONFIG.rsi_sell_min
    ):
        signal = "SELL"
        motivos_tecnicos = [
            "BOS de venda: preco rompeu minima dos ultimos candles.",
            "Sweep comprador: houve varredura de topo/liquidez antes da venda.",
            "Tendencia: EMA20 abaixo da EMA50.",
            "Momentum: MACD abaixo do sinal.",
            f"RSI controlado para venda: {rsi:.2f}.",
        ]

    score_tecnico = 6 if signal else 0
    score_tecnico_total = 6

    if resultado_ia:
        sentimento = str(resultado_ia.get("label", "")).upper()
        score = float(resultado_ia.get("score", 0.0))
        ia_resumo = f"IA sentimento: {sentimento} ({score:.2f})."
        if score >= CONFIG.sentiment_min_score:
            if signal == "BUY" and sentimento == "NEGATIVE":
                ia_bloqueio = "IA bloqueou BUY por sentimento NEGATIVE forte."
                signal = None
            elif signal == "SELL" and sentimento == "POSITIVE":
                ia_bloqueio = "IA bloqueou SELL por sentimento POSITIVE forte."
                signal = None
            elif signal:
                motivos_tecnicos.append(f"IA nao bloqueou a entrada: {sentimento} ({score:.2f}).")
        elif signal:
            motivos_tecnicos.append(f"IA ignorada por score baixo: {sentimento} ({score:.2f}).")

    contexto = {
        "price": price,
        "rsi": rsi,
        "ema20": ema20,
        "ema50": ema50,
        "macd": macd_value,
        "macd_signal": macd_signal,
        "trend_strength_points": trend_strength_points,
        "suporte": suporte,
        "resistencia": resistencia,
        "bos_buy": bos_buy,
        "bos_sell": bos_sell,
        "sweep_buy": liquidity_sweep_buy,
        "sweep_sell": liquidity_sweep_sell,
        "ia": resultado_ia,
        "ia_resumo": ia_bloqueio or ia_resumo,
        "motivos_tecnicos": motivos_tecnicos,
        "score_tecnico": score_tecnico,
        "score_tecnico_total": score_tecnico_total,
        "noticias_status": dict(LAST_NEWS_STATUS),
    }

    return signal, contexto


# =========================
# ORDENS
# =========================


def enviar_ordem(symbol: str, signal: str, tick: Any, info: Any, contexto: dict[str, Any]) -> bool:
    point = float(info.point)
    digits = int(info.digits)
    spread_points = (float(tick.ask) - float(tick.bid)) / point
    broker_stop_points = max(
        float(getattr(info, "trade_stops_level", 0) or 0),
        float(getattr(info, "trade_freeze_level", 0) or 0),
    )
    min_stop_points = broker_stop_points + CONFIG.stop_buffer_points
    sl_points = max(CONFIG.sl_points, min_stop_points)
    tp_points = max(CONFIG.tp_points, sl_points * CONFIG.reward_risk_ratio, min_stop_points)

    if signal == "BUY":
        order_type = mt5.ORDER_TYPE_BUY
        price_order = float(tick.ask)
        sl = float(tick.bid) - sl_points * point
        tp = price_order + tp_points * point
    else:
        order_type = mt5.ORDER_TYPE_SELL
        price_order = float(tick.bid)
        sl = float(tick.ask) + sl_points * point
        tp = price_order - tp_points * point

    volume, risco_planejado = calcular_volume_por_risco(symbol, signal, price_order, sl, info)
    risco_real = mt5.order_calc_profit(order_type, symbol, volume, price_order, sl)
    retorno_real = mt5.order_calc_profit(order_type, symbol, volume, price_order, tp)
    risco_real_abs = abs(float(risco_real or 0.0))
    retorno_real_abs = abs(float(retorno_real or 0.0))
    rr_real = retorno_real_abs / risco_real_abs if risco_real_abs else CONFIG.reward_risk_ratio
    win_rate_minimo = breakeven_win_rate(rr_real)

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": volume,
        "type": order_type,
        "price": arredondar_preco(price_order, digits),
        "sl": arredondar_preco(sl, digits),
        "tp": arredondar_preco(tp, digits),
        "deviation": 20,
        "magic": CONFIG.magic,
        "comment": "ROBO IA SMC ADV",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    titulo = "ORDEM DE TESTE" if contexto.get("teste") else "SINAL SMC DETECTADO"
    motivos = contexto.get("motivos_tecnicos") or ["Ordem manual de teste; nao veio da estrategia."]
    motivo_tecnico = " | ".join(str(item) for item in motivos[:6])
    noticias = contexto.get("noticias_status") or LAST_NEWS_STATUS
    noticias_resumo = f"{noticias.get('status')} - {noticias.get('summary')} ({noticias.get('source')})"
    setup_quality = "ALTA" if contexto.get("score_tecnico", 0) >= 5 else "TESTE" if contexto.get("teste") else "MODERADA"
    linhas: list[str] = [
        f"RELATORIO DE ENTRADA - {titulo}",
        f"Gerado em: {formatar_horario()}",
        "",
    ]
    linhas += telegram_section(
        "DECISAO",
        [
            f"Ativo: {symbol}",
            f"Direcao: {direcao_pt(signal)}",
            f"Qualidade do setup: {setup_quality}",
            f"Modo: {'SIMULACAO' if CONFIG.dry_run else 'REAL'}",
        ],
    )
    linhas += telegram_section(
        "EXECUCAO",
        [
            f"Entrada: {request['price']}",
            f"Lote: {volume}",
            f"Stop Loss: {request['sl']} ({sl_points:.0f} pips)",
            f"Take Profit: {request['tp']} ({tp_points:.0f} pips)",
            f"Spread atual: {spread_points:.1f} pips",
            f"Stop minimo broker: {broker_stop_points:.0f} pips",
        ],
    )
    linhas += telegram_section(
        "RISCO",
        [
            f"Risco estimado: {risco_real_abs:.2f} ({CONFIG.risk_percent:.2f}% alvo)",
            f"Retorno alvo: {retorno_real_abs:.2f}",
            f"R:R planejado: 1:{rr_real:.2f}",
            f"Win rate minimo p/ breakeven: {win_rate_minimo:.1f}%",
            f"Lote automatico por risco: {'SIM' if CONFIG.use_risk_lot else 'NAO'}",
        ],
    )
    linhas += telegram_section(
        "TESE TECNICA",
        [
            f"Score tecnico: {contexto.get('score_tecnico', 0)}/{contexto.get('score_tecnico_total', 6)}",
            f"Motivo: {motivo_tecnico}",
            f"RSI: {contexto['rsi']:.2f}",
            f"Forca tendencia: {contexto['trend_strength_points']:.1f} pips",
            f"BOS: compra={contexto['bos_buy']} venda={contexto['bos_sell']}",
            f"Sweep: compra={contexto['sweep_buy']} venda={contexto['sweep_sell']}",
        ],
    )
    linhas += telegram_section(
        "IA E NOTICIAS",
        [
            f"Sentimento: {contexto.get('ia_resumo', 'IA sem leitura neste ciclo.')}",
            f"Calendario: {noticias_resumo}",
        ],
    )
    linhas += telegram_section(
        "REGISTRO",
        [
            f"Planilha: {reports_path(CONFIG.trade_log_file)}",
            "Observacao: decisao automatica do robo, nao recomendacao financeira.",
        ],
    )
    mensagem = "\n".join(linhas).strip()

    enviar_telegram(mensagem)

    if CONFIG.dry_run:
        agora = datetime.now()
        registrar_operacao(
            {
                "event_id": f"OPEN-SIM-{agora.strftime('%Y%m%d%H%M%S')}",
                "event_type": "OPEN_SIMULATED",
                "date": agora.strftime("%Y-%m-%d"),
                "time": agora.strftime("%H:%M:%S"),
                "symbol": symbol,
                "direction": direcao_pt(signal),
                "status": "SIMULADA",
                "reason": titulo,
                "volume": volume,
                "entry_price": request["price"],
                "sl": request["sl"],
                "tp": request["tp"],
                "risk_money": f"{risco_real_abs:.2f}",
                "target_money": f"{retorno_real_abs:.2f}",
                "rr": f"1:{rr_real:.2f}",
                "win_rate_min": f"{win_rate_minimo:.1f}%",
                "score_tecnico": f"{contexto.get('score_tecnico', 0)}/{contexto.get('score_tecnico_total', 6)}",
                "ia": contexto.get("ia_resumo", ""),
                "noticias": noticias_resumo,
                "motivo_tecnico": motivo_tecnico,
                "mode": "SIMULACAO",
            }
        )
        log.info("[DRY_RUN] Ordem simulada: %s", request)
        return True

    result = mt5.order_send(request)
    log.info("Resultado da ordem: %s", result)

    if not result or result.retcode != mt5.TRADE_RETCODE_DONE:
        agora = datetime.now()
        registrar_operacao(
            {
                "event_id": f"REJECTED-{agora.strftime('%Y%m%d%H%M%S')}",
                "event_type": "REJECTED",
                "date": agora.strftime("%Y-%m-%d"),
                "time": agora.strftime("%H:%M:%S"),
                "symbol": symbol,
                "direction": direcao_pt(signal),
                "status": "RECUSADA",
                "reason": str(result),
                "volume": volume,
                "entry_price": request["price"],
                "sl": request["sl"],
                "tp": request["tp"],
                "risk_money": f"{risco_real_abs:.2f}",
                "target_money": f"{retorno_real_abs:.2f}",
                "rr": f"1:{rr_real:.2f}",
                "win_rate_min": f"{win_rate_minimo:.1f}%",
                "score_tecnico": f"{contexto.get('score_tecnico', 0)}/{contexto.get('score_tecnico_total', 6)}",
                "ia": contexto.get("ia_resumo", ""),
                "noticias": noticias_resumo,
                "motivo_tecnico": motivo_tecnico,
                "mode": "REAL",
            }
        )
        enviar_telegram(
            "\n".join(
                [
                    "ORDEM RECUSADA",
                    f"Hora: {formatar_horario()}",
                    f"Ativo: {symbol}",
                    f"Ordem: {direcao_pt(signal)}",
                    f"Preco tentado: {request['price']}",
                    f"Resultado: {result}",
                ]
            )
        )
        return False

    agora = datetime.now()
    account = mt5.account_info()
    registrar_operacao(
        {
            "event_id": f"OPEN-{result.order or result.deal or agora.strftime('%Y%m%d%H%M%S')}",
            "event_type": "OPEN",
            "date": agora.strftime("%Y-%m-%d"),
            "time": agora.strftime("%H:%M:%S"),
            "symbol": symbol,
            "ticket": result.order or result.deal,
            "direction": direcao_pt(signal),
            "status": "ABERTA",
            "reason": titulo,
            "volume": volume,
            "entry_price": request["price"],
            "sl": request["sl"],
            "tp": request["tp"],
            "balance": f"{float(account.balance):.2f}" if account else "",
            "risk_money": f"{risco_real_abs:.2f}",
            "target_money": f"{retorno_real_abs:.2f}",
            "rr": f"1:{rr_real:.2f}",
            "win_rate_min": f"{win_rate_minimo:.1f}%",
            "score_tecnico": f"{contexto.get('score_tecnico', 0)}/{contexto.get('score_tecnico_total', 6)}",
            "ia": contexto.get("ia_resumo", ""),
            "noticias": noticias_resumo,
            "motivo_tecnico": motivo_tecnico,
            "mode": "REAL",
        }
    )

    enviar_telegram(
        "\n".join(
            [
                "CONFIRMACAO DE EXECUCAO",
                f"Gerado em: {formatar_horario()}",
                "",
                "[ORDEM]",
                f"Ativo: {symbol}",
                f"Direcao: {direcao_pt(signal)}",
                f"Lote: {volume}",
                f"Entrada: {request['price']}",
                f"Stop Loss: {request['sl']}",
                f"Take Profit: {request['tp']}",
                f"Ticket: {result.order}",
                "",
                "[GESTAO]",
                f"Risco estimado: {risco_real_abs:.2f}",
                f"Retorno alvo: {retorno_real_abs:.2f}",
                f"R:R: 1:{rr_real:.2f}",
            ]
        )
    )
    return True


# =========================
# LOOP
# =========================


def total_posicoes_abertas_do_robo(mercados: list[MarketConfig]) -> int:
    return sum(len(posicoes_do_robo(mercado.symbol)) for mercado in mercados)


def analisar_mercado(mercado: MarketConfig, sentiment_model: Any | None) -> dict[str, Any] | None:
    info = selecionar_simbolo(mercado.symbol)
    if info is None:
        return None

    if posicoes_do_robo(mercado.symbol):
        log.info("%s ignorado: ja existe posicao aberta do robo.", mercado.symbol)
        return None

    tick = mt5.symbol_info_tick(mercado.symbol)
    if tick is None:
        log.warning("%s ignorado: tick indisponivel.", mercado.symbol)
        return None

    spread_points = (float(tick.ask) - float(tick.bid)) / float(info.point)
    log.info("%s | Spread %.1f pips | Limite %.1f", mercado.symbol, spread_points, mercado.spread_limit_points)
    if spread_points > mercado.spread_limit_points:
        log.info("%s ignorado: spread acima do limite.", mercado.symbol)
        return None

    resultado_ia = analisar_sentimento(sentiment_model, mercado.yf_ticker)
    df = baixar_dados(mercado.yf_ticker)
    if df is None:
        return None

    df = calcular_indicadores(df)
    signal, contexto = gerar_sinal(df, float(info.point), resultado_ia)

    log.info(
        "%s | Preco %.2f | RSI %.2f | EMA20 %.2f | EMA50 %.2f | MACD %.2f/%.2f",
        mercado.symbol,
        contexto.get("price", 0),
        contexto.get("rsi", 0),
        contexto.get("ema20", 0),
        contexto.get("ema50", 0),
        contexto.get("macd", 0),
        contexto.get("macd_signal", 0),
    )
    log.info(
        "%s | SMC BOS buy=%s sell=%s | Sweep buy=%s sell=%s | Sinal=%s",
        mercado.symbol,
        contexto.get("bos_buy"),
        contexto.get("bos_sell"),
        contexto.get("sweep_buy"),
        contexto.get("sweep_sell"),
        signal,
    )

    if signal is None:
        return None

    spread_score = 0.0
    if mercado.spread_limit_points > 0:
        spread_score = max(0.0, (mercado.spread_limit_points - spread_points) / mercado.spread_limit_points) * 2.0
    trend_score = min(
        float(contexto.get("trend_strength_points", 0.0)) / max(CONFIG.min_trend_strength_points, 1.0),
        2.0,
    )
    rank_score = float(contexto.get("score_tecnico", 0.0)) + spread_score + trend_score

    contexto["symbol"] = mercado.symbol
    contexto["yf_ticker"] = mercado.yf_ticker
    contexto["spread_points"] = spread_points
    contexto["spread_limit_points"] = mercado.spread_limit_points
    contexto["rank_score"] = rank_score
    contexto["motivos_tecnicos"] = [
        f"Scanner selecionou {mercado.symbol}: score {rank_score:.2f}, spread {spread_points:.1f} pips.",
        *contexto.get("motivos_tecnicos", []),
    ]

    return {
        "mercado": mercado,
        "info": info,
        "tick": tick,
        "signal": signal,
        "contexto": contexto,
        "rank_score": rank_score,
    }


def executar_ciclo(sentiment_model: Any | None) -> None:
    global TEST_ORDER_DONE

    if not conectar_mt5():
        return

    try:
        mercados = mercados_configurados()
        log.info("Scanner ativo: %s mercado(s).", len(mercados))

        for mercado in mercados:
            info = selecionar_simbolo(mercado.symbol)
            if info is None:
                continue
            verificar_resultados_fechados(mercado.symbol, info)
            gerenciar_posicoes_abertas(mercado.symbol, info)

        if total_posicoes_abertas_do_robo(mercados) >= CONFIG.max_open_positions:
            log.info("Limite de posicoes abertas atingido: %s", CONFIG.max_open_positions)
            return

        if risco_diario_bloqueado(None):
            log.info("Risco diario bloqueou novas entradas.")
            return

        if verificar_noticias_fortes():
            log.info("Mercado bloqueado por noticia forte.")
            enviar_telegram("MERCADO PERIGOSO - noticia forte detectada")
            return

        if CONFIG.test_order:
            if CONFIG.test_order not in {"BUY", "SELL"}:
                log.warning("TEST_ORDER invalido: use BUY ou SELL.")
                return
            if TEST_ORDER_DONE:
                log.info("Ordem de teste ja foi enviada nesta execucao.")
                return

            mercado = mercados[0]
            info = selecionar_simbolo(mercado.symbol)
            if info is None:
                return
            tick = mt5.symbol_info_tick(mercado.symbol)
            if tick is None:
                log.warning("Tick indisponivel para TEST_ORDER em %s.", mercado.symbol)
                return

            contexto_teste = {
                "teste": True,
                "rsi": 0.0,
                "trend_strength_points": 0.0,
                "bos_buy": CONFIG.test_order == "BUY",
                "bos_sell": CONFIG.test_order == "SELL",
                "sweep_buy": False,
                "sweep_sell": False,
                "score_tecnico": 0,
                "score_tecnico_total": 6,
                "motivos_tecnicos": ["Ordem forcada por TEST_ORDER para teste em demo."],
                "ia_resumo": "IA ignorada no modo TEST_ORDER.",
                "noticias_status": dict(LAST_NEWS_STATUS),
            }
            log.warning("Modo TEST_ORDER ativo: enviando %s sem esperar sinal SMC.", CONFIG.test_order)
            enviar_ordem(mercado.symbol, CONFIG.test_order, tick, info, contexto_teste)
            TEST_ORDER_DONE = True
            return

        candidatos: list[dict[str, Any]] = []
        for mercado in mercados:
            candidato = analisar_mercado(mercado, sentiment_model)
            if candidato is not None:
                candidatos.append(candidato)

        if not candidatos:
            log.info("Scanner: nenhum mercado com entrada valida neste ciclo.")
            return

        melhor = max(candidatos, key=lambda item: float(item["rank_score"]))
        mercado = melhor["mercado"]
        contexto = melhor["contexto"]
        contexto["motivos_tecnicos"] = [
            f"Melhor setup entre {len(mercados)} mercado(s) analisados.",
            *contexto.get("motivos_tecnicos", []),
        ]

        log.info(
            "Scanner escolheu %s | sinal=%s | rank=%.2f",
            mercado.symbol,
            melhor["signal"],
            float(melhor["rank_score"]),
        )
        enviar_ordem(mercado.symbol, melhor["signal"], melhor["tick"], melhor["info"], contexto)

    finally:
        mt5.shutdown()


def main() -> None:
    mercados = mercados_configurados()
    mercados_resumo = ", ".join(f"{m.symbol}/{m.yf_ticker}" for m in mercados[:8])
    if len(mercados) > 8:
        mercados_resumo += f" +{len(mercados) - 8}"

    log.info("Robo iniciado | mercados=%s | dry_run=%s", len(mercados), CONFIG.dry_run)
    inicializar_relatorios()
    enviar_telegram(
        "\n".join(
            [
                "STATUS OPERACIONAL - SMC AI TRADER",
                f"Gerado em: {formatar_horario()}",
                "",
                "[AMBIENTE]",
                f"Scanner mercados: {len(mercados)}",
                f"Lista: {mercados_resumo}",
                f"Modo: {'SIMULACAO' if CONFIG.dry_run else 'REAL'}",
                f"Teste forcado: {CONFIG.test_order or 'DESLIGADO'}",
                f"Max posicoes abertas: {CONFIG.max_open_positions}",
                "",
                "[RISCO]",
                f"Lote por risco: {'SIM' if CONFIG.use_risk_lot else 'NAO'}",
                f"Lote fixo base: {CONFIG.lot}",
                f"Risco por trade: {CONFIG.risk_percent:.2f}%",
                f"R:R alvo: 1:{CONFIG.reward_risk_ratio:.2f}",
                f"Win rate minimo: {breakeven_win_rate(CONFIG.reward_risk_ratio):.1f}%",
                f"Limite perda diaria: {CONFIG.max_daily_loss_percent:.2f}%",
                f"Max trades/dia: {CONFIG.max_trades_per_day}",
                "",
                "[INTELIGENCIA]",
                f"IA sentimento: {'LIGADA' if CONFIG.use_ai_sentiment else 'DESLIGADA'}",
                f"Filtro noticias: {'LIGADO' if CONFIG.block_news else 'DESLIGADO'}",
                f"Moedas noticia: {CONFIG.news_currencies}",
                "",
                "[RELATORIOS]",
                f"Planilha operacoes: {reports_path(CONFIG.trade_log_file)}",
                f"Resumo diario: {reports_path(CONFIG.daily_report_file)}",
                "Telegram profissional: ATIVO",
            ]
        )
    )

    sentiment_model = carregar_sentiment_pipeline()

    while True:
        inicio = datetime.now()
        log.info("Novo ciclo: %s", inicio.strftime("%Y-%m-%d %H:%M:%S"))

        try:
            executar_ciclo(sentiment_model)
        except KeyboardInterrupt:
            log.info("Robo interrompido pelo usuario.")
            break
        except Exception as erro:
            log.exception("Erro inesperado no ciclo: %s", erro)
            enviar_telegram(f"ERRO NO ROBO\n{erro}")

        time.sleep(CONFIG.loop_seconds)


if __name__ == "__main__":
    main()






