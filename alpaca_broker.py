"""
===============================================================================
MODULE BROKER ALPACA MARKETS (REST API v2 — PAPER & LIVE TRADING)
XGBoost Stock Predictor Pro - Clean Architecture
===============================================================================
Module Python pur (sans dépendance à Streamlit) gérant :
1. Persistance multi-emplacements de `AlpacaConfig` (avec repli sur variables
   d'environnement Docker : ALPACA_API_KEY, ALPACA_SECRET_KEY, ALPACA_PAPER).
2. Normalisation des symboles (NASDAQ:AAPL -> AAPL, BRK-B -> BRK.B) et contrôle
   de compatibilité marchés US.
3. Client REST Alpaca v2 (`AlpacaBrokerClient`) thread-safe :
   - Compte, positions ouvertes, ordres, exécutions (FILL), historique d'équité
   - Passage d'ordres (BUY / SELL, Market / Limit) avec polling rapide du fill
   - Fermeture de position, liquidation totale (Kill-Switch), annulation d'ordres
   - Initialisation / remise à zéro fictive à 100 000 € (Paper Trading)
   - Miroir complet Alpaca (P/L, volumes traités, achats/ventes par titre)
   - Synchronisation miroir avec `portfolio.json` en préservant SL/TP locaux.
===============================================================================
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    import requests as _requests
except Exception:
    _requests = None


NON_US_EXCHANGE_SUFFIXES = (
    ".PA",
    ".DE",
    ".L",
    ".SW",
    ".MI",
    ".MC",
    ".AS",
    ".BR",
    ".TO",
    ".HK",
    ".T",
    ".SS",
    ".SZ",
)

ALPACA_TERMINAL_FAILURE_STATUSES = (
    "rejected",
    "canceled",
    "expired",
    "suspended",
)


def _get_persistent_alpaca_dirs() -> List[str]:
    """Retourne les dossiers persistants (XGBOOST_PORTFOLIO_DIR, ~/.xgboost_trader, ./data)."""
    dirs: List[str] = []
    env_dir = os.environ.get("XGBOOST_PORTFOLIO_DIR", "").strip()
    if env_dir:
        dirs.append(os.path.abspath(env_dir))
    try:
        user_home = os.path.expanduser("~")
        if user_home and user_home != "~":
            dirs.append(os.path.join(user_home, ".xgboost_trader"))
    except Exception:
        pass
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dirs.append(os.path.join(base_dir, "data"))

    unique: List[str] = []
    seen = set()
    for d in dirs:
        norm = os.path.normcase(os.path.abspath(d))
        if norm not in seen:
            seen.add(norm)
            unique.append(os.path.abspath(d))
    return unique


def _get_default_alpaca_file() -> str:
    for target_dir in _get_persistent_alpaca_dirs():
        try:
            os.makedirs(target_dir, exist_ok=True)
            return os.path.join(target_dir, "alpaca_config.json")
        except Exception:
            continue
    return "alpaca_config.json"


ALPACA_CONFIG_FILE = _get_default_alpaca_file()


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        return float(val)
    except Exception:
        return default


def _parse_bool_env(val: str, default: bool = True) -> bool:
    s = str(val or "").strip().lower()
    if not s:
        return default
    if s in ("0", "false", "no", "non", "live", "off"):
        return False
    if s in ("1", "true", "yes", "oui", "paper", "on"):
        return True
    return default


@dataclass
class AlpacaConfig:
    """Configuration de connexion à l'API Alpaca Markets (Paper ou Live)."""

    enabled: bool = False
    paper: bool = True
    api_key: str = ""
    secret_key: str = ""
    initial_capital: float = 100000.0
    display_currency: str = "€"
    sync_portfolio_on_trade: bool = True
    default_time_in_force: str = "day"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "AlpacaConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in (data or {}).items() if k in valid_fields}
        if "initial_capital" in filtered:
            cap = _safe_float(filtered["initial_capital"], 100000.0)
            filtered["initial_capital"] = cap if cap > 0 else 100000.0
        if "display_currency" in filtered:
            cur = str(filtered["display_currency"] or "€").strip()
            filtered["display_currency"] = cur if cur in ("€", "$") else "€"
        if "default_time_in_force" in filtered:
            tif = str(filtered["default_time_in_force"] or "day").strip().lower()
            filtered["default_time_in_force"] = tif if tif in ("day", "gtc", "ioc", "fok") else "day"
        return cls(**filtered)

    def resolve_with_env(self) -> "AlpacaConfig":
        """Complète les champs vides depuis les variables d'environnement."""
        data = self.to_dict()
        if not str(data.get("api_key") or "").strip():
            env_key = os.environ.get("ALPACA_API_KEY", "").strip()
            if env_key:
                data["api_key"] = env_key
        if not str(data.get("secret_key") or "").strip():
            env_sec = os.environ.get("ALPACA_SECRET_KEY", "").strip()
            if env_sec:
                data["secret_key"] = env_sec

        env_paper = os.environ.get("ALPACA_PAPER", "").strip()
        if env_paper and "paper" in data:
            # Ne remplace le mode que si aucune clé n'était encore enregistrée localement
            if not str(self.api_key or "").strip():
                data["paper"] = _parse_bool_env(env_paper, default=bool(data["paper"]))

        env_cap = os.environ.get("ALPACA_INITIAL_CAPITAL", "").strip()
        if env_cap and abs(_safe_float(data.get("initial_capital"), 100000.0) - 100000.0) < 0.01:
            parsed_cap = _safe_float(env_cap, 100000.0)
            if parsed_cap > 0:
                data["initial_capital"] = parsed_cap

        env_cur = os.environ.get("ALPACA_DISPLAY_CURRENCY", "").strip()
        if env_cur in ("€", "$") and not str(self.api_key or "").strip():
            data["display_currency"] = env_cur

        return AlpacaConfig.from_dict(data)

    def base_url(self) -> str:
        return "https://paper-api.alpaca.markets" if self.paper else "https://api.alpaca.markets"

    def dashboard_url(self) -> str:
        return (
            "https://app.alpaca.markets/paper/dashboard/overview"
            if self.paper
            else "https://app.alpaca.markets/live/dashboard/overview"
        )

    def login_url(self) -> str:
        return "https://app.alpaca.markets/login"

    def website_url(self) -> str:
        return "https://alpaca.markets/"

    def is_configured(self) -> bool:
        resolved = self.resolve_with_env()
        return bool(resolved.api_key.strip() and resolved.secret_key.strip())

    def is_active(self) -> bool:
        return bool(self.enabled and self.is_configured())


def save_alpaca_config(
    config: AlpacaConfig,
    filepath: str = ALPACA_CONFIG_FILE,
) -> None:
    """Sauvegarde atomique multi-emplacements de la configuration Alpaca."""
    targets = [filepath]
    if filepath == ALPACA_CONFIG_FILE:
        for d in _get_persistent_alpaca_dirs():
            p = os.path.join(d, "alpaca_config.json")
            if os.path.normcase(os.path.abspath(p)) != os.path.normcase(os.path.abspath(filepath)):
                targets.append(p)
    payload = config.to_dict()
    payload["_updated_at"] = time.time()
    for target in targets:
        try:
            parent = os.path.dirname(os.path.abspath(target))
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp_path = f"{target}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, target)
        except Exception:
            pass


def load_alpaca_config(filepath: str = ALPACA_CONFIG_FILE) -> AlpacaConfig:
    """Charge la configuration Alpaca la plus récente parmi les emplacements persistants."""
    candidates = [filepath]
    if filepath == ALPACA_CONFIG_FILE:
        for d in _get_persistent_alpaca_dirs():
            candidates.append(os.path.join(d, "alpaca_config.json"))
        candidates.append("alpaca_config.json")

    best_data = None
    best_score = (-1.0, -1.0)
    for path in candidates:
        if path and os.path.exists(path):
            try:
                mtime = os.path.getmtime(path)
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    continue
                upd = _safe_float(data.get("_updated_at"), 0.0)
                score = (upd, mtime)
                if score >= best_score:
                    best_score = score
                    best_data = data
            except Exception:
                continue
    if best_data is not None:
        return AlpacaConfig.from_dict(best_data)
    return AlpacaConfig()


# =============================================================================
# NORMALISATION DES SYMBOLES POUR ALPACA
# =============================================================================

def normalize_symbol_for_alpaca(symbol: str) -> str:
    """
    Convertit un symbole Google/Yahoo Finance en symbole Alpaca Markets :
    - 'NASDAQ:AAPL' / 'NYSE:BRK-B' -> 'AAPL' / 'BRK.B'
    - 'BRK-B' / 'BF-B' -> 'BRK.B' / 'BF.B'
    """
    raw = str(symbol or "").strip().upper()
    if not raw:
        return ""
    if ":" in raw:
        prefix, rest = raw.split(":", 1)
        if prefix in ("NASDAQ", "NYSE", "AMEX", "ARCA", "BATS", "IEX"):
            raw = rest.strip()
    if any(raw.endswith(suf) for suf in NON_US_EXCHANGE_SUFFIXES):
        return raw
    if "-" in raw:
        base, suffix = raw.rsplit("-", 1)
        if base and len(suffix) == 1 and suffix.isalpha():
            raw = f"{base}.{suffix}"
    return raw


def is_likely_alpaca_supported(symbol: str) -> Tuple[bool, str]:
    """Vérifie si le symbole est compatible avec le trading US d'Alpaca."""
    norm = normalize_symbol_for_alpaca(symbol)
    if not norm:
        return False, "Symbole boursier vide."
    for suf in NON_US_EXCHANGE_SUFFIXES:
        if norm.endswith(suf):
            return (
                False,
                f"Le titre '{norm}' (place hors États-Unis {suf}) n'est pas éligible sur l'API actions US d'Alpaca.",
            )
    return True, ""


# =============================================================================
# TRANSPORT HTTP & PARSING RÉPONSES
# =============================================================================

def _default_http_request(
    method: str,
    url: str,
    headers: Dict[str, str],
    payload: Optional[Dict[str, Any]],
    timeout: float,
) -> Tuple[int, str]:
    method_up = str(method or "GET").upper()
    if _requests is not None:
        resp = _requests.request(
            method=method_up,
            url=url,
            headers=headers,
            json=payload if payload is not None else None,
            timeout=timeout,
        )
        return int(resp.status_code), resp.text

    body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=body_bytes,
        headers=headers,
        method=method_up,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return int(r.status), r.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as err:
        err_body = ""
        try:
            err_body = err.read().decode("utf-8", errors="replace")
        except Exception:
            err_body = str(err)
        return int(err.code), err_body


def _extract_alpaca_error(status_code: int, raw_body: str) -> str:
    try:
        parsed = json.loads(raw_body) if raw_body else {}
        if isinstance(parsed, dict) and parsed.get("message"):
            return f"Alpaca HTTP {status_code}: {parsed['message']}"
    except Exception:
        pass
    snippet = (raw_body or "").strip()[:240]
    return f"Alpaca HTTP {status_code}: {snippet or 'Erreur API'}"


def _format_alpaca_qty(qty: float) -> Tuple[str, bool]:
    """Formate la quantité pour Alpaca et indique si elle est fractionnaire."""
    q = float(qty)
    if q <= 0:
        return "0", False
    rounded_int = round(q)
    if abs(q - rounded_int) < 1e-6:
        return str(int(rounded_int)), False
    txt = f"{q:.6f}".rstrip("0").rstrip(".")
    return txt, True


def _normalize_order_dict(raw: Dict[str, Any]) -> Dict[str, Any]:
    qty = _safe_float(raw.get("qty"), 0.0)
    filled_qty = _safe_float(raw.get("filled_qty"), 0.0)
    filled_avg_price = _safe_float(raw.get("filled_avg_price"), 0.0)
    limit_price = _safe_float(raw.get("limit_price"), 0.0) if raw.get("limit_price") is not None else None
    stop_price = _safe_float(raw.get("stop_price"), 0.0) if raw.get("stop_price") is not None else None
    notional_exec = round(filled_qty * filled_avg_price, 4) if (filled_qty > 0 and filled_avg_price > 0) else 0.0
    return {
        "id": str(raw.get("id") or ""),
        "client_order_id": str(raw.get("client_order_id") or ""),
        "symbol": str(raw.get("symbol") or "").upper(),
        "side": str(raw.get("side") or "").lower(),
        "type": str(raw.get("type") or "market").lower(),
        "time_in_force": str(raw.get("time_in_force") or "day").lower(),
        "status": str(raw.get("status") or "").lower(),
        "qty": qty,
        "filled_qty": filled_qty,
        "filled_avg_price": filled_avg_price,
        "limit_price": limit_price,
        "stop_price": stop_price,
        "notional_executed": notional_exec,
        "created_at": str(raw.get("created_at") or ""),
        "filled_at": str(raw.get("filled_at") or ""),
        "submitted_at": str(raw.get("submitted_at") or ""),
    }


def _normalize_position_dict(raw: Dict[str, Any]) -> Dict[str, Any]:
    qty = _safe_float(raw.get("qty"), 0.0)
    avg_entry = _safe_float(raw.get("avg_entry_price"), 0.0)
    cur_px = _safe_float(raw.get("current_price"), avg_entry)
    mkt_val = _safe_float(raw.get("market_value"), qty * cur_px)
    cost_basis = _safe_float(raw.get("cost_basis"), qty * avg_entry)
    unr_pl = _safe_float(raw.get("unrealized_pl"), mkt_val - cost_basis)
    unr_plpc = _safe_float(raw.get("unrealized_plpc"), 0.0) * 100.0
    intraday_pl = _safe_float(raw.get("unrealized_intraday_pl"), 0.0)
    intraday_plpc = _safe_float(raw.get("unrealized_intraday_plpc"), 0.0) * 100.0
    return {
        "symbol": str(raw.get("symbol") or "").upper(),
        "qty": qty,
        "qty_available": _safe_float(raw.get("qty_available"), qty),
        "side": str(raw.get("side") or "long").lower(),
        "avg_entry_price": avg_entry,
        "current_price": cur_px,
        "lastday_price": _safe_float(raw.get("lastday_price"), cur_px),
        "market_value": mkt_val,
        "cost_basis": cost_basis,
        "unrealized_pl": unr_pl,
        "unrealized_plpc_pct": unr_plpc,
        "unrealized_intraday_pl": intraday_pl,
        "unrealized_intraday_plpc_pct": intraday_plpc,
        "exchange": str(raw.get("exchange") or ""),
    }


def _normalize_fill_dict(raw: Dict[str, Any]) -> Dict[str, Any]:
    qty = _safe_float(raw.get("qty"), 0.0)
    price = _safe_float(raw.get("price"), 0.0)
    return {
        "id": str(raw.get("id") or ""),
        "order_id": str(raw.get("order_id") or ""),
        "transaction_time": str(raw.get("transaction_time") or ""),
        "symbol": str(raw.get("symbol") or "").upper(),
        "side": str(raw.get("side") or "").lower(),
        "qty": qty,
        "price": price,
        "amount": round(qty * price, 4),
        "order_status": str(raw.get("order_status") or "").lower(),
    }


# =============================================================================
# CLIENT BROKER ALPACA MARKETS
# =============================================================================

class AlpacaBrokerClient:
    """Client thread-safe pour l'API REST Alpaca v2 (Paper et Live)."""

    def __init__(
        self,
        config: Optional[AlpacaConfig] = None,
        http_requester: Optional[
            Callable[[str, str, Dict[str, str], Optional[Dict[str, Any]], float], Tuple[int, str]]
        ] = None,
        timeout: float = 10.0,
        fill_poll_attempts: int = 3,
        fill_poll_delay: float = 0.35,
    ) -> None:
        self._lock = threading.RLock()
        self._config: AlpacaConfig = config if config is not None else load_alpaca_config()
        self._http = http_requester or _default_http_request
        self._timeout = float(timeout)
        self._fill_poll_attempts = max(0, int(fill_poll_attempts))
        self._fill_poll_delay = max(0.0, float(fill_poll_delay))
        self._api_log: List[Dict[str, Any]] = []
        self._orders_count: int = 0
        self._errors_count: int = 0
        self._last_order_at: Optional[str] = None

    def get_config(self) -> AlpacaConfig:
        with self._lock:
            return AlpacaConfig.from_dict(self._config.to_dict())

    def update_config(self, config: AlpacaConfig, persist: bool = True) -> None:
        with self._lock:
            self._config = AlpacaConfig.from_dict(config.to_dict())
        if persist:
            save_alpaca_config(self._config)

    def is_active(self) -> bool:
        return self.get_config().is_active()

    def _record_log(
        self,
        action: str,
        symbol: str,
        ok: bool,
        detail: str,
        order_id: str = "",
        source: str = "SYSTEM",
    ) -> None:
        entry = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source": source,
            "action": action,
            "symbol": symbol,
            "status": "✅ OK" if ok else "❌ ERREUR",
            "order_id": order_id,
            "detail": detail,
        }
        with self._lock:
            self._api_log.append(entry)
            if len(self._api_log) > 150:
                self._api_log = self._api_log[-150:]
            if not ok:
                self._errors_count += 1

    def get_api_log(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._api_log[-int(limit):])[::-1]

    def get_summary(self) -> Dict[str, Any]:
        with self._lock:
            cfg = self._config.resolve_with_env()
            return {
                "enabled": bool(cfg.enabled),
                "configured": bool(cfg.is_configured()),
                "active": bool(cfg.is_active()),
                "paper": bool(cfg.paper),
                "mode_label": "PAPER (Fictif)" if cfg.paper else "LIVE (Réel)",
                "initial_capital": float(cfg.initial_capital),
                "display_currency": cfg.display_currency,
                "orders_count": self._orders_count,
                "errors_count": self._errors_count,
                "last_order_at": self._last_order_at,
                "dashboard_url": cfg.dashboard_url(),
            }

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
        override_config: Optional[AlpacaConfig] = None,
    ) -> Tuple[bool, Any, str]:
        cfg = (override_config if override_config is not None else self.get_config()).resolve_with_env()
        if not cfg.api_key.strip() or not cfg.secret_key.strip():
            return False, None, "Clés API Alpaca manquantes (API Key ID et Secret Key requis)."

        url = f"{cfg.base_url()}{path}"
        if params:
            clean_params = {k: v for k, v in params.items() if v is not None and v != ""}
            if clean_params:
                url = f"{url}?{urllib.parse.urlencode(clean_params)}"

        headers = {
            "APCA-API-KEY-ID": cfg.api_key.strip(),
            "APCA-API-SECRET-KEY": cfg.secret_key.strip(),
            "Accept": "application/json",
        }
        if payload is not None:
            headers["Content-Type"] = "application/json"

        try:
            status_code, raw_body = self._http(method, url, headers, payload, self._timeout)
        except Exception as exc:
            return False, None, f"Impossible de joindre Alpaca ({cfg.base_url()}) : {exc}"

        if not (200 <= int(status_code) < 300):
            return False, None, _extract_alpaca_error(int(status_code), raw_body)

        if not raw_body or not str(raw_body).strip():
            return True, {}, "OK"
        try:
            return True, json.loads(raw_body), "OK"
        except Exception:
            return True, {"raw": raw_body}, "OK"

    # -------------------------------------------------------------------------
    # Lecture Compte / Positions / Ordres / Fills / Historique
    # -------------------------------------------------------------------------
    def get_account(self, override_config: Optional[AlpacaConfig] = None) -> Tuple[bool, Dict[str, Any], str]:
        ok, data, msg = self._request_json("GET", "/v2/account", override_config=override_config)
        if not ok or not isinstance(data, dict):
            return False, {}, msg

        equity = _safe_float(data.get("equity"), 0.0)
        last_equity = _safe_float(data.get("last_equity"), equity)
        day_pl = equity - last_equity
        day_pl_pct = (day_pl / last_equity * 100.0) if last_equity > 0 else 0.0
        account = {
            "id": str(data.get("id") or ""),
            "account_number": str(data.get("account_number") or ""),
            "status": str(data.get("status") or "").upper(),
            "currency": str(data.get("currency") or "USD").upper(),
            "cash": _safe_float(data.get("cash"), 0.0),
            "equity": equity,
            "buying_power": _safe_float(data.get("buying_power"), 0.0),
            "portfolio_value": _safe_float(data.get("portfolio_value"), equity),
            "last_equity": last_equity,
            "long_market_value": _safe_float(data.get("long_market_value"), 0.0),
            "short_market_value": _safe_float(data.get("short_market_value"), 0.0),
            "day_pl": day_pl,
            "day_pl_pct": day_pl_pct,
            "trading_blocked": bool(data.get("trading_blocked", False)),
            "account_blocked": bool(data.get("account_blocked", False)),
            "pattern_day_trader": bool(data.get("pattern_day_trader", False)),
        }
        return True, account, "Compte Alpaca récupéré."

    def test_connection(self, config: Optional[AlpacaConfig] = None) -> Tuple[bool, Dict[str, Any], str]:
        cfg = (config if config is not None else self.get_config()).resolve_with_env()
        ok, account, msg = self.get_account(override_config=cfg)
        mode_lbl = "PAPER (Fictif)" if cfg.paper else "LIVE (Réel)"
        if ok:
            detail = (
                f"Connexion Alpaca {mode_lbl} réussie — Compte #{account.get('account_number') or 'N/A'} "
                f"({account.get('status')}) | Cash: {account.get('cash', 0.0):,.2f} $ | "
                f"Équité: {account.get('equity', 0.0):,.2f} $"
            )
            self._record_log("TEST_CONNEXION", "", True, detail, source="UI")
            return True, account, detail
        self._record_log("TEST_CONNEXION", "", False, msg, source="UI")
        return False, {}, msg

    def get_positions(self) -> Tuple[bool, List[Dict[str, Any]], str]:
        ok, data, msg = self._request_json("GET", "/v2/positions")
        if not ok:
            return False, [], msg
        if not isinstance(data, list):
            return True, [], "Aucune position."
        positions = [_normalize_position_dict(p) for p in data if isinstance(p, dict)]
        positions.sort(key=lambda x: x["market_value"], reverse=True)
        return True, positions, f"{len(positions)} position(s) récupérée(s)."

    def get_orders(self, status: str = "all", limit: int = 100) -> Tuple[bool, List[Dict[str, Any]], str]:
        ok, data, msg = self._request_json(
            "GET",
            "/v2/orders",
            params={"status": status, "limit": int(limit), "direction": "desc"},
        )
        if not ok:
            return False, [], msg
        if not isinstance(data, list):
            return True, [], "Aucun ordre."
        orders = [_normalize_order_dict(o) for o in data if isinstance(o, dict)]
        return True, orders, f"{len(orders)} ordre(s) récupéré(s)."

    def get_open_orders_summary(self) -> Tuple[bool, Dict[str, Any], str]:
        """Retourne les ordres ouverts/en attente sur Alpaca et les ensembles de symboles BUY/SELL."""
        ok, orders, msg = self.get_orders(status="open", limit=200)
        if not ok:
            return False, {
                "open_orders": [],
                "pending_buy_symbols": set(),
                "pending_sell_symbols": set(),
                "pending_buy_count": 0,
                "pending_sell_count": 0,
            }, msg
        pending_buys = {
            o["symbol"] for o in orders if o.get("side") == "buy" and o.get("symbol")
        }
        protective_stop_orders = [
            o for o in orders
            if o.get("side") == "sell" and o.get("type") in ("stop", "stop_limit")
        ]
        pending_sells = {
            o["symbol"]
            for o in orders
            if o.get("side") == "sell"
            and o.get("symbol")
            and o.get("type") not in ("stop", "stop_limit")
        }
        return True, {
            "open_orders": orders,
            "pending_buy_symbols": pending_buys,
            "pending_sell_symbols": pending_sells,
            "protective_stop_orders": protective_stop_orders,
            "protective_stop_symbols": {o["symbol"] for o in protective_stop_orders if o.get("symbol")},
            "pending_buy_count": len(pending_buys),
            "pending_sell_count": len(pending_sells),
        }, f"{len(orders)} ordre(s) ouvert(s) récupéré(s)."

    def get_clock(self) -> Tuple[bool, Dict[str, Any], str]:
        """Retourne l'état d'ouverture du marché US via `/v2/clock`."""
        ok, data, msg = self._request_json("GET", "/v2/clock")
        if not ok or not isinstance(data, dict):
            return False, {}, msg
        return True, {
            "is_open": bool(data.get("is_open", False)),
            "next_open": str(data.get("next_open") or ""),
            "next_close": str(data.get("next_close") or ""),
            "timestamp": str(data.get("timestamp") or ""),
        }, "Horloge marché Alpaca récupérée."

    def get_fill_activities(self, page_size: int = 100) -> Tuple[bool, List[Dict[str, Any]], str]:
        ok, data, msg = self._request_json(
            "GET",
            "/v2/account/activities",
            params={"activity_types": "FILL", "page_size": int(page_size), "direction": "desc"},
        )
        if not ok:
            return False, [], msg
        if not isinstance(data, list):
            return True, [], "Aucune exécution."
        fills = [_normalize_fill_dict(item) for item in data if isinstance(item, dict)]
        return True, fills, f"{len(fills)} exécution(s) récupérée(s)."

    def get_portfolio_history(
        self,
        period: str = "1M",
        timeframe: str = "1D",
    ) -> Tuple[bool, Dict[str, Any], str]:
        ok, data, msg = self._request_json(
            "GET",
            "/v2/account/portfolio/history",
            params={"period": period, "timeframe": timeframe},
        )
        if not ok or not isinstance(data, dict):
            return False, {}, msg
        timestamps = list(data.get("timestamp") or [])
        equities = list(data.get("equity") or [])
        pls = list(data.get("profit_loss") or [])
        pl_pcts = list(data.get("profit_loss_pct") or [])
        rows: List[Dict[str, Any]] = []
        for idx, ts in enumerate(timestamps):
            eq_val = equities[idx] if idx < len(equities) else None
            if eq_val is None:
                continue
            try:
                dt_str = datetime.fromtimestamp(int(ts)).strftime("%Y-%m-%d %H:%M")
            except Exception:
                dt_str = str(ts)
            pl_val = pls[idx] if idx < len(pls) else 0.0
            pct_val = pl_pcts[idx] if idx < len(pl_pcts) else 0.0
            rows.append({
                "time": dt_str,
                "equity": _safe_float(eq_val, 0.0),
                "profit_loss": _safe_float(pl_val, 0.0),
                "profit_loss_pct": _safe_float(pct_val, 0.0) * 100.0,
            })
        return True, {
            "base_value": _safe_float(data.get("base_value"), 0.0),
            "timeframe": str(data.get("timeframe") or timeframe),
            "rows": rows,
        }, "Historique d'équité Alpaca récupéré."

    # -------------------------------------------------------------------------
    # Exécution d'ordres (BUY / SELL / Fermeture / Kill-Switch)
    # -------------------------------------------------------------------------
    def cancel_order(self, order_id: str, source: str = "SYSTEM") -> Tuple[bool, str]:
        """Annule un ordre ouvert spécifique sur Alpaca via `DELETE /v2/orders/{id}`."""
        oid = str(order_id or "").strip()
        if not oid:
            return False, "ID d'ordre vide."
        ok, _, msg = self._request_json("DELETE", f"/v2/orders/{urllib.parse.quote(oid, safe='')}")
        detail = f"Ordre Alpaca {oid} annulé." if ok else msg
        self._record_log("CANCEL_ORDER", "", ok, detail, order_id=oid, source=source)
        return ok, detail

    def reconcile_before_action(
        self,
        symbol: str,
        action: str,
        requested_qty: float = 0.0,
        local_qty: float = 0.0,
    ) -> Tuple[bool, Dict[str, Any], str]:
        """
        Réconcilie en temps réel la position et les ordres ouverts côté Alpaca
        avant toute nouvelle action (`buy`, `sell`, `partial_sell`).
        Mode fail-closed : en cas d'erreur API Alpaca, bloque l'action et signale
        qu'une vérification / intervention manuelle peut être nécessaire.
        """
        alp_sym = normalize_symbol_for_alpaca(symbol)
        supported, err_sym = is_likely_alpaca_supported(alp_sym)
        if not supported:
            info = {
                "allow": False,
                "code": "UNSUPPORTED_SYMBOL",
                "symbol": alp_sym or str(symbol),
                "reconciliation_failed": False,
                "manual_intervention_required": False,
                "real_qty": 0.0,
                "qty_available": 0.0,
                "effective_qty": 0.0,
                "open_orders": [],
                "blocking_orders": [],
                "discrepancies": [err_sym],
            }
            return False, info, err_sym

        ok_pos, positions, err_pos = self.get_positions()
        if not ok_pos:
            err_msg = f"Réconciliation Alpaca impossible avant {action} {alp_sym} (positions): {err_pos}"
            self._record_log("RECONCILE_FAILED", alp_sym, False, err_msg, source="AUTOPILOT")
            return False, {
                "allow": False,
                "code": "RECONCILE_API_ERROR",
                "symbol": alp_sym,
                "reconciliation_failed": True,
                "manual_intervention_required": True,
                "real_qty": 0.0,
                "qty_available": 0.0,
                "effective_qty": 0.0,
                "open_orders": [],
                "blocking_orders": [],
                "discrepancies": [err_pos],
            }, err_msg

        ok_ord, open_orders, err_ord = self.get_orders(status="open", limit=200)
        if not ok_ord:
            err_msg = f"Réconciliation Alpaca impossible avant {action} {alp_sym} (ordres ouverts): {err_ord}"
            self._record_log("RECONCILE_FAILED", alp_sym, False, err_msg, source="AUTOPILOT")
            return False, {
                "allow": False,
                "code": "RECONCILE_API_ERROR",
                "symbol": alp_sym,
                "reconciliation_failed": True,
                "manual_intervention_required": True,
                "real_qty": 0.0,
                "qty_available": 0.0,
                "effective_qty": 0.0,
                "open_orders": [],
                "blocking_orders": [],
                "discrepancies": [err_ord],
            }, err_msg

        real_pos = next((p for p in positions if p.get("symbol") == alp_sym), None)
        real_qty = _safe_float(real_pos.get("qty"), 0.0) if real_pos else 0.0
        qty_available = _safe_float(real_pos.get("qty_available"), real_qty) if real_pos else 0.0
        sym_open_orders = [o for o in open_orders if o.get("symbol") == alp_sym]
        open_buys = [o for o in sym_open_orders if o.get("side") == "buy"]
        open_sells = [o for o in sym_open_orders if o.get("side") == "sell"]
        protective_stops = [o for o in open_sells if o.get("type") in ("stop", "stop_limit")]
        active_sells = [o for o in open_sells if o.get("type") not in ("stop", "stop_limit")]

        discrepancies: List[str] = []
        if local_qty > 0 and abs(real_qty - float(local_qty)) > 1e-4:
            discrepancies.append(f"Écart quantité locale ({local_qty:g}) vs Alpaca ({real_qty:g})")
        if real_qty > 0 and (real_qty - qty_available) > 1e-6:
            discrepancies.append(f"Quantité bloquée par ordre(s) ouvert(s) : {real_qty - qty_available:g}/{real_qty:g}")

        act = str(action or "").strip().lower()
        info: Dict[str, Any] = {
            "allow": True,
            "code": "OK",
            "symbol": alp_sym,
            "reconciliation_failed": False,
            "manual_intervention_required": False,
            "real_qty": real_qty,
            "qty_available": qty_available,
            "effective_qty": float(requested_qty or 0.0),
            "open_orders": sym_open_orders,
            "protective_stop_orders": protective_stops,
            "needs_cancel_stops_first": False,
            "blocking_orders": [],
            "discrepancies": discrepancies,
        }

        if act == "buy":
            if real_qty > 0:
                msg = f"Achat {alp_sym} bloqué par réconciliation : position déjà ouverte côté Alpaca ({real_qty:g} actions)."
                info.update({"allow": False, "code": "ALREADY_HELD", "effective_qty": 0.0})
                self._record_log("RECONCILE_BLOCKED", alp_sym, False, msg, source="AUTOPILOT")
                return False, info, msg
            if open_buys:
                oid = str(open_buys[0].get("id") or "")
                msg = f"Achat {alp_sym} bloqué par réconciliation : ordre BUY déjà ouvert (ID: {oid})."
                info.update({"allow": False, "code": "DUPLICATE_OPEN_ORDER", "effective_qty": 0.0, "blocking_orders": open_buys})
                self._record_log("RECONCILE_BLOCKED", alp_sym, False, msg, order_id=oid, source="AUTOPILOT")
                return False, info, msg
            if open_sells:
                oid = str(open_sells[0].get("id") or "")
                msg = f"Achat {alp_sym} bloqué : ordre SELL ouvert en conflit côté Alpaca (ID: {oid}). Intervention manuelle requise."
                info.update({
                    "allow": False,
                    "code": "CONFLICTING_OPEN_ORDER",
                    "manual_intervention_required": True,
                    "effective_qty": 0.0,
                    "blocking_orders": open_sells,
                })
                self._record_log("RECONCILE_BLOCKED", alp_sym, False, msg, order_id=oid, source="AUTOPILOT")
                return False, info, msg
            return True, info, f"Réconciliation BUY {alp_sym} OK."

        if act in ("sell", "partial_sell"):
            if real_qty <= 0:
                msg = f"Vente {alp_sym} ignorée après réconciliation : aucune position ouverte sur Alpaca."
                info.update({"allow": False, "code": "POSITION_ALREADY_CLOSED", "effective_qty": 0.0})
                self._record_log("RECONCILE_BLOCKED", alp_sym, False, msg, source="AUTOPILOT")
                return False, info, msg
            if active_sells:
                oid = str(active_sells[0].get("id") or "")
                msg = f"Vente {alp_sym} bloquée par réconciliation : ordre SELL déjà ouvert (ID: {oid}). Doublon évité."
                info.update({"allow": False, "code": "DUPLICATE_OPEN_ORDER", "effective_qty": 0.0, "blocking_orders": active_sells})
                self._record_log("RECONCILE_BLOCKED", alp_sym, False, msg, order_id=oid, source="AUTOPILOT")
                return False, info, msg
            target_qty = real_qty if (act == "sell" or float(requested_qty or 0.0) <= 0) else min(float(requested_qty), real_qty)
            info["effective_qty"] = target_qty
            stop_locked_qty = sum(_safe_float(o.get("qty"), 0.0) for o in protective_stops)
            if (qty_available + 1e-6 < target_qty) or open_buys:
                if protective_stops and not open_buys and (qty_available + stop_locked_qty + 1e-6 >= target_qty):
                    info.update({
                        "allow": True,
                        "code": "OK_CANCEL_PROTECTIVE_STOPS",
                        "needs_cancel_stops_first": True,
                    })
                    return True, info, (
                        f"Réconciliation {act.upper()} {alp_sym} OK : "
                        f"{len(protective_stops)} stop(s) protecteur(s) à annuler avant sortie."
                    )
                msg = (
                    f"Sortie {alp_sym} bloquée : actions verrouillées par des ordres ouverts côté Alpaca "
                    f"(dispo {qty_available:g} / requis {target_qty:g}). Intervention manuelle requise."
                )
                info.update({
                    "allow": False,
                    "code": "SHARES_LOCKED_BY_OPEN_ORDER",
                    "manual_intervention_required": True,
                    "blocking_orders": sym_open_orders,
                })
                self._record_log("RECONCILE_BLOCKED", alp_sym, False, msg, source="AUTOPILOT")
                return False, info, msg
            if protective_stops and act == "sell":
                info["needs_cancel_stops_first"] = True
            return True, info, f"Réconciliation {act.upper()} {alp_sym} OK ({target_qty:g} actions disponibles)."

        return False, {**info, "allow": False, "code": "INVALID_ACTION"}, f"Action de réconciliation invalide : {action}"

    def cancel_protective_stops(self, symbol: str, source: str = "AUTOPILOT") -> Tuple[bool, int, str]:
        """Annule tous les ordres Stop-Loss protecteurs ouverts côté Alpaca pour `symbol`."""
        alp_sym = normalize_symbol_for_alpaca(symbol)
        ok_ord, open_orders, err_ord = self.get_orders(status="open", limit=200)
        if not ok_ord:
            return False, 0, f"Lecture ordres ouverts impossible avant annulation stop {alp_sym}: {err_ord}"
        stops = [
            o for o in open_orders
            if o.get("symbol") == alp_sym
            and o.get("side") == "sell"
            and o.get("type") in ("stop", "stop_limit")
        ]
        if not stops:
            return True, 0, f"Aucun stop protecteur ouvert pour {alp_sym}."
        cancelled = 0
        for st_ord in stops:
            oid = str(st_ord.get("id") or "")
            if not oid:
                continue
            ok_c, msg_c = self.cancel_order(oid, source=source)
            if not ok_c:
                return False, cancelled, f"Échec annulation stop protecteur {alp_sym} ({oid}): {msg_c}"
            cancelled += 1
        return True, cancelled, f"{cancelled} stop(s) protecteur(s) annulé(s) pour {alp_sym}."

    def sync_broker_stop_loss(
        self,
        symbol: str,
        qty: float,
        stop_price: float,
        source: str = "AUTOPILOT",
    ) -> Tuple[bool, str, str]:
        """
        Place ou met à jour de manière idempotente un ordre Stop-Loss GTC natif côté Alpaca.
        Retourne (ok, order_id, message).
        """
        cfg = self.get_config().resolve_with_env()
        if not cfg.is_active():
            return False, "", "Alpaca n'est pas activé ou les clés API sont manquantes."
        alp_sym = normalize_symbol_for_alpaca(symbol)
        supported, err_sym = is_likely_alpaca_supported(alp_sym)
        if not supported:
            return False, "", err_sym
        stop_qty = int(float(qty or 0.0))
        sp = round(float(stop_price or 0.0), 2)
        if stop_qty < 1 or sp <= 0:
            return False, "", f"Paramètres stop invalides pour {alp_sym} (qty={qty}, stop={stop_price})."

        ok_ord, open_orders, err_ord = self.get_orders(status="open", limit=200)
        if not ok_ord:
            return False, "", f"Impossible de vérifier les stops existants pour {alp_sym}: {err_ord}"

        existing_stops = [
            o for o in open_orders
            if o.get("symbol") == alp_sym
            and o.get("side") == "sell"
            and o.get("type") in ("stop", "stop_limit")
        ]
        if len(existing_stops) == 1:
            cur_st = existing_stops[0]
            cur_qty = int(_safe_float(cur_st.get("qty"), 0.0))
            cur_sp = _safe_float(cur_st.get("stop_price"), 0.0)
            if cur_qty == stop_qty and abs(cur_sp - sp) < 0.02:
                return True, str(cur_st.get("id") or ""), "Stop-Loss broker déjà synchronisé."

        for cur_st in existing_stops:
            oid = str(cur_st.get("id") or "")
            if oid:
                ok_c, msg_c = self.cancel_order(oid, source=source)
                if not ok_c:
                    return False, "", f"Échec annulation ancien stop {alp_sym} ({oid}): {msg_c}"

        ok_sub, order, msg_sub = self.submit_order(
            alp_sym,
            "sell",
            stop_qty,
            order_type="stop",
            time_in_force="gtc",
            stop_price=sp,
            source=source,
            prevent_duplicate_open=False,
        )
        if not ok_sub:
            return False, "", msg_sub
        return True, str(order.get("id") or ""), msg_sub

    def _poll_order_fill(self, order_dict: Dict[str, Any]) -> Dict[str, Any]:
        oid = order_dict.get("id")
        if not oid:
            return order_dict
        current = order_dict
        for _ in range(self._fill_poll_attempts):
            if current.get("status") == "filled" and current.get("filled_avg_price", 0.0) > 0:
                break
            if current.get("status") in ("canceled", "expired", "rejected", "suspended"):
                break
            if self._fill_poll_delay > 0:
                time.sleep(self._fill_poll_delay)
            ok_get, raw_get, _ = self._request_json("GET", f"/v2/orders/{urllib.parse.quote(oid, safe='')}")
            if ok_get and isinstance(raw_get, dict):
                current = _normalize_order_dict(raw_get)
        return current

    def submit_order(
        self,
        symbol: str,
        side: str,
        qty: float,
        order_type: str = "market",
        time_in_force: Optional[str] = None,
        limit_price: Optional[float] = None,
        stop_price: Optional[float] = None,
        source: str = "MANUAL",
        prevent_duplicate_open: bool = True,
    ) -> Tuple[bool, Dict[str, Any], str]:
        cfg = self.get_config().resolve_with_env()
        if not cfg.is_active():
            return False, {}, "Alpaca n'est pas activé ou les clés API sont manquantes."

        alp_sym = normalize_symbol_for_alpaca(symbol)
        supported, err_sym = is_likely_alpaca_supported(alp_sym)
        if not supported:
            self._record_log(f"ORDER_{str(side).upper()}", alp_sym or str(symbol), False, err_sym, source=source)
            return False, {}, err_sym

        side_low = str(side or "").strip().lower()
        if side_low not in ("buy", "sell"):
            return False, {}, f"Sens d'ordre invalide : {side} (attendu 'buy' ou 'sell')."

        qty_f = _safe_float(qty, 0.0)
        if qty_f <= 0:
            return False, {}, f"Quantité invalide ({qty}) pour {alp_sym}."

        if prevent_duplicate_open:
            ok_oo, open_orders, _ = self.get_orders(status="open", limit=200)
            if ok_oo:
                for existing_order in open_orders:
                    if existing_order.get("symbol") == alp_sym and existing_order.get("side") == side_low:
                        dup_msg = (
                            f"Ordre {side_low.upper()} déjà en attente sur Alpaca pour {alp_sym} "
                            f"(statut: {existing_order.get('status')}, ID: {existing_order.get('id')}). Doublon bloqué."
                        )
                        self._record_log(
                            "DUPLICATE_BLOCKED",
                            alp_sym,
                            False,
                            dup_msg,
                            order_id=str(existing_order.get("id") or ""),
                            source=source,
                        )
                        return False, existing_order, dup_msg

        qty_str, is_fractional = _format_alpaca_qty(qty_f)
        tif = str(time_in_force or cfg.default_time_in_force or "day").strip().lower()
        if is_fractional:
            tif = "day"  # Exigence Alpaca : les ordres fractionnaires doivent utiliser time_in_force='day'

        otype = str(order_type or "market").strip().lower()
        if otype not in ("market", "limit", "stop", "stop_limit"):
            otype = "market"

        payload: Dict[str, Any] = {
            "symbol": alp_sym,
            "qty": qty_str,
            "side": side_low,
            "type": otype,
            "time_in_force": tif,
        }
        if otype in ("limit", "stop_limit") and limit_price is not None and float(limit_price) > 0:
            payload["limit_price"] = str(round(float(limit_price), 4))
        if otype in ("stop", "stop_limit") and stop_price is not None and float(stop_price) > 0:
            payload["stop_price"] = str(round(float(stop_price), 4))

        ok, raw, msg = self._request_json("POST", "/v2/orders", payload=payload)
        if not ok or not isinstance(raw, dict):
            self._record_log(f"ORDER_{side_low.upper()}", alp_sym, False, msg, source=source)
            return False, {}, msg

        order = self._poll_order_fill(_normalize_order_dict(raw))
        with self._lock:
            self._orders_count += 1
            self._last_order_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        ord_status = str(order.get("status") or "").lower()
        if ord_status in ALPACA_TERMINAL_FAILURE_STATUSES:
            err_detail = (
                f"[ALPACA {'PAPER' if cfg.paper else 'LIVE'}] Ordre {side_low.upper()} {qty_str} {alp_sym} "
                f"{ord_status.upper()} par Alpaca (ID: {order.get('id')}). Intervention manuelle potentiellement requise."
            )
            self._record_log(
                f"ORDER_{side_low.upper()}_FAILED",
                alp_sym,
                False,
                err_detail,
                order_id=order.get("id", ""),
                source=source,
            )
            return False, order, err_detail

        fill_info = (
            f" @ {order['filled_avg_price']:.2f} $"
            if order.get("filled_avg_price", 0.0) > 0
            else ""
        )
        detail = (
            f"[ALPACA {'PAPER' if cfg.paper else 'LIVE'}] {side_low.upper()} {qty_str} {alp_sym} "
            f"({order.get('status')}{fill_info}) | ID: {order.get('id')}"
        )
        self._record_log(f"ORDER_{side_low.upper()}", alp_sym, True, detail, order_id=order.get("id", ""), source=source)
        return True, order, detail

    def close_position(
        self,
        symbol: str,
        qty: Optional[float] = None,
        source: str = "MANUAL",
    ) -> Tuple[bool, Dict[str, Any], str]:
        cfg = self.get_config().resolve_with_env()
        if not cfg.is_active():
            return False, {}, "Alpaca n'est pas activé ou les clés API sont manquantes."

        alp_sym = normalize_symbol_for_alpaca(symbol)
        supported, err_sym = is_likely_alpaca_supported(alp_sym)
        if not supported:
            self._record_log("CLOSE_POSITION", alp_sym or str(symbol), False, err_sym, source=source)
            return False, {}, err_sym

        params: Optional[Dict[str, Any]] = None
        if qty is not None and float(qty) > 0:
            qty_str, _ = _format_alpaca_qty(float(qty))
            params = {"qty": qty_str}

        ok, raw, msg = self._request_json(
            "DELETE",
            f"/v2/positions/{urllib.parse.quote(alp_sym, safe='')}",
            params=params,
        )
        if not ok:
            self._record_log("CLOSE_POSITION", alp_sym, False, msg, source=source)
            return False, {}, msg

        order = _normalize_order_dict(raw) if isinstance(raw, dict) and raw.get("id") else {"symbol": alp_sym, "status": "closed"}
        if order.get("id"):
            order = self._poll_order_fill(order)
        with self._lock:
            self._orders_count += 1
            self._last_order_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        ord_status = str(order.get("status") or "").lower()
        if ord_status in ALPACA_TERMINAL_FAILURE_STATUSES:
            err_detail = (
                f"[ALPACA] Clôture {alp_sym} {ord_status.upper()} par Alpaca "
                f"(ID: {order.get('id') or 'N/A'}). Intervention manuelle requise."
            )
            self._record_log(
                "CLOSE_POSITION_FAILED",
                alp_sym,
                False,
                err_detail,
                order_id=str(order.get("id") or ""),
                source=source,
            )
            return False, order, err_detail

        fill_info = (
            f" @ {order['filled_avg_price']:.2f} $"
            if order.get("filled_avg_price", 0.0) > 0
            else ""
        )
        detail = f"[ALPACA] Position {alp_sym} clôturée ({order.get('status')}{fill_info})"
        self._record_log("CLOSE_POSITION", alp_sym, True, detail, order_id=str(order.get("id") or ""), source=source)
        return True, order, detail

    def cancel_all_orders(self, source: str = "SYSTEM") -> Tuple[bool, str]:
        ok, _, msg = self._request_json("DELETE", "/v2/orders")
        detail = "Tous les ordres ouverts Alpaca annulés." if ok else msg
        self._record_log("CANCEL_ALL_ORDERS", "", ok, detail, source=source)
        return ok, detail

    def close_all_positions(
        self,
        cancel_orders: bool = True,
        source: str = "KILL-SWITCH",
    ) -> Tuple[bool, List[Dict[str, Any]], str]:
        cfg = self.get_config().resolve_with_env()
        if not cfg.is_configured():
            return False, [], "Clés API Alpaca manquantes."

        if cancel_orders:
            self.cancel_all_orders(source=source)

        ok, raw, msg = self._request_json(
            "DELETE",
            "/v2/positions",
            params={"cancel_orders": "true" if cancel_orders else "false"},
        )
        if not ok:
            self._record_log("CLOSE_ALL", "", False, msg, source=source)
            return False, [], msg

        closed_items = list(raw) if isinstance(raw, list) else []
        detail = f"[ALPACA] Liquidation totale exécutée ({len(closed_items)} position(s) traitée(s))."
        self._record_log("CLOSE_ALL", "", True, detail, source=source)
        return True, closed_items, detail

    # -------------------------------------------------------------------------
    # Initialisation compte fictif 100 000 € & Miroir / Synchronisation
    # -------------------------------------------------------------------------
    def initialize_paper_account_100k(
        self,
        target_capital: float = 100000.0,
        display_currency: str = "€",
    ) -> Tuple[bool, Dict[str, Any], str]:
        """
        Initialise le mode Paper Alpaca pour démarrer proprement à 100 000 € fictifs :
        1. Refuse toute exécution sur un compte LIVE (sécurité stricte).
        2. Annule tous les ordres ouverts et clôture toutes les positions sur Alpaca Paper.
        3. Enregistre `initial_capital = 100 000` et la devise d'affichage.
        4. Vérifie le solde réel du compte Paper Alpaca et signale si un Reset du solde
           est nécessaire côté dashboard web Alpaca (l'API REST Alpaca v2 ne fournit pas
           d'endpoint de réinitialisation directe du cash).
        """
        cfg = self.get_config().resolve_with_env()
        if not cfg.paper:
            msg = "Sécurité : l'initialisation à 100 000 € fictifs est strictement réservée au mode Paper Trading."
            self._record_log("INIT_100K", "", False, msg, source="UI")
            return False, {}, msg
        if not cfg.is_configured():
            return False, {}, "Renseignez d'abord votre API Key ID et Secret Key Alpaca."

        ok_close, closed_items, close_msg = self.close_all_positions(cancel_orders=True, source="INIT_100K")
        if not ok_close:
            return False, {}, close_msg

        cap = float(target_capital) if float(target_capital) > 0 else 100000.0
        cur = display_currency if display_currency in ("€", "$") else "€"
        cfg.initial_capital = cap
        cfg.display_currency = cur
        self.update_config(cfg, persist=True)

        # Laisser un léger délai si des positions venaient d'être clôturées
        if closed_items and self._fill_poll_delay > 0:
            time.sleep(min(0.5, self._fill_poll_delay))

        ok_acc, acc, acc_msg = self.get_account(override_config=cfg)
        cash_alp = _safe_float(acc.get("cash"), 0.0) if ok_acc else 0.0
        eq_alp = _safe_float(acc.get("equity"), 0.0) if ok_acc else 0.0
        needs_web_reset = ok_acc and (abs(cash_alp - cap) > 1.0 or abs(eq_alp - cap) > 1.0)

        report = {
            "closed_positions_count": len(closed_items),
            "initial_capital": cap,
            "display_currency": cur,
            "cash_alpaca": cash_alp,
            "equity_alpaca": eq_alp,
            "account_fetched": ok_acc,
            "needs_dashboard_balance_reset": bool(needs_web_reset),
            "dashboard_url": cfg.dashboard_url(),
        }
        if not ok_acc:
            detail = (
                f"Positions Alpaca clôturées ({len(closed_items)}) et référence {cap:,.0f} {cur} enregistrée, "
                f"mais lecture du solde impossible : {acc_msg}"
            )
        elif needs_web_reset:
            detail = (
                f"Ordres annulés & {len(closed_items)} position(s) clôturée(s). Référence fixée à {cap:,.0f} {cur}. "
                f"Solde actuel sur Alpaca Paper : {cash_alp:,.2f} (l'API REST Alpaca ne réinitialise pas le cash : "
                f"utilisez 'Reset Account' / 'Open New Paper Account' à {cap:,.0f} sur votre Dashboard Alpaca si besoin)."
            )
        else:
            detail = (
                f"Compte Alpaca Paper prêt à {cash_alp:,.2f} {cur} "
                f"(0 position ouverte, référence {cap:,.0f} {cur})."
            )
        self._record_log("INIT_100K", "", True, detail, source="UI")
        return True, report, detail

    def get_mirror_snapshot(
        self,
        orders_limit: int = 100,
        fills_limit: int = 100,
    ) -> Tuple[bool, Dict[str, Any], str]:
        """
        Construit un instantané miroir complet d'Alpaca :
        - Compte (cash, équité, pouvoir d'achat, P/L jour, P/L vs capital initial fictif)
        - Positions ouvertes
        - Ordres achetés/vendus & exécutions (FILL)
        - Volumes totaux traités & synthèse P/L réalisée FIFO par action.
        """
        cfg = self.get_config().resolve_with_env()
        ok_acc, account, err_acc = self.get_account(override_config=cfg)
        if not ok_acc:
            return False, {}, err_acc

        ok_pos, positions, err_pos = self.get_positions()
        if not ok_pos:
            return False, {}, err_pos

        ok_ord, orders, err_ord = self.get_orders(status="all", limit=orders_limit)
        if not ok_ord:
            orders = []

        ok_fill, fills, _ = self.get_fill_activities(page_size=fills_limit)
        if not ok_fill:
            fills = []

        # Calcul agrégé des volumes achetés/vendus et du P/L réalisé FIFO depuis les fills (ou ordres exécutés)
        fill_source = fills if fills else [
            {
                "symbol": o["symbol"],
                "side": o["side"],
                "qty": o["filled_qty"],
                "price": o["filled_avg_price"],
                "amount": o["notional_executed"],
                "transaction_time": o.get("filled_at") or o.get("created_at") or "",
            }
            for o in orders
            if o.get("filled_qty", 0.0) > 0 and o.get("filled_avg_price", 0.0) > 0
        ]

        # Tri chronologique croissant pour le calcul FIFO du P/L réalisé
        chrono_fills = sorted(fill_source, key=lambda x: str(x.get("transaction_time") or ""))
        fifo_lots: Dict[str, List[List[float]]] = {}
        per_sym: Dict[str, Dict[str, Any]] = {}

        for fl in chrono_fills:
            sym = str(fl.get("symbol") or "").upper()
            side = str(fl.get("side") or "").lower()
            qty = _safe_float(fl.get("qty"), 0.0)
            px = _safe_float(fl.get("price"), 0.0)
            amt = _safe_float(fl.get("amount"), qty * px)
            if not sym or qty <= 0:
                continue

            rec = per_sym.setdefault(
                sym,
                {
                    "Symbole": sym,
                    "Qté Achetée": 0.0,
                    "Volume Achat": 0.0,
                    "Qté Vendue": 0.0,
                    "Volume Vente": 0.0,
                    "Volume Total": 0.0,
                    "P/L Réalisé": 0.0,
                    "P/L Latent": 0.0,
                },
            )
            if side == "buy":
                rec["Qté Achetée"] += qty
                rec["Volume Achat"] += amt
                rec["Volume Total"] += amt
                fifo_lots.setdefault(sym, []).append([qty, px])
            elif side == "sell":
                rec["Qté Vendue"] += qty
                rec["Volume Vente"] += amt
                rec["Volume Total"] += amt
                rem = qty
                lots = fifo_lots.setdefault(sym, [])
                while rem > 1e-9 and lots:
                    lot_qty, lot_px = lots[0]
                    matched = min(rem, lot_qty)
                    rec["P/L Réalisé"] += matched * (px - lot_px)
                    lot_qty -= matched
                    rem -= matched
                    if lot_qty <= 1e-9:
                        lots.pop(0)
                    else:
                        lots[0][0] = lot_qty

        for p in positions:
            sym = p["symbol"]
            rec = per_sym.setdefault(
                sym,
                {
                    "Symbole": sym,
                    "Qté Achetée": 0.0,
                    "Volume Achat": 0.0,
                    "Qté Vendue": 0.0,
                    "Volume Vente": 0.0,
                    "Volume Total": 0.0,
                    "P/L Réalisé": 0.0,
                    "P/L Latent": 0.0,
                },
            )
            rec["P/L Latent"] = p["unrealized_pl"]

        per_symbol_summary = []
        for rec in per_sym.values():
            rec["Qté Achetée"] = round(rec["Qté Achetée"], 4)
            rec["Volume Achat"] = round(rec["Volume Achat"], 2)
            rec["Qté Vendue"] = round(rec["Qté Vendue"], 4)
            rec["Volume Vente"] = round(rec["Volume Vente"], 2)
            rec["Volume Total"] = round(rec["Volume Total"], 2)
            rec["P/L Réalisé"] = round(rec["P/L Réalisé"], 2)
            rec["P/L Latent"] = round(rec["P/L Latent"], 2)
            rec["P/L Total"] = round(rec["P/L Réalisé"] + rec["P/L Latent"], 2)
            per_symbol_summary.append(rec)
        per_symbol_summary.sort(key=lambda r: r["Volume Total"], reverse=True)

        total_unr_pl = sum(p["unrealized_pl"] for p in positions)
        total_realized_fifo = sum(r["P/L Réalisé"] for r in per_symbol_summary)
        total_vol_shares = sum(_safe_float(fl.get("qty"), 0.0) for fl in fill_source)
        total_vol_notional = sum(_safe_float(fl.get("amount"), 0.0) for fl in fill_source)
        buy_count = sum(1 for o in orders if o.get("side") == "buy")
        sell_count = sum(1 for o in orders if o.get("side") == "sell")
        filled_buy_count = sum(1 for o in orders if o.get("side") == "buy" and o.get("status") == "filled")
        filled_sell_count = sum(1 for o in orders if o.get("side") == "sell" and o.get("status") == "filled")

        init_cap = float(cfg.initial_capital or 100000.0)
        equity = float(account.get("equity", 0.0))
        net_pl_vs_init = equity - init_cap
        net_pl_vs_init_pct = (net_pl_vs_init / init_cap * 100.0) if init_cap > 0 else 0.0

        open_status_set = {
            "new", "accepted", "pending_new", "partially_filled",
            "accepted_for_bidding", "pending_cancel", "pending_replace",
        }
        open_orders = [o for o in orders if str(o.get("status") or "").lower() in open_status_set]

        snapshot = {
            "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "config": self.get_summary(),
            "account": account,
            "positions": positions,
            "orders": orders,
            "open_orders": open_orders,
            "fills": fills,
            "per_symbol_summary": per_symbol_summary,
            "kpis": {
                "cash": float(account.get("cash", 0.0)),
                "equity": equity,
                "buying_power": float(account.get("buying_power", 0.0)),
                "initial_capital": init_cap,
                "display_currency": cfg.display_currency,
                "net_pl_vs_initial": round(net_pl_vs_init, 2),
                "net_pl_vs_initial_pct": round(net_pl_vs_init_pct, 2),
                "total_unrealized_pl": round(total_unr_pl, 2),
                "total_day_pl": round(float(account.get("day_pl", 0.0)), 2),
                "total_day_pl_pct": round(float(account.get("day_pl_pct", 0.0)), 2),
                "realized_pl_fifo": round(total_realized_fifo, 2),
                "open_positions_count": len(positions),
                "open_orders_count": len(open_orders),
                "buy_orders_count": buy_count,
                "sell_orders_count": sell_count,
                "filled_buy_orders_count": filled_buy_count,
                "filled_sell_orders_count": filled_sell_count,
                "total_volume_shares": round(total_vol_shares, 4),
                "total_traded_notional": round(total_vol_notional, 2),
            },
        }
        return True, snapshot, "Miroir Alpaca actualisé."

    def sync_local_portfolio_from_alpaca(
        self,
        load_pf_fn: Callable[..., Dict[str, Any]],
        save_pf_fn: Callable[..., Dict[str, Any]],
        portfolio_path: Optional[str] = None,
    ) -> Tuple[bool, Dict[str, Any], str]:
        """
        Synchronise `portfolio.json` (miroir local) avec les soldes, positions et
        ordres exécutés sur Alpaca tout en préservant les Stop-Loss / Take-Profit
        et plus-hauts locaux pour le moteur Autopilot.
        """
        ok_acc, acc, err_acc = self.get_account()
        if not ok_acc:
            return False, {}, err_acc

        ok_pos, alp_positions, err_pos = self.get_positions()
        if not ok_pos:
            return False, {}, err_pos

        ok_ord, alp_orders, _ = self.get_orders(status="closed", limit=100)

        pf = load_pf_fn(filepath=portfolio_path) if portfolio_path else load_pf_fn()
        if not isinstance(pf, dict):
            pf = {"cash": 100000.0, "positions": {}, "history": []}
        old_positions = dict(pf.get("positions") or {})
        old_history = list(pf.get("history") or [])

        new_positions: Dict[str, Dict[str, Any]] = {}
        for ap in alp_positions:
            sym = ap["symbol"]
            qty = ap["qty"]
            if qty <= 0:
                continue
            avg_px = ap["avg_entry_price"]
            prev = old_positions.get(sym, {}) if isinstance(old_positions.get(sym), dict) else {}
            new_positions[sym] = {
                "qty": qty,
                "avg_price": avg_px,
                "stop_loss": prev.get("stop_loss"),
                "take_profit": prev.get("take_profit"),
                "highest_price": max(
                    _safe_float(prev.get("highest_price"), 0.0),
                    avg_px,
                    ap.get("current_price", avg_px),
                ),
                "partial_tp_taken": bool(prev.get("partial_tp_taken", False)),
                "opened_at": prev.get("opened_at"),
                "broker_stop_order_id": prev.get("broker_stop_order_id"),
                "broker": "ALPACA",
            }

        existing_ids = {
            str(h.get("alpaca_order_id"))
            for h in old_history
            if isinstance(h, dict) and h.get("alpaca_order_id")
        }
        added_hist: List[Dict[str, Any]] = []
        if ok_ord:
            for o in reversed(alp_orders):
                oid = o.get("id")
                if not oid or oid in existing_ids:
                    continue
                if o.get("status") != "filled" or o.get("filled_qty", 0.0) <= 0:
                    continue
                side_up = "BUY" if o.get("side") == "buy" else "SELL"
                added_hist.append({
                    "date": str(o.get("filled_at") or o.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"))[:19].replace("T", " "),
                    "action": f"{side_up} (Alpaca)",
                    "ticker": o["symbol"],
                    "qty": o["filled_qty"],
                    "price": o["filled_avg_price"],
                    "total": o["notional_executed"],
                    "pnl": 0.0,
                    "alpaca_order_id": oid,
                    "broker": "ALPACA",
                })
                existing_ids.add(oid)

        pf["cash"] = float(acc.get("cash", 0.0))
        pf["positions"] = new_positions
        pf["history"] = (old_history + added_hist)[-500:]
        pf["_alpaca_synced_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if portfolio_path:
            saved = save_pf_fn(pf, filepath=portfolio_path, allow_reset=True)
        else:
            saved = save_pf_fn(pf, allow_reset=True)

        msg = (
            f"Portefeuille local synchronisé avec Alpaca : Cash {pf['cash']:,.2f} $ | "
            f"{len(new_positions)} position(s) | +{len(added_hist)} transaction(s) importée(s)."
        )
        self._record_log("SYNC_MIRROR", "", True, msg, source="MIRROR")
        return True, saved, msg


# Singleton global partagé par l'interface Web et l'Autopilot
_GLOBAL_ALPACA_LOCK = threading.Lock()
_GLOBAL_ALPACA_BROKER: Optional[AlpacaBrokerClient] = None


def get_global_alpaca_broker() -> AlpacaBrokerClient:
    """Retourne l'instance singleton globale de `AlpacaBrokerClient`."""
    global _GLOBAL_ALPACA_BROKER
    with _GLOBAL_ALPACA_LOCK:
        if _GLOBAL_ALPACA_BROKER is None:
            _GLOBAL_ALPACA_BROKER = AlpacaBrokerClient()
        return _GLOBAL_ALPACA_BROKER
