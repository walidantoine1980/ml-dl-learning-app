"""
===============================================================================
MODULE DE NOTIFICATIONS TEMPS RÉEL (TELEGRAM BOT & EMAIL SMTP)
XGBoost Stock Predictor Pro - Clean Architecture
===============================================================================
Module Python pur (sans dépendance à Streamlit, compatible stdlib pure) :
1. Persistance multi-emplacements de `NotificationConfig` (avec priorité/repli
   sur variables d'environnement Docker).
2. Formatage riche des alertes d'ordres exécutés (BUY, SELL, SELL (PARTIAL),
   SELL (KILL-SWITCH), y compris en mode [DRY-RUN]) et des alertes de
   protection (Coupe-circuit VIX, Coupe-circuit Drawdown, Breakeven Stop).
3. Envoi asynchrone non bloquant via file + worker thread dédié avec timeout
   strict et retry léger, afin de ne jamais ralentir ou bloquer le robot.
4. Envoi synchrone de test et détection automatique du Chat ID Telegram.
===============================================================================
"""

from __future__ import annotations

import html
import json
import os
import queue
import smtplib
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    import requests as _requests
except Exception:
    _requests = None


def _get_persistent_notification_dirs() -> List[str]:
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


def _get_default_notification_file() -> str:
    for target_dir in _get_persistent_notification_dirs():
        try:
            os.makedirs(target_dir, exist_ok=True)
            return os.path.join(target_dir, "auto_trader_notifications.json")
        except Exception:
            continue
    return "auto_trader_notifications.json"


NOTIFICATION_CONFIG_FILE = _get_default_notification_file()


@dataclass
class NotificationConfig:
    """Configuration des notifications temps réel (Telegram & Email SMTP)."""

    enabled: bool = False
    # Canal Telegram
    telegram_enabled: bool = False
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    # Canal Email (SMTP TLS/SSL)
    email_enabled: bool = False
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_use_tls: bool = True
    smtp_username: str = ""
    smtp_password: str = ""
    email_from: str = ""
    email_to: str = ""
    # Événements notifiés
    notify_on_buy: bool = True
    notify_on_sell: bool = True
    notify_on_protection: bool = True
    notify_in_dry_run: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "NotificationConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in (data or {}).items() if k in valid_fields}
        if "smtp_port" in filtered:
            try:
                filtered["smtp_port"] = int(filtered["smtp_port"])
            except Exception:
                filtered["smtp_port"] = 587
        return cls(**filtered)

    def resolve_with_env(self) -> "NotificationConfig":
        """Complète les champs vides à partir des variables d'environnement."""
        data = self.to_dict()

        def _pick(key: str, env_name: str) -> None:
            if not str(data.get(key) or "").strip():
                env_val = os.environ.get(env_name, "").strip()
                if env_val:
                    data[key] = env_val

        _pick("telegram_bot_token", "NOTIFY_TELEGRAM_TOKEN")
        _pick("telegram_chat_id", "NOTIFY_TELEGRAM_CHAT_ID")
        _pick("smtp_host", "NOTIFY_SMTP_HOST")
        _pick("smtp_username", "NOTIFY_SMTP_USERNAME")
        _pick("smtp_password", "NOTIFY_SMTP_PASSWORD")
        _pick("email_from", "NOTIFY_EMAIL_FROM")
        _pick("email_to", "NOTIFY_EMAIL_TO")

        env_port = os.environ.get("NOTIFY_SMTP_PORT", "").strip()
        if env_port and int(data.get("smtp_port") or 587) == 587:
            try:
                data["smtp_port"] = int(env_port)
            except Exception:
                pass

        if not str(data.get("email_from") or "").strip() and str(data.get("smtp_username") or "").strip():
            data["email_from"] = str(data["smtp_username"]).strip()

        return NotificationConfig.from_dict(data)

    def active_channels(self) -> List[str]:
        """Retourne la liste des canaux prêts à émettre."""
        if not self.enabled:
            return []
        resolved = self.resolve_with_env()
        channels: List[str] = []
        if resolved.telegram_enabled and resolved.telegram_bot_token.strip() and resolved.telegram_chat_id.strip():
            channels.append("telegram")
        if (
            resolved.email_enabled
            and resolved.smtp_host.strip()
            and resolved.email_to.strip()
            and (resolved.email_from.strip() or resolved.smtp_username.strip())
        ):
            channels.append("email")
        return channels


def save_notification_config(
    config: NotificationConfig,
    filepath: str = NOTIFICATION_CONFIG_FILE,
) -> None:
    """Sauvegarde atomique de la configuration des notifications."""
    targets = [filepath]
    if filepath == NOTIFICATION_CONFIG_FILE:
        for d in _get_persistent_notification_dirs():
            p = os.path.join(d, "auto_trader_notifications.json")
            if os.path.normcase(os.path.abspath(p)) != os.path.normcase(os.path.abspath(filepath)):
                targets.append(p)
    payload = config.to_dict()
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


def load_notification_config(filepath: str = NOTIFICATION_CONFIG_FILE) -> NotificationConfig:
    """Charge la configuration de notifications la plus récente."""
    candidates = [filepath]
    if filepath == NOTIFICATION_CONFIG_FILE:
        for d in _get_persistent_notification_dirs():
            candidates.append(os.path.join(d, "auto_trader_notifications.json"))
        candidates.append("auto_trader_notifications.json")

    best_data = None
    best_mtime = -1.0
    for path in candidates:
        if path and os.path.exists(path):
            try:
                mtime = os.path.getmtime(path)
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and mtime >= best_mtime:
                    best_mtime = mtime
                    best_data = data
            except Exception:
                continue
    if best_data is not None:
        return NotificationConfig.from_dict(best_data)
    return NotificationConfig()


# =============================================================================
# FORMATAGE DES NOTIFICATIONS (TELEGRAM HTML + EMAIL HTML/TEXTE)
# =============================================================================

def _fmt_qty(qty: Any) -> str:
    try:
        q = float(qty)
        return f"{int(q)}" if q.is_integer() else f"{q:.4f}".rstrip("0").rstrip(".")
    except Exception:
        return str(qty)


def _fmt_money(val: Any, signed: bool = False) -> str:
    try:
        v = float(val)
        return f"{v:+,.2f} $" if signed else f"{v:,.2f} $"
    except Exception:
        return "—"


def _wrap_email_html(
    accent_color: str,
    badge_text: str,
    title: str,
    rows: List[Tuple[str, str]],
    footer: str,
    dry_run: bool = False,
) -> str:
    dry_badge = (
        "<span style='display:inline-block;background:#f59e0b;color:#111827;"
        "font-weight:700;font-size:11px;padding:2px 8px;border-radius:999px;margin-left:8px;'>"
        "[DRY-RUN] SIMULATION</span>"
        if dry_run
        else ""
    )
    rows_html = "".join(
        "<tr>"
        f"<td style='padding:7px 10px;border-bottom:1px solid #1e293b;color:#94a3b8;font-size:13px;'>{html.escape(k)}</td>"
        f"<td style='padding:7px 10px;border-bottom:1px solid #1e293b;color:#f8fafc;font-size:13px;font-weight:600;'>{html.escape(v)}</td>"
        "</tr>"
        for k, v in rows
    )
    return (
        "<!DOCTYPE html><html><body style='margin:0;padding:16px;background:#0b1120;font-family:Arial,sans-serif;'>"
        "<div style='max-width:600px;margin:0 auto;background:#0f172a;border:1px solid #1e293b;"
        f"border-top:4px solid {accent_color};border-radius:10px;overflow:hidden;'>"
        "<div style='padding:16px 20px;border-bottom:1px solid #1e293b;'>"
        f"<span style='display:inline-block;background:{accent_color};color:#0b1120;font-weight:700;"
        f"font-size:11px;padding:3px 9px;border-radius:999px;'>{html.escape(badge_text)}</span>{dry_badge}"
        f"<h2 style='margin:10px 0 0 0;color:#f8fafc;font-size:18px;'>{html.escape(title)}</h2>"
        "</div>"
        f"<table style='width:100%;border-collapse:collapse;padding:8px 12px;'>{rows_html}</table>"
        f"<div style='padding:12px 20px;background:#090d16;color:#94a3b8;font-size:12px;'>{html.escape(footer)}</div>"
        "</div></body></html>"
    )


def format_order_notification(
    action: str,
    symbol: str,
    company_name: str = "",
    qty: float = 0.0,
    price: float = 0.0,
    reason: str = "",
    dry_run: bool = False,
    avg_price: Optional[float] = None,
    pnl: Optional[float] = None,
    pnl_pct: Optional[float] = None,
    stop_loss: Optional[float] = None,
    take_profit: Optional[float] = None,
    atr: Optional[float] = None,
    score: Optional[float] = None,
    prob_buy: Optional[float] = None,
    market_regime: Optional[str] = None,
    alloc_pct: Optional[float] = None,
    cash_after: Optional[float] = None,
    equity_after: Optional[float] = None,
    open_positions: Optional[int] = None,
    max_positions: Optional[int] = None,
    session_realized_pnl: Optional[float] = None,
    timestamp: Optional[str] = None,
) -> Dict[str, str]:
    """Construit les messages Telegram HTML, Email sujet/texte/HTML pour un ordre exécuté."""
    ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    act_up = str(action or "").upper()
    sym = str(symbol or "").strip()
    comp = str(company_name or "").strip()
    if comp and comp.upper() != sym.upper():
        asset_label = f"{sym} — {comp}"
    else:
        asset_label = sym

    if "KILL-SWITCH" in act_up:
        emoji, action_title, badge, accent = "🚨", "LIQUIDATION KILL-SWITCH", "KILL-SWITCH", "#ef4444"
    elif "PARTIAL" in act_up:
        emoji, action_title, badge, accent = "💰", "VENTE PARTIELLE EXÉCUTÉE", "VENTE PARTIELLE", "#f59e0b"
    elif "SELL" in act_up:
        emoji, action_title, badge, accent = "🔴", "VENTE EXÉCUTÉE", "VENTE", "#ef4444"
    else:
        emoji, action_title, badge, accent = "🟢", "ACHAT EXÉCUTÉ", "ACHAT", "#10b981"

    dry_prefix = "[DRY-RUN] " if dry_run else ""
    total_amt = float(qty) * float(price)

    rows: List[Tuple[str, str]] = [
        ("Action", asset_label),
        ("Type d'ordre", f"{dry_prefix}{action_title}"),
        ("Quantité", f"{_fmt_qty(qty)} action(s)"),
        ("Prix d'exécution", _fmt_money(price)),
        ("Montant total", _fmt_money(total_amt)),
    ]

    is_sell = "SELL" in act_up
    if is_sell:
        if avg_price is not None and float(avg_price) > 0:
            rows.append(("PRU d'entrée", _fmt_money(avg_price)))
        if pnl is not None:
            pct_str = f" ({float(pnl_pct):+.2f}%)" if pnl_pct is not None else ""
            rows.append(("PnL Réalisé", f"{_fmt_money(pnl, signed=True)}{pct_str}"))
        if session_realized_pnl is not None:
            rows.append(("PnL Session cumulé", _fmt_money(session_realized_pnl, signed=True)))
    else:
        risk_parts: List[str] = []
        if stop_loss is not None and float(stop_loss) > 0:
            sl_pct = ((float(stop_loss) - float(price)) / float(price) * 100.0) if float(price) > 0 else 0.0
            risk_parts.append(f"SL {_fmt_money(stop_loss)} ({sl_pct:+.1f}%)")
        if take_profit is not None and float(take_profit) > 0:
            tp_pct = ((float(take_profit) - float(price)) / float(price) * 100.0) if float(price) > 0 else 0.0
            risk_parts.append(f"TP {_fmt_money(take_profit)} ({tp_pct:+.1f}%)")
        if atr is not None and float(atr) > 0:
            risk_parts.append(f"ATR {float(atr):.2f}")
        if risk_parts:
            rows.append(("Gestion du risque", " | ".join(risk_parts)))

        ia_parts: List[str] = []
        if score is not None:
            ia_parts.append(f"Score {float(score):.1f}/100")
        if prob_buy is not None:
            ia_parts.append(f"Prob IA {float(prob_buy) * 100.0:.1f}%")
        if ia_parts:
            rows.append(("Signal IA", " • ".join(ia_parts)))

        if market_regime or alloc_pct is not None:
            reg_str = str(market_regime or "").strip()
            if alloc_pct is not None:
                reg_str = f"{reg_str} • Alloc {float(alloc_pct):.1f}%".strip(" •")
            rows.append(("Régime & Sizing", reg_str))

    if reason:
        rows.append(("Motif", str(reason)))

    pf_parts: List[str] = []
    if cash_after is not None:
        pf_parts.append(f"Cash {_fmt_money(cash_after)}")
    if equity_after is not None:
        pf_parts.append(f"Équité {_fmt_money(equity_after)}")
    if open_positions is not None:
        pos_str = f"{open_positions}/{max_positions}" if max_positions is not None else str(open_positions)
        pf_parts.append(f"Positions {pos_str}")
    if pf_parts:
        rows.append(("Portefeuille", " • ".join(pf_parts)))

    rows.append(("Horodatage", ts))

    subject = f"{emoji} {dry_prefix}{action_title} — {asset_label} @ {_fmt_money(price)}"
    tg_lines = [f"{emoji} <b>{html.escape(dry_prefix + action_title)} — {html.escape(asset_label)}</b>"]
    text_lines = [subject, "-" * 50]
    for k, v in rows[1:]:
        tg_lines.append(f"• <b>{html.escape(k)} :</b> <code>{html.escape(v)}</code>")
        text_lines.append(f"{k} : {v}")

    email_html = _wrap_email_html(
        accent_color=accent,
        badge_text=badge,
        title=f"{action_title} — {asset_label}",
        rows=rows,
        footer="Robot Trader Aoun • Supervision en Temps Réel",
        dry_run=dry_run,
    )

    return {
        "subject": subject,
        "telegram_html": "\n".join(tg_lines),
        "email_text": "\n".join(text_lines),
        "email_html": email_html,
    }


def format_protection_notification(
    alert_type: str,
    title: str,
    details: str,
    symbol: str = "",
    company_name: str = "",
    dry_run: bool = False,
    cash: Optional[float] = None,
    equity: Optional[float] = None,
    timestamp: Optional[str] = None,
) -> Dict[str, str]:
    """Construit les messages Telegram HTML et Email pour une alerte de protection."""
    ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    atype = str(alert_type or "PROTECTION").upper()
    if "DRAWDOWN" in atype:
        emoji, badge, accent = "🚨", "COUPE-CIRCUIT DRAWDOWN", "#ef4444"
    elif "VIX" in atype:
        emoji, badge, accent = "⚡", "COUPE-CIRCUIT VIX", "#f59e0b"
    elif "BREAKEVEN" in atype:
        emoji, badge, accent = "🛡️", "BREAKEVEN STOP", "#38bdf8"
    else:
        emoji, badge, accent = "🛡️", "ALERTE PROTECTION", "#f59e0b"

    dry_prefix = "[DRY-RUN] " if dry_run else ""
    sym = str(symbol or "").strip()
    comp = str(company_name or "").strip()
    asset_label = f"{sym} — {comp}" if sym and comp and comp.upper() != sym.upper() else sym

    rows: List[Tuple[str, str]] = [("Type d'alerte", f"{dry_prefix}{badge}")]
    if asset_label:
        rows.append(("Action", asset_label))
    rows.append(("Événement", str(title)))
    if details:
        rows.append(("Détail", str(details)))
    if cash is not None or equity is not None:
        pf_parts = []
        if cash is not None:
            pf_parts.append(f"Cash {_fmt_money(cash)}")
        if equity is not None:
            pf_parts.append(f"Équité {_fmt_money(equity)}")
        rows.append(("Portefeuille", " • ".join(pf_parts)))
    rows.append(("Horodatage", ts))

    subject_target = f" ({asset_label})" if asset_label else ""
    subject = f"{emoji} {dry_prefix}{badge}{subject_target} — {title}"
    tg_lines = [f"{emoji} <b>{html.escape(dry_prefix + badge)}{html.escape(subject_target)}</b>"]
    text_lines = [subject, "-" * 50]
    for k, v in rows[1:]:
        tg_lines.append(f"• <b>{html.escape(k)} :</b> <code>{html.escape(v)}</code>")
        text_lines.append(f"{k} : {v}")

    email_html = _wrap_email_html(
        accent_color=accent,
        badge_text=badge,
        title=f"{title}{subject_target}",
        rows=rows,
        footer="Robot Trader Aoun • Bouclier de Protection Temps Réel",
        dry_run=dry_run,
    )

    return {
        "subject": subject,
        "telegram_html": "\n".join(tg_lines),
        "email_text": "\n".join(text_lines),
        "email_html": email_html,
    }


# =============================================================================
# TRANSPORTS RÉSEAU (TELEGRAM BOT API & SMTP)
# =============================================================================

def _send_telegram_default(
    token: str,
    chat_id: str,
    html_text: str,
    timeout: float = 8.0,
) -> Tuple[bool, str]:
    """Envoie un message HTML via l'API officielle Telegram Bot."""
    tok = str(token or "").strip()
    cid = str(chat_id or "").strip()
    if not tok or not cid:
        return False, "Bot Token ou Chat ID manquant."

    url = f"https://api.telegram.org/bot{tok}/sendMessage"
    payload = {
        "chat_id": cid,
        "text": html_text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        if _requests is not None:
            resp = _requests.post(url, json=payload, timeout=timeout)
            if 200 <= resp.status_code < 300:
                return True, "Message Telegram envoyé."
            try:
                desc = resp.json().get("description", resp.text)
            except Exception:
                desc = resp.text
            return False, f"HTTP {resp.status_code}: {desc}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8", errors="replace")
            if 200 <= r.status < 300:
                return True, "Message Telegram envoyé."
            return False, f"HTTP {r.status}: {body}"
    except Exception as exc:
        return False, str(exc)


def _send_email_default(
    cfg: NotificationConfig,
    subject: str,
    text_body: str,
    html_body: str,
    timeout: float = 8.0,
) -> Tuple[bool, str]:
    """Envoie un email texte + HTML via SMTP (TLS STARTTLS port 587 ou SSL port 465)."""
    host = str(cfg.smtp_host or "").strip()
    port = int(cfg.smtp_port or 587)
    username = str(cfg.smtp_username or "").strip()
    password = str(cfg.smtp_password or "")
    sender = str(cfg.email_from or username or "").strip()
    recipients = [r.strip() for r in str(cfg.email_to or "").split(",") if r.strip()]

    if not host:
        return False, "Serveur SMTP manquant."
    if not sender:
        return False, "Adresse expéditeur manquante."
    if not recipients:
        return False, "Adresse destinataire manquante."

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = ", ".join(recipients)
    msg.attach(MIMEText(text_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    try:
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=timeout) as server:
                if username and password:
                    server.login(username, password)
                server.sendmail(sender, recipients, msg.as_string())
        else:
            with smtplib.SMTP(host, port, timeout=timeout) as server:
                server.ehlo()
                if cfg.smtp_use_tls:
                    server.starttls()
                    server.ehlo()
                if username and password:
                    server.login(username, password)
                server.sendmail(sender, recipients, msg.as_string())
        return True, f"Email envoyé à {', '.join(recipients)}."
    except Exception as exc:
        return False, str(exc)


def detect_telegram_chat_id(bot_token: str, timeout: float = 8.0) -> Tuple[bool, str, str]:
    """
    Interroge `getUpdates` sur l'API Telegram pour détecter automatiquement le dernier Chat ID
    ayant écrit au bot. Retourne (ok, chat_id, message).
    """
    tok = str(bot_token or "").strip()
    if not tok:
        return False, "", "Veuillez saisir votre Bot Token Telegram."
    url = f"https://api.telegram.org/bot{tok}/getUpdates"
    try:
        if _requests is not None:
            resp = _requests.get(url, timeout=timeout)
            data = resp.json()
        else:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                data = json.loads(r.read().decode("utf-8", errors="replace"))
        if not isinstance(data, dict) or not data.get("ok"):
            desc = data.get("description", "Réponse invalide") if isinstance(data, dict) else "Réponse invalide"
            return False, "", f"Erreur Telegram : {desc}"
        updates = data.get("result") or []
        for upd in reversed(updates):
            if not isinstance(upd, dict):
                continue
            for key in ("message", "edited_message", "channel_post", "my_chat_member"):
                block = upd.get(key)
                if isinstance(block, dict) and isinstance(block.get("chat"), dict):
                    cid = block["chat"].get("id")
                    if cid is not None:
                        return True, str(cid), f"Chat ID détecté : {cid}"
        return (
            False,
            "",
            "Aucun message trouvé. Ouvrez votre bot sur Telegram, cliquez sur Démarrer (/start) puis envoyez 'bonjour' et réessayez.",
        )
    except Exception as exc:
        return False, "", f"Impossible de contacter Telegram : {exc}"


# =============================================================================
# DISPATCHER ASYNCHRONE NON BLOQUANT
# =============================================================================

class NotificationDispatcher:
    """File asynchrone thread-safe envoyant les alertes vers Telegram et Email SMTP."""

    def __init__(
        self,
        config: Optional[NotificationConfig] = None,
        telegram_sender: Optional[Callable[[str, str, str, float], Tuple[bool, str]]] = None,
        email_sender: Optional[Callable[[NotificationConfig, str, str, str, float], Tuple[bool, str]]] = None,
        timeout: float = 8.0,
        max_retries: int = 1,
    ) -> None:
        self._lock = threading.RLock()
        self._config: NotificationConfig = config or NotificationConfig()
        self._telegram_sender = telegram_sender or _send_telegram_default
        self._email_sender = email_sender or _send_email_default
        self._timeout = float(timeout)
        self._max_retries = max(0, int(max_retries))

        self._queue: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue(maxsize=200)
        self._worker: Optional[threading.Thread] = None
        self._history: List[Dict[str, Any]] = []
        self._sent_count: int = 0
        self._failed_count: int = 0

    def get_config(self) -> NotificationConfig:
        with self._lock:
            return NotificationConfig.from_dict(self._config.to_dict())

    def update_config(self, config: NotificationConfig) -> None:
        with self._lock:
            self._config = NotificationConfig.from_dict(config.to_dict())

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._worker_loop,
                    name="AutoTraderNotifier",
                    daemon=True,
                )
                self._worker.start()

    def _record_delivery(
        self,
        channel: str,
        event_type: str,
        symbol: str,
        dry_run: bool,
        ok: bool,
        detail: str,
    ) -> None:
        entry = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "channel": channel,
            "event_type": event_type,
            "ticker": symbol or "SYSTÈME",
            "dry_run": bool(dry_run),
            "status": "ENVOYÉ" if ok else "ÉCHEC",
            "detail": str(detail),
        }
        with self._lock:
            if ok:
                self._sent_count += 1
            else:
                self._failed_count += 1
            self._history.append(entry)
            if len(self._history) > 200:
                self._history = self._history[-200:]

    def _dispatch_one_channel(
        self,
        channel: str,
        cfg: NotificationConfig,
        payload: Dict[str, str],
        event_type: str,
        symbol: str,
        dry_run: bool,
    ) -> Tuple[bool, str]:
        ok, detail = False, "Canal inconnu"
        for attempt in range(self._max_retries + 1):
            try:
                if channel == "telegram":
                    ok, detail = self._telegram_sender(
                        cfg.telegram_bot_token,
                        cfg.telegram_chat_id,
                        payload["telegram_html"],
                        self._timeout,
                    )
                elif channel == "email":
                    ok, detail = self._email_sender(
                        cfg,
                        payload["subject"],
                        payload["email_text"],
                        payload["email_html"],
                        self._timeout,
                    )
                else:
                    ok, detail = False, f"Canal inconnu : {channel}"
                    break
            except Exception as exc:
                ok, detail = False, str(exc)

            if ok:
                break
            if attempt < self._max_retries:
                time.sleep(0.15)

        self._record_delivery(channel, event_type, symbol, dry_run, ok, detail)
        return ok, detail

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    break
                cfg: NotificationConfig = item["cfg"]
                payload: Dict[str, str] = item["payload"]
                event_type: str = item["event_type"]
                symbol: str = item["symbol"]
                dry_run: bool = item["dry_run"]
                for ch in cfg.active_channels():
                    self._dispatch_one_channel(ch, cfg, payload, event_type, symbol, dry_run)
            except Exception:
                pass
            finally:
                self._queue.task_done()

    def _enqueue(
        self,
        cfg: NotificationConfig,
        payload: Dict[str, str],
        event_type: str,
        symbol: str,
        dry_run: bool,
    ) -> bool:
        if not cfg.active_channels():
            return False
        self._ensure_worker()
        try:
            self._queue.put_nowait({
                "cfg": cfg,
                "payload": payload,
                "event_type": event_type,
                "symbol": symbol,
                "dry_run": dry_run,
            })
            return True
        except queue.Full:
            self._record_delivery("system", event_type, symbol, dry_run, False, "File de notifications saturée.")
            return False

    def notify_order(self, **kwargs: Any) -> bool:
        """Enfile une notification d'ordre exécuté (BUY / SELL / SELL (PARTIAL) / SELL (KILL-SWITCH))."""
        cfg = self.get_config().resolve_with_env()
        if not cfg.enabled or not cfg.active_channels():
            return False
        dry_run = bool(kwargs.get("dry_run", False))
        if dry_run and not cfg.notify_in_dry_run:
            return False
        act_up = str(kwargs.get("action", "")).upper()
        is_sell = "SELL" in act_up
        if is_sell and not cfg.notify_on_sell:
            return False
        if not is_sell and not cfg.notify_on_buy:
            return False

        payload = format_order_notification(**kwargs)
        return self._enqueue(
            cfg=cfg,
            payload=payload,
            event_type=str(kwargs.get("action", "ORDER")),
            symbol=str(kwargs.get("symbol", "")),
            dry_run=dry_run,
        )

    def notify_protection(self, **kwargs: Any) -> bool:
        """Enfile une notification d'alerte de protection (VIX / Drawdown / Breakeven)."""
        cfg = self.get_config().resolve_with_env()
        if not cfg.enabled or not cfg.active_channels():
            return False
        if not cfg.notify_on_protection:
            return False
        dry_run = bool(kwargs.get("dry_run", False))
        if dry_run and not cfg.notify_in_dry_run:
            return False

        payload = format_protection_notification(**kwargs)
        return self._enqueue(
            cfg=cfg,
            payload=payload,
            event_type=str(kwargs.get("alert_type", "PROTECTION")),
            symbol=str(kwargs.get("symbol", "")),
            dry_run=dry_run,
        )

    def send_test_notification(self, config: Optional[NotificationConfig] = None) -> Dict[str, Tuple[bool, str]]:
        """Envoie de manière synchrone une notification de test sur tous les canaux actifs."""
        raw_cfg = config if config is not None else self.get_config()
        cfg = raw_cfg.resolve_with_env()
        if not cfg.enabled:
            return {"system": (False, "Activez d'abord l'interrupteur 'Activer les notifications temps réel'.")}
        channels = cfg.active_channels()
        if not channels:
            return {
                "system": (
                    False,
                    "Aucun canal configuré (vérifiez Telegram Bot Token + Chat ID et/ou Email SMTP + Destinataire).",
                )
            }

        payload = format_order_notification(
            action="BUY",
            symbol="NFLX",
            company_name="Netflix",
            qty=10,
            price=685.40,
            stop_loss=657.98,
            take_profit=726.52,
            atr=12.40,
            score=78.4,
            prob_buy=0.642,
            market_regime="TEST SUPERVISION TEMPS RÉEL",
            alloc_pct=12.0,
            cash_after=93146.00,
            equity_after=100000.00,
            open_positions=1,
            max_positions=10,
            reason="🧪 Test de connexion Telegram & Email SMTP",
            dry_run=True,
        )
        results: Dict[str, Tuple[bool, str]] = {}
        for ch in channels:
            results[ch] = self._dispatch_one_channel(ch, cfg, payload, "TEST (DRY-RUN)", "NFLX", True)
        return results

    def flush(self, timeout: float = 3.0) -> bool:
        """Attend la vidange de la file asynchrone jusqu'à `timeout` secondes (utile en test)."""
        deadline = time.time() + max(0.0, float(timeout))
        while self._queue.unfinished_tasks > 0 and time.time() < deadline:
            time.sleep(0.02)
        return self._queue.unfinished_tasks == 0

    def get_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._history[-int(limit):])[::-1]

    def get_summary(self) -> Dict[str, Any]:
        with self._lock:
            cfg = self._config
            return {
                "enabled": bool(cfg.enabled),
                "active_channels": cfg.active_channels(),
                "sent_count": self._sent_count,
                "failed_count": self._failed_count,
                "history": list(self._history[-50:])[::-1],
            }
