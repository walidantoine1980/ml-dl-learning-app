"""
===============================================================================
TESTS UNITAIRES DES NOTIFICATIONS TEMPS RÉEL (TELEGRAM & EMAIL SMTP)
Exécutable avec la bibliothèque standard Python (aucune dépendance externe).
===============================================================================
"""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from notifications import (
    NotificationConfig,
    NotificationDispatcher,
    detect_telegram_chat_id,
    format_order_notification,
    format_protection_notification,
    load_notification_config,
    save_notification_config,
)


class TestNotifications(unittest.TestCase):
    """Validation complète du module `notifications.py`."""

    def test_01_config_persistence_and_env_resolution(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, "notif.json")
            cfg = NotificationConfig(
                enabled=True,
                telegram_enabled=True,
                telegram_bot_token="",
                telegram_chat_id="123456",
                email_enabled=True,
                smtp_host="smtp.example.com",
                smtp_port=587,
                smtp_username="bot@example.com",
                smtp_password="",
                email_to="user@example.com",
                notify_in_dry_run=True,
            )
            save_notification_config(cfg, filepath=cfg_path)
            loaded = load_notification_config(filepath=cfg_path)
            self.assertEqual(loaded.telegram_chat_id, "123456")
            self.assertEqual(loaded.smtp_host, "smtp.example.com")

            with patch.dict(
                os.environ,
                {
                    "NOTIFY_TELEGRAM_TOKEN": "999:ABC_TOKEN",
                    "NOTIFY_SMTP_PASSWORD": "app_password_secret",
                },
                clear=False,
            ):
                resolved = loaded.resolve_with_env()
                self.assertEqual(resolved.telegram_bot_token, "999:ABC_TOKEN")
                self.assertEqual(resolved.smtp_password, "app_password_secret")
                self.assertEqual(resolved.email_from, "bot@example.com")
                self.assertEqual(resolved.active_channels(), ["telegram", "email"])

    def test_02_order_and_protection_formatting_and_html_escape(self):
        buy_msg = format_order_notification(
            action="BUY",
            symbol="NFLX",
            company_name="Netflix",
            qty=10,
            price=685.40,
            stop_loss=657.98,
            take_profit=726.52,
            atr=12.4,
            score=78.4,
            prob_buy=0.642,
            market_regime="DÉFENSIF (VIX=23.8)",
            alloc_pct=6.0,
            reason="Top Score <78> & Signal",
            dry_run=True,
            cash_after=93146.0,
            equity_after=100000.0,
            open_positions=1,
            max_positions=10,
        )
        self.assertIn("[DRY-RUN]", buy_msg["subject"])
        self.assertIn("NFLX — Netflix", buy_msg["subject"])
        self.assertIn("&lt;78&gt; &amp; Signal", buy_msg["telegram_html"])
        self.assertIn("[DRY-RUN] SIMULATION", buy_msg["email_html"])

        sell_msg = format_order_notification(
            action="SELL (PARTIAL)",
            symbol="NWG.L",
            company_name="NatWest Group",
            qty=50,
            price=6.42,
            avg_price=6.05,
            pnl=18.50,
            pnl_pct=6.12,
            reason="TP Partiel",
            dry_run=False,
            session_realized_pnl=18.50,
        )
        self.assertIn("VENTE PARTIELLE", sell_msg["subject"])
        self.assertIn("NWG.L — NatWest Group", sell_msg["subject"])
        self.assertIn("+18.50 $ (+6.12%)", sell_msg["email_text"])

        prot_msg = format_protection_notification(
            alert_type="VIX_BREAKER",
            title="VIX critique (32.4 > 30.0)",
            details="Achats suspendus",
            dry_run=True,
            cash=50000.0,
            equity=98000.0,
        )
        self.assertIn("[DRY-RUN]", prot_msg["subject"])
        self.assertIn("COUPE-CIRCUIT VIX", prot_msg["subject"])

    def test_03_async_dispatcher_retries_isolation_and_dry_run_filter(self):
        tg_calls = []
        mail_calls = []
        tg_attempts = {"n": 0}

        def fake_tg(token, chat_id, html_text, timeout):
            tg_attempts["n"] += 1
            if tg_attempts["n"] == 1:
                return False, "Timeout transitoire"
            tg_calls.append((token, chat_id, html_text))
            return True, "OK TG"

        def fake_mail(cfg, subject, text_body, html_body, timeout):
            raise RuntimeError("SMTP unreachable")

        cfg = NotificationConfig(
            enabled=True,
            telegram_enabled=True,
            telegram_bot_token="tok_123",
            telegram_chat_id="chat_456",
            email_enabled=True,
            smtp_host="smtp.example.com",
            smtp_username="bot@example.com",
            email_to="dest@example.com",
            notify_in_dry_run=True,
        )
        disp = NotificationDispatcher(
            config=cfg,
            telegram_sender=fake_tg,
            email_sender=fake_mail,
            max_retries=1,
        )
        queued = disp.notify_order(
            action="BUY",
            symbol="NFLX",
            company_name="Netflix",
            qty=5,
            price=600.0,
            dry_run=True,
        )
        self.assertTrue(queued)
        self.assertTrue(disp.flush(timeout=3.0))
        # Telegram a réussi au 2e essai malgré l'exception du canal Email
        self.assertEqual(len(tg_calls), 1)
        self.assertIn("[DRY-RUN]", tg_calls[0][2])

        summary = disp.get_summary()
        self.assertEqual(summary["sent_count"], 1)
        self.assertEqual(summary["failed_count"], 1)
        # Les secrets ne doivent jamais apparaître dans get_summary()
        summary_json = json.dumps(summary)
        self.assertNotIn("tok_123", summary_json)

        # Filtrage dry_run désactivé
        cfg.notify_in_dry_run = False
        disp.update_config(cfg)
        self.assertFalse(disp.notify_order(action="BUY", symbol="AAPL", qty=1, price=100.0, dry_run=True))

        # Test synchrone
        def ok_mail(cfg_obj, subject, text_body, html_body, timeout):
            mail_calls.append(subject)
            return True, "OK MAIL"

        cfg.notify_in_dry_run = True
        disp2 = NotificationDispatcher(config=cfg, telegram_sender=fake_tg, email_sender=ok_mail, max_retries=0)
        res = disp2.send_test_notification()
        self.assertTrue(res["telegram"][0])
        self.assertTrue(res["email"][0])
        self.assertEqual(len(mail_calls), 1)

    def test_04_detect_telegram_chat_id(self):
        fake_resp_payload = json.dumps({
            "ok": True,
            "result": [
                {"update_id": 1, "message": {"chat": {"id": 987654321}, "text": "/start"}}
            ],
        }).encode("utf-8")

        class _FakeHTTPResp:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return fake_resp_payload

        with patch("notifications._requests", None), patch("urllib.request.urlopen", return_value=_FakeHTTPResp()):
            ok, cid, _ = detect_telegram_chat_id("dummy_token")
        self.assertTrue(ok)
        self.assertEqual(cid, "987654321")


if __name__ == "__main__":
    unittest.main()
