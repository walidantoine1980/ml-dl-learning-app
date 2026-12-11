"""
Tests unitaires du module `alpaca_broker.py` (100% stdlib pure + mock HTTP).
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alpaca_broker import (
    AlpacaBrokerClient,
    AlpacaConfig,
    is_likely_alpaca_supported,
    load_alpaca_config,
    normalize_symbol_for_alpaca,
    save_alpaca_config,
)


class _MockAlpacaServer:
    """Simule les endpoints REST v2 d'Alpaca en mémoire pour les tests."""

    def __init__(self, cash=100000.0, equity=100000.0):
        self.calls = []
        self.account = {
            "id": "acc-123",
            "account_number": "PA123456",
            "status": "ACTIVE",
            "currency": "USD",
            "cash": f"{cash:.2f}",
            "equity": f"{equity:.2f}",
            "buying_power": f"{cash * 2:.2f}",
            "portfolio_value": f"{equity:.2f}",
            "last_equity": "100000.00",
            "long_market_value": f"{equity - cash:.2f}",
            "short_market_value": "0.00",
            "trading_blocked": False,
            "account_blocked": False,
        }
        self.positions = [
            {
                "symbol": "AAPL",
                "qty": "10",
                "side": "long",
                "avg_entry_price": "200.00",
                "current_price": "210.00",
                "lastday_price": "205.00",
                "market_value": "2100.00",
                "cost_basis": "2000.00",
                "unrealized_pl": "100.00",
                "unrealized_plpc": "0.05",
                "unrealized_intraday_pl": "50.00",
                "unrealized_intraday_plpc": "0.02439",
                "exchange": "NASDAQ",
            }
        ]
        self.orders = [
            {
                "id": "ord-buy-1",
                "client_order_id": "c-1",
                "symbol": "AAPL",
                "side": "buy",
                "type": "market",
                "time_in_force": "day",
                "status": "filled",
                "qty": "10",
                "filled_qty": "10",
                "filled_avg_price": "200.00",
                "created_at": "2026-12-01T15:00:00Z",
                "filled_at": "2026-12-01T15:00:01Z",
            },
            {
                "id": "ord-buy-2",
                "client_order_id": "c-2",
                "symbol": "MSFT",
                "side": "buy",
                "type": "market",
                "time_in_force": "day",
                "status": "filled",
                "qty": "5",
                "filled_qty": "5",
                "filled_avg_price": "400.00",
                "created_at": "2026-12-01T15:10:00Z",
                "filled_at": "2026-12-01T15:10:01Z",
            },
            {
                "id": "ord-sell-2",
                "client_order_id": "c-3",
                "symbol": "MSFT",
                "side": "sell",
                "type": "market",
                "time_in_force": "day",
                "status": "filled",
                "qty": "5",
                "filled_qty": "5",
                "filled_avg_price": "420.00",
                "created_at": "2026-12-01T16:00:00Z",
                "filled_at": "2026-12-01T16:00:01Z",
            },
        ]
        self.fills = [
            {
                "id": "fill-1",
                "order_id": "ord-buy-1",
                "transaction_time": "2026-12-01T15:00:01Z",
                "symbol": "AAPL",
                "side": "buy",
                "qty": "10",
                "price": "200.00",
                "order_status": "filled",
            },
            {
                "id": "fill-2",
                "order_id": "ord-buy-2",
                "transaction_time": "2026-12-01T15:10:01Z",
                "symbol": "MSFT",
                "side": "buy",
                "qty": "5",
                "price": "400.00",
                "order_status": "filled",
            },
            {
                "id": "fill-3",
                "order_id": "ord-sell-2",
                "transaction_time": "2026-12-01T16:00:01Z",
                "symbol": "MSFT",
                "side": "sell",
                "qty": "5",
                "price": "420.00",
                "order_status": "filled",
            },
        ]
        self._order_seq = 10

    def handle(self, method, url, headers, payload, timeout):
        self.calls.append((method, url, headers, payload))
        if headers.get("APCA-API-KEY-ID") == "BAD":
            return 401, json.dumps({"message": "forbidden"})

        if method == "GET" and url.endswith("/v2/account"):
            return 200, json.dumps(self.account)

        if method == "GET" and url.endswith("/v2/positions"):
            return 200, json.dumps(self.positions)

        if method == "GET" and "/v2/orders?" in url:
            if "status=open" in url:
                open_set = {"new", "accepted", "pending_new", "partially_filled"}
                return 200, json.dumps([o for o in self.orders if str(o.get("status", "")).lower() in open_set])
            return 200, json.dumps(self.orders)

        if method == "GET" and "/v2/account/activities" in url:
            return 200, json.dumps(self.fills)

        if method == "GET" and "/v2/account/portfolio/history" in url:
            return 200, json.dumps({
                "timestamp": [1733000000, 1733086400],
                "equity": [100000.0, 100200.0],
                "profit_loss": [0.0, 200.0],
                "profit_loss_pct": [0.0, 0.002],
                "base_value": 100000.0,
                "timeframe": "1D",
            })

        if method == "POST" and url.endswith("/v2/orders"):
            self._order_seq += 1
            oid = f"ord-new-{self._order_seq}"
            new_ord = {
                "id": oid,
                "symbol": payload["symbol"],
                "side": payload["side"],
                "type": payload["type"],
                "time_in_force": payload["time_in_force"],
                "status": "new",
                "qty": payload["qty"],
                "filled_qty": "0",
                "filled_avg_price": None,
                "limit_price": payload.get("limit_price"),
                "stop_price": payload.get("stop_price"),
                "created_at": "2026-12-01T17:00:00Z",
            }
            self.orders.insert(0, new_ord)
            return 200, json.dumps(new_ord)

        if method == "GET" and "/v2/orders/" in url:
            oid = url.rsplit("/", 1)[-1].split("?")[0]
            for o in self.orders:
                if o["id"] == oid:
                    if o.get("type") not in ("stop", "stop_limit"):
                        o["status"] = "filled"
                        o["filled_qty"] = o["qty"]
                        o["filled_avg_price"] = "150.25"
                        o["filled_at"] = "2026-12-01T17:00:01Z"
                    return 200, json.dumps(o)
            return 404, json.dumps({"message": "order not found"})

        if method == "DELETE" and "/v2/orders/" in url:
            oid = url.rsplit("/", 1)[-1].split("?")[0]
            for o in self.orders:
                if o["id"] == oid:
                    o["status"] = "canceled"
                    return 204, ""
            return 404, json.dumps({"message": "order not found"})

        if method == "DELETE" and url.endswith("/v2/orders"):
            for o in self.orders:
                if str(o.get("status", "")).lower() in ("new", "accepted", "pending_new", "partially_filled"):
                    o["status"] = "canceled"
            return 207, json.dumps([])

        if method == "DELETE" and "/v2/positions/" in url:
            sym = url.rsplit("/", 1)[-1].split("?")[0]
            self.positions = [p for p in self.positions if p["symbol"] != sym]
            return 200, json.dumps({
                "id": "ord-close-1",
                "symbol": sym,
                "side": "sell",
                "type": "market",
                "time_in_force": "day",
                "status": "filled",
                "qty": "10",
                "filled_qty": "10",
                "filled_avg_price": "210.00",
            })

        if method == "DELETE" and "/v2/positions" in url:
            closed = [{"symbol": p["symbol"], "status": 200} for p in self.positions]
            self.positions = []
            self.account["cash"] = "100200.00"
            self.account["equity"] = "100200.00"
            return 207, json.dumps(closed)

        return 404, json.dumps({"message": f"Unhandled {method} {url}"})


class TestAlpacaBroker(unittest.TestCase):
    def test_01_config_persistence_and_env(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, "alpaca_config.json")
            cfg = AlpacaConfig(
                enabled=True,
                paper=True,
                api_key="PK123",
                secret_key="SK456",
                initial_capital=100000.0,
                display_currency="€",
            )
            save_alpaca_config(cfg, filepath=cfg_path)
            loaded = load_alpaca_config(filepath=cfg_path)
            self.assertTrue(loaded.is_active())
            self.assertEqual(loaded.api_key, "PK123")
            self.assertEqual(loaded.secret_key, "SK456")
            self.assertEqual(loaded.base_url(), "https://paper-api.alpaca.markets")
            self.assertEqual(loaded.display_currency, "€")

    def test_02_symbol_normalization_and_validation(self):
        self.assertEqual(normalize_symbol_for_alpaca("NASDAQ:AAPL"), "AAPL")
        self.assertEqual(normalize_symbol_for_alpaca("NYSE:BRK-B"), "BRK.B")
        self.assertEqual(normalize_symbol_for_alpaca("brk-b"), "BRK.B")
        ok_us, _ = is_likely_alpaca_supported("NVDA")
        self.assertTrue(ok_us)
        ok_fr, reason_fr = is_likely_alpaca_supported("MC.PA")
        self.assertFalse(ok_fr)
        self.assertIn(".PA", reason_fr)

    def test_03_orders_polling_mirror_and_sync(self):
        srv = _MockAlpacaServer(cash=98000.0, equity=100200.0)
        cfg = AlpacaConfig(enabled=True, paper=True, api_key="PK1", secret_key="SK1", initial_capital=100000.0)
        client = AlpacaBrokerClient(
            config=cfg,
            http_requester=srv.handle,
            fill_poll_attempts=2,
            fill_poll_delay=0.0,
        )

        # Connexion
        ok_conn, acc, _ = client.test_connection()
        self.assertTrue(ok_conn)
        self.assertEqual(acc["account_number"], "PA123456")

        # Passage d'ordre avec polling du fill
        ok_ord, order, _ = client.submit_order("NASDAQ:NVDA", "buy", 4, source="MANUAL")
        self.assertTrue(ok_ord)
        self.assertEqual(order["symbol"], "NVDA")
        self.assertEqual(order["status"], "filled")
        self.assertAlmostEqual(order["filled_avg_price"], 150.25, places=2)
        self.assertEqual(srv.calls[1][2]["APCA-API-KEY-ID"], "PK1")

        # Miroir complet (P/L FIFO MSFT = 5 * (420 - 400) = +100, AAPL latent = +100)
        ok_m, snap, _ = client.get_mirror_snapshot()
        self.assertTrue(ok_m)
        self.assertAlmostEqual(snap["kpis"]["realized_pl_fifo"], 100.0, places=2)
        self.assertAlmostEqual(snap["kpis"]["total_unrealized_pl"], 100.0, places=2)
        self.assertAlmostEqual(snap["kpis"]["net_pl_vs_initial"], 200.0, places=2)
        self.assertGreater(snap["kpis"]["total_traded_notional"], 0.0)

        # Synchronisation locale préservant SL/TP sur AAPL
        mem_pf = {
            "cash": 50000.0,
            "positions": {
                "AAPL": {"qty": 10.0, "avg_price": 200.0, "stop_loss": 185.0, "take_profit": 230.0}
            },
            "history": [],
        }
        saved_box = {}

        def _load_fn(**kwargs):
            return dict(mem_pf)

        def _save_fn(pf, **kwargs):
            saved_box["pf"] = pf
            return pf

        ok_s, synced, _ = client.sync_local_portfolio_from_alpaca(_load_fn, _save_fn)
        self.assertTrue(ok_s)
        self.assertAlmostEqual(synced["cash"], 98000.0, places=2)
        self.assertEqual(synced["positions"]["AAPL"]["stop_loss"], 185.0)
        self.assertEqual(synced["positions"]["AAPL"]["take_profit"], 230.0)
        self.assertGreaterEqual(len(synced["history"]), 3)

    def test_04_init_100k_guard_and_execution(self):
        srv = _MockAlpacaServer(cash=98000.0, equity=100200.0)
        live_cfg = AlpacaConfig(enabled=True, paper=False, api_key="PK", secret_key="SK")
        client = AlpacaBrokerClient(config=live_cfg, http_requester=srv.handle, fill_poll_delay=0.0)

        # Garde-fou LIVE
        ok_live, _, msg_live = client.initialize_paper_account_100k()
        self.assertFalse(ok_live)
        self.assertIn("Paper", msg_live)

        # Mode Paper -> annule ordres, clôture positions, signale écart vs 100k si cash = 100200
        import alpaca_broker as ab_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_file = os.path.join(tmpdir, "alpaca_cfg.json")
            orig_save = ab_mod.save_alpaca_config
            ab_mod.save_alpaca_config = lambda c, filepath=cfg_file: orig_save(c, filepath=cfg_file)
            try:
                paper_cfg = AlpacaConfig(enabled=True, paper=True, api_key="PK", secret_key="SK")
                client._config = paper_cfg
                ok_p, rep, _ = client.initialize_paper_account_100k(target_capital=100000.0, display_currency="€")
                self.assertTrue(ok_p)
                self.assertEqual(rep["closed_positions_count"], 1)
                self.assertTrue(rep["needs_dashboard_balance_reset"])
                self.assertEqual(len(srv.positions), 0)
                loaded_saved = load_alpaca_config(filepath=cfg_file)
                self.assertEqual(loaded_saved.display_currency, "€")
            finally:
                ab_mod.save_alpaca_config = orig_save

    def test_05_anti_duplicate_open_orders_and_cancel(self):
        """Vérifie le blocage des ordres en double hors séance (`accepted`/`new`) et l'annulation."""
        srv = _MockAlpacaServer(cash=100000.0, equity=100000.0)
        cfg = AlpacaConfig(enabled=True, paper=True, api_key="PK", secret_key="SK")
        # fill_poll_attempts=0 simule un ordre restant en attente hors séance (status='new')
        client = AlpacaBrokerClient(
            config=cfg,
            http_requester=srv.handle,
            fill_poll_attempts=0,
            fill_poll_delay=0.0,
        )

        ok1, ord1, _ = client.submit_order("KLAC", "buy", 78, source="AUTOPILOT")
        self.assertTrue(ok1)
        self.assertEqual(ord1["status"], "new")

        # 2e ordre BUY sur KLAC alors que le 1er est encore en attente -> DOIT ÊTRE BLOQUÉ
        ok2, dup_ord, dup_msg = client.submit_order("KLAC", "buy", 78, source="AUTOPILOT")
        self.assertFalse(ok2)
        self.assertIn("Doublon bloqué", dup_msg)
        self.assertEqual(dup_ord["id"], ord1["id"])

        ok_oo, oo_info, _ = client.get_open_orders_summary()
        self.assertTrue(ok_oo)
        self.assertIn("KLAC", oo_info["pending_buy_symbols"])
        self.assertEqual(oo_info["pending_buy_count"], 1)

        # Après annulation des ordres ouverts, un nouvel ordre est autorisé
        ok_c, _ = client.cancel_all_orders(source="MIRROR")
        self.assertTrue(ok_c)
        ok_oo2, oo_info2, _ = client.get_open_orders_summary()
        self.assertTrue(ok_oo2)
        self.assertEqual(oo_info2["pending_buy_count"], 0)

        ok3, _, _ = client.submit_order("KLAC", "buy", 78, source="AUTOPILOT")
        self.assertTrue(ok3)

    def test_06_reconcile_before_action_and_rejected_order_handling(self):
        """Vérifie la réconciliation pré-action (fail-closed, actions verrouillées) et le rejet d'ordres."""
        srv = _MockAlpacaServer(cash=98000.0, equity=100200.0)
        cfg = AlpacaConfig(enabled=True, paper=True, api_key="PK", secret_key="SK")
        client = AlpacaBrokerClient(
            config=cfg,
            http_requester=srv.handle,
            fill_poll_attempts=1,
            fill_poll_delay=0.0,
        )

        # 1. Ordre terminal REJECTED -> submit_order et close_position doivent retourner False
        def _rejected_handler(method, url, headers, payload, timeout):
            if method == "POST" and url.endswith("/v2/orders"):
                return 200, json.dumps({
                    "id": "ord-rej-1",
                    "symbol": payload["symbol"],
                    "side": payload["side"],
                    "type": payload["type"],
                    "time_in_force": payload["time_in_force"],
                    "status": "rejected",
                    "qty": payload["qty"],
                    "filled_qty": "0",
                })
            if method == "DELETE" and "/v2/positions/" in url:
                return 200, json.dumps({
                    "id": "ord-close-rej-1",
                    "symbol": "AAPL",
                    "side": "sell",
                    "type": "market",
                    "time_in_force": "day",
                    "status": "rejected",
                    "qty": "10",
                    "filled_qty": "0",
                })
            return srv.handle(method, url, headers, payload, timeout)

        rej_client = AlpacaBrokerClient(
            config=cfg, http_requester=_rejected_handler, fill_poll_attempts=0, fill_poll_delay=0.0
        )
        ok_sub, ord_sub, msg_sub = rej_client.submit_order("AAPL", "sell", 10, source="AUTOPILOT")
        self.assertFalse(ok_sub)
        self.assertEqual(ord_sub["status"], "rejected")
        self.assertIn("REJECTED", msg_sub)

        ok_cls, ord_cls, msg_cls = rej_client.close_position("AAPL", source="AUTOPILOT")
        self.assertFalse(ok_cls)
        self.assertEqual(ord_cls["status"], "rejected")
        self.assertIn("Intervention manuelle", msg_cls)

        # 2. Réconciliation BUY : bloqué si déjà détenu sur Alpaca
        ok_b1, info_b1, _ = client.reconcile_before_action("AAPL", "buy", requested_qty=5)
        self.assertFalse(ok_b1)
        self.assertEqual(info_b1["code"], "ALREADY_HELD")

        # Réconciliation BUY : autorisé sur titre absent et sans ordre ouvert
        ok_b2, info_b2, _ = client.reconcile_before_action("MSFT", "buy", requested_qty=5)
        self.assertTrue(ok_b2)
        self.assertEqual(info_b2["code"], "OK")

        # 3. Réconciliation SELL : bloqué si position déjà fermée sur Alpaca
        ok_s0, info_s0, _ = client.reconcile_before_action("MSFT", "sell", requested_qty=5)
        self.assertFalse(ok_s0)
        self.assertEqual(info_s0["code"], "POSITION_ALREADY_CLOSED")

        # 4. Actions verrouillées (qty_available < qty) -> intervention manuelle requise
        srv.positions[0]["qty_available"] = "4"
        ok_s1, info_s1, msg_s1 = client.reconcile_before_action("AAPL", "sell", requested_qty=10, local_qty=10)
        self.assertFalse(ok_s1)
        self.assertEqual(info_s1["code"], "SHARES_LOCKED_BY_OPEN_ORDER")
        self.assertTrue(info_s1["manual_intervention_required"])
        self.assertIn("Intervention manuelle", msg_s1)

        # 5. Erreur API pendant réconciliation -> fail-closed
        def _err_handler(method, url, headers, payload, timeout):
            if method == "GET" and url.endswith("/v2/positions"):
                return 503, json.dumps({"message": "service unavailable"})
            return srv.handle(method, url, headers, payload, timeout)

        err_client = AlpacaBrokerClient(config=cfg, http_requester=_err_handler, fill_poll_delay=0.0)
        ok_err, info_err, _ = err_client.reconcile_before_action("AAPL", "sell", requested_qty=10)
        self.assertFalse(ok_err)
        self.assertEqual(info_err["code"], "RECONCILE_API_ERROR")
        self.assertTrue(info_err["reconciliation_failed"])
        self.assertTrue(info_err["manual_intervention_required"])

    def test_07_broker_stop_loss_sync_and_cancel_before_exit(self):
        """Vérifie le Stop-Loss natif GTC Alpaca, son idempotence, sa mise à jour et son annulation avant sortie."""
        srv = _MockAlpacaServer(cash=98000.0, equity=100200.0)
        cfg = AlpacaConfig(enabled=True, paper=True, api_key="PK", secret_key="SK")
        client = AlpacaBrokerClient(
            config=cfg, http_requester=srv.handle, fill_poll_attempts=1, fill_poll_delay=0.0
        )

        # 1. Placement initial d'un stop GTC sur AAPL (10 @ 190.0)
        ok1, st_id1, _ = client.sync_broker_stop_loss("AAPL", 10, 190.0, source="AUTOPILOT")
        self.assertTrue(ok1)
        self.assertTrue(bool(st_id1))

        # Idempotence : même prix -> ne recrée pas d'ordre
        orders_before = len(srv.orders)
        ok_idem, st_id_idem, _ = client.sync_broker_stop_loss("AAPL", 10, 190.0, source="AUTOPILOT")
        self.assertTrue(ok_idem)
        self.assertEqual(st_id_idem, st_id1)
        self.assertEqual(len(srv.orders), orders_before)

        # 2. Montée du SL à 200.0 -> annule l'ancien stop et en place un nouveau
        ok2, st_id2, _ = client.sync_broker_stop_loss("AAPL", 10, 200.0, source="AUTOPILOT")
        self.assertTrue(ok2)
        self.assertNotEqual(st_id2, st_id1)

        # 3. get_open_orders_summary distingue les stops protecteurs des ventes actives
        ok_oo, oo_info, _ = client.get_open_orders_summary()
        self.assertTrue(ok_oo)
        self.assertNotIn("AAPL", oo_info["pending_sell_symbols"])
        self.assertIn("AAPL", oo_info["protective_stop_symbols"])

        # 4. Actions verrouillées uniquement par notre stop protecteur -> autorise sortie après annulation stop
        srv.positions[0]["qty_available"] = "0"
        ok_rec, rec_info, _ = client.reconcile_before_action("AAPL", "sell", requested_qty=10, local_qty=10)
        self.assertTrue(ok_rec)
        self.assertEqual(rec_info["code"], "OK_CANCEL_PROTECTIVE_STOPS")
        self.assertTrue(rec_info["needs_cancel_stops_first"])

        ok_can, n_can, _ = client.cancel_protective_stops("AAPL", source="AUTOPILOT")
        self.assertTrue(ok_can)
        self.assertEqual(n_can, 1)


if __name__ == "__main__":
    unittest.main()
