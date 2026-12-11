"""
===============================================================================
SUITE DE TESTS AUTOMATISÉS : MODE TRADING AUTOMATIQUE (AUTOPILOT) & MULTI-CSV
XGBoost Stock Predictor Pro - Test Suite
===============================================================================
Exécution :
    python tests/test_auto_trader.py
    ou
    pytest tests/
===============================================================================
"""

import json
import os
import sys
import tempfile
import time
import unittest
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from auto_trader_engine import (
    AutoTraderConfig,
    AutoTraderEngine,
    list_watchlist_csv_files,
    load_auto_trader_config,
    load_tickers_from_csv_files,
    save_auto_trader_config,
)
from quant_core import load_portfolio, save_portfolio


class _StubTrader:
    """Stub léger imitant un MLTrader déjà entraîné (pour tests déterministes hors-ligne)."""

    def __init__(self, prob_value: float = 0.75, accuracy: float = 0.68, sharpe: float = 1.6, pf: float = 1.9):
        self.is_trained = True
        self.prob_value = prob_value
        self.accuracy = accuracy
        self.advanced_metrics = {
            "Sharpe Ratio": sharpe,
            "Profit Factor": pf,
            "VaR (95%)": -0.02,
        }

    def get_feature_list(self, df):
        return ["Close"]

    def predict(self, last_row, features):
        return self.prob_value


def _make_ohlcv_df(base_price: float = 100.0, n_days: int = 80, final_price: float | None = None) -> pd.DataFrame:
    """Génère un DataFrame OHLCV synthétique valide pour add_features()."""
    dates = pd.date_range("2025-01-01", periods=n_days, freq="B")
    rng = np.random.default_rng(123)
    noise = rng.normal(0.0005, 0.008, size=n_days)
    prices = base_price * np.exp(np.cumsum(noise))
    if final_price is not None:
        prices[-1] = final_price
    high = prices * 1.01
    low = prices * 0.99
    open_p = prices * 1.00
    volume = np.full(n_days, 1_000_000, dtype=int)
    return pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": prices, "Volume": volume},
        index=dates,
    )


class TestAutoTraderEngine(unittest.TestCase):
    """Tests unitaires et d'intégration pour le mode automatique et la sélection multi-CSV."""

    def test_01_multi_csv_discovery_and_merge(self):
        """Vérifie la découverte des CSV dans WatchList/ et la fusion dédupliquée multi-fichiers."""
        real_csvs = list_watchlist_csv_files()
        self.assertGreater(len(real_csvs), 0, "Le dossier WatchList/ doit contenir des fichiers CSV.")

        # Test avec 2 fichiers CSV temporaires contenant des doublons et suffixes Reuters/Google
        with tempfile.TemporaryDirectory() as tmpdir:
            csv1 = os.path.join(tmpdir, "tech_Watchlist.csv")
            csv2 = os.path.join(tmpdir, "eu_Watchlist.csv")
            with open(csv1, "w", encoding="utf-8") as f:
                f.write("Name;Symbol;Exchange\nApple;AAPL;NASDAQ\nOracle;ORCL.K;NYSE\n")
            with open(csv2, "w", encoding="utf-8") as f:
                f.write("Name,Symbol,Exchange\nApple Inc,AAPL,NASDAQ\nLVMH,EPA:MC,EPA\n")

            files = list_watchlist_csv_files(tmpdir)
            self.assertEqual(len(files), 2)

            merged = load_tickers_from_csv_files(files, watchlists_dir=tmpdir)
            self.assertEqual(len(merged["errors"]), 0)
            self.assertEqual(merged["total_unique"], 3)
            self.assertEqual(set(merged["symbols"]), {"AAPL", "ORCL", "MC.PA"})

    def test_02_config_persistence_roundtrip(self):
        """Vérifie la sauvegarde et le rechargement atomique de AutoTraderConfig."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, "auto_cfg.json")
            cfg = AutoTraderConfig(
                tickers=["AAPL", "MSFT", "MC.PA"],
                csv_sources=["a.csv", "b.csv"],
                scan_interval_sec=30,
                max_open_positions=4,
                take_profit_pct=7.5,
                stop_loss_pct=2.5,
                learning_mode="Walk-Forward Analysis (WFA)",
            )
            save_auto_trader_config(cfg, filepath=cfg_path)
            reloaded = load_auto_trader_config(filepath=cfg_path)
            self.assertEqual(reloaded.tickers, ["AAPL", "MSFT", "MC.PA"])
            self.assertEqual(reloaded.csv_sources, ["a.csv", "b.csv"])
            self.assertEqual(reloaded.take_profit_pct, 7.5)
            self.assertEqual(reloaded.learning_mode, "Walk-Forward Analysis (WFA)")

    def test_03_candidate_scoring_ranking(self):
        """Vérifie que le score composite privilégie la meilleure rentabilité/conviction."""
        strong = AutoTraderEngine.compute_candidate_score(
            prob_buy=0.80,
            metrics={"Sharpe Ratio": 2.0, "Profit Factor": 2.4, "accuracy": 0.72},
            triggers={"trend_regime": {"status": "BULLISH"}, "volume_surge": {"status": "INSTITUTIONAL_INFLOW"}},
        )
        weak = AutoTraderEngine.compute_candidate_score(
            prob_buy=0.55,
            metrics={"Sharpe Ratio": 0.2, "Profit Factor": 1.0, "accuracy": 0.51},
            triggers={"trend_regime": {"status": "BEARISH"}},
        )
        self.assertGreater(strong, weak)

    def test_04_full_autonomous_buy_sell_rebuy_cycle(self):
        """Vérifie la boucle complète : Achat auto -> Take-Profit Vente auto -> Ré-achat auto."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pf_path = os.path.join(tmpdir, "pf.json")
            state_path = os.path.join(tmpdir, "state.json")
            save_portfolio({"cash": 100000.0, "positions": {}, "history": []}, filepath=pf_path, allow_reset=True)

            # Prix pilotés par étape
            price_state = {"AAPL": 100.0, "MSFT": 200.0}
            stubs = {
                "AAPL": _StubTrader(prob_value=0.82, sharpe=2.1, pf=2.3),
                "MSFT": _StubTrader(prob_value=0.74, sharpe=1.5, pf=1.8),
            }

            def mock_fetch(sym, period, interval):
                return _make_ohlcv_df(base_price=price_state[sym], final_price=price_state[sym])

            def mock_macro(period, interval):
                dates = pd.date_range("2025-01-01", periods=80, freq="B")
                return pd.DataFrame({"VIX": np.full(80, 16.0)}, index=dates)

            engine = AutoTraderEngine(
                data_fetcher=mock_fetch,
                macro_fetcher=mock_macro,
                price_fetcher=lambda s: price_state[s],
                state_file=state_path,
            )
            cfg = AutoTraderConfig(
                tickers=["AAPL", "MSFT"],
                max_open_positions=1,
                position_size_pct=20.0,
                min_cash_reserve_pct=10.0,
                min_buy_prob=0.60,
                sell_prob_threshold=0.45,
                take_profit_pct=5.0,
                stop_loss_pct=3.0,
                use_rsi_shield=False,
                cooldown_sec=0,
                portfolio_path=pf_path,
            )
            engine.config = cfg
            engine.register_models(stubs)

            # CYCLE 1 : doit sélectionner et acheter AAPL (score le plus élevé)
            r1 = engine.run_single_cycle()
            self.assertEqual(len(r1["buys"]), 1)
            self.assertEqual(r1["buys"][0]["symbol"], "AAPL")
            pf1 = load_portfolio(filepath=pf_path)
            self.assertIn("AAPL", pf1["positions"])

            # CYCLE 2 : AAPL monte de +10% (>= TP 5%) -> Vente automatique + Ré-achat dans la foulée
            price_state["AAPL"] = 110.0
            stubs["AAPL"].prob_value = 0.50  # Neutre après prise de profit
            r2 = engine.run_single_cycle()
            self.assertEqual(len(r2["sells"]), 1)
            self.assertEqual(r2["sells"][0]["symbol"], "AAPL")
            self.assertGreater(r2["sells"][0]["pnl"], 0.0, "Le Take-Profit doit générer un PnL positif.")
            # Cash libéré -> achat automatique de MSFT au même cycle !
            self.assertEqual(len(r2["buys"]), 1)
            self.assertEqual(r2["buys"][0]["symbol"], "MSFT")
            pf2 = load_portfolio(filepath=pf_path)
            self.assertNotIn("AAPL", pf2["positions"])
            self.assertIn("MSFT", pf2["positions"])

    def test_05_stop_loss_and_vix_circuit_breaker(self):
        """Vérifie la vente automatique sur Stop-Loss et le blocage d'achat si VIX > seuil."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pf_path = os.path.join(tmpdir, "pf.json")
            state_path = os.path.join(tmpdir, "state.json")
            # Portefeuille avec position ouverte sur NVDA à 100 $
            save_portfolio(
                {
                    "cash": 80000.0,
                    "positions": {"NVDA": {"qty": 100, "avg_price": 100.0, "stop_loss": 95.0, "take_profit": 115.0}},
                    "history": [],
                },
                filepath=pf_path,
                allow_reset=True,
            )

            stubs = {
                "NVDA": _StubTrader(prob_value=0.70),
                "MSFT": _StubTrader(prob_value=0.85),
            }

            def mock_fetch(sym, period, interval):
                px = 90.0 if sym == "NVDA" else 200.0  # NVDA chute -10% -> Stop-Loss !
                return _make_ohlcv_df(base_price=100.0 if sym == "NVDA" else 200.0, final_price=px)

            def mock_macro_crisis(period, interval):
                dates = pd.date_range("2025-01-01", periods=80, freq="B")
                return pd.DataFrame({"VIX": np.full(80, 38.0)}, index=dates)  # Panique VIX > 30

            engine = AutoTraderEngine(
                data_fetcher=mock_fetch,
                macro_fetcher=mock_macro_crisis,
                price_fetcher=lambda s: 90.0 if s == "NVDA" else 200.0,
                state_file=state_path,
            )
            engine.config = AutoTraderConfig(
                tickers=["NVDA", "MSFT"],
                stop_loss_pct=5.0,
                use_vix_breaker=True,
                vix_max_threshold=30.0,
                use_rsi_shield=False,
                portfolio_path=pf_path,
            )
            engine.register_models(stubs)

            rep = engine.run_single_cycle()
            self.assertEqual(len(rep["sells"]), 1, "NVDA doit être vendue automatiquement par Stop-Loss.")
            self.assertEqual(len(rep["buys"]), 0, "Aucun achat ne doit avoir lieu quand le VIX dépasse 30.")

    def test_06_background_loop_start_pause_resume_and_clean_stop(self):
        """Vérifie le démarrage en boucle, la pause/reprise et l'interruption propre par stop()."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pf_path = os.path.join(tmpdir, "pf.json")
            state_path = os.path.join(tmpdir, "state.json")
            save_portfolio({"cash": 50000.0, "positions": {}, "history": []}, filepath=pf_path, allow_reset=True)

            engine = AutoTraderEngine(
                data_fetcher=lambda s, p, i: _make_ohlcv_df(100.0, final_price=100.0),
                macro_fetcher=lambda p, i: None,
                price_fetcher=lambda s: 100.0,
                state_file=state_path,
            )
            cfg = AutoTraderConfig(
                tickers=["AAPL"],
                scan_interval_sec=1,
                min_buy_prob=0.90,  # Pas d'ordre pour tester uniquement la boucle
                dry_run=True,
                portfolio_path=pf_path,
            )

            ok, msg = engine.start(cfg, trained_models={"AAPL": _StubTrader(prob_value=0.60)})
            self.assertTrue(ok, msg)
            time.sleep(1.3)

            st_running = engine.get_status()
            self.assertTrue(st_running["is_running"])
            self.assertGreaterEqual(st_running["cycle_count"], 1)

            engine.pause()
            self.assertTrue(engine.get_status()["is_paused"])
            engine.resume()
            self.assertFalse(engine.get_status()["is_paused"])

            ok_stop, _ = engine.stop(timeout=3.0)
            self.assertTrue(ok_stop)
            self.assertFalse(engine.get_status()["is_running"])

    def test_07_emergency_kill_switch_liquidate_all(self):
        """Vérifie que le Kill Switch interrompt le moteur et liquide 100% des positions en Cash."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pf_path = os.path.join(tmpdir, "pf.json")
            state_path = os.path.join(tmpdir, "state.json")
            save_portfolio(
                {
                    "cash": 50000.0,
                    "positions": {
                        "AAPL": {"qty": 10, "avg_price": 150.0},
                        "MSFT": {"qty": 5, "avg_price": 300.0},
                    },
                    "history": [],
                },
                filepath=pf_path,
                allow_reset=True,
            )

            engine = AutoTraderEngine(
                price_fetcher=lambda s: 160.0 if s == "AAPL" else 310.0,
                state_file=state_path,
            )
            engine.config = AutoTraderConfig(tickers=["AAPL", "MSFT"], portfolio_path=pf_path)

            closed, pnl, _ = engine.emergency_liquidate_all()
            self.assertEqual(closed, 2)
            self.assertGreater(pnl, 0.0)
            pf_after = load_portfolio(filepath=pf_path)
            self.assertEqual(len(pf_after["positions"]), 0)
            self.assertGreater(pf_after["cash"], 50000.0)

    def test_08_new_quant_features_and_time_decay_weights(self):
        """Vérifie les nouvelles features quantitatives (DI_Diff, ER_10, Donchian, MACD_Hist, etc.) et la pondération temporelle."""
        from quant_core import MLTrader, add_features, join_macro_data

        df_raw = _make_ohlcv_df(base_price=100.0, n_days=120)
        df_feat = add_features(df_raw, labeling_mode="triple_barrier")
        dates = df_raw.index
        macro_df = pd.DataFrame({
            "SPY_Return": np.zeros(len(dates)),
            "SPY_Ret_5d": np.zeros(len(dates)),
            "SPY_Ret_20d": np.zeros(len(dates)),
            "VIX": np.linspace(15.0, 22.0, len(dates)),
            "TNX": np.full(len(dates), 4.2),
            "DXY_Return": np.zeros(len(dates)),
            "VIX_Term_Ratio": np.ones(len(dates)),
            "Yield_Spread": np.full(len(dates), 0.5),
        }, index=dates)
        df_full = join_macro_data(df_feat, macro_df)

        for col in ["RSI_Change_5", "MACD_Hist", "MACD_Hist_Slope", "DI_Diff", "ER_10",
                    "Donchian_Pos_20", "Downside_Vol_20", "Pos_52w", "VIX_Change_5d"]:
            self.assertIn(col, df_full.columns, f"Nouvelle feature {col} manquante.")

        # Dernière bougie t strictement conservée avec Target NaN
        self.assertEqual(df_full.index[-1], df_raw.index[-1])
        self.assertTrue(np.isnan(df_full["Target"].iloc[-1]))

        # Pondération temporelle croissante (les observations récentes pèsent plus que les anciennes)
        y_mock = pd.Series([0, 1, 0, 0, 1, 0, 0, 1, 0, 1])
        w = MLTrader._compute_sample_weights(y_mock, min_decay_weight=0.45)
        self.assertEqual(len(w), len(y_mock))
        self.assertAlmostEqual(float(np.mean(w)), 1.0, places=4)
        self.assertGreater(w[-1], w[1], "Le poids de la classe 1 récente doit dépasser celui de la classe 1 ancienne.")

    def test_09_wfa_quality_filter_and_adaptive_regime_sizing(self):
        """Vérifie le filtre Qualité WFA (Point 1) et le Sizing Adaptatif SPY/VIX (Point 2)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pf_path = os.path.join(tmpdir, "pf.json")
            state_path = os.path.join(tmpdir, "state.json")
            save_portfolio({"cash": 100000.0, "positions": {}, "history": []}, filepath=pf_path, allow_reset=True)

            # GOOD : PF 1.30 / Sharpe +0.35 -> doit passer
            # BAD  : Prob 0.85 mais PF 0.65 / Sharpe -0.30 -> doit être bloquée par Filtre Qualité WFA !
            stubs = {
                "MA": _StubTrader(prob_value=0.60, sharpe=0.35, pf=1.30),
                "MCO": _StubTrader(prob_value=0.85, sharpe=-0.30, pf=0.65),
            }

            def mock_fetch(sym, period, interval):
                return _make_ohlcv_df(base_price=100.0, final_price=100.0)

            # Régime défensif : VIX = 24.0 (>= 20) et SPY < SMA200 (0.0) -> taille divisée par 2 (15% -> 7.5%)
            def mock_macro_defensive(period, interval):
                dates = pd.date_range("2025-01-01", periods=80, freq="B")
                return pd.DataFrame(
                    {"VIX": np.full(80, 24.0), "SPY_Above_SMA200": np.zeros(80)},
                    index=dates,
                )

            engine = AutoTraderEngine(
                data_fetcher=mock_fetch,
                macro_fetcher=mock_macro_defensive,
                price_fetcher=lambda s: 100.0,
                state_file=state_path,
            )
            engine.config = AutoTraderConfig(
                tickers=["MA", "MCO"],
                max_open_positions=5,
                position_size_pct=15.0,
                min_buy_prob=0.52,
                use_rsi_shield=False,
                use_wfa_quality_filter=True,
                min_wfa_profit_factor=1.0,
                min_wfa_sharpe=0.0,
                use_adaptive_regime_sizing=True,
                defensive_size_multiplier=0.50,
                portfolio_path=pf_path,
            )
            engine.register_models(stubs)

            rep = engine.run_single_cycle()
            self.assertEqual(len(rep["buys"]), 1, "Seule MA doit être achetée ; MCO doit être filtrée par Qualité WFA.")
            self.assertEqual(rep["buys"][0]["symbol"], "MA")
            # En régime défensif (x0.50), allocation = 7.5% de 100 000$ = 7 500$ -> ~74 actions à 100$ (et non 149)
            self.assertLessEqual(rep["buys"][0]["qty"], 75)
            self.assertGreaterEqual(rep["buys"][0]["qty"], 70)

            st_snap = engine.get_status()
            self.assertIn("DÉFENSIF", st_snap["market_regime"])
            self.assertAlmostEqual(st_snap["effective_position_pct"], 7.5, places=1)
            mco_row = next(r for r in st_snap["last_rankings"] if r["symbol"] == "MCO")
            self.assertIn("QUALITÉ WFA", mco_row["status"])

    def test_10_state_persistence_and_restore_after_restart(self):
        """Vérifie que les transactions (trade_events, logs, PnL) sont restaurées après régénération de l'appli."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pf_path = os.path.join(tmpdir, "pf.json")
            state_path = os.path.join(tmpdir, "auto_state.json")
            save_portfolio({"cash": 100000.0, "positions": {}, "history": []}, filepath=pf_path, allow_reset=True)

            # Vérifier aussi les nouvelles valeurs par défaut (capture utilisateur)
            d = AutoTraderConfig()
            self.assertEqual(d.scan_interval_sec, 3600)
            self.assertEqual(d.max_open_positions, 10)
            self.assertEqual(d.position_size_pct, 12.0)
            self.assertEqual(d.min_cash_reserve_pct, 10.0)
            self.assertEqual(d.min_buy_prob, 0.52)
            self.assertEqual(d.sell_prob_threshold, 0.45)
            self.assertEqual(d.take_profit_pct, 6.0)
            self.assertEqual(d.stop_loss_pct, 4.0)
            self.assertTrue(d.use_live_intraday_price)
            self.assertEqual(d.trailing_atr_mult, 2.0)
            self.assertEqual(d.trailing_stop_pct, 3.0)
            self.assertTrue(d.use_partial_take_profit)
            self.assertEqual(d.partial_take_profit_pct, 3.0)
            self.assertEqual(d.partial_take_profit_ratio, 0.45)
            self.assertEqual(d.cooldown_sec, 21600)
            self.assertEqual(d.min_wfa_profit_factor, 1.05)
            self.assertEqual(d.min_wfa_sharpe, 0.20)
            self.assertEqual(d.defensive_size_multiplier, 0.50)

            engine1 = AutoTraderEngine(
                data_fetcher=lambda s, p, i: _make_ohlcv_df(100.0, final_price=100.0),
                macro_fetcher=lambda p, i: None,
                price_fetcher=lambda s: 100.0,
                state_file=state_path,
            )
            engine1.config = AutoTraderConfig(
                tickers=["AAPL"],
                use_rsi_shield=False,
                portfolio_path=pf_path,
            )
            engine1.register_models({"AAPL": _StubTrader(prob_value=0.70, sharpe=0.30, pf=1.25)})
            engine1.run_single_cycle()
            self.assertEqual(engine1.get_status()["total_buys"], 1)

            # Simule un redémarrage complet / régénération de l'application (nouvelle instance)
            engine2 = AutoTraderEngine(state_file=state_path)
            st2 = engine2.get_status()
            self.assertEqual(st2["total_buys"], 1, "Le compteur d'achats doit être restauré après redémarrage.")
            self.assertEqual(len(st2["trade_events"]), 1, "Les transactions Autopilot doivent être restaurées.")
            self.assertEqual(st2["trade_events"][0]["ticker"], "AAPL")
            self.assertGreaterEqual(st2["cycle_count"], 1)

    def test_11_live_intraday_price_partial_tp_and_tight_trailing_stop(self):
        """Vérifie le prix live intraday (Point 1), la prise de profit partielle et le trailing stop serré (Point 2)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pf_path = os.path.join(tmpdir, "pf.json")
            state_path = os.path.join(tmpdir, "state_11.json")
            save_portfolio(
                {
                    "cash": 90000.0,
                    "positions": {
                        "AAPL": {"qty": 10, "avg_price": 100.0, "stop_loss": 96.0, "take_profit": 110.0},
                        "MSFT": {"qty": 10, "avg_price": 200.0, "stop_loss": 192.0, "take_profit": 220.0},
                    },
                    "history": [],
                },
                filepath=pf_path,
                allow_reset=True,
            )

            # Close journalier figé à 100 / 200, mais prix live intraday qui bouge !
            live_prices = {"AAPL": 101.8, "MSFT": 206.5}
            stubs = {
                "AAPL": _StubTrader(prob_value=0.65),
                "MSFT": _StubTrader(prob_value=0.65),
            }

            engine = AutoTraderEngine(
                data_fetcher=lambda s, p, i: _make_ohlcv_df(base_price=100.0 if s == "AAPL" else 200.0, final_price=100.0 if s == "AAPL" else 200.0),
                macro_fetcher=lambda p, i: None,
                price_fetcher=lambda s: live_prices[s],
                state_file=state_path,
            )
            engine.config = AutoTraderConfig(
                tickers=["AAPL", "MSFT"],
                use_live_intraday_price=True,
                take_profit_pct=3.0,
                sell_prob_threshold=0.50,
                use_trailing_stop=True,
                trailing_stop_pct=1.5,
                trailing_atr_mult=1.25,
                use_partial_take_profit=True,
                partial_take_profit_pct=1.5,
                partial_take_profit_ratio=0.50,
                min_buy_prob=0.95,  # Pas de rachat pour isoler les ventes
                portfolio_path=pf_path,
            )
            engine.register_models(stubs)

            # CYCLE 1 :
            # - MSFT prix live = 206.5 (+3.25% >= TP 3%) -> Vente totale grâce au prix live intraday !
            # - AAPL prix live = 101.8 (+1.8% >= TP partiel 1.5%, < TP 3%) -> Vente partielle 50% (5 actions) + SL au PRU
            r1 = engine.run_single_cycle()
            self.assertEqual(len(r1["sells"]), 2)
            pf1 = load_portfolio(filepath=pf_path)
            self.assertNotIn("MSFT", pf1["positions"], "MSFT doit être vendue totalement sur prix live +3.25%.")
            self.assertIn("AAPL", pf1["positions"])
            self.assertEqual(pf1["positions"]["AAPL"]["qty"], 5, "50% d'AAPL (5 actions) doivent rester ouvertes.")
            self.assertTrue(pf1["positions"]["AAPL"].get("partial_tp_taken"))
            self.assertGreaterEqual(pf1["positions"]["AAPL"]["stop_loss"], 100.0, "Le SL doit être sécurisé au PRU.")

            # CYCLE 2 : AAPL monte à 102.8 -> le Trailing Stop serré (1.5% sous 102.8 = 101.258) remonte
            live_prices["AAPL"] = 102.8
            r2 = engine.run_single_cycle()
            self.assertEqual(len(r2["sells"]), 0)
            pf2 = load_portfolio(filepath=pf_path)
            self.assertAlmostEqual(pf2["positions"]["AAPL"]["stop_loss"], 102.8 * (1.0 - 0.015), places=2)

            # CYCLE 3 : AAPL recule à 101.10 (sous le Trailing Stop 101.26) -> Vente totale du solde en gain !
            live_prices["AAPL"] = 101.10
            r3 = engine.run_single_cycle()
            self.assertEqual(len(r3["sells"]), 1)
            self.assertEqual(r3["sells"][0]["symbol"], "AAPL")
            self.assertEqual(r3["sells"][0]["qty"], 5)
            self.assertGreater(r3["sells"][0]["pnl"], 0.0)
            pf3 = load_portfolio(filepath=pf_path)
            self.assertNotIn("AAPL", pf3["positions"])

    def test_12_single_ticker_error_does_not_abort_cycle(self):
        """Vérifie qu'une exception sur un ticker n'interrompt pas le cycle Autopilot ni l'évaluation des autres titres."""
        class _BrokenStub(_StubTrader):
            def predict(self, last_row, features):
                raise ValueError("feature_names mismatch simulated")

        with tempfile.TemporaryDirectory() as tmpdir:
            pf_path = os.path.join(tmpdir, "pf.json")
            state_path = os.path.join(tmpdir, "state_12.json")
            save_portfolio({"cash": 100000.0, "positions": {}, "history": []}, filepath=pf_path, allow_reset=True)

            engine = AutoTraderEngine(
                data_fetcher=lambda s, p, i: _make_ohlcv_df(100.0, final_price=100.0),
                macro_fetcher=lambda p, i: None,
                price_fetcher=lambda s: 100.0,
                state_file=state_path,
            )
            engine.config = AutoTraderConfig(
                tickers=["BROKEN", "NVDA"],
                use_rsi_shield=False,
                use_wfa_quality_filter=False,
                portfolio_path=pf_path,
            )
            engine.register_models({
                "BROKEN": _BrokenStub(prob_value=0.70),
                "NVDA": _StubTrader(prob_value=0.75, sharpe=0.50, pf=1.40),
            })

            report = engine.run_single_cycle()
            self.assertEqual(report["rankings_count"], 1)
            self.assertEqual(len(report["buys"]), 1)
            self.assertEqual(report["buys"][0]["symbol"], "NVDA")
            st = engine.get_status()
            self.assertTrue(any(log.get("level") == "WARN" and log.get("ticker") == "BROKEN" for log in st["logs"]))

    def test_13_successful_single_cycle_clears_last_error_and_heals_features(self):
        """Vérifie qu'un cycle manuel réussi efface `last_error` et synchronise `trader.features`."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pf_path = os.path.join(tmpdir, "pf.json")
            state_path = os.path.join(tmpdir, "state_13.json")
            save_portfolio({"cash": 100000.0, "positions": {}, "history": []}, filepath=pf_path, allow_reset=True)

            class _MismatchHealingStub(_StubTrader):
                def __init__(self):
                    super().__init__(prob_value=0.70, sharpe=0.60, pf=1.50)
                    self.features = ["OBSOLETE_COL"]

                def _resolve_expected_features(self, fallback_features=None):
                    return ["Returns", "RSI"]

            stub = _MismatchHealingStub()
            engine = AutoTraderEngine(
                data_fetcher=lambda s, p, i: _make_ohlcv_df(100.0, final_price=100.0),
                macro_fetcher=lambda p, i: None,
                price_fetcher=lambda s: 100.0,
                state_file=state_path,
            )
            engine.config = AutoTraderConfig(
                tickers=["AAPL"],
                use_rsi_shield=False,
                use_wfa_quality_filter=False,
                portfolio_path=pf_path,
            )
            engine._last_error = "feature_names mismatch: old error"
            engine.register_models({"AAPL": stub})

            self.assertEqual(stub.features, ["Returns", "RSI"])
            report = engine.run_single_cycle()
            self.assertEqual(report["rankings_count"], 1)
            self.assertIsNone(engine.get_status()["last_error"])

    def test_14_realtime_notifications_orders_protections_and_dry_run(self):
        """Vérifie le déclenchement des notifications sur BUY, SELL, PARTIAL, Breakeven, VIX, Drawdown, Kill-Switch et Dry-Run."""
        from notifications import NotificationConfig, NotificationDispatcher

        with tempfile.TemporaryDirectory() as tmpdir:
            pf_path = os.path.join(tmpdir, "pf.json")
            state_path = os.path.join(tmpdir, "state_14.json")
            save_portfolio(
                {
                    "cash": 50000.0,
                    "positions": {
                        "AAPL": {"qty": 10, "avg_price": 100.0, "stop_loss": 96.0, "take_profit": 115.0},
                        "MSFT": {"qty": 10, "avg_price": 200.0, "stop_loss": 192.0, "take_profit": 210.0},
                    },
                    "history": [],
                },
                filepath=pf_path,
                allow_reset=True,
            )

            tg_events = []
            mail_events = []
            cfg_notif = NotificationConfig(
                enabled=True,
                telegram_enabled=True,
                telegram_bot_token="tok",
                telegram_chat_id="123",
                email_enabled=True,
                smtp_host="smtp.example.com",
                smtp_username="bot@example.com",
                email_to="user@example.com",
                notify_on_buy=True,
                notify_on_sell=True,
                notify_on_protection=True,
                notify_in_dry_run=True,
            )
            dispatcher = NotificationDispatcher(
                config=cfg_notif,
                telegram_sender=lambda tok, cid, html_txt, timeout: (tg_events.append(html_txt) or True, "OK"),
                email_sender=lambda c, subj, txt, html_b, timeout: (mail_events.append(subj) or True, "OK"),
                max_retries=0,
            )

            live_prices = {"AAPL": 104.5, "MSFT": 211.0, "NVDA": 100.0}
            macro_vix = {"val": 15.0}

            def _macro_fn(p, i):
                dates = pd.date_range("2025-01-01", periods=30, freq="B")
                return pd.DataFrame(
                    {
                        "SPY_Return": np.zeros(30),
                        "VIX": np.full(30, macro_vix["val"]),
                        "TNX": np.full(30, 4.0),
                        "DXY_Return": np.zeros(30),
                        "SPY_Above_SMA200": np.ones(30),
                    },
                    index=dates,
                )

            engine = AutoTraderEngine(
                data_fetcher=lambda s, p, i: _make_ohlcv_df(base_price=live_prices[s], final_price=live_prices[s]),
                macro_fetcher=_macro_fn,
                price_fetcher=lambda s: live_prices[s],
                state_file=state_path,
                notifier=dispatcher,
            )
            engine.config = AutoTraderConfig(
                tickers=["AAPL", "MSFT", "NVDA"],
                use_live_intraday_price=True,
                take_profit_pct=5.0,
                use_atr_stops=False,
                use_breakeven_stop=True,
                use_partial_take_profit=True,
                partial_take_profit_pct=3.0,
                partial_take_profit_ratio=0.40,
                use_vix_breaker=True,
                vix_max_threshold=30.0,
                use_rsi_shield=False,
                use_wfa_quality_filter=False,
                min_buy_prob=0.60,
                portfolio_path=pf_path,
            )
            engine.register_models({
                "AAPL": _StubTrader(prob_value=0.65),
                "MSFT": _StubTrader(prob_value=0.65),
                "NVDA": _StubTrader(prob_value=0.80, sharpe=0.70, pf=1.50),
            })

            # Cycle 1 : MSFT -> Vente Totale (TP +5.5%), AAPL -> Breakeven (+4.5% >= +1R) + Vente Partielle (40%), NVDA -> Achat
            engine.run_single_cycle()
            self.assertTrue(dispatcher.flush(timeout=3.0))
            joined_subj = "\n".join(mail_events)
            self.assertIn("BREAKEVEN STOP", joined_subj)
            self.assertIn("VENTE PARTIELLE EXÉCUTÉE — AAPL", joined_subj)
            self.assertIn("VENTE EXÉCUTÉE — MSFT", joined_subj)
            self.assertIn("ACHAT EXÉCUTÉ — NVDA", joined_subj)
            self.assertEqual(len(tg_events), len(mail_events))

            # Cycle 2 : VIX critique -> Coupe-circuit VIX (1 seule alerte grâce à l'anti-spam)
            mail_events.clear()
            macro_vix["val"] = 33.5
            engine.run_single_cycle()
            engine.run_single_cycle()
            self.assertTrue(dispatcher.flush(timeout=3.0))
            vix_alerts = [s for s in mail_events if "COUPE-CIRCUIT VIX" in s]
            self.assertEqual(len(vix_alerts), 1)

            # Mode Dry-Run : doit aussi notifier avec le badge [DRY-RUN]
            mail_events.clear()
            macro_vix["val"] = 15.0
            engine.config.dry_run = True
            engine.run_single_cycle()
            self.assertTrue(dispatcher.flush(timeout=3.0))
            self.assertTrue(any("[DRY-RUN]" in s for s in mail_events))

            # Kill-Switch -> Liquidation d'urgence notifiée
            mail_events.clear()
            engine.config.dry_run = False
            closed, _, _ = engine.emergency_liquidate_all()
            self.assertGreaterEqual(closed, 1)
            self.assertTrue(dispatcher.flush(timeout=3.0))
            self.assertTrue(any("LIQUIDATION KILL-SWITCH" in s for s in mail_events))

    def test_14_equity_history_sync_on_kill_switch_manual_liquidation_and_reset(self):
        """Vérifie la synchronisation de la courbe d'équité après Kill-Switch, liquidation manuelle et reset."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pf_path = os.path.join(tmpdir, "pf_sync.json")
            state_path = os.path.join(tmpdir, "state_sync.json")

            save_portfolio(
                {
                    "cash": 50000.0,
                    "positions": {
                        "AAPL": {"qty": 100.0, "avg_price": 500.0, "stop_loss": 470.0, "take_profit": 560.0}
                    },
                    "history": [{"action": "BUY", "ticker": "AAPL", "qty": 100.0, "price": 500.0}],
                },
                filepath=pf_path,
                allow_reset=True,
            )

            engine = AutoTraderEngine(
                data_fetcher=lambda s, p, i: _make_ohlcv_df(base_price=500.0, final_price=500.0),
                macro_fetcher=lambda p, i: None,
                price_fetcher=lambda s: 500.0,
                state_file=state_path,
            )
            engine.config = AutoTraderConfig(
                tickers=["AAPL"],
                use_rsi_shield=False,
                use_wfa_quality_filter=False,
                portfolio_path=pf_path,
            )
            engine.register_models({"AAPL": _StubTrader(prob_value=0.65)})
            engine.run_single_cycle()

            # 1. Kill-Switch : doit ajouter un point post-liquidation avec 0 position ouverte et cash == equity
            closed, _, _ = engine.emergency_liquidate_all()
            self.assertEqual(closed, 1)
            st_after_ks = engine.get_status()
            last_pt = st_after_ks["equity_history"][-1]
            self.assertEqual(last_pt["open_positions"], 0)
            self.assertAlmostEqual(last_pt["cash"], last_pt["equity"], places=2)
            self.assertGreater(last_pt["cash"], 90000.0)

            # 2. Liquidation manuelle externe sur un portefeuille à 2 positions -> sync_portfolio_snapshot
            pf_manual = {
                "cash": 70000.0,
                "positions": {"MSFT": {"qty": 100.0, "avg_price": 300.0}},
                "history": [{"action": "BUY", "ticker": "MSFT", "qty": 100.0, "price": 300.0}],
            }
            self.assertTrue(engine.sync_portfolio_snapshot(pf_manual, live_equity=100000.0))
            st_after_buy = engine.get_status()
            self.assertEqual(st_after_buy["equity_history"][-1]["open_positions"], 1)
            self.assertAlmostEqual(st_after_buy["equity_history"][-1]["cash"], 70000.0, places=2)

            pf_liquidated = {
                "cash": 100500.0,
                "positions": {},
                "history": [
                    {"action": "BUY", "ticker": "MSFT", "qty": 100.0, "price": 300.0},
                    {"action": "SELL (Manual)", "ticker": "MSFT", "qty": 100.0, "price": 305.0, "pnl": 500.0},
                ],
            }
            self.assertTrue(engine.sync_portfolio_snapshot(pf_liquidated, live_equity=100500.0))
            st_after_man = engine.get_status()
            self.assertEqual(st_after_man["equity_history"][-1]["open_positions"], 0)
            self.assertAlmostEqual(st_after_man["equity_history"][-1]["cash"], 100500.0, places=2)
            # Appel répété sans changement : ne doit pas dupliquer de point
            self.assertFalse(engine.sync_portfolio_snapshot(pf_liquidated, live_equity=100500.0))

            # 3. Reset complet à 100 000 $ (0 position, 0 historique) -> purge la courbe fantôme et survit au rechargement
            empty_pf = {"cash": 100000.0, "positions": {}, "history": []}
            self.assertTrue(engine.sync_portfolio_snapshot(empty_pf, live_equity=100000.0))
            self.assertEqual(engine.get_status()["equity_history"], [])

            engine_reloaded = AutoTraderEngine(state_file=state_path)
            self.assertEqual(engine_reloaded.get_status()["equity_history"], [])
            self.assertEqual(engine_reloaded.get_status()["cycle_count"], 0)

    def test_15_alpaca_reconciliation_fail_closed_and_rejected_exit_manual_intervention(self):
        """Vérifie la réconciliation fail-closed Alpaca et l'alerte d'intervention manuelle sur sortie rejetée."""
        from alpaca_broker import AlpacaBrokerClient, AlpacaConfig

        with tempfile.TemporaryDirectory() as tmpdir:
            pf_path = os.path.join(tmpdir, "pf_alp_rec.json")
            state_path = os.path.join(tmpdir, "state_alp_rec.json")
            save_portfolio(
                {
                    "cash": 80000.0,
                    "positions": {
                        "AAPL": {"qty": 10.0, "avg_price": 200.0, "stop_loss": 190.0, "take_profit": 240.0}
                    },
                    "history": [],
                },
                filepath=pf_path,
                allow_reset=True,
            )

            mode = {"sync_down": False, "reject_sell": True}
            placed_buys = []

            def _mock_http(method, url, headers, payload, timeout):
                if mode["sync_down"] and method == "GET" and url.endswith("/v2/positions"):
                    return 503, json.dumps({"message": "alpaca api timeout"})
                if method == "GET" and url.endswith("/v2/account"):
                    return 200, json.dumps({
                        "id": "acc-1", "account_number": "PA1", "status": "ACTIVE",
                        "cash": "80000.00", "equity": "81800.00", "buying_power": "160000.00",
                    })
                if method == "GET" and url.endswith("/v2/positions"):
                    return 200, json.dumps([{
                        "symbol": "AAPL", "qty": "10", "qty_available": "10", "side": "long",
                        "avg_entry_price": "200.00", "current_price": "180.00",
                        "market_value": "1800.00", "cost_basis": "2000.00",
                    }])
                if method == "GET" and "/v2/orders?" in url:
                    return 200, json.dumps([])
                if method == "DELETE" and "/v2/positions/" in url:
                    return 200, json.dumps({
                        "id": "ord-close-rej", "symbol": "AAPL", "side": "sell",
                        "type": "market", "time_in_force": "day",
                        "status": "rejected" if mode["reject_sell"] else "filled",
                        "qty": "10", "filled_qty": "0" if mode["reject_sell"] else "10",
                        "filled_avg_price": None if mode["reject_sell"] else "180.00",
                    })
                if method == "POST" and url.endswith("/v2/orders"):
                    if payload.get("side") == "buy":
                        placed_buys.append(payload["symbol"])
                    return 200, json.dumps({
                        "id": "ord-sub-rej", "symbol": payload["symbol"], "side": payload["side"],
                        "type": "market", "time_in_force": "day", "status": "rejected",
                        "qty": payload["qty"], "filled_qty": "0",
                    })
                return 404, json.dumps({"message": f"Unhandled {method} {url}"})

            prot_events = []
            broker = AlpacaBrokerClient(
                config=AlpacaConfig(enabled=True, paper=False, api_key="PK", secret_key="SK"),
                http_requester=_mock_http,
                fill_poll_attempts=0,
                fill_poll_delay=0.0,
            )
            notifier = NotificationDispatcher(NotificationConfig(enabled=True, notify_on_protection=True))
            notifier.notify_protection = lambda **kw: prot_events.append(kw) or True

            engine = AutoTraderEngine(
                data_fetcher=lambda s, p, i: _make_ohlcv_df(base_price=180.0, final_price=180.0),
                macro_fetcher=lambda p, i: None,
                price_fetcher=lambda s: 180.0,
                state_file=state_path,
                notifier=notifier,
                broker=broker,
            )
            engine.config = AutoTraderConfig(
                tickers=["AAPL", "MSFT"],
                dry_run=False,
                use_rsi_shield=False,
                use_wfa_quality_filter=False,
                portfolio_path=pf_path,
            )
            engine.register_models({
                "AAPL": _StubTrader(prob_value=0.35),
                "MSFT": _StubTrader(prob_value=0.80),
            })

            # 1. Sortie SL rejetée sur AAPL -> alerte intervention manuelle + aucun nouvel achat sur MSFT
            res1 = engine.run_single_cycle()
            st1 = engine.get_status()
            self.assertTrue(st1["manual_intervention_required"])
            self.assertTrue(any(a["action"] == "SELL_REJECTED" and a["symbol"] == "AAPL" for a in st1["manual_intervention_alerts"]))
            self.assertTrue(any(e.get("alert_type") == "MANUAL_INTERVENTION" for e in prot_events))
            self.assertEqual(placed_buys, [], "Aucun achat ne doit être tenté tant qu'une sortie est rejetée.")
            self.assertEqual(len(res1["sells"]), 0)

            # 2. Acquittement manuel puis panne de réconciliation pré-cycle -> fail-closed bloque aussi les achats
            self.assertGreaterEqual(engine.clear_manual_intervention(), 1)
            mode["sync_down"] = True
            engine.run_single_cycle()
            st2 = engine.get_status()
            self.assertFalse(st2["reconciliation_ok"])
            self.assertTrue(st2["manual_intervention_required"])
            self.assertEqual(placed_buys, [], "Le mode fail-closed doit bloquer tout achat si Alpaca est injoignable.")

    def test_16_earnings_shield_and_sector_exposure_cap(self):
        """Vérifie le Bouclier Earnings (blackout + SL breakeven) et le Plafond d'Exposition par Secteur."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pf_path = os.path.join(tmpdir, "pf_es.json")
            state_path = os.path.join(tmpdir, "state_es.json")
            save_portfolio(
                {
                    "cash": 90000.0,
                    "positions": {
                        # Position déjà en gain avec SL sous PRU et earnings dans 2 jours -> doit remonter au PRU
                        "MSFT": {"qty": 50.0, "avg_price": 200.0, "stop_loss": 185.0, "take_profit": 260.0}
                    },
                    "history": [],
                },
                filepath=pf_path,
                allow_reset=True,
            )

            prot_events = []
            notifier = NotificationDispatcher(NotificationConfig(enabled=True, notify_on_protection=True))
            notifier.notify_protection = lambda **kw: prot_events.append(kw) or True

            earnings_map = {"MSFT": 2, "TSLA": 2, "NVDA": 15, "AMD": 20, "AVGO": 25, "LLY": 30}
            sector_map = {
                "MSFT": "Technology",
                "TSLA": "Consumer Cyclical",
                "NVDA": "Semiconductors",
                "AMD": "Semiconductors",
                "AVGO": "Semiconductors",
                "LLY": "Healthcare",
            }

            engine = AutoTraderEngine(
                data_fetcher=lambda s, p, i: _make_ohlcv_df(base_price=210.0, final_price=210.0),
                macro_fetcher=lambda p, i: None,
                price_fetcher=lambda s: 210.0,
                state_file=state_path,
                notifier=notifier,
                earnings_fetcher=lambda s: earnings_map.get(s),
                sector_fetcher=lambda s: sector_map.get(s, "Unknown"),
            )
            engine.config = AutoTraderConfig(
                tickers=["TSLA", "NVDA", "AMD", "AVGO", "LLY"],
                max_open_positions=6,
                position_size_pct=15.0,
                use_rsi_shield=False,
                use_wfa_quality_filter=False,
                use_earnings_shield=True,
                earnings_blackout_days=3,
                earnings_breakeven_protect=True,
                use_sector_cap=True,
                max_positions_per_sector=2,
                max_sector_exposure_pct=25.0,
                portfolio_path=pf_path,
            )
            engine.register_models({
                "MSFT": _StubTrader(prob_value=0.65),
                "TSLA": _StubTrader(prob_value=0.95),
                "NVDA": _StubTrader(prob_value=0.90),
                "AMD": _StubTrader(prob_value=0.88),
                "AVGO": _StubTrader(prob_value=0.86),
                "LLY": _StubTrader(prob_value=0.84),
            })

            res = engine.run_single_cycle()
            bought_syms = [b["symbol"] for b in res["buys"]]

            # 1. TSLA (earnings J-2) bloqué par Bouclier Earnings
            self.assertNotIn("TSLA", bought_syms)
            tsla_rank = next(r for r in engine.get_status()["last_rankings"] if r["symbol"] == "TSLA")
            self.assertIn("EARNINGS", tsla_rank["status"])

            # 2. MSFT (position ouverte en gain, earnings J-2) -> SL sécurisé au moins au PRU (200.0)
            pf_after = load_portfolio(filepath=pf_path)
            self.assertGreaterEqual(float(pf_after["positions"]["MSFT"]["stop_loss"]), 200.0)
            self.assertTrue(any(e.get("alert_type") == "EARNINGS_BREAKEVEN" and e.get("symbol") == "MSFT" for e in prot_events))

            # 3. Semi-conducteurs : max 2 positions & expo max 25% -> AVGO bloqué, LLY (Healthcare) acheté
            semi_buys = [s for s in bought_syms if s in ("NVDA", "AMD", "AVGO")]
            self.assertLessEqual(len(semi_buys), 2)
            self.assertNotIn("AVGO", bought_syms)
            self.assertIn("LLY", bought_syms)
            self.assertIn("Semiconductors", res.get("sector_exposure", {}))
            self.assertLessEqual(res["sector_exposure"]["Semiconductors"]["exposure_pct"], 25.5)

    def test_17_market_clock_limit_buy_broker_stop_and_time_stop(self):
        """Vérifie le filtre horloge marché (#4), l'achat Limite protégé (#4), le Stop Broker (#5) et le Time-Stop (#2)."""
        from datetime import datetime, timedelta
        from alpaca_broker import AlpacaBrokerClient, AlpacaConfig

        with tempfile.TemporaryDirectory() as tmpdir:
            pf_path = os.path.join(tmpdir, "pf_live452.json")
            state_path = os.path.join(tmpdir, "state_live452.json")
            old_opened = (datetime.now() - timedelta(days=20)).strftime("%Y-%m-%d %H:%M:%S")
            save_portfolio(
                {
                    "cash": 85000.0,
                    "positions": {
                        "ZOMB": {
                            "qty": 10.0,
                            "avg_price": 100.0,
                            "stop_loss": 92.0,
                            "take_profit": 130.0,
                            "opened_at": old_opened,
                        }
                    },
                    "history": [],
                },
                filepath=pf_path,
                allow_reset=True,
            )

            clock_state = {"is_open": False}
            orders_store = [
                {
                    "id": "ord-stop-zomb",
                    "symbol": "ZOMB",
                    "side": "sell",
                    "type": "stop",
                    "time_in_force": "gtc",
                    "status": "new",
                    "qty": "10",
                    "stop_price": "92.0",
                    "filled_qty": "0",
                }
            ]
            alp_pos = [
                {
                    "symbol": "ZOMB",
                    "qty": "10",
                    "qty_available": "0",
                    "side": "long",
                    "avg_entry_price": "100.00",
                    "current_price": "100.50",
                    "market_value": "1005.00",
                    "cost_basis": "1000.00",
                }
            ]
            posted_orders = []
            seq = {"n": 0}

            def _mock_http(method, url, headers, payload, timeout):
                if method == "GET" and url.endswith("/v2/clock"):
                    return 200, json.dumps({
                        "is_open": clock_state["is_open"],
                        "next_open": "2026-12-10T14:30:00Z",
                        "next_close": "2026-12-10T21:00:00Z",
                        "timestamp": "2026-12-10T15:00:00Z",
                    })
                if method == "GET" and url.endswith("/v2/account"):
                    return 200, json.dumps({
                        "id": "acc-1", "account_number": "PA1", "status": "ACTIVE",
                        "cash": "85000.00", "equity": "86005.00", "buying_power": "170000.00",
                    })
                if method == "GET" and url.endswith("/v2/positions"):
                    return 200, json.dumps(alp_pos)
                if method == "GET" and "/v2/orders?" in url:
                    if "status=open" in url:
                        return 200, json.dumps([o for o in orders_store if o["status"] == "new"])
                    return 200, json.dumps(orders_store)
                if method == "DELETE" and "/v2/orders/" in url:
                    oid = url.rsplit("/", 1)[-1].split("?")[0]
                    for o in orders_store:
                        if o["id"] == oid:
                            o["status"] = "canceled"
                            for p in alp_pos:
                                if p["symbol"] == o["symbol"]:
                                    p["qty_available"] = p["qty"]
                    return 204, ""
                if method == "DELETE" and "/v2/positions/" in url:
                    sym = url.rsplit("/", 1)[-1].split("?")[0]
                    alp_pos[:] = [p for p in alp_pos if p["symbol"] != sym]
                    return 200, json.dumps({
                        "id": "ord-close-zomb", "symbol": sym, "side": "sell",
                        "type": "market", "time_in_force": "day", "status": "filled",
                        "qty": "10", "filled_qty": "10", "filled_avg_price": "100.50",
                    })
                if method == "POST" and url.endswith("/v2/orders"):
                    seq["n"] += 1
                    oid = f"ord-{seq['n']}"
                    posted_orders.append(dict(payload))
                    if payload.get("type") == "stop":
                        ord_obj = {
                            "id": oid, "symbol": payload["symbol"], "side": "sell",
                            "type": "stop", "time_in_force": "gtc", "status": "new",
                            "qty": payload["qty"], "stop_price": payload.get("stop_price"),
                            "filled_qty": "0",
                        }
                        orders_store.append(ord_obj)
                        return 200, json.dumps(ord_obj)
                    ord_obj = {
                        "id": oid, "symbol": payload["symbol"], "side": payload["side"],
                        "type": payload["type"], "time_in_force": payload["time_in_force"],
                        "status": "filled", "qty": payload["qty"], "filled_qty": payload["qty"],
                        "filled_avg_price": "100.00", "limit_price": payload.get("limit_price"),
                    }
                    orders_store.append(ord_obj)
                    return 200, json.dumps(ord_obj)
                return 404, json.dumps({"message": f"Unhandled {method} {url}"})

            broker = AlpacaBrokerClient(
                config=AlpacaConfig(enabled=True, paper=False, api_key="PK", secret_key="SK"),
                http_requester=_mock_http, fill_poll_attempts=0, fill_poll_delay=0.0,
            )
            engine = AutoTraderEngine(
                data_fetcher=lambda s, p, i: _make_ohlcv_df(base_price=100.0, final_price=100.5 if s == "ZOMB" else 100.0),
                macro_fetcher=lambda p, i: None,
                price_fetcher=lambda s: 100.5 if s == "ZOMB" else 100.0,
                state_file=state_path,
                broker=broker,
            )
            engine.config = AutoTraderConfig(
                tickers=["ZOMB", "AAPL"],
                dry_run=False,
                use_rsi_shield=False,
                use_wfa_quality_filter=False,
                require_market_open_for_buys=True,
                use_limit_buy_protection=True,
                limit_buy_slippage_pct=0.5,
                use_broker_stop_loss=True,
                use_time_stop=True,
                time_stop_max_days=15,
                time_stop_stagnation_band_pct=2.0,
                portfolio_path=pf_path,
            )
            engine.register_models({
                "ZOMB": _StubTrader(prob_value=0.60),
                "AAPL": _StubTrader(prob_value=0.90),
            })

            # 1. Marché fermé -> Time-Stop vend ZOMB (en annulant son stop protecteur) mais AAPL achat bloqué
            res1 = engine.run_single_cycle()
            self.assertEqual(len(res1["sells"]), 1)
            self.assertIn("Time-Stop", res1["sells"][0]["reason"])
            self.assertEqual(len(res1["buys"]), 0)
            self.assertFalse(any(o.get("symbol") == "AAPL" for o in posted_orders))

            # 2. Marché ouvert -> AAPL acheté via ordre LIMIT protégé + Stop Broker GTC placé automatiquement
            clock_state["is_open"] = True
            res2 = engine.run_single_cycle()
            self.assertEqual(len(res2["buys"]), 1)
            buy_ord = next(o for o in posted_orders if o.get("symbol") == "AAPL" and o.get("side") == "buy")
            self.assertEqual(buy_ord["type"], "limit")
            self.assertAlmostEqual(float(buy_ord["limit_price"]), 100.5, places=2)
            stop_ord = next(o for o in posted_orders if o.get("symbol") == "AAPL" and o.get("type") == "stop")
            self.assertEqual(stop_ord["time_in_force"], "gtc")
            pf_after = load_portfolio(filepath=pf_path)
            self.assertTrue(bool(pf_after["positions"]["AAPL"].get("broker_stop_order_id")))
            self.assertTrue(bool(pf_after["positions"]["AAPL"].get("opened_at")))


if __name__ == "__main__":
    unittest.main()
