import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import xgboost as xgb
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
try:
    from google import genai
except ImportError:
    genai = None
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
import time
import pickle
import os
import sys
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
import json
import subprocess
import scipy.stats as si
from scipy.optimize import brentq
try:
    import shap
    HAS_SHAP = True
except ImportError:
    shap = None
    HAS_SHAP = False
from tickers_db import (
    MAJOR_STOCKS,
    PREDEFINED_PORTFOLIOS,
    parse_and_validate_watchlist_csv,
    save_translated_watchlist_csv,
)
import glob

# Import du moteur quantitatif centralisé
from quant_core import (
    add_features, get_macro_data as qc_get_macro_data, join_macro_data,
    MLTrader, convert_google_to_yahoo_ticker, get_company_name_from_yahoo,
    get_real_company_name,
    get_option_multiplier_and_legislation, get_black_litterman_weights,
    black_scholes, find_strike_for_delta, run_options_backtest_simulation,
    get_portfolio_path, load_portfolio, save_portfolio, reset_portfolio,
    get_options_portfolio_path, load_options_portfolio, save_options_portfolio, reset_options_portfolio,
    execute_equity_trade, evaluate_multi_regime_triggers
)
from academy_core import (
    render_indicators_academy,
    render_xgboost_academy,
    render_strategy_academy,
    render_advanced_academy,
    render_options_academy,
    render_news_academy
)
from auto_trader_engine import (
    AutoTraderConfig,
    get_global_auto_trader,
    list_watchlist_csv_files,
    load_tickers_from_csv_files,
    load_auto_trader_config,
    save_auto_trader_config,
)
from notifications import (
    NotificationConfig,
    detect_telegram_chat_id,
    load_notification_config,
    save_notification_config,
)
from alpaca_broker import (
    AlpacaConfig,
    get_global_alpaca_broker,
    load_alpaca_config,
    normalize_symbol_for_alpaca,
    save_alpaca_config,
)


def _route_manual_order_via_alpaca(ticker, side, qty, fallback_price, close_full=False):
    """
    Si Alpaca est actif, exécute l'ordre manuel sur Alpaca Markets.
    Retourne None si Alpaca est inactif (mode simulation locale inchangé),
    sinon (ok, order_dict, message, exec_price).
    """
    broker = get_global_alpaca_broker()
    if not broker.is_active():
        return None
    side_low = str(side or "").strip().lower()
    if close_full and side_low == "sell":
        ok, order, msg = broker.close_position(ticker, source="MANUAL")
        if not ok:
            ok, order, msg = broker.submit_order(ticker, "sell", qty, source="MANUAL")
    else:
        ok, order, msg = broker.submit_order(ticker, side_low, qty, source="MANUAL")
    if not ok:
        return False, order, msg, float(fallback_price or 0.0)
    fill_px = float(order.get("filled_avg_price") or 0.0)
    exec_px = fill_px if fill_px > 0 else float(fallback_price or 0.0)
    return True, order, msg, exec_px
# Le chargement des portefeuilles personnalisés est maintenant géré dynamiquement par tickers_db.py

@st.cache_resource(show_spinner="Chargement du modèle Deep Learning NLP (FinBERT)...")
def load_finbert():
    try:
        import torch
        from transformers import pipeline
        # Configuration sur CPU ou GPU selon la disponibilité
        device = 0 if torch.cuda.is_available() else -1
        return pipeline("sentiment-analysis", model="ProsusAI/finbert", device=device)
    except Exception:
        return None


@st.cache_data(ttl=3600)
def get_macro_data(period, interval):
    """Télécharge l'historique des indicateurs macroéconomiques avec cache Streamlit"""
    return qc_get_macro_data(period=period, interval=interval)

@st.cache_data(ttl=3600)
def get_news_sentiment(ticker):
    """Analyse le sentiment des dernières actualités via Deep Learning (FinBERT)"""
    try:
        stock = yf.Ticker(ticker)
        news = stock.news
        if not news:
            return 0, []
            
        finbert = load_finbert()
        if finbert is None:
            return 0, [] # Fallback si le modèle crash
            
        polarities = []
        articles = []
        for n in news[:5]:
            content = n.get('content', {})
            title = content.get('title', '')
            if title:
                result = finbert(title)[0]
                label = result['label']
                score = result['score']
                
                # Traduire le label FinBERT en polarité
                if label == 'positive':
                    pol = score
                elif label == 'negative':
                    pol = -score
                else:
                    pol = 0.0
                    
                polarities.append(pol)
                articles.append({'title': title, 'link': content.get('clickThroughUrl', ''), 'polarity': pol})
                
        avg_polarity = np.mean(polarities) if polarities else 0
        return avg_polarity, articles
    except Exception:
        return 0, []

@st.cache_data(ttl=3600)
def get_implied_volatility(ticker, spot_price=None):
    """Récupère la volatilité implicite moyenne (IV) des options ATM les plus proches."""
    try:
        stock = yf.Ticker(ticker)
        dates = stock.options
        if not dates:
            return 0.20 # Fallback
        
        # Prendre la première échéance (front month)
        chain = stock.option_chain(dates[0])
        
        if spot_price:
            # Filtrer les calls autour de la monnaie (ATM)
            calls = chain.calls
            calls['dist'] = abs(calls['strike'] - spot_price)
            atm_calls = calls.sort_values('dist').head(3)
            iv = atm_calls['impliedVolatility'].mean()
        else:
            iv = chain.calls['impliedVolatility'].median()
            
        if pd.isna(iv) or iv == 0:
            return 0.20
        return float(iv)
    except Exception:
        return 0.20



# Création du dossier pour les modèles
os.makedirs("models", exist_ok=True)

# Configuration de la page
st.set_page_config(page_title="XGBoost Stock Predictor Pro", layout="wide", page_icon="📈")

# --- STYLE CSS PERSONNALISÉ ---
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stMetric {
        background-color: #1e2130;
        padding: 12px;
        border-radius: 10px;
        border: 1px solid #3e4259;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.25rem !important;
        white-space: normal !important;
        word-break: break-word !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.9rem !important;
    }
    .signal-buy {
        color: #00ff00;
        font-weight: bold;
        font-size: 24px;
    }
    .signal-sell {
        color: #ff4b4b;
        font-weight: bold;
        font-size: 24px;
    }
    </style>
    """, unsafe_allow_html=True)

# --- MOTEUR QUANTITATIF ---
# Les fonctions de calcul d'indicateurs (add_features), l'Ensemble Machine Learning (MLTrader),
# et les convertisseurs de tickers sont désormais importés directement depuis quant_core.py.

# --- MODES D'AFFICHAGE ---

def run_single_mode(ticker, period, interval, initial_capital, optimize_model, use_wfa=False, wfa_train_window="5Y", wfa_step="6M", wfa_start_date=None, wfa_end_date=None, strategy_cfg=None):
    st.subheader(f"Analyse Individuelle : {get_company_name_from_yahoo(ticker)}")
    model_path = f"models/{ticker}_model.pkl"
    scfg = strategy_cfg or {}
    labeling_mode = scfg.get("labeling_mode", "triple_barrier")
    calibrate_probs = scfg.get("calibrate_probs", True)
    use_trailing_stop = scfg.get("use_trailing_stop", True)
    use_regime_filters = scfg.get("use_regime_filters", True)
    use_vol_sizing = scfg.get("use_vol_sizing", False)
    
    if f"trader_{ticker}" not in st.session_state:
        st.session_state[f"trader_{ticker}"] = MLTrader()
        
    trader = st.session_state[f"trader_{ticker}"]

    with st.spinner(f"Téléchargement des données pour {ticker}..."):
        df_raw = yf.download(ticker, period=period, interval=interval, progress=False)
        if df_raw.empty:
            st.error(f"Erreur lors du téléchargement. Vérifiez le ticker (recherché: {ticker}).")
            return
        if isinstance(df_raw.columns, pd.MultiIndex):
            df_raw.columns = df_raw.columns.droplevel(1)
        # S'assurer qu'il n'y a pas de colonnes dupliquées (arrive si yfinance télécharge plusieurs tickers)
        df_raw = df_raw.loc[:, ~df_raw.columns.duplicated()].copy()
            
        macro_df = get_macro_data(period, interval)

    df = add_features(df_raw, labeling_mode=labeling_mode)
    if macro_df is not None:
        df = join_macro_data(df, macro_df)
    
    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
    
    with col1:
        if st.button("🧠 Entraîner l'IA sur cette action", use_container_width=True):
            with st.status("Entraînement en cours...") as status:
                try:
                    features = trader.train(
                        df, optimize=optimize_model, use_wfa=use_wfa,
                        wfa_train_window=wfa_train_window, wfa_step=wfa_step,
                        wfa_start_date=wfa_start_date, wfa_end_date=wfa_end_date,
                        calibrate=calibrate_probs,
                        use_trailing_stop=use_trailing_stop,
                        use_regime_filters=use_regime_filters,
                        use_vol_sizing=use_vol_sizing
                    )
                    st.session_state[f"features_{ticker}"] = features
                    try:
                        os.makedirs("models", exist_ok=True)
                        trader.save(model_path)
                        get_global_auto_trader().register_models({ticker: trader})
                    except Exception:
                        pass
                    status.update(label="✅ Modèle entraîné !", state="complete")
                except ValueError as ve:
                    status.update(label="❌ Erreur de paramétrage WFA", state="error")
                    st.error(f"⚠️ {ve}")
                    return
                except Exception as ex:
                    status.update(label="❌ Erreur d'entraînement", state="error")
                    st.error(f"Erreur imprévue : {ex}")
                    return
                
    with col2:
        if trader.is_trained:
            if st.button("💾 Sauvegarder", use_container_width=True):
                trader.save(model_path)
                st.toast("Modèle sauvegardé sur le disque !", icon="💾")
                
    with col3:
        if os.path.exists(model_path):
            if st.button("📂 Charger", use_container_width=True):
                st.session_state[f"trader_{ticker}"] = MLTrader.load(model_path)
                st.toast("Modèle chargé depuis le disque !", icon="📂")
                st.rerun()
                
    with col4:
        if trader.is_trained:
            st.metric("Précision du Modèle", f"{trader.accuracy:.2%}")

    if trader.is_trained:
        last_row = df.iloc[-1:]
        # Default features if loaded from disk without re-training session
        features = trader.get_feature_list(df)
        prob = trader.predict(last_row, features)
        st.progress(float(prob))
        
        st.divider()
        # --- NLP Sentiment Logic ---
        st.subheader("📰 Filtre de Sentiment Actuel (FinBERT)")
        try:
            avg_sentiment, articles = get_news_sentiment(ticker)
            if articles:
                sentiment_text = "Neutre"
                color = "gray"
                if avg_sentiment > 0.15:
                    sentiment_text = "Positif 🟢"
                    color = "green"
                elif avg_sentiment < -0.15:
                    sentiment_text = "Négatif 🔴"
                    color = "red"
                    
                st.markdown(f"Score de Sentiment FinBERT : **<span style='color:{color}'>{avg_sentiment:+.2f} ({sentiment_text})</span>**", unsafe_allow_html=True)
                
                # Alerte de contradiction
                if prob > 0.55 and avg_sentiment < -0.2:
                    st.warning("⚠️ **Contradiction Fondamentale** : L'IA mathématique recommande l'ACHAT, mais l'IA linguistique détecte des nouvelles très NÉGATIVES. Risque de fausse cassure élevé.")
                elif prob < 0.45 and avg_sentiment > 0.2:
                    st.warning("⚠️ **Contradiction Fondamentale** : L'IA mathématique recommande la VENTE, mais l'IA linguistique détecte des nouvelles très POSITIVES.")
            else:
                st.write("Aucune actualité récente disponible pour le NLP.")
        except:
            st.write("Impossible de récupérer les actualités.")
            
        st.divider()
        st.header("📝 Plan de Trading du Jour (Money Management)")
        
        c1, c2, c3, c4 = st.columns([1, 1, 1.5, 1])
        with c1:
            st.subheader("🔮 Signal")
            current_price = last_row['Close'].values[0]
            sma_200 = last_row['SMA_200'].values[0] if 'SMA_200' in last_row.columns else current_price
            
            # --- FILTRE DE RÉGIME (SMA 200) ---
            regime_bull = current_price > sma_200
            
            if prob == 0.0:
                st.markdown("<span class='signal-sell'>⚠️ KRACH (VIX>30) - CASH</span>", unsafe_allow_html=True)
            elif prob > 0.55:
                if regime_bull:
                    st.markdown("<span class='signal-buy'>🟢 ACHAT FORT</span>", unsafe_allow_html=True)
                    st.write("Contexte : Régime Haussier (>SMA 200)")
                else:
                    st.markdown("<span style='color:orange; font-weight:bold; font-size:20px;'>🟡 ACHAT RISQUÉ</span>", unsafe_allow_html=True)
                    st.write("⚠️ Contre-Tendance (<SMA 200)")
                st.write(f"Confiance IA : {prob:.1%}")
            elif prob < 0.45:
                if not regime_bull:
                    st.markdown("<span class='signal-sell'>🔴 VENTE / SHORT</span>", unsafe_allow_html=True)
                else:
                    st.markdown("<span class='signal-sell'>🔴 VENTE / CASH</span>", unsafe_allow_html=True)
                st.write(f"Confiance Baisse : {1-prob:.1%}")
            else:
                st.write("⚪ **NEUTRE** / Attente")
                
        with c2:
            st.subheader("📰 Sentiment News")
            avg_pol, articles = get_news_sentiment(ticker)
            if avg_pol > 0.1:
                st.success(f"Positif (+{avg_pol:.2f})")
            elif avg_pol < -0.1:
                st.error(f"Négatif ({avg_pol:.2f})")
            else:
                st.info(f"Neutre ({avg_pol:.2f})")
                
        with c3:
            st.subheader("🛡️ Gestion du Risque (Kelly)")
            current_atr = last_row['ATR'].values[0] if 'ATR' in last_row.columns else current_price * 0.02
            
            stop_loss = current_price - (1.5 * current_atr) if prob > 0.5 else current_price + (1.5 * current_atr)
            take_profit = current_price + (3 * current_atr) if prob > 0.5 else current_price - (3 * current_atr)
            risk_per_share = abs(current_price - stop_loss)
            
            # --- CRITÈRE DE KELLY (Half-Kelly) ---
            adv_m = getattr(trader, 'advanced_metrics', {})
            kelly_pct = adv_m.get('Kelly %', adv_m.get('Trade Kelly %', 0.0))
            half_kelly_pct = adv_m.get('Half Kelly %', min(0.05, max(0.0, kelly_pct / 2.0)))
            if kelly_pct > 0:
                risk_pct = min(half_kelly_pct, 0.05) # Max 5% du compte
                st.info(f"Half-Kelly Actif : {risk_pct*100:.2f}% (Plein Kelly: {kelly_pct*100:.2f}%)")
            elif adv_m.get('Total Trades', 0) > 0:
                risk_pct = 0.01
                st.warning("Edge statistique insuffisant (Kelly ≤ 0). Risque prudent par défaut : 1.00%")
            else:
                risk_pct = 0.01
                st.info("Historique de trades insuffisant pour Kelly. Risque par défaut : 1.00%")
                
            max_loss = initial_capital * risk_pct
            
            if prob > 0.55:
                # Régime ACHAT
                stop_loss = current_price - (1.5 * current_atr)
                take_profit = current_price + (3.0 * current_atr)
                risk_per_share = abs(current_price - stop_loss)
                position_size = int(max_loss / risk_per_share) if risk_per_share > 0 else 0
                total_investment = position_size * current_price
                if total_investment > initial_capital:
                    position_size = int(initial_capital / current_price)
                    total_investment = position_size * current_price
                st.markdown(f"""
                - **Orientation** : 🟢 **ACHAT FORT (LONG)**
                - **Prix Actuel** : {current_price:.2f} $
                - **Taille de position** : {position_size} actions ({total_investment:,.2f} $)
                - **Stop-Loss (1.5 ATR)** : <span style='color:red'>{stop_loss:.2f} $</span>
                - **Take-Profit (3.0 ATR)** : <span style='color:green'>{take_profit:.2f} $</span>
                """, unsafe_allow_html=True)
            elif prob < 0.45:
                # Régime VENTE / SHORT
                stop_loss = current_price + (1.5 * current_atr)
                take_profit = current_price - (3.0 * current_atr)
                position_size = 0
                total_investment = 0.0
                st.markdown(f"""
                - **Orientation** : 🔴 **VENTE / CASH (SHORT)**
                - **Prix Actuel** : {current_price:.2f} $
                - **Position suggérée** : **0 action (100% Cash / Put)**
                - **Invalidation Haussière (SL)** : <span style='color:red'>{stop_loss:.2f} $</span>
                - **Cible Baissière (TP)** : <span style='color:green'>{take_profit:.2f} $</span>
                """, unsafe_allow_html=True)
            else:
                # Régime NEUTRE / ATTENTE
                sl_ref = current_price - (1.5 * current_atr)
                tp_ref = current_price + (3.0 * current_atr)
                position_size = 0
                total_investment = 0.0
                stop_loss = sl_ref
                take_profit = tp_ref
                st.markdown(f"""
                - **Orientation** : ⚪ **NEUTRE (ATTENTE)**
                - **Prix Actuel** : {current_price:.2f} $
                - **Position suggérée** : **0 action (En attente de signal clair)**
                - *Niveaux de référence Achat : SL = {sl_ref:.2f} $ | TP = {tp_ref:.2f} $*
                """)
                
        with c4:
            st.subheader("📑 Exécution & Export")
            sig_name = 'ACHAT' if prob > 0.55 else ('VENTE/SHORT' if prob < 0.45 else 'NEUTRE/ATTENTE')
            export_text = f"DATE: {datetime.now().strftime('%Y-%m-%d')}\n"
            export_text += f"ACTION: {ticker}\n"
            export_text += f"SIGNAL: {sig_name}\n"
            export_text += f"PRIX ENTREE: {current_price:.2f} $\n"
            export_text += f"STOP-LOSS: {stop_loss:.2f} $\n"
            export_text += f"TAKE-PROFIT: {take_profit:.2f} $\n"
            export_text += f"TAILLE POSITION: {position_size} actions\n"
            export_text += f"RISQUE MAX: {max_loss:.2f} $\n"
            
            st.download_button(
                label="📥 Télécharger le Plan",
                data=export_text,
                file_name=f"Trading_Plan_{ticker}.txt",
                mime="text/plain"
            )
            
            # --- PAPER TRADING BUTTON ---
            if prob > 0.55 and position_size > 0:
                if st.button("🚀 Exécuter sur le Paper Trading", key=f"exec_paper_buy_{ticker}"):
                    pf = load_portfolio()
                    if not isinstance(pf.get('positions'), dict):
                        pf['positions'] = {}
                    if not isinstance(pf.get('history'), list):
                        pf['history'] = []

                    alp_res = _route_manual_order_via_alpaca(ticker, "buy", position_size, current_price)
                    if alp_res is not None:
                        ok_alp, alp_order, alp_msg, exec_price = alp_res
                        if not ok_alp:
                            st.error(f"❌ Échec ordre Alpaca : {alp_msg}")
                        else:
                            total_cost = position_size * exec_price
                            if pf.get('cash', 0.0) >= total_cost:
                                pf['cash'] -= total_cost
                            if ticker in pf['positions']:
                                old_qty = pf['positions'][ticker]['qty']
                                old_price = pf['positions'][ticker]['avg_price']
                                new_qty = old_qty + position_size
                                new_price = ((old_qty * old_price) + total_cost) / new_qty
                                pf['positions'][ticker] = {'qty': new_qty, 'avg_price': new_price, 'stop_loss': float(stop_loss), 'take_profit': float(take_profit), 'broker': 'ALPACA'}
                            else:
                                pf['positions'][ticker] = {'qty': position_size, 'avg_price': exec_price, 'stop_loss': float(stop_loss), 'take_profit': float(take_profit), 'broker': 'ALPACA'}
                            pf['history'].append({
                                'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                'action': 'BUY (Alpaca)',
                                'ticker': normalize_symbol_for_alpaca(ticker),
                                'qty': position_size,
                                'price': exec_price,
                                'total': total_cost,
                                'alpaca_order_id': alp_order.get('id', ''),
                                'broker': 'ALPACA',
                            })
                            save_portfolio(pf)
                            get_global_auto_trader().sync_portfolio_snapshot(pf)
                            st.success(f"🦙 {alp_msg}")
                    else:
                        # Simulation Event-Driven (Slippage + Commissions)
                        exec_price = current_price * 1.0010  # +0.10% Slippage
                        cost = position_size * exec_price
                        commission = cost * 0.0005           # +0.05% Frais
                        total_cost = cost + commission
                        
                        if pf.get('cash', 0.0) >= total_cost:
                            pf['cash'] -= total_cost
                            # Update positions
                            if ticker in pf['positions']:
                                old_qty = pf['positions'][ticker]['qty']
                                old_price = pf['positions'][ticker]['avg_price']
                                new_qty = old_qty + position_size
                                new_price = ((old_qty * old_price) + total_cost) / new_qty
                                pf['positions'][ticker] = {'qty': new_qty, 'avg_price': new_price, 'stop_loss': float(stop_loss), 'take_profit': float(take_profit)}
                            else:
                                pf['positions'][ticker] = {'qty': position_size, 'avg_price': exec_price, 'stop_loss': float(stop_loss), 'take_profit': float(take_profit)}
                            
                            pf['history'].append({
                                'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                'action': 'BUY',
                                'ticker': ticker,
                                'qty': position_size,
                                'price': exec_price,
                                'total': total_cost
                            })
                            save_portfolio(pf)
                            get_global_auto_trader().sync_portfolio_snapshot(pf)
                            st.success(f"Ordre exécuté virtuellement ! {position_size} actions {ticker} achetées (Slippage et Frais inclus).")
                        else:
                            st.error("Fonds insuffisants dans le Paper Trading.")
            elif prob < 0.45:
                if st.button("🔴 Liquider Position (Paper Trading)", key=f"exec_paper_sell_{ticker}"):
                    pf = load_portfolio()
                    if not isinstance(pf.get('positions'), dict):
                        pf['positions'] = {}
                    if not isinstance(pf.get('history'), list):
                        pf['history'] = []
                    pos_key = ticker if ticker in pf['positions'] else normalize_symbol_for_alpaca(ticker)
                    if pos_key in pf['positions'] and pf['positions'][pos_key].get('qty', 0) > 0:
                        qty = pf['positions'][pos_key]['qty']
                        alp_res = _route_manual_order_via_alpaca(pos_key, "sell", qty, current_price, close_full=True)
                        if alp_res is not None:
                            ok_alp, alp_order, alp_msg, exec_price = alp_res
                            if not ok_alp:
                                st.error(f"❌ Échec liquidation Alpaca : {alp_msg}")
                            else:
                                net_revenue = qty * exec_price
                                pf['cash'] += net_revenue
                                pf['history'].append({
                                    'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                    'action': 'SELL (Alpaca)',
                                    'ticker': normalize_symbol_for_alpaca(pos_key),
                                    'qty': qty,
                                    'price': exec_price,
                                    'total': net_revenue,
                                    'pnl': net_revenue - (qty * pf['positions'][pos_key]['avg_price']),
                                    'alpaca_order_id': alp_order.get('id', ''),
                                    'broker': 'ALPACA',
                                })
                                del pf['positions'][pos_key]
                                save_portfolio(pf)
                                get_global_auto_trader().sync_portfolio_snapshot(pf)
                                st.success(f"🦙 {alp_msg}")
                        else:
                            # Simulation Event-Driven (Slippage + Commissions)
                            exec_price = current_price * 0.9990 # -0.10% Slippage
                            gross_revenue = qty * exec_price
                            commission = gross_revenue * 0.0005 # -0.05% Frais
                            net_revenue = gross_revenue - commission
                            
                            pf['cash'] += net_revenue
                            pf['history'].append({
                                'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                'action': 'SELL',
                                'ticker': pos_key,
                                'qty': qty,
                                'price': exec_price,
                                'total': net_revenue,
                                'pnl': net_revenue - (qty * pf['positions'][pos_key]['avg_price'])
                            })
                            del pf['positions'][pos_key]
                            save_portfolio(pf)
                            get_global_auto_trader().sync_portfolio_snapshot(pf)
                            st.success(f"Position liquidée virtuellement ! {qty} actions {pos_key} vendues (Slippage et Frais déduits).")
                    else:
                        st.warning("Aucune position ouverte sur ce titre.")

        # --- NOUVEAU: COCKPIT DES DÉCLENCHEURS INSTITUTIONNELS (TRIGGERS ENGINE) ---
        st.divider()
        st.subheader("🎯 Cockpit des Déclencheurs Institutionnels (Multi-Triggers)")
        current_vix = float(last_row['VIX'].values[0]) if 'VIX' in last_row.columns and not pd.isna(last_row['VIX'].values[0]) else None
        triggers = evaluate_multi_regime_triggers(
            last_row.iloc[0], current_price, current_atr=current_atr, 
            trader_prob=prob, current_vix=current_vix
        )
        
        trig_c1, trig_c2, trig_c3, trig_c4 = st.columns(4)
        with trig_c1:
            st.markdown(f"**Régime Macro**\n\n{triggers['trend_regime']['badge']}")
            st.caption(triggers['trend_regime']['action'])
        with trig_c2:
            st.markdown(f"**Bouclier RSI**\n\n{triggers['rsi_shield']['badge']}")
            st.caption(triggers['rsi_shield']['action'])
        with trig_c3:
            st.markdown(f"**Flux Volume**\n\n{triggers['volume_surge']['badge']}")
            st.caption(triggers['volume_surge']['action'])
        with trig_c4:
            st.markdown(f"**Volatilité & Squeeze**\n\n{triggers['bollinger_squeeze']['badge']}")
            st.caption(triggers['bollinger_squeeze']['action'])
            
        r_levels = triggers.get('risk_levels', {})
        st.info(
            f"🔒 **Déclencheur de Sécurisation (Breakeven)** : Dès que le cours atteint **{r_levels.get('breakeven_trigger', 0.0):.2f} $** (+1.5 ATR / 1R de gain), "
            f"le Stop-Loss initial (**{r_levels.get('initial_sl', 0.0):.2f} $**) est automatiquement remonté à **{current_price:.2f} $** pour un risque nul !"
        )

        # --- NOUVEAU: STRATÉGIE OPTIONS RECOMMANDÉE ---
        st.divider()
        st.subheader("🛡️ Stratégie Dérivée Recommandée (Options)")
        current_price_opt = last_row['Close'].values[0]
        
        # Approximation de la volatilité et du taux sans risque
        vol_opt = df['Returns'].std() * np.sqrt(252)
        r_opt = 0.05
        
        if prob > 0.55:
            multiplier, legislation = get_option_multiplier_and_legislation(ticker)
            # Recommande un Call ATM à 30 jours
            strike_opt = round(current_price_opt, 2)
            t_opt_days = 30
            price_opt, delta_opt, gamma_opt, theta_opt, vega_opt = black_scholes(current_price_opt, strike_opt, t_opt_days/365, r_opt, vol_opt, "call")
            st.success(f"**Recommandation : ACHAT de CALL (Pari Haussier avec Levier)**")
            c_o1, c_o2, c_o3 = st.columns(3)
            c_o1.markdown(f"""
            - **Type** : Call
            - **Strike** : {strike_opt} $
            - **Expiration** : Dans {t_opt_days} jours
            """)
            c_o2.markdown(f"""
            - **Prime Estimée (Coût)** : {price_opt:.2f} $ par action
            - **Coût total du contrat (x{multiplier})** : {price_opt*multiplier:.2f} $
            - **Norme** : {legislation}
            """)
            c_o3.markdown(f"""
            - **Levier Estimé** : {(current_price_opt * delta_opt) / price_opt:.1f}x
            """)
            
            # --- EXÉCUTION CALL OPTIONS ---
            if price_opt > 0:
                cost_per_contract = price_opt * multiplier
                qty_to_buy = int(max_loss / cost_per_contract) if cost_per_contract > 0 else 0
                qty_to_buy = max(1, qty_to_buy) # Au moins 1 contrat
                total_premium = qty_to_buy * cost_per_contract
                
                if st.button(f"🚀 Acheter {qty_to_buy} Contrats CALL (Paper Trading Options)", key=f"exec_opt_call_{ticker}"):
                    pf_opt = load_options_portfolio()
                    if not isinstance(pf_opt.get('positions'), dict):
                        pf_opt['positions'] = {}
                    if not isinstance(pf_opt.get('history'), list):
                        pf_opt['history'] = []
                    if pf_opt.get('cash', 0.0) >= total_premium:
                        pf_opt['cash'] -= total_premium
                        contract_id = f"{ticker}_CALL_{strike_opt}_{t_opt_days}d_{datetime.now().strftime('%Y%m%d%H%M%S')}"
                        pf_opt['positions'][contract_id] = {
                            'ticker': ticker,
                            'type': 'call',
                            'strike': float(strike_opt),
                            'days_to_expiry': int(t_opt_days),
                            'premium': float(price_opt),
                            'qty': int(qty_to_buy),
                            'multiplier': int(multiplier),
                            'underlying_price_at_buy': float(current_price_opt),
                            'buy_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        }
                        pf_opt['history'].append({
                            'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            'action': 'BUY OPTION',
                            'ticker': ticker,
                            'contract': f"CALL Strike {strike_opt}",
                            'qty': int(qty_to_buy),
                            'premium_paid': float(price_opt),
                            'total_cost': float(total_premium)
                        })
                        save_options_portfolio(pf_opt)
                        st.success(f"{qty_to_buy} contrats CALL achetés virtuellement ! Retrouvez-les dans 'Paper Trading (Options)'.")
                    else:
                        st.error("Fonds virtuels (Options) insuffisants.")
        elif prob < 0.45:
            multiplier, legislation = get_option_multiplier_and_legislation(ticker)
            # Recommande un Put ATM à 30 jours
            strike_opt = round(current_price_opt, 2)
            t_opt_days = 30
            price_opt, delta_opt, gamma_opt, theta_opt, vega_opt = black_scholes(current_price_opt, strike_opt, t_opt_days/365, r_opt, vol_opt, "put")
            st.error(f"**Recommandation : ACHAT de PUT (Pari Baissier ou Couverture)**")
            c_o1, c_o2, c_o3 = st.columns(3)
            c_o1.markdown(f"""
            - **Type** : Put
            - **Strike** : {strike_opt} $
            - **Expiration** : Dans {t_opt_days} jours
            """)
            c_o2.markdown(f"""
            - **Prime Estimée (Coût)** : {price_opt:.2f} $ par action
            - **Coût total du contrat (x{multiplier})** : {price_opt*multiplier:.2f} $
            - **Norme** : {legislation}
            """)
            c_o3.markdown(f"""
            - **Levier Estimé** : {(current_price_opt * abs(delta_opt)) / price_opt:.1f}x
            """)
            
            # --- EXÉCUTION PUT OPTIONS ---
            if price_opt > 0:
                cost_per_contract = price_opt * multiplier
                qty_to_buy = int(max_loss / cost_per_contract) if cost_per_contract > 0 else 0
                qty_to_buy = max(1, qty_to_buy) # Au moins 1 contrat
                total_premium = qty_to_buy * cost_per_contract
                
                if st.button(f"🔴 Acheter {qty_to_buy} Contrats PUT (Paper Trading Options)", key=f"exec_opt_put_{ticker}"):
                    pf_opt = load_options_portfolio()
                    if not isinstance(pf_opt.get('positions'), dict):
                        pf_opt['positions'] = {}
                    if not isinstance(pf_opt.get('history'), list):
                        pf_opt['history'] = []
                    if pf_opt.get('cash', 0.0) >= total_premium:
                        pf_opt['cash'] -= total_premium
                        contract_id = f"{ticker}_PUT_{strike_opt}_{t_opt_days}d_{datetime.now().strftime('%Y%m%d%H%M%S')}"
                        pf_opt['positions'][contract_id] = {
                            'ticker': ticker,
                            'type': 'put',
                            'strike': float(strike_opt),
                            'days_to_expiry': int(t_opt_days),
                            'premium': float(price_opt),
                            'qty': int(qty_to_buy),
                            'multiplier': int(multiplier),
                            'underlying_price_at_buy': float(current_price_opt),
                            'buy_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        }
                        pf_opt['history'].append({
                            'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            'action': 'BUY OPTION',
                            'ticker': ticker,
                            'contract': f"PUT Strike {strike_opt}",
                            'qty': int(qty_to_buy),
                            'premium_paid': float(price_opt),
                            'total_cost': float(total_premium)
                        })
                        save_options_portfolio(pf_opt)
                        st.success(f"{qty_to_buy} contrats PUT achetés virtuellement ! Retrouvez-les dans 'Paper Trading (Options)'.")
                    else:
                        st.error("Fonds virtuels (Options) insuffisants.")
        else:
            st.info("Aucune stratégie d'options recommandée en régime neutre ou très incertain.")

    st.divider()
    tab1, tab2, tab3 = st.tabs(["📊 Graphique Technique", "📉 Métriques de Backtest", "🧠 Importance des Variables"])
    
    with tab1:
        st.subheader(f"Analyse Technique : {ticker}")
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, 
                           vertical_spacing=0.1, subplot_titles=('Prix & Moyennes', 'RSI'),
                           row_heights=[0.7, 0.3])
        fig.add_trace(go.Candlestick(x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], name='Prix'), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_20'], name='SMA 20', line=dict(color='orange', width=1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_50'], name='SMA 50', line=dict(color='blue', width=1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['BB_Upper'], name='BB Upper', line=dict(color='rgba(173, 216, 230, 0.5)', dash='dot')), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['BB_Lower'], name='BB Lower', line=dict(color='rgba(173, 216, 230, 0.5)', dash='dot')), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['RSI'], name='RSI', line=dict(color='purple')), row=2, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
        fig.update_layout(height=800, template="plotly_dark", xaxis_rangeslider_visible=False)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        if trader.is_trained:
            raw_bt = getattr(trader, 'backtest_results', None)
            if raw_bt is None or len(raw_bt) == 0:
                st.info("Aucun historique de backtest disponible pour ce modèle. Cliquez sur « Entraîner l'IA sur cette action » pour générer la courbe de test.")
            else:
                with st.expander("🎛️ Laboratoire Backtest (re-simulation instantanée sans ré-entraîner)", expanded=True):
                    bt_profile = st.radio(
                        "Profil de simulation Backtest",
                        [
                            "Classique (55% / 45%)",
                            "Adaptatif WFA (auto)",
                            "Miroir Autopilot",
                            "Personnalisé",
                        ],
                        index=2,
                        horizontal=True,
                        key=f"bt_lab_profile_{ticker}",
                        help="Re-simule uniquement le backtest sur les prédictions de test déjà calculées, sans modifier le modèle ni le robot réel.",
                    )

                    saved_auto_cfg = load_auto_trader_config()
                    sim_use_adaptive = False
                    sim_adaptive_entry_margin = 0.03
                    sim_adaptive_exit_margin = 0.04
                    sim_entry_thr = 0.55
                    sim_exit_thr = 0.45
                    sim_use_atr_stops = True
                    sim_use_trailing_stop = bool(use_trailing_stop)
                    sim_trailing_atr_mult = 2.0
                    sim_trailing_stop_pct = 0.0
                    sim_use_breakeven = True
                    sim_tp_pct = 0.0
                    sim_sl_pct = 0.0
                    sim_use_partial_tp = False
                    sim_partial_tp_pct = 3.0
                    sim_partial_tp_ratio = 0.45
                    sim_use_regime_filters = bool(use_regime_filters)
                    sim_use_vol_sizing = bool(use_vol_sizing)

                    if bt_profile == "Adaptatif WFA (auto)":
                        sim_use_adaptive = True
                        ac1, ac2 = st.columns(2)
                        sim_adaptive_entry_margin = ac1.slider(
                            "Marge d'entrée au-dessus du taux de base (%)",
                            min_value=0.0, max_value=12.0, value=3.0, step=0.5,
                            key=f"bt_lab_ad_in_{ticker}",
                        ) / 100.0
                        sim_adaptive_exit_margin = ac2.slider(
                            "Marge de sortie sous le taux de base (%)",
                            min_value=1.0, max_value=15.0, value=4.0, step=0.5,
                            key=f"bt_lab_ad_out_{ticker}",
                        ) / 100.0
                        st.caption("Débloque les plateaux plats Triple Barrier + Calibration en ajustant automatiquement le seuil selon le taux de base d'entraînement (strictement causal).")
                    elif bt_profile == "Miroir Autopilot":
                        sim_entry_thr = float(saved_auto_cfg.min_buy_prob)
                        sim_exit_thr = float(saved_auto_cfg.sell_prob_threshold)
                        sim_use_atr_stops = bool(saved_auto_cfg.use_atr_stops)
                        sim_use_trailing_stop = bool(saved_auto_cfg.use_trailing_stop)
                        sim_trailing_atr_mult = float(saved_auto_cfg.trailing_atr_mult)
                        sim_trailing_stop_pct = float(saved_auto_cfg.trailing_stop_pct)
                        sim_use_breakeven = bool(saved_auto_cfg.use_breakeven_stop)
                        sim_tp_pct = float(saved_auto_cfg.take_profit_pct)
                        sim_sl_pct = float(saved_auto_cfg.stop_loss_pct)
                        sim_use_partial_tp = bool(saved_auto_cfg.use_partial_take_profit)
                        sim_partial_tp_pct = float(saved_auto_cfg.partial_take_profit_pct)
                        sim_partial_tp_ratio = float(saved_auto_cfg.partial_take_profit_ratio)
                        sim_use_regime_filters = bool(saved_auto_cfg.use_sma200_filter or saved_auto_cfg.use_rsi_shield)
                        st.info(
                            f"**Réglages Autopilot chargés :** Achat `>= {sim_entry_thr*100:.0f}%` · Vente `<= {sim_exit_thr*100:.0f}%` · "
                            f"TP `{sim_tp_pct:.1f}%` · SL `{sim_sl_pct:.1f}%` · Trailing `{sim_trailing_stop_pct:.1f}%` "
                            f"({'TP Partiel ' + f'{sim_partial_tp_pct:.1f}% ({int(round(sim_partial_tp_ratio*100))}%)' if sim_use_partial_tp else 'Sans TP Partiel'})"
                        )
                    elif bt_profile == "Personnalisé":
                        pc1, pc2, pc3, pc4 = st.columns(4)
                        sim_entry_thr = pc1.slider("Seuil Achat IA (%)", 35, 75, int(round(saved_auto_cfg.min_buy_prob * 100)), 1, key=f"bt_lab_in_{ticker}") / 100.0
                        sim_exit_thr = pc2.slider("Seuil Vente IA (%)", 25, 65, int(round(saved_auto_cfg.sell_prob_threshold * 100)), 1, key=f"bt_lab_out_{ticker}") / 100.0
                        sim_tp_pct = pc3.number_input("Take-Profit (%)", 0.0, 100.0, float(saved_auto_cfg.take_profit_pct), 0.5, key=f"bt_lab_tp_{ticker}")
                        sim_sl_pct = pc4.number_input("Stop-Loss (%)", 0.0, 50.0, float(saved_auto_cfg.stop_loss_pct), 0.5, key=f"bt_lab_sl_{ticker}")

                        pd1, pd2, pd3, pd4 = st.columns(4)
                        sim_use_adaptive = pd1.checkbox("Seuils Adaptatifs (WFA)", value=False, key=f"bt_lab_ad_{ticker}")
                        sim_trailing_stop_pct = pd2.number_input("Trailing Stop (%)", 0.0, 20.0, float(saved_auto_cfg.trailing_stop_pct), 0.25, key=f"bt_lab_tsl_{ticker}")
                        sim_use_partial_tp = pd3.checkbox("TP Partiel", value=bool(saved_auto_cfg.use_partial_take_profit), key=f"bt_lab_ptp_{ticker}")
                        sim_partial_tp_pct = pd4.number_input("Seuil TP Partiel (%)", 0.5, 50.0, float(saved_auto_cfg.partial_take_profit_pct), 0.25, key=f"bt_lab_ptp_pct_{ticker}")
                        if sim_use_partial_tp:
                            sim_partial_tp_ratio = st.slider(
                                "Part vendue TP Partiel (%)", 20, 80,
                                int(round(saved_auto_cfg.partial_take_profit_ratio * 100)), 5,
                                key=f"bt_lab_ptp_ratio_{ticker}",
                            ) / 100.0

                    cash_yield_pct = st.slider(
                        "Rendement du Cash hors marché (%/an)",
                        min_value=0.0, max_value=6.0, value=0.0, step=0.5,
                        key=f"bt_lab_cash_yield_{ticker}",
                        help="Simule la rémunération du capital lorsqu'il est 100% cash (ex: fonds monétaire à 3,5%/an).",
                    )

                if bt_profile == "Classique (55% / 45%)" and cash_yield_pct == 0.0:
                    bt_df = raw_bt.copy()
                    adv = dict(getattr(trader, 'advanced_metrics', {}))
                    trades_list = list(getattr(trader, 'closed_trades', []))
                    # Recalibrage sur le capital initial choisi dans la sidebar si différent
                    if float(initial_capital) != 100000.0:
                        bt_df, adv, trades_list = trader.simulate_backtest(
                            initial_capital=float(initial_capital),
                            use_trailing_stop=bool(use_trailing_stop),
                            use_regime_filters=bool(use_regime_filters),
                            use_vol_sizing=bool(use_vol_sizing),
                        )
                else:
                    bt_df, adv, trades_list = trader.simulate_backtest(
                        initial_capital=float(initial_capital),
                        use_atr_stops=sim_use_atr_stops,
                        use_breakeven_stop=sim_use_breakeven,
                        use_trailing_stop=sim_use_trailing_stop,
                        use_regime_filters=sim_use_regime_filters,
                        use_vol_sizing=sim_use_vol_sizing,
                        entry_threshold=sim_entry_thr,
                        exit_threshold=sim_exit_thr,
                        use_adaptive_thresholds=sim_use_adaptive,
                        adaptive_entry_margin=sim_adaptive_entry_margin,
                        adaptive_exit_margin=sim_adaptive_exit_margin,
                        take_profit_pct=sim_tp_pct,
                        stop_loss_pct=sim_sl_pct,
                        trailing_stop_pct=sim_trailing_stop_pct,
                        trailing_atr_mult=sim_trailing_atr_mult,
                        use_partial_take_profit=sim_use_partial_tp,
                        partial_take_profit_pct=sim_partial_tp_pct,
                        partial_take_profit_ratio=sim_partial_tp_ratio,
                        cash_yield_annual=cash_yield_pct / 100.0,
                    )

                bt_df['Port_Strategy'] = float(initial_capital) * bt_df['Cum_Strategy_Return']
                bt_df['Port_Market'] = float(initial_capital) * bt_df['Cum_Market_Return']

                fig_perf = go.Figure()
                fig_perf.add_trace(go.Scatter(x=bt_df.index, y=bt_df['Port_Strategy'], name='Portefeuille XGBoost ($)', line=dict(color='#00ff00', width=2)))
                fig_perf.add_trace(go.Scatter(x=bt_df.index, y=bt_df['Port_Market'], name='Portefeuille Buy & Hold ($)', line=dict(color='gray', dash='dash')))
                if 'Trade_Event' in bt_df.columns:
                    buys_df = bt_df[bt_df['Trade_Event'] == 'BUY']
                    sells_df = bt_df[bt_df['Trade_Event'] == 'SELL']
                    ptp_df = bt_df[bt_df['Trade_Event'] == 'PARTIAL_TP']
                    if not buys_df.empty:
                        fig_perf.add_trace(go.Scatter(
                            x=buys_df.index, y=buys_df['Port_Strategy'], mode='markers', name='Achat',
                            marker=dict(symbol='triangle-up', size=8, color='#22c55e')
                        ))
                    if not ptp_df.empty:
                        fig_perf.add_trace(go.Scatter(
                            x=ptp_df.index, y=ptp_df['Port_Strategy'], mode='markers', name='TP Partiel',
                            marker=dict(symbol='diamond', size=8, color='#38bdf8')
                        ))
                    if not sells_df.empty:
                        fig_perf.add_trace(go.Scatter(
                            x=sells_df.index, y=sells_df['Port_Strategy'], mode='markers', name='Vente / Stop',
                            marker=dict(symbol='triangle-down', size=8, color='#f97316')
                        ))
                fig_perf.update_layout(height=500, template="plotly_dark", title=f"Évolution du Portefeuille (Données de Test — {bt_profile})", yaxis_title="Valeur en $")
                st.plotly_chart(fig_perf, use_container_width=True)

                # --- Diagnostic visuel des Probabilités IA (Amélioration #3) ---
                if 'Prob' in bt_df.columns:
                    probs_pct = bt_df['Prob'] * 100.0
                    st.markdown("#### 🧠 Diagnostic du Signal IA : Probabilités vs Seuils & Exposition")
                    st.caption(
                        f"Probabilités IA sur la période de test — Min : **{probs_pct.min():.1f}%** · "
                        f"Médiane : **{probs_pct.median():.1f}%** · Max : **{probs_pct.max():.1f}%** · "
                        f"Trades exécutés : **{len(trades_list)}**"
                    )
                    fig_prob = make_subplots(specs=[[{"secondary_y": True}]])
                    fig_prob.add_trace(
                        go.Scatter(
                            x=bt_df.index, y=probs_pct, name="Probabilité IA (%)",
                            line=dict(color="#60a5fa", width=1.6)
                        ),
                        secondary_y=False,
                    )
                    if 'Entry_Threshold' in bt_df.columns:
                        fig_prob.add_trace(
                            go.Scatter(
                                x=bt_df.index, y=bt_df['Entry_Threshold'] * 100.0,
                                name="Seuil Achat (%)", line=dict(color="#22c55e", width=1.2, dash="dot")
                            ),
                            secondary_y=False,
                        )
                    if 'Exit_Threshold' in bt_df.columns:
                        fig_prob.add_trace(
                            go.Scatter(
                                x=bt_df.index, y=bt_df['Exit_Threshold'] * 100.0,
                                name="Seuil Vente (%)", line=dict(color="#ef4444", width=1.2, dash="dot")
                            ),
                            secondary_y=False,
                        )
                    if 'Invested' in bt_df.columns:
                        fig_prob.add_trace(
                            go.Scatter(
                                x=bt_df.index, y=bt_df['Invested'],
                                name="En position (1=Oui, 0=Cash)",
                                fill="tozeroy",
                                line=dict(color="rgba(34, 197, 94, 0.25)", width=0),
                                fillcolor="rgba(34, 197, 94, 0.16)",
                            ),
                            secondary_y=True,
                        )
                        fig_prob.update_yaxes(title_text="Investi", range=[0, 1.15], showgrid=False, secondary_y=True)
                    fig_prob.update_yaxes(title_text="Probabilité (%)", range=[0, 100], secondary_y=False)
                    fig_prob.update_layout(height=280, template="plotly_dark", margin=dict(t=25, b=20), hovermode="x unified")
                    st.plotly_chart(fig_prob, use_container_width=True)

                st.subheader("📉 Larmes Quantitatives (Tearsheet)")
                
                final_strategy = bt_df['Port_Strategy'].iloc[-1]
                final_market = bt_df['Port_Market'].iloc[-1]
                profit_strategy = final_strategy - initial_capital
                profit_market = final_market - initial_capital
                diff_profit = profit_strategy - profit_market
                
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Capital Final", f"{final_strategy:,.2f} $", delta=f"{profit_strategy:+,.2f} $")
                m2.metric("Win Rate", f"{adv.get('Win Rate', 0)*100:.1f}%")
                m3.metric("Max Drawdown", f"{adv.get('Max Drawdown', 0)*100:.2f}%")
                m4.metric("Sharpe", f"{adv.get('Sharpe Ratio', 0):.2f}")
                if diff_profit > 0:
                    m5.metric("Alpha", f"+{diff_profit:,.2f} $", delta="IA bat le marché", delta_color="normal")
                else:
                    m5.metric("Alpha", f"{diff_profit:,.2f} $", delta="Marché bat l'IA", delta_color="inverse")
                    
                st.divider()
                t1, t2, t3, t4, t5 = st.columns(5)
                t1.metric("CAGR", f"{adv.get('CAGR', 0)*100:.2f}%", help="Taux de croissance annuel composé de la stratégie.")
                t2.metric("Profit Factor", f"{adv.get('Profit Factor', 0):.2f}", help="Ratio Gains bruts / Pertes brutes (> 1.5 recommandé).")
                t3.metric("Calmar Ratio", f"{adv.get('Calmar Ratio', 0):.2f}", help="CAGR / |Max Drawdown|.")
                t4.metric("Exposition", f"{adv.get('Exposure %', 0)*100:.1f}%", help="Pourcentage du temps passé investi sur le marché.")
                t5.metric("Sharpe Buy & Hold", f"{adv.get('Market Sharpe Ratio', 0):.2f}", help="Sharpe du marché sur la même période de test.")

                st.divider()
                n1, n2, n3 = st.columns(3)
                var_pct = adv.get('VaR (95%)', 0) * 100
                cvar_pct = adv.get('CVaR', 0) * 100
                prob_ruin = adv.get('Probabilité de Ruine', 0) * 100
                n1.metric("VaR Historique (95%)", f"{var_pct:.2f}%", help="Perte maximale journalière dans 95% des cas.")
                n2.metric("CVaR (Expected Shortfall)", f"{cvar_pct:.2f}%", help="Perte moyenne lorsque la VaR est dépassée (Risque extrême).")
                n3.metric("Probabilité de Ruine (MC)", f"{prob_ruin:.2f}%", help="Probabilité de perdre 20% du capital (Bootstrap Monte Carlo).")

                # --- Journal détaillé des Trades Simulés (Amélioration #3) ---
                with st.expander(f"📋 Journal des Trades Simulés ({len(trades_list)} opérations)", expanded=False):
                    if not trades_list:
                        st.info("Aucun trade clôturé sur cette simulation (vérifiez les seuils sur le graphique de Probabilité IA ci-dessus).")
                    else:
                        trades_df = pd.DataFrame(trades_list)
                        reasons_counts = trades_df['reason'].value_counts()
                        st.caption("Répartition des sorties : " + " · ".join(f"**{r}** ({cnt})" for r, cnt in reasons_counts.items()))
                        disp_df = pd.DataFrame({
                            "Entrée": pd.to_datetime(trades_df['entry_date']).dt.strftime('%Y-%m-%d'),
                            "Sortie": pd.to_datetime(trades_df['exit_date']).dt.strftime('%Y-%m-%d'),
                            "Prix Entrée ($)": trades_df['entry_price'].round(2),
                            "Prix Sortie ($)": trades_df['exit_price'].round(2),
                            "Durée (j)": trades_df['duration_days'].astype(int),
                            "PnL ($)": trades_df['pnl'].round(2),
                            "PnL (%)": (trades_df['pnl_pct'] * 100.0).round(2),
                            "Motif": trades_df['reason'],
                        })
                        st.dataframe(disp_df, use_container_width=True, hide_index=True)
                    
                st.divider()
                st.subheader("🎲 Simulation de Monte Carlo (Value at Risk)")
                st.markdown("Projection probabiliste sur 30 jours (1000 scénarios) pour mesurer le risque extrême.")
                
                # Paramètres
                days_to_simulate = 30
                num_simulations = 1000
                
                # Calcul de la dérive (drift) et de la volatilité de la stratégie
                strat_returns = bt_df['Strategy_Return'].dropna()
                mu = strat_returns.mean()
                sigma = strat_returns.std()
                
                # Génération des chemins aléatoires
                last_price = bt_df['Port_Strategy'].iloc[-1]
                simulation_df = pd.DataFrame()
                
                # Numpy vectorization pour plus de rapidité (au lieu d'une boucle lente)
                daily_returns = np.random.normal(mu, sigma, (days_to_simulate, num_simulations))
                price_paths = np.zeros_like(daily_returns)
                price_paths[0] = last_price
                for t in range(1, days_to_simulate):
                    price_paths[t] = price_paths[t-1] * (1 + daily_returns[t])
                    
                simulation_df = pd.DataFrame(price_paths)
                
                # Affichage graphique (on prend un échantillon de 100 courbes pour ne pas surcharger)
                fig_mc = go.Figure()
                for x in range(100):
                    fig_mc.add_trace(go.Scatter(y=simulation_df[x], mode='lines', line=dict(width=1, color='rgba(0, 255, 0, 0.05)')))
                fig_mc.update_layout(height=400, template="plotly_dark", title="100 Scénarios de Monte Carlo", showlegend=False)
                st.plotly_chart(fig_mc, use_container_width=True)
                
                # Calcul de la VaR (Value at Risk à 95%)
                final_prices = simulation_df.iloc[-1]
                var_95 = np.percentile(final_prices, 5) # Le 5ème centile pire
                perte_potentielle = last_price - var_95
                
                st.error(f"⚠️ **Value at Risk (VaR 95%) sur 1 mois** : Dans 95% des cas, la valeur du portefeuille ne chutera pas en dessous de **{var_95:,.2f} $**.")
                st.info(f"Pire perte estimée sur 30 jours : **-{perte_potentielle:,.2f} $**")
        else:
            st.info("Entraînez le modèle pour voir les performances de backtest.")

    with tab3:
        st.subheader("🤖 Dans le cerveau de XGBoost")
        if trader.is_trained:
            # --- NOUVEAU : SHAP WATERFALL ---
            st.markdown("### 🔬 Explicabilité de la décision du jour (SHAP)")
            if not HAS_SHAP or shap is None:
                st.info("Le package `shap` n'est pas installé dans cet environnement. Exécutez `pip install shap` pour afficher les explications SHAP.")
            else:
                try:
                    # Extraction robuste du modèle XGBoost (VotingClassifier ou CalibratedClassifierCV)
                    if hasattr(trader.model, "estimators_"):
                        fitted_xgb = trader.model.estimators_[0]
                    elif hasattr(trader.model, "calibrated_classifiers_"):
                        fitted_xgb = trader.model.calibrated_classifiers_[0].estimator.estimators_[0]
                    else:
                        fitted_xgb = trader.xgb_model
                    explainer = shap.TreeExplainer(fitted_xgb)
                    shap_features = (
                        trader._resolve_expected_features(features)
                        if hasattr(trader, "_resolve_expected_features")
                        else (getattr(trader, "features", None) or features)
                    )
                    X_shap = (
                        last_row.reindex(columns=shap_features, fill_value=0.0)
                        .replace([np.inf, -np.inf], 0.0)
                        .fillna(0.0)
                    )
                    shap_values = explainer.shap_values(X_shap)
                    
                    if isinstance(shap_values, list):
                        sv = shap_values[1][0]
                    elif len(shap_values.shape) > 1:
                        sv = shap_values[0]
                    else:
                        sv = shap_values
                    
                    shap_df = pd.DataFrame({'Feature': shap_features, 'Contribution': sv})
                    shap_df = shap_df.sort_values(by='Contribution', key=abs, ascending=True).tail(10)
                    
                    fig_shap = go.Figure(go.Waterfall(
                        name="SHAP", orientation="h",
                        measure=["relative"] * len(shap_df),
                        y=shap_df['Feature'],
                        x=shap_df['Contribution'],
                        text=[f"{x:+.3f}" for x in shap_df['Contribution']],
                        textposition="outside",
                        connector={"line": {"color": "rgb(63, 63, 63)"}},
                        decreasing={"marker": {"color": "red"}},
                        increasing={"marker": {"color": "green"}}
                    ))
                    fig_shap.update_layout(
                        title="Impact des variables sur le dernier signal",
                        template="plotly_dark", height=400, margin=dict(l=20, r=20, t=40, b=20)
                    )
                    st.plotly_chart(fig_shap, use_container_width=True)
                except Exception as e:
                    st.error(f"Erreur lors du calcul SHAP : {e}")

            st.divider()
            st.subheader("Importance Globale des Variables")
            df_imp = trader.feature_importances
            fig_imp = go.Figure(go.Bar(
                x=df_imp['Importance'], y=df_imp['Feature'], orientation='h',
                marker=dict(color=df_imp['Importance'], colorscale='viridis')
            ))
            fig_imp.update_layout(title="Importance des Variables", xaxis_title="Poids", yaxis_title="Indicateur", template="plotly_dark", height=500)
            st.plotly_chart(fig_imp, use_container_width=True)
            st.info("💡 Pour comprendre comment XGBoost fonctionne, consultez '🤖 Académie: XGBoost' dans le menu de gauche.")
        else:
            st.warning("Entraînez le modèle pour débloquer l'analyse du cerveau de l'IA.")

# get_black_litterman_weights est importé de quant_core.py

def run_portfolio_mode(tickers, period, interval, initial_capital, optimize_model, use_wfa=False, wfa_train_window="5Y", wfa_step="6M", wfa_start_date=None, wfa_end_date=None, strategy_cfg=None):
    scfg = strategy_cfg or {}
    labeling_mode = scfg.get("labeling_mode", "triple_barrier")
    calibrate_probs = scfg.get("calibrate_probs", True)
    use_trailing_stop = scfg.get("use_trailing_stop", True)
    use_regime_filters = scfg.get("use_regime_filters", True)
    use_vol_sizing = scfg.get("use_vol_sizing", False)
    st.subheader("🌐 Mode Portefeuille Institutionnel (Black-Litterman)")
    st.markdown("""
    Ce mode combine **deux piliers de la finance quantitative** :
    1. **Le Prior (L'Équilibre)** : L'allocation initiale est gérée par la Parité des Risques (Inverse Volatilité) pour lisser le risque statistique.
    2. **Les Vues (L'Alpha XGBoost)** : Le modèle de *Black-Litterman* (Goldman Sachs) prend l'équilibre initial et le "tord" mathématiquement en fonction de la conviction de notre IA sur chaque action.
    """)
    
    if st.button("🧠 Entraîner et Optimiser le Portefeuille", use_container_width=True):
        with st.status("Analyse Macro & Entraînement des modèles...") as status:
            data_dict = {}
            returns_dict = {}
            volatility_dict = {}
            
            for t in tickers:
                st.write(f"Récupération pour {t}...")
                df_raw = yf.download(t, period=period, interval=interval, progress=False)
                if not df_raw.empty:
                    if isinstance(df_raw.columns, pd.MultiIndex):
                        df_raw.columns = df_raw.columns.droplevel(1)
                    # S'assurer qu'il n'y a pas de colonnes dupliquées (évite les DataFrame dans df_raw['Close'])
                    df_raw = df_raw.loc[:, ~df_raw.columns.duplicated()].copy()
                    
                    data_dict[t] = df_raw
                    ret = df_raw['Close'].pct_change().dropna()
                    returns_dict[t] = ret
                    vol_hist = ret.std()
                    
                    if pd.isna(vol_hist) or float(vol_hist) <= 0:
                        volatility_dict[t] = 0.01
                    else:
                        volatility_dict[t] = float(vol_hist)

            # --- 1. Poids d'Équilibre (Risk Parity) ---
            if not volatility_dict:
                st.error("❌ Aucune donnée de cours valide n'a pu être récupérée pour les tickers sélectionnés.")
                return
            sum_inv_vol = sum(1/v for v in volatility_dict.values())
            if sum_inv_vol == 0:
                sum_inv_vol = 1e-9
            market_weights = {t: (1/v)/sum_inv_vol for t, v in volatility_dict.items()}
            
            # --- 2. Entraînement IA & Génération des Vues ---
            macro_df = get_macro_data(period, interval)
            views_dict = {}
            for t, df_raw in data_dict.items():
                st.write(f"Entraînement de l'IA pour {t}...")
                df = add_features(df_raw, labeling_mode=labeling_mode)
                if macro_df is not None:
                    df = join_macro_data(df, macro_df)
                trader = MLTrader()
                try:
                    features = trader.train(
                        df, optimize=optimize_model, use_wfa=use_wfa,
                        wfa_train_window=wfa_train_window, wfa_step=wfa_step,
                        wfa_start_date=wfa_start_date, wfa_end_date=wfa_end_date,
                        calibrate=calibrate_probs,
                        use_trailing_stop=use_trailing_stop,
                        use_regime_filters=use_regime_filters,
                        use_vol_sizing=use_vol_sizing
                    )
                except ValueError as ve:
                    st.warning(f"⚠️ {t} : {ve}")
                    # Repli sur entraînement standard
                    features = trader.train(
                        df, optimize=optimize_model, use_wfa=False,
                        calibrate=calibrate_probs,
                        use_trailing_stop=use_trailing_stop,
                        use_regime_filters=use_regime_filters,
                        use_vol_sizing=use_vol_sizing
                    )
                st.session_state[f"port_trader_{t}"] = trader
                try:
                    os.makedirs("models", exist_ok=True)
                    trader.save(f"models/{t}_model.pkl")
                    get_global_auto_trader().register_models({t: trader})
                except Exception:
                    pass
                
                # Prédiction actuelle pour le Black-Litterman (La Vue)
                last_row = df.iloc[-1:]
                prob = trader.predict(last_row, features)
                # Transformation de la probabilité en rendement excédentaire attendu
                # Ex: prob=0.60 => (0.60 - 0.50) * 0.50 = +0.05 (+5% d'excès)
                expected_excess = (prob - 0.50) * 0.50 if prob is not None else 0.0
                views_dict[t] = expected_excess
                
                if "probs_dict" not in st.session_state:
                    st.session_state["probs_dict"] = {}
                st.session_state["probs_dict"][t] = prob
                
            # --- 3. Optimisation Black-Litterman ---
            st.write("🧮 Optimisation de la Matrice de Covariance (Black-Litterman)...")
            returns_df = pd.DataFrame(returns_dict).dropna(how='all').fillna(0.0)
            
            # Application du modèle (annualisation adaptée à l'intervalle)
            ppy = 52 if interval == "1wk" else 252
            bl_weights = get_black_litterman_weights(returns_df, market_weights, views_dict, periods_per_year=ppy)
            
            st.session_state["bl_weights"] = bl_weights
            st.session_state["market_weights"] = market_weights
            
            for t, w in bl_weights.items():
                st.session_state[f"port_capital_{t}"] = initial_capital * w
                
            status.update(label="✅ Portefeuille Institutionnel généré et optimisé !", state="complete")
            
    valid_tickers = [t for t in tickers if f"port_trader_{t}" in st.session_state]
    is_ready = len(valid_tickers) > 0
    
    if is_ready:
        if "bl_weights" in st.session_state:
            st.subheader("💼 Allocation Optimisée du Portefeuille (Signal d'Investissement)")
            bl_weights = st.session_state["bl_weights"]
            market_weights = st.session_state["market_weights"]
            probs_dict = st.session_state.get("probs_dict", {})
            
            cols = st.columns(min(len(valid_tickers), 4))
            idx = 0
            for t, w in bl_weights.items():
                if t in valid_tickers:
                    m_w = market_weights.get(t, 0)
                    diff = w - m_w
                    prob = probs_dict.get(t)
                    if prob is None: prob = 0.5
                    amount = initial_capital * w
                    
                    with cols[idx % 4]:
                        st.metric(label=get_company_name_from_yahoo(t), value=f"{w*100:.1f}%", delta=f"{diff*100:+.1f}% (Ajustement IA)")
                        st.write(f"Capital: **{amount:,.2f} $**")
                        st.write(f"Probabilité IA: **{prob*100:.1f}%**")
                        
                        if amount > 10: # Ne proposer l'investissement que si le montant est significatif
                            if st.button(f"🛒 Investir {t}", key=f"inv_{t}"):
                                pf = load_portfolio()
                                if not isinstance(pf.get('positions'), dict):
                                    pf['positions'] = {}
                                if not isinstance(pf.get('history'), list):
                                    pf['history'] = []
                                if pf.get('cash', 0.0) < amount:
                                    st.error("Liquidités insuffisantes !")
                                else:
                                    try:
                                        df_last = yf.download(t, period="5d", progress=False)
                                        current_price = df_last['Close'].dropna().iloc[-1]
                                        if isinstance(current_price, pd.Series):
                                            current_price = current_price.iloc[0]
                                        px_raw = float(current_price)
                                        qty_raw = round(amount / px_raw, 4) if px_raw > 0 else 0.0
                                        alp_res = _route_manual_order_via_alpaca(t, "buy", qty_raw, px_raw)
                                        if alp_res is not None:
                                            ok_alp, alp_order, alp_msg, exec_price = alp_res
                                            if not ok_alp:
                                                st.error(f"❌ Échec ordre Alpaca : {alp_msg}")
                                            else:
                                                qty = qty_raw
                                                total_bl = qty * exec_price
                                                pf['cash'] = max(0.0, pf.get('cash', 0.0) - total_bl)
                                                if t in pf['positions']:
                                                    old_qty = pf['positions'][t]['qty']
                                                    old_avg = pf['positions'][t]['avg_price']
                                                    pf['positions'][t]['avg_price'] = ((old_qty * old_avg) + (qty * exec_price)) / (old_qty + qty)
                                                    pf['positions'][t]['qty'] += qty
                                                    pf['positions'][t]['broker'] = 'ALPACA'
                                                else:
                                                    pf['positions'][t] = {'qty': qty, 'avg_price': exec_price, 'broker': 'ALPACA'}
                                                pf['history'].append({
                                                    'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                                    'action': 'BUY (BL Alpaca)',
                                                    'ticker': normalize_symbol_for_alpaca(t),
                                                    'qty': qty,
                                                    'price': exec_price,
                                                    'total': total_bl,
                                                    'pnl': 0.0,
                                                    'alpaca_order_id': alp_order.get('id', ''),
                                                    'broker': 'ALPACA',
                                                })
                                                save_portfolio(pf)
                                                get_global_auto_trader().sync_portfolio_snapshot(pf)
                                                st.toast(f"🦙 {alp_msg}", icon="✅")
                                        else:
                                            exec_price = px_raw * 1.001
                                            qty = amount / exec_price
                                            commission = amount * 0.0005
                                            pf['cash'] -= (amount + commission)
                                            if t in pf['positions']:
                                                old_qty = pf['positions'][t]['qty']
                                                old_avg = pf['positions'][t]['avg_price']
                                                pf['positions'][t]['avg_price'] = ((old_qty * old_avg) + (qty * exec_price)) / (old_qty + qty)
                                                pf['positions'][t]['qty'] += qty
                                            else:
                                                pf['positions'][t] = {'qty': qty, 'avg_price': exec_price}
                                            pf['history'].append({
                                                'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                                'action': 'BUY (Action indiv. BL)',
                                                'ticker': t, 'qty': qty, 'price': exec_price, 'total': amount + commission, 'pnl': 0.0
                                            })
                                            save_portfolio(pf)
                                            get_global_auto_trader().sync_portfolio_snapshot(pf)
                                            st.toast(f"✅ {t} ajouté au portefeuille avec succès !", icon="✅")
                                    except Exception as e:
                                        st.error(f"Erreur d'exécution: {e}")
                    idx += 1
            st.divider()

        all_port_strategy = pd.DataFrame()
        all_port_market = pd.DataFrame()
        
        for t in valid_tickers:
            trader = st.session_state[f"port_trader_{t}"]
            # Récupère le capital alloué ou un capital équitable par défaut
            capital_for_t = st.session_state.get(f"port_capital_{t}", initial_capital/len(valid_tickers))
            bt = trader.backtest_results
            
            if bt is None or bt.empty:
                continue
                
            if all_port_strategy.empty:
                all_port_strategy['Total'] = bt['Cum_Strategy_Return'] * capital_for_t
                all_port_market['Total'] = bt['Cum_Market_Return'] * capital_for_t
            else:
                all_port_strategy['Total'] = all_port_strategy['Total'].add(bt['Cum_Strategy_Return'] * capital_for_t, fill_value=0)
                all_port_market['Total'] = all_port_market['Total'].add(bt['Cum_Market_Return'] * capital_for_t, fill_value=0)
                
        if all_port_strategy.empty:
            st.warning("⚠️ Pas assez de données de backtest disponibles pour générer le graphique de synthèse. Certaines actions n'ont peut-être pas assez d'historique.")
        else:
            all_port_strategy = all_port_strategy.dropna()
            all_port_market = all_port_market.dropna()
            
            fig_perf = go.Figure()
            fig_perf.add_trace(go.Scatter(x=all_port_strategy.index, y=all_port_strategy['Total'], name='Portefeuille Quantitatif ($)', line=dict(color='#00ff00', width=2)))
            fig_perf.add_trace(go.Scatter(x=all_port_market.index, y=all_port_market['Total'], name='Portefeuille Buy & Hold ($)', line=dict(color='gray', dash='dash')))
            fig_perf.update_layout(height=500, template="plotly_dark", title="Évolution Globale du Portefeuille (Risk Parity)", yaxis_title="Valeur en $")
            st.plotly_chart(fig_perf, use_container_width=True)
            
            final_strategy = all_port_strategy['Total'].iloc[-1]
            final_market = all_port_market['Total'].iloc[-1]
            profit_strategy = final_strategy - initial_capital
            profit_market = final_market - initial_capital
            diff_profit = profit_strategy - profit_market
            
            m1, m2, m3 = st.columns(3)
            m1.metric("Capital Final (IA)", f"{final_strategy:,.2f} $", delta=f"{profit_strategy:+,.2f} $")
            m2.metric("Capital Final (Marché)", f"{final_market:,.2f} $", delta=f"{profit_market:+,.2f} $", delta_color="off")
            
            if diff_profit > 0:
                m3.metric("Surperformance Globale", f"+{diff_profit:,.2f} $", delta="L'IA bat le marché", delta_color="normal")
            else:
                m3.metric("Sous-performance Globale", f"{diff_profit:,.2f} $", delta="Le marché bat l'IA", delta_color="inverse")
    else:
        st.warning("Veuillez cliquer sur Entraîner pour générer la synthèse globale.")


# --- PAGES ACADÉMIE ---

def page_indicators():
    render_indicators_academy()

def page_xgboost():
    render_xgboost_academy()

def page_news():
    render_news_academy()

def format_large_number(num):
    if num is None or pd.isna(num): return "N/A"
    try:
        num = float(num)
    except Exception:
        return str(num)
    sign = "-" if num < 0 else ""
    abs_num = abs(num)
    if abs_num >= 1e12: return f"{sign}{abs_num/1e12:.2f} T"
    if abs_num >= 1e9: return f"{sign}{abs_num/1e9:.2f} B"
    if abs_num >= 1e6: return f"{sign}{abs_num/1e6:.2f} M"
    return f"{sign}{abs_num:,.2f}"

def page_fundamentals(tickers):
    st.title("🏢 Analyse Fondamentale & Screener")
    st.markdown("Plongez dans les bilans financiers et comparez la santé réelle des entreprises sélectionnées.")
    
    with st.expander("📖 Guide Détaillé des Indicateurs Fondamentaux (Lexique)"):
        st.markdown("""
        **📈 Valorisation & Prix**
        *   **Capitalisation Boursière :** La valeur totale de l'entreprise sur les marchés financiers. (Prix d'une action × Nombre total d'actions).
        *   **P/E Ratio (Price-to-Earnings ou PER) :** Le "Prix sur Bénéfices". Il indique combien d'années de bénéfices il faut pour rembourser le prix de l'action. Un PER élevé indique de fortes attentes de croissance.
        *   **PEG Ratio :** Le P/E Ratio divisé par la croissance attendue des bénéfices. Un PEG < 1 signale souvent que l'action est sous-évaluée par rapport à sa croissance future.
        *   **Price / Sales :** Capitalisation divisée par le Chiffre d'Affaires. Très utile pour les entreprises en forte croissance qui ne dégagent pas encore de bénéfices nets.
        *   **EV / EBITDA :** Valeur d'Entreprise sur EBITDA (bénéfices bruts). C'est le ratio préféré des fonds d'investissement (M&A, Private Equity) car il prend en compte la dette.

        **💵 Trésorerie & Dette**
        *   **Debt / Equity (Dette sur Capitaux Propres) :** Mesure le niveau d'endettement. Un ratio > 100 signifie que l'entreprise a plus de dettes que d'argent apporté par les actionnaires (Risque élevé en cas de crise).
        *   **Current Ratio :** Liquidité à court terme (Actifs / Dettes à moins d'un an). S'il est < 1, l'entreprise pourrait avoir du mal à payer ses factures immédiates.
        *   **Free Cash Flow (Flux de Trésorerie Disponible) :** L'argent "réel" qu'il reste en caisse après avoir payé le fonctionnement et les investissements. C'est le cash qui sert à payer les dividendes ou racheter des actions.
        *   **Rendement Dividende :** Le pourcentage du prix de l'action qui est payé chaque année en cash aux actionnaires.

        **🚀 Rentabilité & Risque**
        *   **Marge Nette :** Le pourcentage de profit pur réalisé sur chaque vente. Une entreprise avec une marge élevée possède un fort pouvoir de fixation des prix (Pricing Power).
        *   **ROE (Return On Equity) :** La rentabilité financière. Si vous donnez 100$ à la direction, combien de profit génère-t-elle ? Un ROE > 15% est généralement excellent.
        *   **Beta :** L'indicateur de volatilité systémique. Beta = 1 équivaut au marché. Beta > 1 signifie que l'action amplifie les mouvements du marché (Plus risquée). Beta < 1 indique une valeur défensive.
        """)

    if not tickers:
        st.warning("Veuillez sélectionner au moins une action dans le menu latéral (Configuration Globale).")
        return
        
    comparative_data = []
    detailed_views = []
    
    with st.spinner("Téléchargement des données fondamentales en cours..."):
        for ticker in tickers:
            try:
                stock = yf.Ticker(ticker)
                info = stock.info
                
                if 'shortName' not in info and 'longName' not in info:
                    continue
                    
                name = info.get('longName', info.get('shortName', ticker))
                
                # Extraction des métriques pour la table comparative
                comparative_data.append({
                    "Entreprise": name,
                    "Ticker": ticker,
                    "Secteur": info.get('sector', 'N/A'),
                    "Cap. Boursière": info.get('marketCap'),
                    "P/E (Actuel)": info.get('trailingPE'),
                    "P/E (Futur)": info.get('forwardPE'),
                    "PEG Ratio": info.get('pegRatio'),
                    "Marge Nette": info.get('profitMargins'),
                    "ROE": info.get('returnOnEquity'),
                    "Debt/Equity": info.get('debtToEquity'),
                    "Dividende": info.get('dividendYield'),
                    "Beta": info.get('beta')
                })
                
                # Sauvegarde l'info complète pour l'affichage détaillé
                detailed_views.append({'ticker': ticker, 'name': name, 'info': info})
                
            except Exception as e:
                st.error(f"Erreur lors de la récupération pour {ticker}: {e}")

    # --- 1. TABLEAU COMPARATIF ---
    if len(comparative_data) > 1:
        st.header("📊 Synthèse Comparative (Screener)")
        df_comp = pd.DataFrame(comparative_data)
        
        # Formatage du DataFrame pour l'affichage
        df_display = df_comp.copy()
        df_display['Cap. Boursière'] = df_display['Cap. Boursière'].apply(lambda x: format_large_number(x))
        df_display['Marge Nette'] = df_display['Marge Nette'].apply(lambda x: f"{x*100:.2f}%" if pd.notnull(x) else "N/A")
        df_display['ROE'] = df_display['ROE'].apply(lambda x: f"{x*100:.2f}%" if pd.notnull(x) else "N/A")
        df_display['Dividende'] = df_display['Dividende'].apply(lambda x: f"{x*100:.2f}%" if pd.notnull(x) else "N/A")
        
        # Arrondir les colonnes numériques
        for col in ['P/E (Actuel)', 'P/E (Futur)', 'PEG Ratio', 'Debt/Equity', 'Beta']:
            df_display[col] = df_display[col].apply(lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A")
            
        st.dataframe(df_display, use_container_width=True, hide_index=True)
        st.divider()

    # --- 2. FICHES DÉTAILLÉES ---
    st.header("🔍 Fiches Détaillées (Deep Dive)")
    for item in detailed_views:
        info = item['info']
        name = item['name']
        ticker = item['ticker']
        
        st.subheader(f"{name} ({ticker})")
        
        sector = info.get('sector', 'N/A')
        industry = info.get('industry', 'N/A')
        summary = info.get('longBusinessSummary', 'Aucune description disponible.')
        
        with st.expander(f"📝 Profil de l'entreprise : {sector} - {industry}"):
            st.write(summary)
            
        # Colonnes principales
        st.markdown("##### 📈 Valorisation & Prix")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Capitalisation", format_large_number(info.get('marketCap')), help="Valeur totale de l'entreprise sur le marché (Prix × Nombre d'actions).")
        c2.metric("P/E Ratio", f"{info.get('trailingPE'):.2f}" if info.get('trailingPE') else "N/A", help="Price-to-Earnings (PER). Indique combien d'années de bénéfices il faut pour rembourser le prix de l'action. Mesure la cherté de l'action.")
        c3.metric("Price / Sales", f"{info.get('priceToSalesTrailing12Months'):.2f}" if info.get('priceToSalesTrailing12Months') else "N/A", help="Capitalisation divisée par le chiffre d'affaires. Utile pour les entreprises non rentables.")
        c4.metric("EV / EBITDA", f"{info.get('enterpriseToEbitda'):.2f}" if info.get('enterpriseToEbitda') else "N/A", help="Valeur d'Entreprise / EBITDA. Évalue la rentabilité brute indépendamment de la dette ou des impôts.")

        st.markdown("##### 💵 Trésorerie & Dette")
        c5, c6, c7, c8 = st.columns(4)
        de = info.get('debtToEquity')
        c5.metric("Debt / Equity", f"{de:.2f}" if de else "N/A", help="Ratio Dette sur Capitaux Propres. > 100 signifie que l'entreprise a plus de dettes que de fonds propres.")
        c6.metric("Current Ratio", f"{info.get('currentRatio'):.2f}" if info.get('currentRatio') else "N/A", help="Liquidité à court terme (>1 = entreprise saine capable de payer ses factures imminentes).")
        c7.metric("Free Cash Flow", format_large_number(info.get('freeCashflow')), help="Le cash réel qu'il reste à l'entreprise après tout paiement. L'oxygène de l'entreprise.")
        c8.metric("Rendement Dividende", f"{info.get('dividendYield')*100:.2f}%" if info.get('dividendYield') else "N/A", help="Le rendement annuel versé en cash directement aux actionnaires.")

        st.markdown("##### 🚀 Rentabilité & Risque")
        c9, c10, c11, c12 = st.columns(4)
        c9.metric("Marge Nette", f"{info.get('profitMargins')*100:.2f}%" if info.get('profitMargins') else "N/A", help="Sur 100$ de ventes, combien reste-t-il de profit net ? Mesure l'avantage concurrentiel.")
        c10.metric("ROE", f"{info.get('returnOnEquity')*100:.2f}%" if info.get('returnOnEquity') else "N/A", help="Return on Equity : Efficacité de la direction à générer du profit avec l'argent des actionnaires.")
        c11.metric("Beta", f"{info.get('beta'):.2f}" if info.get('beta') else "N/A", help="Volatilité systémique. >1 = Plus risqué et volatil que le marché global.")
        c12.metric("PEG Ratio", f"{info.get('pegRatio'):.2f}" if info.get('pegRatio') else "N/A", help="P/E Ratio divisé par la croissance. < 1 signale une action potentiellement sous-évaluée.")
        
        st.markdown("##### 🕵️ Données Alternatives & Marché")
        c13, c14, c15, c16 = st.columns(4)
        c13.metric("Détention Initiés", f"{info.get('heldPercentInsiders')*100:.2f}%" if info.get('heldPercentInsiders') else "N/A", help="Pourcentage d'actions détenues par les dirigeants et fondateurs. Un chiffre élevé montre qu'ils croient en leur entreprise (Skin in the game).")
        c14.metric("Détention Institutionnelle", f"{info.get('heldPercentInstitutions')*100:.2f}%" if info.get('heldPercentInstitutions') else "N/A", help="Pourcentage d'actions détenues par les Hedge Funds et Banques. Un chiffre élevé = confiance de la 'Smart Money'.")
        c15.metric("52-Week High", f"{info.get('fiftyTwoWeekHigh'):.2f} $" if info.get('fiftyTwoWeekHigh') else "N/A", help="Prix le plus haut atteint sur les 52 dernières semaines.")
        c16.empty()
        
        st.write("---")

def page_strategy_academy():
    render_strategy_academy()

# Fonctions de persistance de portefeuille importées de quant_core.py

def page_paper_trading():
    st.title("🕹️ Simulateur Paper Trading")
    st.markdown("Exécutez vos stratégies en conditions réelles sans risquer votre argent. Solde de départ : **100 000 $**.")
    _alp_broker = get_global_alpaca_broker()
    if _alp_broker.is_active():
        _alp_cfg = _alp_broker.get_config()
        st.info(
            f"🦙 **Routage Alpaca {'PAPER' if _alp_cfg.paper else 'LIVE'} actif** : "
            "vos ordres manuels et liquidations sont exécutés sur Alpaca Markets. "
            "Consultez le miroir complet dans **🦙 Alpaca Broker (Miroir & API)**."
        )
    
    pf = load_portfolio()
    if not isinstance(pf.get('positions'), dict):
        pf['positions'] = {}
    if not isinstance(pf.get('history'), list):
        pf['history'] = []
    
    st.header("💼 Mon Portefeuille Virtuel")
    c1, c2, c3 = st.columns(3)
    c1.metric("Liquidités (Cash)", f"{pf['cash']:,.2f} $")
    
    total_positions_value = 0
    if pf['positions']:
        # Fetch current prices for open positions
        tickers_list = list(pf['positions'].keys())
        st.subheader("📈 Positions Ouvertes")
        pos_data = []
        for t in tickers_list:
            try:
                df_p = yf.download(t, period="5d", progress=False)
                current_price = df_p['Close'].dropna().iloc[-1]
                if isinstance(current_price, pd.Series):
                    current_price = current_price.iloc[0]
                current_price = float(current_price)
                if pd.isna(current_price) or current_price <= 0:
                    current_price = float(pf['positions'][t]['avg_price'])
            except Exception:
                current_price = float(pf['positions'][t]['avg_price']) # fallback
            
            qty = pf['positions'][t]['qty']
            avg_price = pf['positions'][t]['avg_price']
            value = qty * current_price
            pnl = value - (qty * avg_price)
            pnl_pct = (pnl / (qty * avg_price)) * 100 if (qty * avg_price) > 0 else 0.0
            
            total_positions_value += value
            
            with st.expander(f"📦 {get_company_name_from_yahoo(t)} | Valeur: {value:.2f} $ | P&L: {pnl:+.2f} $ ({pnl_pct:+.2f}%)"):
                col1, col2 = st.columns(2)
                col1.write(f"**Quantité:** {qty}")
                col1.write(f"**Prix d'Achat Moyen:** {avg_price:.2f} $")
                col2.write(f"**Prix Actuel:** {current_price:.2f} $")
                
                # --- AVIS EXPERT ---
                st.markdown("---")
                st.markdown("##### 🧠 Avis Expert (Money Management)")
                if pnl_pct >= 20.0:
                    st.success(f"**Take Profit Fortement Recommandé.** Vous avez sécurisé +{pnl_pct:.2f}% de plus-value. En finance quantitative, un tel gain justifie une prise de bénéfices (totale ou partielle) pour lisser la courbe de performance.")
                elif pnl_pct >= 10.0:
                    st.info(f"**Sécurisation Suggérée.** Belle performance de +{pnl_pct:.2f}%. Pensez à remonter votre Stop-Loss (Trailing Stop) au niveau de votre prix d'achat pour garantir un 'Risk-Free Trade' (Trade gratuit).")
                elif pnl_pct <= -15.0:
                    st.error(f"**Stop-Loss Critique !** Perte sévère de {pnl_pct:.2f}%. Les mathématiques du Drawdown sont cruelles : il faudra un gain beaucoup plus fort pour rattraper cette perte. Clôturez la position pour préserver le capital.")
                elif pnl_pct <= -7.0:
                    st.warning(f"**Zone de Danger.** Votre position affiche {pnl_pct:.2f}%. Assurez-vous que votre thèse d'investissement initiale est toujours valide, sinon n'hésitez pas à couper court à la perte.")
                else:
                    st.write(f"**Maintien (Hold).** La position oscille dans sa zone neutre ({pnl_pct:+.2f}%). Laissez le trade respirer pour éviter de sur-réagir au bruit du marché à court terme.")
                st.markdown("---")
                
                if st.button(f"🔴 Liquider {t} au marché", key=f"liq_{t}"):
                    alp_res = _route_manual_order_via_alpaca(t, "sell", qty, current_price, close_full=True)
                    if alp_res is not None:
                        ok_alp, alp_order, alp_msg, exec_price = alp_res
                        if not ok_alp:
                            st.error(f"❌ Échec liquidation Alpaca : {alp_msg}")
                        else:
                            net_revenue = qty * exec_price
                            pf['cash'] += net_revenue
                            pf['history'].append({
                                'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                'action': 'SELL (Manual Alpaca)',
                                'ticker': normalize_symbol_for_alpaca(t),
                                'qty': qty,
                                'price': exec_price,
                                'total': net_revenue,
                                'pnl': net_revenue - (qty * avg_price),
                                'alpaca_order_id': alp_order.get('id', ''),
                                'broker': 'ALPACA',
                            })
                            del pf['positions'][t]
                            save_portfolio(pf)
                            get_global_auto_trader().sync_portfolio_snapshot(pf)
                            st.success(f"🦙 {alp_msg}")
                            st.rerun()
                    else:
                        # Simulation Event-Driven (Slippage + Commissions)
                        exec_price = current_price * 0.9990 # -0.10% Slippage
                        gross_revenue = qty * exec_price
                        commission = gross_revenue * 0.0005 # -0.05% Frais
                        net_revenue = gross_revenue - commission
                        
                        pf['cash'] += net_revenue
                        pf['history'].append({
                            'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            'action': 'SELL (Manual)',
                            'ticker': t,
                            'qty': qty,
                            'price': exec_price,
                            'total': net_revenue,
                            'pnl': net_revenue - (qty * avg_price)
                        })
                        del pf['positions'][t]
                        save_portfolio(pf)
                        get_global_auto_trader().sync_portfolio_snapshot(pf)
                        st.success(f"Position {t} liquidée avec succès (Slippage et Frais déduits) !")
                        st.rerun()
    else:
        st.info("Aucune position ouverte actuellement. Utilisez le Terminal de Trading pour acheter.")
        
    c2.metric("Valeur des Positions", f"{total_positions_value:,.2f} $")
    c3.metric("Valeur Totale du Portefeuille", f"{(pf['cash'] + total_positions_value):,.2f} $", delta=f"{((pf['cash'] + total_positions_value) - 100000):+,.2f} $")
    
    st.divider()
    st.header("📜 Historique des Transactions")
    if pf['history']:
        hist_df = pd.DataFrame(pf['history'])
        st.dataframe(hist_df, use_container_width=True)
    else:
        st.write("Aucun historique pour le moment.")
        
    if st.button("⚠️ Réinitialiser le compte (Remise à 100 000 $)", key="btn_reset_equity_portfolio"):
        reset_portfolio()
        get_global_auto_trader().reset_session_state()
        st.success("Compte réinitialisé.")
        st.rerun()

def page_options_paper_trading():
    st.title("🕹️ Paper Trading (Options & Dérivés)")
    st.markdown("Exécutez vos stratégies d'options (Call/Put) en conditions réelles sans risquer votre argent. Solde de départ indépendant : **100 000 $**.")
    
    pf = load_options_portfolio()
    if not isinstance(pf.get('positions'), dict):
        pf['positions'] = {}
    if not isinstance(pf.get('history'), list):
        pf['history'] = []
    
    st.header("💼 Mon Portefeuille Virtuel (Options)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Liquidités (Cash)", f"{pf['cash']:,.2f} $")
    
    total_positions_value = 0
    if pf['positions']:
        st.subheader("📈 Contrats d'Options Ouverts")
        keys_to_remove = []
        for contract_id, data in pf['positions'].items():
            t = data['ticker']
            qty = data['qty']
            avg_price = data['premium']
            K = data['strike']
            T_days = data['days_to_expiry']
            opt_type = data['type']
            
            # Recalculate price today using Black Scholes
            try:
                df = yf.download(t, period="1y", progress=False)
                close_s = df['Close'].dropna()
                current_price = close_s.iloc[-1].item() if isinstance(close_s.iloc[-1], pd.Series) else float(close_s.iloc[-1])
                if pd.isna(current_price) or current_price <= 0:
                    current_price = float(data['underlying_price_at_buy'])
                sigma = get_implied_volatility(t, current_price)
            except Exception:
                current_price = float(data['underlying_price_at_buy'])
                sigma = 0.20
                
            T = T_days / 365.0
            if T <= 0.001: T = 0.001 # prevent division by zero
            r = 0.05
            
            # Nouvelle estimation du contrat
            current_premium, delta, gamma, theta, vega = black_scholes(current_price, K, T, r, sigma, opt_type.lower())
            
            # Utilise le multiplicateur enregistré ou tente de le retrouver
            multiplier = data.get('multiplier', get_option_multiplier_and_legislation(t)[0])
            
            value = qty * current_premium * multiplier # *multiplier selon la norme
            buy_value = qty * avg_price * multiplier
            pnl = value - buy_value
            pnl_pct = (pnl / buy_value) * 100 if buy_value > 0 else 0
            
            total_positions_value += value
            
            is_expanded = (st.session_state.get('show_lifecycle_for') == contract_id)
            with st.expander(f"📦 {qty} Contrat(s) {opt_type.upper()} sur {t} | Valeur: {value:.2f} $ | P&L: {pnl:+.2f} $ ({pnl_pct:+.2f}%)", expanded=is_expanded):
                col1, col2 = st.columns(2)
                col1.write(f"**Strike (K):** {K} $")
                col1.write(f"**Prime d'Achat:** {avg_price:.2f} $")
                col1.write(f"**Prix Sous-jacent actuel:** {current_price:.2f} $")
                col1.write(f"**Jours restants:** {T_days}")
                
                col2.write(f"**Prime Actuelle (BS):** {current_premium:.2f} $")
                col2.write(f"**Delta (Direction):** {delta:.3f}")
                col2.write(f"**Gamma (Accélération):** {gamma:.3f}")
                col2.write(f"**Theta (Usure/Temps):** {theta:.3f}")
                col2.write(f"**Vega (Volatilité):** {vega:.3f}")
                
                is_eu = "Européenne" in get_option_multiplier_and_legislation(t)[1]
                can_sell = not (is_eu and T_days > 0)
                
                if not can_sell:
                    st.warning("⚠️ Législation EU : Exercice et Revente bloqués avant l'échéance.")
                
                c_btn1, c_btn2 = st.columns(2)
                
                with c_btn1:
                    if st.button(f"🔴 Revendre le contrat", key=f"liq_opt_{contract_id}", disabled=not can_sell, use_container_width=True):
                        revenue = value
                        pf['cash'] += revenue
                        pf['history'].append({
                            'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            'action': 'SELL OPTION',
                            'ticker': t,
                            'contract': f"{opt_type.upper()} Strike {K}",
                            'qty': qty,
                            'premium_sold': current_premium,
                            'total_received': revenue,
                            'pnl': pnl
                        })
                        keys_to_remove.append(contract_id)
                        st.success(f"Contrat sur {t} revendu avec succès !")
                
                with c_btn2:
                    if st.button(f"📈 Analyser le Cycle de Vie", key=f"life_btn_{contract_id}", use_container_width=True):
                        if st.session_state.get('show_lifecycle_for') == contract_id:
                            st.session_state['show_lifecycle_for'] = None
                        else:
                            st.session_state['show_lifecycle_for'] = contract_id
                        st.rerun()

                if st.session_state.get('show_lifecycle_for') == contract_id:
                    with st.spinner("⏳ Reconstruction de la timeline du contrat..."):
                        try:
                            # Extraction de la date d'achat du contract_id (format YYYYMMDDHHMMSS)
                            purchase_date_str = contract_id.split('_')[-1]
                            purchase_dt = datetime.strptime(purchase_date_str, "%Y%m%d%H%M%S")
                            start_date = purchase_dt.strftime("%Y-%m-%d")
                            
                            hist_df = yf.download(t, start=start_date, progress=False)
                            
                            if not hist_df.empty:
                                dates = []
                                prices = []
                                bs_premiums = []
                                deltas = []
                                thetas = []
                                
                                for date, row in hist_df.iterrows():
                                    days_passed = (date.tz_localize(None) - purchase_dt).days
                                    if days_passed < 0: days_passed = 0
                                    current_T_days = T_days - days_passed
                                    if current_T_days <= 0: current_T_days = 0.001
                                    
                                    spot = row['Close'].item() if isinstance(row['Close'], pd.Series) else row['Close']
                                    
                                    p, d, g, th, v = black_scholes(spot, K, current_T_days/365.0, r, sigma, opt_type.lower())
                                    
                                    dates.append(date)
                                    prices.append(spot)
                                    bs_premiums.append(p * multiplier * qty)
                                    deltas.append(d)
                                    thetas.append(th)
                                    
                                fig_lc = make_subplots(
                                    rows=4, cols=1, 
                                    shared_xaxes=True, 
                                    vertical_spacing=0.08,
                                    subplot_titles=(
                                        f"Course de l'Action vs Strike ({t})", 
                                        f"Prime du Contrat (Valorisation en $)", 
                                        "Grec Directionnel (Delta)",
                                        "Grec Temporel (Theta $/jour)"
                                    )
                                )
                                
                                # Row 1: Action vs Strike
                                fig_lc.add_trace(go.Scatter(x=dates, y=prices, name="Prix Action", line=dict(color='#00d2ff')), row=1, col=1)
                                fig_lc.add_hline(y=K, line_dash="dash", line_color="red", annotation_text="Strike", row=1, col=1)
                                
                                # Row 2: Prime BS (Totale)
                                fig_lc.add_trace(go.Scatter(x=dates, y=bs_premiums, name="Valeur du Contrat ($)", line=dict(color='#00ff88'), fill='tozeroy', fillcolor='rgba(0,255,136,0.1)'), row=2, col=1)
                                fig_lc.add_hline(y=buy_value, line_dash="dash", line_color="orange", annotation_text="Coût d'Achat", row=2, col=1)
                                
                                # Row 3: Delta
                                fig_lc.add_trace(go.Scatter(x=dates, y=deltas, name="Delta", line=dict(color='#ff00ff')), row=3, col=1)
                                
                                # Row 4: Theta
                                fig_lc.add_trace(go.Scatter(x=dates, y=thetas, name="Theta", line=dict(color='#ff3333'), fill='tozeroy', fillcolor='rgba(255,51,51,0.2)'), row=4, col=1)
                                
                                fig_lc.update_layout(height=900, template="plotly_dark", title_text="🧬 Dashboard Rétroactif du Cycle de Vie", margin=dict(l=20, r=20, t=60, b=20), hovermode="x unified")
                                st.plotly_chart(fig_lc, use_container_width=True)
                            else:
                                st.warning("Pas assez de données historiques pour générer le graphique (Achat récent ou week-end). Revenez demain !")
                        except Exception as e:
                            st.error(f"Impossible de reconstruire le cycle de vie. Soit le contrat est trop ancien (avant cette mise à jour), soit une erreur est survenue : {e}")
        
        for k in keys_to_remove:
            del pf['positions'][k]
        if keys_to_remove:
            save_options_portfolio(pf)
            st.rerun()
            
    else:
        st.info("Aucun contrat ouvert. Utilisez le Pricing d'Options pour acheter.")
        
    c2.metric("Valeur des Contrats", f"{total_positions_value:,.2f} $")
    c3.metric("Valeur Totale du Portefeuille", f"{(pf['cash'] + total_positions_value):,.2f} $", delta=f"{((pf['cash'] + total_positions_value) - 100000):+,.2f} $")
    
    st.divider()
    st.header("📜 Historique des Transactions")
    if pf['history']:
        hist_df = pd.DataFrame(pf['history'])
        st.dataframe(hist_df, use_container_width=True)
    else:
        st.write("Aucun historique pour le moment.")
        
    if st.button("⚠️ Réinitialiser le compte d'Options", key="btn_reset_options_portfolio"):
        reset_options_portfolio()
        st.success("Compte d'Options réinitialisé.")
        st.rerun()

def page_advanced_academy():
    render_advanced_academy()

# black_scholes et find_strike_for_delta sont importés de quant_core.py

def page_options_pricing(tickers):
    st.title("🧮 Pricing d'Options (Black-Scholes)")
    st.markdown("Calculez la valeur théorique (Juste Prix) d'une option d'achat (Call) ou de vente (Put) ainsi que ses paramètres de risque (Les Greeks).")
    
    if not tickers:
        st.warning("Veuillez sélectionner au moins une action dans la barre latérale.")
        return
        
    ticker = tickers[0]
    st.header(f"Contrat d'Option sur {ticker}")
    
    # --- IA RECOMMENDATION ---
    st.subheader("🤖 Recommandation Stratégique XGBoost")
    default_opt_index = 0
    if f"trader_{ticker}" in st.session_state:
        trader = st.session_state[f"trader_{ticker}"]
        if trader.is_trained:
            # Re-predict using latest data
            df_raw = yf.download(ticker, period="1y", interval="1d", progress=False)
            if isinstance(df_raw.columns, pd.MultiIndex):
                df_raw.columns = df_raw.columns.droplevel(1)
            macro_df = get_macro_data("1y", "1d")
            df = add_features(df_raw)
            if macro_df is not None:
                df = join_macro_data(df, macro_df)
            
            last_row = df.iloc[-1:]
            features = trader.get_feature_list(df)
            prob = trader.predict(last_row, features)
            
            if prob > 0.6:
                st.success(f"📈 L'IA est fortement **haussière** sur {ticker} (Confiance {prob:.0%}). **Stratégie recommandée : Achat de CALL.**")
                default_opt_index = 0
            elif prob < 0.4:
                st.error(f"📉 L'IA est fortement **baissière** sur {ticker} (Confiance {(1-prob):.0%}). **Stratégie recommandée : Achat de PUT.**")
                default_opt_index = 1
            else:
                st.warning(f"⚖️ L'IA est **neutre** sur {ticker}. Marché incertain, évitez les options directionnelles.")
                default_opt_index = 0
        else:
            st.info("Le modèle IA est présent mais non entraîné.")
            default_opt_index = 0
    else:
        st.info("💡 Entraînez d'abord l'IA dans le Terminal de Trading pour obtenir une recommandation quant à la direction de l'option.")
        default_opt_index = 0

    st.divider()
    
    try:
        df = yf.download(ticker, period="1y", progress=False)
        S = df['Close'].iloc[-1].item() if isinstance(df['Close'].iloc[-1], pd.Series) else df['Close'].iloc[-1]
        returns = df['Close'].pct_change().dropna()
        sigma_hist = returns.std() * np.sqrt(252) # Volatilité annualisée
        if isinstance(sigma_hist, pd.Series):
            sigma_hist = sigma_hist.iloc[0].item()
        elif hasattr(sigma_hist, 'item'):
            sigma_hist = sigma_hist.item()
    except:
        S = 100.0
        sigma_hist = 0.20
        
    col1, col2 = st.columns(2)
    with col1:
        S_input = st.number_input("Prix de l'action (Spot - S)", value=float(S))
        K = st.number_input("Prix d'exercice (Strike - K)", value=float(S))
        T_days = st.slider("Jours avant expiration", 1, 365, 30)
        T = T_days / 365.0
    with col2:
        sigma = st.slider("Volatilité Implicite (σ)", 0.01, 1.0, float(sigma_hist))
        r = st.slider("Taux d'intérêt sans risque (r)", 0.0, 0.10, 0.05)
        opt_type = st.radio("Type d'Option", ["Call", "Put"], index=default_opt_index)
        
    price, delta, gamma, theta, vega = black_scholes(S_input, K, T, r, sigma, opt_type.lower())
    multiplier, legislation = get_option_multiplier_and_legislation(ticker)
    
    st.divider()
    st.subheader(f"Valeur Théorique de l'Option (Black-Scholes) : **{price:.2f} $** par action")
    
    st.info(f"💡 **Prime vs Contrat :** La valeur ci-dessus est la 'Prime' calculée pour **1 action**. Or, la norme de ce titre ({legislation}) impose des lots de **{multiplier} actions**.\n\n👉 **Le coût réel d'un contrat (1 lot) sera donc de : {price:.2f} $ × {multiplier} = {price * multiplier:.2f} $**")
    st.write("### Les Greeks (Paramètres de Risque)")
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Delta (Δ)", f"{delta:.3f}", help="Sensibilité au prix. Si l'action monte de 1$, l'option prendra Delta $. (0 à 1 pour Call, -1 à 0 pour Put).")
    g2.metric("Gamma (Γ)", f"{gamma:.4f}", help="Vitesse du Delta. De combien le Delta change si l'action monte de 1$.")
    g3.metric("Theta (Θ)", f"{theta:.3f} $/jour", help="Érosion du temps. Combien l'option perd de valeur chaque jour qui passe (Time Decay).")
    g4.metric("Vega (ν)", f"{vega/100:.3f}", help="Sensibilité à la volatilité. Si la volatilité augmente de 1%, l'option prend Vega $.")

    # --- GRAPHIQUE DE PAYOFF ---
    st.divider()
    st.subheader("📊 Graphique de Payoff à l'expiration")
    st.markdown(f"**Pourquoi le graphique commence-t-il dans le rouge ?** Parce que pour obtenir ce droit d'acheter/vendre, vous avez payé la Prime aujourd'hui ({price:.2f} $ par action). Pour être rentable au moment de l'expiration, l'action devra donc bouger suffisamment pour rembourser cette prime : c'est le **Break-Even (Seuil de Rentabilité)**.")
    
    # Générer des prix possibles à l'expiration (±30% autour du strike)
    prices_range = np.linspace(K * 0.7, K * 1.3, 100)
    
    if opt_type.lower() == "call":
        payoff = np.maximum(prices_range - K, 0) - price
        breakeven = K + price
    else:
        payoff = np.maximum(K - prices_range, 0) - price
        breakeven = K - price
        
    fig_payoff = go.Figure()
    # Zone de profit (vert) et zone de perte (rouge)
    fig_payoff.add_trace(go.Scatter(
        x=prices_range, y=payoff,
        mode='lines',
        name='Profit/Perte',
        line=dict(color='white', width=3),
        fill='tozeroy',
        fillcolor='rgba(0, 255, 0, 0.2)' if opt_type.lower() == "call" else 'rgba(255, 0, 0, 0.2)'
    ))
    
    # Ligne 0
    fig_payoff.add_hline(y=0, line_dash="dash", line_color="gray")
    
    # Point de Break-even
    fig_payoff.add_vline(x=breakeven, line_dash="dash", line_color="yellow", annotation_text=f"Break-even: {breakeven:.2f} $")
    
    # Prix actuel (Spot)
    fig_payoff.add_vline(x=S_input, line_dash="dot", line_color="blue", annotation_text=f"Spot Actuel: {S_input:.2f} $")

    # Mettre en rouge la partie négative
    payoff_negative = np.where(payoff < 0, payoff, 0)
    fig_payoff.add_trace(go.Scatter(
        x=prices_range, y=payoff_negative,
        mode='none',
        fill='tozeroy',
        fillcolor='rgba(255, 0, 0, 0.5)',
        showlegend=False
    ))
    
    fig_payoff.update_layout(
        title=f"Profil de Profit & Perte (Achat de {opt_type})",
        xaxis_title="Prix du sous-jacent à l'expiration ($)",
        yaxis_title="Profit / Perte ($)",
        template="plotly_dark",
        height=500
    )
    st.plotly_chart(fig_payoff, use_container_width=True)

    # --- ACHAT VIRTUEL ---
    st.divider()
    st.subheader("🛒 Exécution Virtuelle (Paper Trading)")
    st.write(f"**Norme applicable :** {legislation}")
    qty_options = st.number_input(f"Combien de contrats souhaitez-vous acheter ? (1 contrat = {multiplier} actions)", min_value=1, value=1)
    cout_total = qty_options * price * multiplier
    st.info(f"💰 **Total débité de votre compte virtuel :** {qty_options} contrats × {price*multiplier:.2f} $ = **{cout_total:.2f} $**")
    
    if st.button("✅ Acheter ce contrat (Paper Trading)", use_container_width=True, key=f"buy_opt_pricing_{ticker}"):
        pf_opt = load_options_portfolio()
        if not isinstance(pf_opt.get('positions'), dict):
            pf_opt['positions'] = {}
        if not isinstance(pf_opt.get('history'), list):
            pf_opt['history'] = []
        if pf_opt.get('cash', 0.0) >= cout_total:
            pf_opt['cash'] -= cout_total
            contract_id = f"{ticker}_{opt_type.upper()}_{K}_{T_days}d_{datetime.now().strftime('%Y%m%d%H%M%S')}"
            pf_opt['positions'][contract_id] = {
                'ticker': ticker,
                'type': opt_type.lower(),
                'strike': float(K),
                'days_to_expiry': int(T_days),
                'premium': float(price),
                'qty': int(qty_options),
                'multiplier': int(multiplier),
                'underlying_price_at_buy': float(S_input),
                'buy_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            pf_opt['history'].append({
                'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'action': 'BUY OPTION',
                'ticker': ticker,
                'contract': f"{opt_type.upper()} Strike {K}",
                'qty': int(qty_options),
                'premium_paid': float(price),
                'total_cost': float(cout_total)
            })
            save_options_portfolio(pf_opt)
            st.success(f"Contrat acheté avec succès ! Retrouvez-le dans l'onglet 'Paper Trading (Options)'.")
            st.balloons()
        else:
            st.error("Fonds insuffisants dans votre portefeuille d'options virtuel.")

    # --- SURFACE DE VOLATILITÉ ET ANOMALIES ---
    st.divider()
    st.header("🌊 Surface de Volatilité & Scanner d'Anomalies (Live Market)")
    st.markdown("Récupération en temps réel des contrats d'options pour tracer le **Volatility Smile** 3D et détecter les options **Surévaluées/Sous-évaluées** par le marché.")
    
    if st.button("🔍 Lancer le Scanner d'Options en Direct", use_container_width=True):
        with st.spinner("Téléchargement de la chaîne d'options depuis le marché (Cela peut prendre quelques secondes)..."):
            try:
                ticker_obj = yf.Ticker(ticker)
                expirations = ticker_obj.options
                
                if not expirations:
                    st.warning("Aucune chaîne d'options disponible pour cette action sur le marché public.")
                else:
                    data_calls = []
                    # On limite aux 5 prochaines échéances pour ne pas figer l'application
                    for exp in expirations[:5]:
                        try:
                            chain = ticker_obj.option_chain(exp)
                            calls = chain.calls
                            
                            days_to_exp = (pd.to_datetime(exp) - datetime.now()).days
                            if days_to_exp <= 0:
                                continue
                                
                            for _, row in calls.iterrows():
                                strike = row['strike']
                                # Filtre pour ne garder que les strikes proches de la monnaie (± 30%)
                                if 0.7 * S_input <= strike <= 1.3 * S_input:
                                    iv = row['impliedVolatility']
                                    bid = row['bid']
                                    ask = row['ask']
                                    mid_price = (bid + ask) / 2.0
                                    
                                    # Calcul du prix théorique avec la Volatilité Historique (sigma_hist) pour trouver l'anomalie
                                    theo_price = black_scholes(S_input, strike, days_to_exp/365.0, r, sigma_hist, 'call')[0]
                                    
                                    if theo_price > 0:
                                        overval_pct = ((mid_price - theo_price) / theo_price) * 100
                                    else:
                                        overval_pct = 0
                                        
                                    data_calls.append({
                                        'Strike': strike,
                                        'Jours_Expiration': days_to_exp,
                                        'IV': iv,
                                        'Prix_Marché': mid_price,
                                        'Prix_Théorique': theo_price,
                                        'Écart_Surévaluation_%': overval_pct
                                    })
                        except:
                            continue
                    
                    if data_calls:
                        df_surf = pd.DataFrame(data_calls)
                        
                        st.subheader("📊 Surface de Volatilité 3D (Implied Volatility)")
                        fig_3d = go.Figure(data=[go.Mesh3d(
                            x=df_surf['Strike'],
                            y=df_surf['Jours_Expiration'],
                            z=df_surf['IV'],
                            intensity=df_surf['IV'],
                            colorscale='Viridis',
                            opacity=0.8
                        )])
                        fig_3d.update_layout(
                            scene=dict(
                                xaxis_title="Strike ($)",
                                yaxis_title="Jours avant Expiration",
                                zaxis_title="Volatilité Implicite (σ)"
                            ),
                            template="plotly_dark",
                            height=600,
                            margin=dict(l=0, r=0, b=0, t=30)
                        )
                        st.plotly_chart(fig_3d, use_container_width=True)
                        
                        st.subheader("🚨 Scanner d'Anomalies (Opportunités d'Arbitrage)")
                        st.markdown("Ce tableau compare le Prix du Marché (Mid-Price) au Prix Théorique de Black-Scholes. Les contrats fortement surévalués sont d'excellents candidats pour des stratégies de vente (Short Call).")
                        
                        # Trier par les contrats les plus surévalués
                        df_anomalies = df_surf.sort_values(by='Écart_Surévaluation_%', ascending=False).head(15)
                        
                        # Formatage visuel avec Pandas Styler
                        st.dataframe(
                            df_anomalies.style.format({
                                'Strike': '{:.2f} $',
                                'IV': '{:.2%}',
                                'Prix_Marché': '{:.2f} $',
                                'Prix_Théorique': '{:.2f} $',
                                'Écart_Surévaluation_%': '{:+.2f} %'
                            }).background_gradient(subset=['Écart_Surévaluation_%'], cmap='RdYlGn_r'),
                            use_container_width=True
                        )
                    else:
                        st.error("Erreur lors de l'extraction des données ou aucun contrat liquide trouvé.")
            except Exception as e:
                st.error(f"Erreur de connexion à l'API de marché : {e}")

def page_options_academy():
    render_options_academy()

def page_rag_gemini(tickers, gemini_api_key):
    st.title("🧠 Analyse Fondamentale & RAG (Gemini AI)")
    st.markdown("""
    Ce module utilise l'Intelligence Artificielle Générative (Google Gemini) pour agir comme un **Analyste Quantitatif**. 
    L'IA va lire les actualités récentes, les données financières, et rédiger un rapport d'expertise pour anticiper des événements comme l'**IV Crush**.
    """)
    
    if not genai:
        st.error("❌ La librairie `google-genai` n'est pas installée. Le système fonctionnera si vous l'installez via le terminal (`pip install google-genai`).")
        return
        
    if not gemini_api_key:
        gemini_api_key = os.environ.get("GEMINI_API_KEY", "")
        
    if not gemini_api_key:
        st.warning("⚠️ Clé API Gemini non configurée.")
        st.info("""
        ### 🔑 Comment obtenir votre Clé API Gemini 100% Gratuite en 30 secondes :
        1. Rendez-vous sur le portail officiel : **[Google AI Studio (Lien direct)](https://aistudio.google.com/app/apikey)**.
        2. Connectez-vous avec votre compte Google (aucun moyen de paiement ni carte bancaire requis).
        3. Cliquez sur le bouton bleu **"Create API key"** -> **"Create API key in new project"**.
        4. Copiez votre clé (commençant par `AIzaSy...`) et collez-la dans le champ `🔑 Clé API Gemini` dans le menu latéral à gauche.
        
        💡 **Astuce Serveur / VPS** : Vous pouvez également définir la variable d'environnement `GEMINI_API_KEY=AIzaSy...` sur votre machine ou dans un fichier `.env`. L'application la détectera alors automatiquement sans aucune saisie manuelle !
        """)
        return
    # Configure inside the loop now
    if not tickers:
        st.warning("Veuillez sélectionner au moins une action dans le menu latéral.")
        return
        
    selected_ticker = st.selectbox("Sélectionnez l'action à analyser", tickers)
    
    if st.button(f"🔍 Lancer l'Analyse Stratégique sur {selected_ticker}", use_container_width=True):
        with st.spinner(f"Récupération des données et réflexion de l'IA sur {selected_ticker}..."):
            try:
                stock = yf.Ticker(selected_ticker)
                
                # 1. Retrieval (Extraction)
                info = stock.info
                news = stock.news
                
                company_name = info.get('longName', selected_ticker)
                sector = info.get('sector', 'Inconnu')
                industry = info.get('industry', 'Inconnu')
                forward_pe = info.get('forwardPE', 'N/A')
                div_yield = info.get('dividendYield', 'N/A')
                
                # Format news
                news_text = ""
                if news:
                    for n in news[:5]:
                        # Handle different formats returned by yfinance news
                        title = n.get('content', {}).get('title', n.get('title', ''))
                        summary = n.get('content', {}).get('summary', n.get('summary', ''))
                        if not summary:
                            summary = n.get('publisher', '')
                        news_text += f"- Titre : {title}\n  Contexte : {summary}\n\n"
                else:
                    news_text = "Aucune actualité récente trouvée."
                    
                # 1.5 Calcul Quantitatif Réel (XGBoost)
                prob_text = "Non calculé"
                try:
                    df_raw_quant = yf.download(selected_ticker, period="2y", interval="1d", progress=False)
                    if not df_raw_quant.empty:
                        if isinstance(df_raw_quant.columns, pd.MultiIndex):
                            df_raw_quant.columns = df_raw_quant.columns.droplevel(1)
                        df_raw_quant = df_raw_quant.loc[:, ~df_raw_quant.columns.duplicated()].copy()
                        df_quant = add_features(df_raw_quant)
                        macro_df_q = get_macro_data(period="2y", interval="1d")
                        if macro_df_q is not None:
                            df_quant = df_quant.join(macro_df_q, how='left').ffill()
                        df_quant = df_quant.dropna()
                        
                        trader_key = f"port_trader_{selected_ticker}"
                        if trader_key in st.session_state and st.session_state[trader_key].is_trained:
                            trader_quant = st.session_state[trader_key]
                        else:
                            trader_quant = MLTrader()
                            features_quant = trader_quant.train(df_quant, optimize=False, use_wfa=False)
                            
                        features_to_use = trader_quant.get_feature_list(df_quant)
                        prob_quant = trader_quant.predict(df_quant.iloc[-1:], features_to_use)
                        if prob_quant is not None:
                            direction = "HAUSSIÈRE" if prob_quant > 0.55 else ("BAISSIÈRE" if prob_quant < 0.45 else "NEUTRE")
                            prob_text = f"{prob_quant:.1%} de probabilité {direction}"
                except Exception as ex_q:
                    prob_text = f"Calcul indisponible ({ex_q})"

                # 2. Le Prompt
                prompt = f"""
Agis comme un Trader Quantitatif Institutionnel expert en Options et Dérivés.
Ton objectif est de rédiger un rapport stratégique d'analyse fondamentale sur l'action {company_name} (Ticker: {selected_ticker}).

Voici les informations extraites aujourd'hui (Retrieval) :
- Secteur : {sector} ({industry})
- Forward P/E : {forward_pe}
- Dividend Yield : {div_yield}

Dernières actualités de la société (très important) :
{news_text}

Information Cruciale - Prédiction Quantitative (XGBoost) :
Notre algorithme de Machine Learning (XGBoost) vient d'analyser techniquement cette action.
Prédiction mathématique : {prob_text}

Ta mission est de fusionner ces deux visions pour devenir le Portfolio Manager ultime. Rédige un rapport structuré en français (Markdown) contenant :
1. **Le Sentiment Profond :** Quelle est l'ambiance générale autour de l'entreprise au vu des news ? Y a-t-il un momentum caché ?
2. **Confrontation IA vs Marché :** La prédiction mathématique de XGBoost est-elle alignée avec les fondamentaux actuels, ou y a-t-il une divergence dangereuse ?
3. **Risque d'IV Crush & Volatilité :** Au vu des actus, y a-t-il un événement imminent qui pourrait causer un pic d'Implied Volatility (IV) suivi d'un écrasement brutal ?
4. **Stratégie d'Options Recommandée :** En fonction du sentiment, de XGBoost et de la volatilité, quelle stratégie d'options recommanderais-tu (ex: Vendre des Puts, Iron Condor, etc.) et pourquoi ?

Ne mets pas de blabla d'introduction de chatbot, va droit au but avec un ton très professionnel, technique et institutionnel. Utilise du gras et des listes à puces.
"""
                # 3. Generation
                success = False
                all_errors = {}
                # Modèles récents et stables recommandés par l'API Google en 2026
                models_to_try = [
                    'gemini-3.8-flash',
                    'gemini-3.1-pro-preview',
                    'gemini-3.1-pro',
                    'gemini-2.0-flash',
                    'gemini-2.5-flash',
                    'gemini-2.5-pro',
                    'gemini-1.5-flash'
                ]
                
                response = None
                client = genai.Client(api_key=gemini_api_key.strip())
                for m_name in models_to_try:
                    try:
                        response = client.models.generate_content(model=m_name, contents=prompt)
                        st.info(f"Modèle utilisé avec succès : `{m_name}`")
                        success = True
                        break
                    except Exception as e:
                        all_errors[m_name] = str(e)
                        continue
                        
                if not success:
                    st.error("Aucun modèle Gemini n'a pu traiter la requête.")
                    
                    # Détection spécifique du blocage de service ou clé restreinte
                    if any("API_KEY_SERVICE_BLOCKED" in str(err) for err in all_errors.values()):
                        st.error("""
                        ### 🔑 Diagnostic : Votre clé API a le service Gemini bloqué (Code 403 - API_KEY_SERVICE_BLOCKED)
                        
                        Ce blocage est causé par la configuration de votre clé sur Google Cloud (Projet `283448164473`) :
                        
                        1. **Méthode Recommandée (La plus rapide - 30 sec)** :
                           - Rendez-vous sur **[Google AI Studio](https://aistudio.google.com/app/apikey)**.
                           - Cliquez sur **"Create API Key"** -> **"Create API key in new project"**.
                           - Copiez cette clé neuve (elle n'a aucune restriction et l'API Gemini est activée par défaut).
                           - Collez-la dans la barre latérale sous `🔑 Clé API Gemini`.
                        
                        2. **Si vous tenez à conserver votre projet Google Cloud existant** :
                           - **Activez l'API** : Allez sur [Activer Generative Language API](https://console.cloud.google.com/apis/library/generativelanguage.googleapis.com) et cliquez sur **ACTIVER**.
                           - **Supprimez les restrictions de la clé** : Dans Google Cloud Console > Identifiants > Cliquez sur votre clé API. Sous *Restrictions d'API*, cochez **"Ne pas restreindre la clé"** (ou ajoutez `Generative Language API` à la liste autorisée).
                        """)
                    else:
                        for m, err in all_errors.items():
                            st.warning(f"**{m}** : {err}")
                    return
                st.success("Analyse terminée avec succès !")
                st.markdown(response.text)
                
            except Exception as e:
                st.error(f"Une erreur est survenue lors de l'analyse : {str(e)}")

def page_bot_config():
    st.title("🤖 Paramétrage du Bot (Headless)")
    st.markdown("Configurez ici l'automatisation. Le bot s'exécutera en tâche de fond tous les soirs, s'entraînera, et vous enverra un signal via Telegram ou Discord.")
    
    BOT_CONFIG_FILE = "bot_config.json"
    
    # Charger la conf existante
    if os.path.exists(BOT_CONFIG_FILE):
        with open(BOT_CONFIG_FILE, "r", encoding="utf-8") as f:
            config = json.load(f)
    else:
        config = {
            "webhook_discord": "",
            "telegram_bot_token": "",
            "telegram_chat_id": "",
            "tickers": ["Apple Inc. (US)"],
            "run_time": "22:00",
            "is_active": False
        }
        
    st.header("1. Cibles d'Analyse Nocturne")
    _sync_custom_watchlists_state()
    pending_bot_pf = st.session_state.pop("pending_pf_bot", None)
    if pending_bot_pf and pending_bot_pf in PREDEFINED_PORTFOLIOS:
        st.session_state["pf_select_bot"] = pending_bot_pf

    col_bot_pf, col_bot_btn = st.columns([6, 1])
    with col_bot_pf:
        st.markdown("**💡 Sélection rapide de portefeuille**")
    with col_bot_btn:
        if st.button("📂", key="btn_import_csv_bot", help="Importer des watchlists CSV depuis un répertoire"):
            if _HAS_ST_DIALOG:
                _watchlist_import_modal("bot")
            else:
                st.session_state["wl_fallback_open_bot"] = not st.session_state.get("wl_fallback_open_bot", False)

    if not _HAS_ST_DIALOG and st.session_state.get("wl_fallback_open_bot", False):
        with st.expander("📂 Importer des Watchlists CSV", expanded=True):
            _render_watchlist_import_body("bot")

    portfolio_choice = st.selectbox(
        "💡 Sélection rapide de portefeuille",
        options=list(PREDEFINED_PORTFOLIOS.keys()),
        index=0,
        key="pf_select_bot",
        label_visibility="collapsed"
    )

    last_bot_pf = st.session_state.get("last_pf_bot")
    if last_bot_pf is not None and last_bot_pf != portfolio_choice:
        st.session_state["wl_complement_bot"] = []
    st.session_state["last_pf_bot"] = portfolio_choice

    if portfolio_choice != "Sélection Manuelle":
        default_selection = list(PREDEFINED_PORTFOLIOS[portfolio_choice])
    else:
        default_selection = list(config.get("tickers", ["Apple Inc. (US)"]))

    for extra_s in st.session_state.get("wl_complement_bot", []):
        if extra_s not in default_selection:
            default_selection.append(extra_s)

    valid_defaults = [s for s in default_selection if s in MAJOR_STOCKS.keys()]
    bot_wl_ver = st.session_state.get("wl_version_bot", 0)

    stock_choices = st.multiselect(
        "Rechercher une ou plusieurs actions",
        options=list(MAJOR_STOCKS.keys())[1:],
        default=valid_defaults,
        key=f"bot_stocks_ms_{portfolio_choice}_{bot_wl_ver}"
    )
    
    selected_tickers = []
    selected_tickers.extend(stock_choices)
    
    # Ajout silencieux des tickers personnalisés du portefeuille (ex: Chine)
    for s in default_selection:
        if s not in MAJOR_STOCKS.keys() and s not in selected_tickers:
            selected_tickers.append(s)
    
    st.header("2. Canaux d'Alertes")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Discord Webhook")
        webhook_discord = st.text_input("URL du Webhook Discord", value=config.get("webhook_discord", ""))
    with c2:
        st.subheader("Telegram Bot API")
        telegram_token = st.text_input("Bot Token", value=config.get("telegram_bot_token", ""))
        telegram_chat = st.text_input("Chat ID", value=config.get("telegram_chat_id", ""))
        
    st.header("3. Planification")
    run_time_val = config.get("run_time", "22:00")
    run_time_obj = datetime.strptime(run_time_val, "%H:%M").time()
    run_time = st.time_input("Heure d'exécution quotidienne", value=run_time_obj)
    
    if st.button("💾 Sauvegarder la Configuration"):
        config["webhook_discord"] = webhook_discord
        config["telegram_bot_token"] = telegram_token
        config["telegram_chat_id"] = telegram_chat
        config["tickers"] = selected_tickers
        config["run_time"] = run_time.strftime("%H:%M")
        with open(BOT_CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4)
        st.success("Configuration sauvegardée !")
        
    st.divider()
    st.header("4. Contrôle du Serveur (Daemon)")
    
    if config.get("is_active", False):
        st.success("🟢 Le Bot Headless est actuellement **ACTIF**.")
        if st.button("🛑 Arrêter le Bot"):
            config["is_active"] = False
            with open(BOT_CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=4)
            st.rerun()
    else:
        st.warning("🔴 Le Bot Headless est actuellement **ARRÊTÉ**.")
        if st.button("🚀 Démarrer le Bot en Arrière-plan"):
            config["is_active"] = True
            with open(BOT_CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=4)
            
            # Lancer le sous-processus sans bloquer
            if os.name == 'nt': # Windows
                subprocess.Popen(["python", "headless_bot.py"], creationflags=subprocess.CREATE_NEW_CONSOLE)
            else: # Linux/Mac
                subprocess.Popen(["python3", "headless_bot.py"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                
            st.success("Bot démarré en tâche de fond ! Il s'entraînera chaque soir.")
            st.rerun()

def page_options_backtester(tickers):
    st.title("⏪ Backtester d'Options (Simulation Quantitative)")
    st.markdown("""
    Ce module est le **Graal** des Quants. Il permet de simuler des **Stratégies de Rente Systématiques** (Yield Generation).
    Le moteur mathématique reconstruit l'historique des prix des options passées en ciblant un Delta précis, et simule l'ouverture et la fermeture des contrats jour par jour.
    """)
    
    if not tickers:
        st.warning("Veuillez sélectionner au moins une action dans le menu latéral.")
        return
        
    ticker = tickers[0]
    st.header(f"Configuration du Backtest sur {ticker}")
    
    c1, c2, c3, c4 = st.columns(4)
    strategy = c1.selectbox("Stratégie", ["Single Leg", "Credit Spread", "Straddle", "Iron Condor"])
    strat_type = c2.selectbox("Direction (Type)", ["PUT", "CALL"]) if strategy in ["Single Leg", "Credit Spread"] else None
    strat_action = c3.selectbox("Action", ["Vendre (Short)", "Acheter (Long)"]) if strategy == "Single Leg" else None
    target_delta_abs = c4.number_input("Delta Cible (absolu)", min_value=0.01, max_value=0.99, value=0.15, step=0.01, help="Delta ciblé pour les options vendues (ex: 0.15)")
    target_dte = st.number_input("DTE (Jours à l'échéance)", min_value=1, max_value=365, value=45, step=1)
    
    c5, c6, c7, c8 = st.columns(4)
    take_profit_pct = c5.number_input("Take Profit (% de la prime max)", min_value=10, max_value=100, value=50, step=5)
    stop_loss_pct = c6.number_input("Stop Loss (% de la prime max)", min_value=10, max_value=1000, value=200, step=10)
    capital = c7.number_input("Capital Initial ($)", value=100000, step=10000)
    period = c8.selectbox("Période d'historique", ["1y", "2y", "5y", "10y"], index=2)
    
    if st.button("🚀 Lancer le Backtest Systématique", use_container_width=True):
        with st.spinner("Téléchargement de l'historique et simulation des options..."):
            try:
                df = yf.download(ticker, period=period, progress=False)
                if df.empty:
                    st.error("Pas de données trouvées.")
                    return
                
                closes = df['Close']
                if isinstance(closes, pd.DataFrame): closes = closes.iloc[:, 0]
                
                # Volatilité historique glissante (30 jours)
                returns = closes.pct_change()
                hist_vol = returns.rolling(window=30).std() * np.sqrt(252)
                hist_vol = hist_vol.bfill()
                
                r = 0.05
                multiplier, _ = get_option_multiplier_and_legislation(ticker)
                
                cash = capital
                equity_curve = []
                trades = []
                current_position = None
                
                pb = st.progress(0)
                total_days = len(closes)
                
                for i, (date, spot) in enumerate(closes.items()):
                    if i % 50 == 0: pb.progress(i / total_days)
                    sigma = hist_vol.iloc[i]
                    if sigma < 0.05: sigma = 0.05
                    
                    if current_position is None:
                        # OPEN POSITION
                        legs = []
                        if strategy == "Single Leg":
                            td = target_delta_abs if strat_type == "CALL" else -target_delta_abs
                            K = find_strike_for_delta(spot, target_dte/365.0, r, sigma, strat_type.lower(), td)
                            legs.append({'type': strat_type.lower(), 'action': 'short' if 'Vendre' in strat_action else 'long', 'strike': K})
                        elif strategy == "Credit Spread":
                            td_short = target_delta_abs if strat_type == "CALL" else -target_delta_abs
                            td_long = (target_delta_abs/2.0) if strat_type == "CALL" else -(target_delta_abs/2.0)
                            K_short = find_strike_for_delta(spot, target_dte/365.0, r, sigma, strat_type.lower(), td_short)
                            K_long = find_strike_for_delta(spot, target_dte/365.0, r, sigma, strat_type.lower(), td_long)
                            legs.append({'type': strat_type.lower(), 'action': 'short', 'strike': K_short})
                            legs.append({'type': strat_type.lower(), 'action': 'long', 'strike': K_long})
                        elif strategy == "Straddle":
                            legs.append({'type': 'call', 'action': 'long', 'strike': spot})
                            legs.append({'type': 'put', 'action': 'long', 'strike': spot})
                        elif strategy == "Iron Condor":
                            Kc_s = find_strike_for_delta(spot, target_dte/365.0, r, sigma, 'call', target_delta_abs)
                            Kc_l = find_strike_for_delta(spot, target_dte/365.0, r, sigma, 'call', target_delta_abs/2.0)
                            Kp_s = find_strike_for_delta(spot, target_dte/365.0, r, sigma, 'put', -target_delta_abs)
                            Kp_l = find_strike_for_delta(spot, target_dte/365.0, r, sigma, 'put', -target_delta_abs/2.0)
                            
                            legs.append({'type': 'call', 'action': 'short', 'strike': Kc_s})
                            legs.append({'type': 'call', 'action': 'long', 'strike': Kc_l})
                            legs.append({'type': 'put', 'action': 'short', 'strike': Kp_s})
                            legs.append({'type': 'put', 'action': 'long', 'strike': Kp_l})
                            
                        total_cost_in = 0
                        for leg in legs:
                            p, _, _, _, _ = black_scholes(spot, leg['strike'], target_dte/365.0, r, sigma, leg['type'])
                            leg['premium_in'] = p
                            leg_cost = p * multiplier
                            if leg['action'] == 'short':
                                total_cost_in += leg_cost
                            else:
                                total_cost_in -= leg_cost
                                
                        current_position = {
                            'entry_date': date,
                            'entry_spot': spot,
                            'legs': legs,
                            'net_cost_in': total_cost_in,
                            'days_passed': 0,
                        }
                        
                        cash += total_cost_in
                        equity_curve.append(cash)
                    
                    else:
                        # MANAGE POSITION
                        current_position['days_passed'] += 1
                        days_remaining = target_dte - current_position['days_passed']
                        
                        if days_remaining <= 0:
                            # EXPIRATION
                            closing_cashflow = 0
                            for leg in current_position['legs']:
                                intrinsic = max(0, spot - leg['strike']) if leg['type'] == 'call' else max(0, leg['strike'] - spot)
                                val = intrinsic * multiplier
                                closing_cashflow += (-val if leg['action'] == 'short' else val)
                                    
                            cash += closing_cashflow
                            pnl = current_position['net_cost_in'] + closing_cashflow
                            
                            trades.append({
                                'entry_date': current_position['entry_date'].strftime('%Y-%m-%d'),
                                'exit_date': date.strftime('%Y-%m-%d'),
                                'strategy': strategy,
                                'reason': 'Expiration',
                                'pnl': pnl
                            })
                            current_position = None
                            equity_curve.append(cash)
                            
                        else:
                            # CHECK TP / SL
                            closing_cashflow = 0
                            for leg in current_position['legs']:
                                p, _, _, _, _ = black_scholes(spot, leg['strike'], days_remaining/365.0, r, sigma, leg['type'])
                                val = p * multiplier
                                closing_cashflow += (-val if leg['action'] == 'short' else val)
                                    
                            current_pnl = current_position['net_cost_in'] + closing_cashflow
                            
                            close_position = False
                            reason = ""
                            
                            if current_position['net_cost_in'] > 0: # Stratégie Crédit (Vente)
                                max_profit = current_position['net_cost_in']
                                if current_pnl >= max_profit * (take_profit_pct / 100.0):
                                    close_position = True
                                    reason = "Take Profit"
                                elif current_pnl <= -max_profit * (stop_loss_pct / 100.0):
                                    close_position = True
                                    reason = "Stop Loss"
                            else: # Stratégie Débit (Achat)
                                max_loss = abs(current_position['net_cost_in'])
                                if max_loss > 0:
                                    if current_pnl >= max_loss * (take_profit_pct / 100.0):
                                        close_position = True
                                        reason = "Take Profit"
                                    elif current_pnl <= -max_loss * (stop_loss_pct / 100.0):
                                        close_position = True
                                        reason = "Stop Loss"
                                        
                            if close_position:
                                cash += closing_cashflow
                                trades.append({
                                    'entry_date': current_position['entry_date'].strftime('%Y-%m-%d'),
                                    'exit_date': date.strftime('%Y-%m-%d'),
                                    'strategy': strategy,
                                    'reason': reason,
                                    'pnl': current_pnl
                                })
                                current_position = None
                                equity_curve.append(cash)
                            else:
                                mtm_equity = cash + closing_cashflow
                                equity_curve.append(mtm_equity)
                
                pb.empty()
                
                # --- RESULTS ---
                st.divider()
                st.header("📊 Résultats de la Simulation")
                
                if not trades:
                    st.warning("Aucun trade n'a pu être clôturé sur cette période.")
                    return
                    
                trades_df = pd.DataFrame(trades)
                total_trades = len(trades_df)
                winning_trades = len(trades_df[trades_df['pnl'] > 0])
                win_rate = winning_trades / total_trades if total_trades > 0 else 0
                total_pnl = trades_df['pnl'].sum()
                
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Capital Final", f"{equity_curve[-1]:,.2f} $", f"{(equity_curve[-1] - capital):+,.2f} $")
                col2.metric("Total Trades", total_trades)
                col3.metric("Win Rate", f"{win_rate:.2%}")
                col4.metric("Profit Net Moyen / Trade", f"{(total_pnl / total_trades):.2f} $")
                
                dates = closes.index
                bnh = (closes / closes.iloc[0]) * capital
                
                fig = make_subplots(rows=1, cols=1)
                fig.add_trace(go.Scatter(x=dates, y=equity_curve, name="Stratégie Options", line=dict(color='#00ff88', width=2)))
                fig.add_trace(go.Scatter(x=dates, y=bnh, name="Buy & Hold (Action)", line=dict(color='#00d2ff', width=1, dash='dot')))
                
                fig.update_layout(title="Évolution du Portefeuille (Equity Curve)", template="plotly_dark", height=500, hovermode="x unified")
                st.plotly_chart(fig, use_container_width=True)
                
                with st.expander("📝 Journal des Transactions (Trades Log)"):
                    st.dataframe(trades_df, use_container_width=True)
                    
            except Exception as e:
                st.error(f"Erreur durant la simulation : {e}")

@st.cache_data(ttl=15, show_spinner=False)
def _fetch_live_price_fast(symbol):
    """Récupère le cours en temps réel (cache 15s) pour la supervision live."""
    try:
        tk = yf.Ticker(symbol)
        fi = getattr(tk, "fast_info", None)
        if fi is not None and hasattr(fi, "last_price"):
            lp = fi.last_price
            if lp is not None and float(lp) > 0:
                return float(lp)
        hist = tk.history(period="2d", interval="1m")
        if hist is not None and not hist.empty and "Close" in hist.columns:
            val = float(hist["Close"].dropna().iloc[-1])
            if val > 0:
                return val
        hist_d = tk.history(period="5d")
        if hist_d is not None and not hist_d.empty and "Close" in hist_d.columns:
            val = float(hist_d["Close"].dropna().iloc[-1])
            if val > 0:
                return val
    except Exception:
        return None
    return None


def _resolve_real_company_name(symbol, df_view=None, allow_yf=True):
    """Résout le nom réel d'une action (CSV session, tableau, WatchList/, MAJOR_STOCKS, Yahoo)."""
    sym = str(symbol or "").strip()
    if not sym:
        return ""

    name_map = {}
    sess_map = st.session_state.get("auto_symbol_name_map")
    if isinstance(sess_map, dict):
        name_map.update(sess_map)

    if df_view is not None and isinstance(df_view, pd.DataFrame) and not df_view.empty:
        if "Symbole" in df_view.columns and "Nom" in df_view.columns:
            for s_val, n_val in zip(df_view["Symbole"], df_view["Nom"]):
                s_str = str(s_val or "").strip()
                n_str = str(n_val or "").strip()
                if s_str and n_str and s_str not in name_map:
                    name_map[s_str] = n_str

    wl_map = st.session_state.get("watchlist_csv_name_map")
    if wl_map is None:
        wl_map = {}
        try:
            csv_files = list_watchlist_csv_files()
            if csv_files:
                bundle = load_tickers_from_csv_files(csv_files)
                for e in bundle.get("entries", []):
                    e_sym = str(e.get("symbol", "")).strip()
                    e_name = str(e.get("name", "")).strip()
                    if e_sym and e_name:
                        wl_map[e_sym] = e_name
        except Exception:
            wl_map = {}
        st.session_state["watchlist_csv_name_map"] = wl_map

    for k, v in wl_map.items():
        if k not in name_map:
            name_map[k] = v

    return get_real_company_name(sym, extra_name_map=name_map, fetch_yahoo=allow_yf)


def _extract_technical_snapshot(sym, df, trader=None, prob_buy=None):
    """Extrait un instantané propre des indicateurs techniques clés sur la dernière bougie t."""
    if df is None or df.empty:
        return None
    row = df.iloc[-1]

    def _f(col, mult=1.0, digits=2):
        if col not in df.columns:
            return None
        val = row[col]
        if pd.isna(val):
            return None
        try:
            return round(float(val) * mult, digits)
        except Exception:
            return None

    close_v = _f("Close", 1.0, 2)
    sma200_ratio = _f("SMA_200_Ratio", 100.0, 2)
    rsi_v = _f("RSI", 1.0, 1)
    bb_width = _f("BB_Width", 100.0, 2)

    if sma200_ratio is not None:
        trend_lbl = "🟢 Haussier" if sma200_ratio >= 0 else "🔴 Baissier"
    else:
        trend_lbl = "⚪ N/A"

    if rsi_v is not None:
        if rsi_v > 75:
            rsi_zone = "🔴 Surachat (>75)"
        elif rsi_v < 30:
            rsi_zone = "🟢 Survente (<30)"
        else:
            rsi_zone = "⚪ Neutre"
    else:
        rsi_zone = "⚪ N/A"

    sharpe_v = None
    pf_v = None
    if trader is not None and isinstance(getattr(trader, "advanced_metrics", None), dict):
        s_raw = trader.advanced_metrics.get("Sharpe Ratio")
        p_raw = trader.advanced_metrics.get("Profit Factor")
        if s_raw is not None:
            sharpe_v = round(float(s_raw), 2)
        if p_raw is not None:
            pf_v = round(float(p_raw), 2)

    return {
        "Symbole": sym,
        "Nom": _resolve_real_company_name(sym, allow_yf=False),
        "Cours ($)": close_v,
        "Tendance SMA200": trend_lbl,
        "Écart SMA20 (%)": _f("SMA_20_Ratio", 100.0, 2),
        "Écart SMA50 (%)": _f("SMA_50_Ratio", 100.0, 2),
        "Écart SMA200 (%)": sma200_ratio,
        "RSI (14)": rsi_v,
        "Zone RSI": rsi_zone,
        "MACD Hist": _f("MACD_Hist", 100.0, 3),
        "Bollinger %B": _f("BB_Percent", 100.0, 1),
        "BB Width (%)": bb_width,
        "ADX (14)": _f("ADX", 1.0, 1),
        "DI Diff (+DI/-DI)": _f("DI_Diff", 1.0, 1),
        "Kaufman ER": _f("ER_10", 1.0, 2),
        "NATR (%)": _f("NATR", 100.0, 2),
        "Volume Ratio": _f("Volume_Ratio", 1.0, 2),
        "CMF (20)": _f("CMF_20", 1.0, 2),
        "Donchian 20j (%)": _f("Donchian_Pos_20", 100.0, 1),
        "Dist. 52s (%)": _f("Dist_High_52w", 100.0, 1),
        "RS vs SPY 20j (%)": _f("RS_vs_SPY_20d", 100.0, 2),
        "Prob. Achat (%)": round(float(prob_buy) * 100.0, 1) if prob_buy is not None else None,
        "Sharpe WFA": sharpe_v,
        "PF WFA": pf_v,
    }


def _safe_last(df, col):
    """Retourne le dernier float valide d'une colonne DataFrame ou None."""
    if df is None or df.empty or col not in df.columns:
        return None
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    if s.empty:
        return None
    val = float(s.iloc[-1])
    return val if np.isfinite(val) else None


def _select_expert_chip(label, options, key):
    """Sélecteur compact sous forme de boutons cliquables (pills si dispo, sinon radio)."""
    if not options:
        return None
    if hasattr(st, "pills"):
        chosen = st.pills(label, options, default=options[0], selection_mode="single", key=key)
        return chosen if chosen in options else options[0]
    return st.radio(label, options, horizontal=True, key=key)


def _render_expert_card(title, badge_txt, badge_color, meaning_md, live_md, trading_md):
    """Affiche une fiche pédagogique d'expert financier claire et structurée."""
    import html as _html
    t_esc = _html.escape(str(title))
    b_esc = _html.escape(str(badge_txt))
    st.markdown(
        f"""
        <div style="background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(148, 163, 184, 0.28);
                    border-left: 4px solid {badge_color}; border-radius: 8px; padding: 12px 16px; margin-top: 6px;">
            <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px;">
                <span style="font-size:1.03rem; font-weight:700; color:#f8fafc;">{t_esc}</span>
                <span style="background:{badge_color}22; color:{badge_color}; border:1px solid {badge_color};
                             padding:2px 10px; border-radius:999px; font-size:0.78rem; font-weight:700;">{b_esc}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**📖 Signification financière**")
        st.markdown(meaning_md)
    with c2:
        st.markdown("**📊 Lecture en direct**")
        st.markdown(live_md)
    with c3:
        st.markdown("**🎯 Lecture Trading**")
        st.markdown(trading_md)


def _build_expert_hist_commentary(sym, df_plot, df_hist_full, indicator_key):
    """Construit le commentaire financier expert pour une courbe ou un oscillateur d'une action."""
    df_ref = df_plot if (df_plot is not None and not df_plot.empty) else df_hist_full
    close = _safe_last(df_ref, "Close")
    sma20 = _safe_last(df_ref, "SMA_20")
    sma50 = _safe_last(df_ref, "SMA_50")
    sma200 = _safe_last(df_ref, "SMA_200")
    ema9 = _safe_last(df_ref, "EMA_9")
    vwap = _safe_last(df_ref, "VWAP")
    bb_up = _safe_last(df_ref, "BB_Upper")
    bb_lo = _safe_last(df_ref, "BB_Lower")
    bb_pct = _safe_last(df_ref, "BB_Percent")
    bb_w = _safe_last(df_ref, "BB_Width")
    rsi = _safe_last(df_ref, "RSI")
    macd = _safe_last(df_ref, "MACD")
    sig_l = _safe_last(df_ref, "Signal_Line")
    macd_h = _safe_last(df_ref, "MACD_Hist")
    adx = _safe_last(df_ref, "ADX")
    di_diff = _safe_last(df_ref, "DI_Diff")
    vol_ratio = _safe_last(df_ref, "Volume_Ratio")
    cmf = _safe_last(df_ref, "CMF_20")
    natr = _safe_last(df_ref, "NATR")
    stoch = _safe_last(df_ref, "Stoch_K")
    er10 = _safe_last(df_ref, "ER_10")

    def _pct_vs(px, ref):
        if px is None or ref is None or ref == 0:
            return None
        return (px / ref - 1.0) * 100.0

    if indicator_key == "📌 Synthèse Globale":
        score_bull = 0
        notes = []
        if close is not None and sma200 is not None:
            d200 = _pct_vs(close, sma200)
            if close >= sma200:
                score_bull += 1
                notes.append(f"Cours **+{d200:.1f}%** au-dessus de SMA 200 (tendance primaire haussière)")
            else:
                score_bull -= 1
                notes.append(f"Cours **{d200:.1f}%** sous SMA 200 (tendance primaire baissière)")
        if sma50 is not None and sma200 is not None:
            if sma50 >= sma200:
                score_bull += 1
                notes.append("SMA 50 > SMA 200 (**Golden Cross** actif)")
            else:
                notes.append("SMA 50 < SMA 200 (**Death Cross** actif)")
        if rsi is not None:
            if rsi > 75:
                score_bull -= 1
                notes.append(f"RSI à **{rsi:.1f}** (surachat, bouclier robot >75)")
            elif rsi < 30:
                notes.append(f"RSI à **{rsi:.1f}** (survente, rebond technique possible)")
            elif rsi >= 50:
                score_bull += 1
                notes.append(f"RSI sain à **{rsi:.1f}** (momentum positif)")
            else:
                notes.append(f"RSI faible à **{rsi:.1f}** (< 50)")
        if macd_h is not None:
            if macd_h >= 0:
                score_bull += 1
                notes.append(f"MACD Hist positif (**{macd_h*100:+.2f}%**)")
            else:
                score_bull -= 1
                notes.append(f"MACD Hist négatif (**{macd_h*100:+.2f}%**)")
        if adx is not None and di_diff is not None:
            if adx >= 25 and di_diff > 0:
                score_bull += 1
                notes.append(f"ADX fort (**{adx:.1f}**) mené par les acheteurs (+DI > -DI)")
            elif adx >= 25 and di_diff < 0:
                score_bull -= 1
                notes.append(f"ADX fort (**{adx:.1f}**) mené par les vendeurs (-DI > +DI)")
            else:
                notes.append(f"ADX modéré (**{adx:.1f} < 25** : marché sans tendance franche)")
        if bb_w is not None and bb_w * 100.0 < 6.0:
            notes.append(f"**Bollinger Squeeze** détecté (largeur {bb_w*100:.1f}% < 6% → explosion de volatilité imminente)")

        if score_bull >= 2:
            badge, col = "BIAIS HAUSSIER STRUCTURÉ", "#00ff88"
            trading = "Configuration favorable aux achats sur repli (pullback vers SMA 20 ou EMA 9) tant que le cours reste au-dessus des supports mobiles."
        elif score_bull <= -2:
            badge, col = "BIAIS BAISSIER / PRUDENCE", "#ff4b4b"
            trading = "Éviter les nouveaux achats agressifs : attendre un retour au-dessus de SMA 20/50 et un croisement haussier du MACD avant d'entrer."
        else:
            badge, col = "RÉGIME MIXTE / CONSOLIDATION", "#f59e0b"
            trading = "Marché en transition ou en range : privilégier la patience, les supports bas (Bollinger basse / Donchian) et le filtre IA avant de s'exposer."

        live_txt = "\n".join(f"- {n}" for n in notes) if notes else "Données insuffisantes sur la dernière séance."
        meaning = (
            f"Lecture croisée de la **tendance** (SMA 50/200), du **momentum** (RSI/MACD), de la **force directionnelle** (ADX) "
            f"et de la **volatilité** (Bollinger) sur **{sym}**."
        )
        return f"📌 Synthèse Expert — {sym}", badge, col, meaning, live_txt, trading

    if indicator_key in ("SMA 20", "SMA 50", "SMA 200", "EMA 9"):
        ma_meta = {
            "EMA 9": (ema9, "Moyenne Mobile Exponentielle 9 séances : réagit très vite au momentum court terme ; sert de guide de suivi de tendance dynamique (trailing visuel).", "court terme"),
            "SMA 20": (sma20, "Moyenne Mobile Simple 20 séances (~1 mois boursier) : axe central des Bandes de Bollinger et zone classique de repli en tendance haussière.", "swing mensuel"),
            "SMA 50": (sma50, "Moyenne Mobile Simple 50 séances (~1 trimestre) : juge de paix de la tendance intermédiaire très suivi par les gérants institutionnels.", "moyen terme"),
            "SMA 200": (sma200, "Moyenne Mobile Simple 200 séances (~1 an) : frontière institutionnelle entre marché haussier (Bull) et baissier (Bear).", "long terme"),
        }
        ma_val, meaning, horizon = ma_meta[indicator_key]
        diff = _pct_vs(close, ma_val)
        if diff is None:
            return indicator_key, "DONNÉES INSUFFISANTES", "#94a3b8", meaning, "Pas assez d'historique pour calculer cette moyenne.", "Allonger la période d'historique."
        if diff >= 0:
            badge = f"AU-DESSUS ({diff:+.2f}%)"
            col = "#00ff88" if diff < 12 else "#f59e0b"
            live = f"Cours : **{close:.2f}** vs {indicator_key} : **{ma_val:.2f}** (**{diff:+.2f}%**)."
            if diff > 12:
                trading = f"Tendance {horizon} haussière mais cours déjà très étiré (+{diff:.1f}%). Mieux vaut attendre un retour vers {indicator_key} plutôt que d'acheter au plus haut."
            else:
                trading = f"Dynamique {horizon} saine. Tant que le cours clôture au-dessus de **{ma_val:.2f}**, cette moyenne joue un rôle de **support dynamique**."
        else:
            badge = f"EN DESSOUS ({diff:+.2f}%)"
            col = "#ff4b4b"
            live = f"Cours : **{close:.2f}** vs {indicator_key} : **{ma_val:.2f}** (**{diff:+.2f}%**)."
            trading = f"Sous {indicator_key}, la pente {horizon} est fragile : cette ligne fait désormais **résistance**. Attendre une reconquête confirmée avant d'acheter."
        return f"📈 {indicator_key} — {sym}", badge, col, meaning, live, trading

    if indicator_key == "VWAP":
        diff = _pct_vs(close, vwap)
        meaning = "Volume-Weighted Average Price (14j) : **prix moyen pondéré par les volumes**. C'est le prix d'équilibre réel payé par les institutionnels sur les deux dernières semaines."
        if diff is None:
            return f"📈 VWAP — {sym}", "INDISPONIBLE", "#94a3b8", meaning, "Données de volume insuffisantes.", "Vérifier la disponibilité des volumes."
        if diff >= 0:
            return (
                f"📈 VWAP — {sym}", f"CONTRÔLE ACHETEUR ({diff:+.2f}%)", "#00ff88", meaning,
                f"Cours (**{close:.2f}**) au-dessus du VWAP (**{vwap:.2f}**).",
                "Les acheteurs récents sont en gain : un repli sur le VWAP attire souvent des ordres d'achat institutionnels.",
            )
        return (
            f"📈 VWAP — {sym}", f"PRESSION VENDEUSE ({diff:+.2f}%)", "#ff4b4b", meaning,
            f"Cours (**{close:.2f}**) sous le VWAP (**{vwap:.2f}**).",
            "La majorité des acheteurs des 14 derniers jours est en perte latente : les rebonds vers le VWAP risquent d'être vendus.",
        )

    if indicator_key == "Bandes de Bollinger":
        meaning = "Enveloppe statistique à ±2 écarts-types autour de la SMA 20 (~95% des cours restent à l'intérieur). Mesure à la fois l'**excès de prix** et la **compression de volatilité (Squeeze)**."
        if bb_pct is None or bb_w is None or bb_up is None or bb_lo is None:
            return f"📊 Bandes de Bollinger — {sym}", "INDISPONIBLE", "#94a3b8", meaning, "Historique insuffisant (< 20 jours).", "Attendre 20 séances de données."
        pct100 = bb_pct * 100.0
        w100 = bb_w * 100.0
        live = f"Bande Haute : **{bb_up:.2f}** | Bande Basse : **{bb_lo:.2f}** | Position %B : **{pct100:.1f}%** | Largeur : **{w100:.2f}%**."
        if w100 < 6.0:
            badge, col = f"SQUEEZE ({w100:.1f}%)", "#00d2ff"
            trading = "Compression forte de volatilité (< 6%) : un mouvement directionnel violent se prépare. Surveiller la cassure de la bande haute (avec volume) ou basse."
        elif pct100 > 95.0:
            badge, col = f"EXCÈS HAUT (%B {pct100:.0f}%)", "#f59e0b"
            trading = "Le prix touche ou dépasse la bande supérieure : fort momentum mais risque de respiration à court terme vers la SMA 20."
        elif pct100 < 5.0:
            badge, col = f"EXCÈS BAS (%B {pct100:.0f}%)", "#00ff88"
            trading = "Prix écrasé sur la bande inférieure : excès baissier possible. Chercher un signal de retournement haussier avant d'intervenir."
        else:
            badge, col = f"ZONE NORMALE (%B {pct100:.0f}%)", "#38bdf8"
            trading = "Évolution régulière dans le canal. Au-dessus de 50% (SMA 20), le contrôle reste haussier."
        return f"📊 Bandes de Bollinger — {sym}", badge, col, meaning, live, trading

    if indicator_key == "Canal Donchian 20j":
        meaning = "Enveloppe des **plus hauts et plus bas des 20 dernières séances** (stratégie des Tortues). Sert à repérer les cassures de range (**breakouts**) et les niveaux de stop structurels."
        if df_hist_full is None or df_hist_full.empty or "High" not in df_hist_full.columns or close is None:
            return f"📏 Canal Donchian 20j — {sym}", "INDISPONIBLE", "#94a3b8", meaning, "Données manquantes.", "N/A"
        d_hi = float(df_hist_full["High"].rolling(20, min_periods=10).max().iloc[-1])
        d_lo = float(df_hist_full["Low"].rolling(20, min_periods=10).min().iloc[-1])
        pos = ((close - d_lo) / (d_hi - d_lo) * 100.0) if d_hi > d_lo else 50.0
        live = f"Plafond 20j : **{d_hi:.2f}** | Plancher 20j : **{d_lo:.2f}** | Position dans le canal : **{pos:.1f}%**."
        if pos >= 90.0:
            badge, col = f"BREAKOUT HAUT ({pos:.0f}%)", "#00ff88"
            trading = "Le titre teste son plus haut mensuel : une clôture au-dessus avec volume valide un breakout haussier."
        elif pos <= 15.0:
            badge, col = f"TEST PLANCHER ({pos:.0f}%)", "#ff4b4b"
            trading = "Proche du plus bas 20j : zone critique. Un rebond offre un stop serré, mais une cassure accélère la baisse."
        else:
            badge, col = f"MILIEU DE CANAL ({pos:.0f}%)", "#38bdf8"
            trading = "Prix à l'intérieur du range des 20 derniers jours : pas de cassure active pour le moment."
        return f"📏 Canal Donchian 20j — {sym}", badge, col, meaning, live, trading

    if indicator_key == "RSI (14)":
        meaning = "Relative Strength Index (14j) : mesure la **vitesse et l'amplitude des hausses vs baisses** sur une échelle 0–100. Repère les excès acheteurs (>75) et vendeurs (<30)."
        if rsi is None:
            return f"⚡ RSI (14) — {sym}", "INDISPONIBLE", "#94a3b8", meaning, "Données insuffisantes.", "Attendre 14 séances."
        live = f"RSI actuel : **{rsi:.1f}** (zone neutre : 30–70, bouclier surachat du robot : **75**)."
        if rsi > 75:
            return f"⚡ RSI (14) — {sym}", f"SURACHAT ({rsi:.1f})", "#ff4b4b", meaning, live, "Excès haussier marqué : le **Bouclier RSI (>75)** bloque les achats du robot pour éviter d'acheter juste avant une correction."
        if rsi < 30:
            return f"⚡ RSI (14) — {sym}", f"SURVENTE ({rsi:.1f})", "#00ff88", meaning, live, "Vendeurs potentiellement épuisés : zone de **rebond technique** si le cours stabilise et si la tendance de fond reste saine."
        if rsi >= 50:
            return f"⚡ RSI (14) — {sym}", f"MOMENTUM HAUSSIER ({rsi:.1f})", "#00ff88", meaning, live, "Zone idéale en tendance haussière : les acheteurs gardent la main sans surchauffe dangereuse."
        return f"⚡ RSI (14) — {sym}", f"MOMENTUM FAIBLE ({rsi:.1f})", "#f59e0b", meaning, live, "Sous 50, la pression vendeuse domine encore : attendre le franchissement de 50 pour confirmer un retournement."

    if indicator_key == "MACD & Histogramme":
        meaning = "Convergence/Divergence des moyennes exponentielles 12 et 26 (normalisée par le prix). L'**histogramme** (barres) mesure l'accélération de la tendance : vert = accélération haussière, rouge = décélération."
        if macd is None or sig_l is None or macd_h is None:
            return f"🌊 MACD — {sym}", "INDISPONIBLE", "#94a3b8", meaning, "Données insuffisantes.", "Attendre 26 séances."
        live = f"MACD : **{macd*100:+.2f}%** | Signal : **{sig_l*100:+.2f}%** | Histogramme : **{macd_h*100:+.3f}%**."
        if macd_h > 0 and macd > 0:
            return f"🌊 MACD — {sym}", "IMPULSION HAUSSIÈRE", "#00ff88", meaning, live, "MACD au-dessus de son signal et au-dessus de 0 : tendance haussière confirmée et accélérée."
        if macd_h > 0:
            return f"🌊 MACD — {sym}", "REPRISE EN COURS", "#00d2ff", meaning, live, "Croisement haussier (histogramme vert) encore sous 0 : début possible de retournement à la hausse."
        if macd_h < 0 and macd < 0:
            return f"🌊 MACD — {sym}", "IMPULSION BAISSIÈRE", "#ff4b4b", meaning, live, "MACD sous son signal et sous 0 : pression vendeuse active, éviter d'entrer à contre-tendance."
        return f"🌊 MACD — {sym}", "ESSOUFFLEMENT", "#f59e0b", meaning, live, "Histogramme rouge (MACD repasse sous son signal) : perte de vitesse haussière, surveiller les prises de profit."

    if indicator_key == "ADX & DI Diff":
        meaning = "**ADX (14)** mesure uniquement la **force de la tendance** (indépendamment du sens : <20 = range, >25 = tendance forte). **DI Diff (+DI − -DI)** indique qui domine : vert = acheteurs, rouge = vendeurs."
        if adx is None:
            return f"🧭 ADX & DI Diff — {sym}", "INDISPONIBLE", "#94a3b8", meaning, "Données insuffisantes.", "Attendre 14 séances."
        di_txt = f"{di_diff:+.1f}" if di_diff is not None else "N/A"
        live = f"ADX (14) : **{adx:.1f}** (seuil tendance : **25**) | DI Diff (+DI / -DI) : **{di_txt}**."
        if adx >= 25 and (di_diff or 0) > 0:
            return f"🧭 ADX & DI Diff — {sym}", f"TENDANCE HAUSSIÈRE FORTE ({adx:.1f})", "#00ff88", meaning, live, "Configuration de suivi de tendance idéale : forte impulsion directionnelle contrôlée par les acheteurs."
        if adx >= 25 and (di_diff or 0) < 0:
            return f"🧭 ADX & DI Diff — {sym}", f"TENDANCE BAISSIÈRE FORTE ({adx:.1f})", "#ff4b4b", meaning, live, "Forte tendance dirigée par les vendeurs : ne pas tenter d'attraper le couteau qui tombe."
        return f"🧭 ADX & DI Diff — {sym}", f"MARCHÉ EN RANGE ({adx:.1f})", "#f59e0b", meaning, live, "ADX sous 25 : tendance faible ou latérale. Les stratégies de suivi de tendance risquent des faux signaux ; privilégier les bornes de range."

    if indicator_key == "Volume & Ratio":
        meaning = "Nombre de titres échangés par séance. Le **Volume Ratio** compare le volume du jour à sa moyenne des 20 derniers jours : les mouvements validés par un pic (>1.5×) reflètent l'activité des **institutionnels**."
        if vol_ratio is None:
            return f"📦 Volume — {sym}", "INDISPONIBLE", "#94a3b8", meaning, "Données de volume absentes.", "N/A"
        live = f"Volume Ratio actuel : **{vol_ratio:.2f}×** la moyenne 20 jours."
        if vol_ratio >= 1.5:
            return f"📦 Volume — {sym}", f"AFFLUX INSTITUTIONNEL ({vol_ratio:.2f}×)", "#00ff88", meaning, live, "Activité nettement supérieure à la normale : un mouvement de prix aujourd'hui est **fortement validé** (cassure fiable ou capitulation)."
        if vol_ratio < 0.7:
            return f"📦 Volume — {sym}", f"FAIBLE PARTICIPATION ({vol_ratio:.2f}×)", "#f59e0b", meaning, live, "Peu de conviction derrière le mouvement du jour : méfiance vis-à-vis des cassures sans volume."
        return f"📦 Volume — {sym}", f"VOLUME NORMAL ({vol_ratio:.2f}×)", "#38bdf8", meaning, live, "Échanges dans la norme des 20 dernières séances, sans anomalie particulière."

    if indicator_key == "CMF (20)":
        meaning = "Chaikin Money Flow (20j) : mesure entre **−1 et +1** si l'action clôture plutôt près de ses plus hauts avec du volume (**accumulation** > 0) ou près de ses plus bas (**distribution** < 0)."
        if cmf is None:
            return f"💰 CMF (20) — {sym}", "INDISPONIBLE", "#94a3b8", meaning, "Données insuffisantes.", "N/A"
        live = f"CMF (20) actuel : **{cmf:+.2f}**."
        if cmf > 0.05:
            return f"💰 CMF (20) — {sym}", f"ACCUMULATION ({cmf:+.2f})", "#00ff88", meaning, live, "Flux de capitaux acheteurs net sur 20 jours : soutient la poursuite d'une hausse."
        if cmf < -0.05:
            return f"💰 CMF (20) — {sym}", f"DISTRIBUTION ({cmf:+.2f})", "#ff4b4b", meaning, live, "Sorties nettes de capitaux : même si le prix tient, les gros porteurs allègent leurs positions."
        return f"💰 CMF (20) — {sym}", f"FLUX NEUTRES ({cmf:+.2f})", "#94a3b8", meaning, live, "Équilibre entre pression acheteuse et vendeuse sur les 20 dernières séances."

    if indicator_key == "NATR (%) / Volatilité":
        meaning = "Normalized Average True Range (ATR / Prix en %) : mesure l'**amplitude moyenne quotidienne** d'une action. Sert à calibrer la distance des Stop-Loss et la taille des positions."
        if natr is None:
            return f"🌪️ NATR (%) — {sym}", "INDISPONIBLE", "#94a3b8", meaning, "Données insuffisantes.", "N/A"
        natr_pct = natr * 100.0
        live = f"NATR actuel : **{natr_pct:.2f}%** par jour (Stop ATR 1.5× ≈ **{natr_pct*1.5:.1f}%**, TP ATR 3× ≈ **{natr_pct*3.0:.1f}%**)."
        if natr_pct >= 4.0:
            return f"🌪️ NATR (%) — {sym}", f"TRÈS VOLATILE ({natr_pct:.2f}%)", "#ff4b4b", meaning, live, "Forts mouvements quotidiens : un stop fixe trop serré (ex: 3%) risque d'être touché par du bruit normal."
        if natr_pct <= 1.5:
            return f"🌪️ NATR (%) — {sym}", f"VALEUR CALME ({natr_pct:.2f}%)", "#00ff88", meaning, live, "Faible volatilité quotidienne : idéale pour des stops serrés et un sizing stable."
        return f"🌪️ NATR (%) — {sym}", f"VOLATILITÉ MODÉRÉE ({natr_pct:.2f}%)", "#38bdf8", meaning, live, "Volatilité standard bien adaptée au couple SL 4% / TP 6% de l'Autopilot."

    if indicator_key == "Bollinger %B & Width":
        meaning = "**BB %B** situe le prix entre la bande basse (0%) et haute (100%). **BB Width** mesure l'écartement entre les deux bandes : sous 6%, il signale un **Squeeze** (calme avant tempête)."
        if bb_pct is None or bb_w is None:
            return f"📐 Bollinger %B & Width — {sym}", "INDISPONIBLE", "#94a3b8", meaning, "Données insuffisantes.", "N/A"
        p100, w100 = bb_pct * 100.0, bb_w * 100.0
        live = f"BB %B : **{p100:.1f}%** | BB Width : **{w100:.2f}%**."
        if w100 < 6.0:
            return f"📐 Bollinger %B & Width — {sym}", f"SQUEEZE ACTIF ({w100:.1f}%)", "#00d2ff", meaning, live, "Volatilité comprimée au minimum : attendre le départ du breakout pour suivre la direction."
        return f"📐 Bollinger %B & Width — {sym}", f"%B {p100:.0f}% · Width {w100:.1f}%", "#38bdf8", meaning, live, "Si %B reste > 50% avec Width qui s'élargit, la tendance haussière gagne en expansion."

    if indicator_key == "Stochastique %K":
        meaning = "Oscillateur rapide (14j) situant le cours de clôture entre le plus bas et le plus haut récents (0–100). Plus nerveux que le RSI pour le **timing d'entrée court terme**."
        if stoch is None:
            return f"🎯 Stochastique %K — {sym}", "INDISPONIBLE", "#94a3b8", meaning, "Données insuffisantes.", "N/A"
        live = f"Stochastique %K actuel : **{stoch:.1f}** (survente < 20, surachat > 80)."
        if stoch > 80:
            return f"🎯 Stochastique %K — {sym}", f"SURACHAT ({stoch:.1f})", "#ff4b4b", meaning, live, "Cours près du sommet de son range 14j : possible pause à court terme (attention : en tendance forte, il peut rester >80 longtemps)."
        if stoch < 20:
            return f"🎯 Stochastique %K — {sym}", f"SURVENTE ({stoch:.1f})", "#00ff88", meaning, live, "Cours près du bas de son range 14j : guetter un croisement haussier pour un point d'entrée précoce."
        return f"🎯 Stochastique %K — {sym}", f"ZONE NEUTRE ({stoch:.1f})", "#38bdf8", meaning, live, "Position intermédiaire sans excès immédiat."

    if indicator_key == "Kaufman ER (10)":
        meaning = "Efficiency Ratio de Kaufman (10j, entre **0 et 1**) : mesure la **propreté du mouvement**. Proche de 1 = tendance nette sans bruit ; proche de 0 = marché erratique en dents de scie."
        if er10 is None:
            return f"📐 Kaufman ER (10) — {sym}", "INDISPONIBLE", "#94a3b8", meaning, "Données insuffisantes.", "N/A"
        live = f"Kaufman ER (10) actuel : **{er10:.2f}**."
        if er10 >= 0.50:
            return f"📐 Kaufman ER (10) — {sym}", f"TENDANCE PROPRE ({er10:.2f})", "#00ff88", meaning, live, "Mouvement directionnel efficace et peu bruité : les signaux techniques et le Trailing Stop fonctionnent bien."
        if er10 <= 0.25:
            return f"📐 Kaufman ER (10) — {sym}", f"MARCHÉ BRUITÉ ({er10:.2f})", "#f59e0b", meaning, live, "Beaucoup de zigzags pour peu de progression : risque élevé de faux signaux (whipsaw)."
        return f"📐 Kaufman ER (10) — {sym}", f"EFFICACITÉ MOYENNE ({er10:.2f})", "#38bdf8", meaning, live, "Alternance normale d'impulsions et de petites consolidations."

    return f"📊 {indicator_key} — {sym}", "ANALYSE", "#38bdf8", "Indicateur technique de l'action sélectionnée.", "Voir les valeurs affichées sur le graphique.", "Croiser cet indicateur avec la tendance (SMA 200) et la probabilité IA."


def _build_expert_multi_commentary(sel_df, indicator_key):
    """Construit le commentaire financier expert pour un indicateur comparé entre plusieurs actions."""
    catalog = {
        "Écart SMA20 (%)": ("Écart du cours par rapport à la **SMA 20** (%).", "Positif = momentum court terme haussier ; > +8% = titre déjà étiré."),
        "Écart SMA50 (%)": ("Écart du cours par rapport à la **SMA 50** (%).", "Mesure la tendance trimestrielle institutionnelle."),
        "Écart SMA200 (%)": ("Écart du cours par rapport à la **SMA 200** (%).", "Positif = marché haussier primaire ; négatif = sous tendance long terme."),
        "RSI (14)": ("Oscillateur de momentum **RSI 14 jours** (0–100).", "Idéal entre 45 et 70 ; > 75 = **Bouclier surachat** (robot bloque l'achat) ; < 30 = survente."),
        "MACD Hist": ("Accélération du momentum **MACD − Signal** (×100).", "Positif = accélération haussière ; négatif = décélération ou baisse."),
        "Bollinger %B": ("Position du prix dans les **Bandes de Bollinger** (0% = bas, 100% = haut).", "> 80% = proche de la borne haute ; < 20% = proche du support bas."),
        "BB Width (%)": ("Largeur relative des **Bandes de Bollinger** (%).", "< 6% = **Bollinger Squeeze** (compression avant forte accélération)."),
        "ADX (14)": ("Force de la tendance (**ADX 14**, sans notion de sens).", "> 25 = tendance forte exploitable ; < 20 = marché latéral (range)."),
        "DI Diff (+DI/-DI)": ("Écart directionnel **+DI − -DI**.", "Positif = domination des acheteurs ; négatif = domination des vendeurs."),
        "Kaufman ER": ("**Efficiency Ratio** (0 à 1) : propreté de la tendance sur 10j.", "> 0.50 = mouvement propre ; < 0.25 = bruit/whipsaw."),
        "NATR (%)": ("Volatilité quotidienne normalisée (**ATR / Cours** en %).", "Élevée (>4%) = gros décalages et risque de stop ; basse = titre calme."),
        "Volume Ratio": ("Volume du jour / **moyenne 20 jours**.", "> 1.5× = afflux institutionnel fort validant le mouvement du prix."),
        "CMF (20)": ("**Chaikin Money Flow** (20j, −1 à +1) : flux acheteurs vs vendeurs.", "> 0 = accumulation institutionnelle ; < 0 = distribution."),
        "Donchian 20j (%)": ("Position du cours entre le plus bas (0%) et plus haut (100%) sur **20 jours**.", "> 90% = proximité breakout haussier ; < 15% = test de plancher."),
        "Dist. 52s (%)": ("Distance en % par rapport au **plus haut annuel (52 semaines)**.", "Proche de 0% = leader près de ses sommets ; < -25% = titre décoté ou en baisse."),
        "RS vs SPY 20j (%)": ("**Force Relative** sur 20j face au S&P 500 (SPY).", "Positif = l'action surperforme le marché ; négatif = sous-performance."),
        "Prob. Achat (%)": ("Probabilité de hausse calculée par l'ensemble **XGBoost + LightGBM**.", "Le robot exige par défaut **≥ 52%** pour acheter et vend sous **45%**."),
        "Sharpe WFA": ("Ratio rendement/risque hors-échantillon en **Walk-Forward Analysis**.", "Le filtre Qualité WFA par défaut exige **Sharpe ≥ 0.20**."),
        "PF WFA": ("**Profit Factor** hors-échantillon (Gains bruts / Pertes brutes en WFA).", "Au-dessus de **1.05**, le modèle a été historiquement rentable après frais."),
    }
    meaning, trading = catalog.get(
        indicator_key,
        ("Indicateur technique quantitatif de l'univers analysé.", "Comparer les leaders et valeurs extrêmes avant sélection."),
    )
    if sel_df is None or sel_df.empty or indicator_key not in sel_df.columns:
        return f"📊 {indicator_key}", "AUCUNE DONNÉE", "#94a3b8", meaning, "Aucune valeur disponible pour cet indicateur.", trading

    tmp = sel_df[["Symbole", indicator_key]].copy()
    tmp[indicator_key] = pd.to_numeric(tmp[indicator_key], errors="coerce")
    tmp = tmp.dropna(subset=[indicator_key])
    if tmp.empty:
        return f"📊 {indicator_key}", "VALEURS MANQUANTES", "#94a3b8", meaning, "Toutes les valeurs sont vides sur cette sélection.", trading

    top_row = tmp.sort_values(indicator_key, ascending=False).iloc[0]
    bot_row = tmp.sort_values(indicator_key, ascending=True).iloc[0]
    avg_val = float(tmp[indicator_key].mean())
    live_lines = [
        f"Moyenne sélection (**{len(tmp)}** actions) : **{avg_val:.2f}**",
        f"Plus élevé : **{top_row['Symbole']}** (**{top_row[indicator_key]:.2f}**)",
        f"Plus bas : **{bot_row['Symbole']}** (**{bot_row[indicator_key]:.2f}**)",
    ]

    if indicator_key == "RSI (14)":
        n_ob = int((tmp[indicator_key] > 75).sum())
        n_os = int((tmp[indicator_key] < 30).sum())
        live_lines.append(f"Surachat (>75) : **{n_ob}** | Survente (<30) : **{n_os}**")
        badge = f"Moy {avg_val:.1f} · {n_ob} surachat(s)"
        col = "#ff4b4b" if n_ob > 0 else ("#00ff88" if avg_val >= 45 else "#f59e0b")
    elif indicator_key == "Prob. Achat (%)":
        n_ok = int((tmp[indicator_key] >= 52.0).sum())
        live_lines.append(f"Éligibles achat (≥ 52%) : **{n_ok}/{len(tmp)}**")
        badge = f"{n_ok}/{len(tmp)} ≥ 52%"
        col = "#00ff88" if n_ok > 0 else "#f59e0b"
    elif indicator_key == "PF WFA":
        n_ok = int((tmp[indicator_key] >= 1.05).sum())
        live_lines.append(f"Qualité WFA OK (≥ 1.05) : **{n_ok}/{len(tmp)}**")
        badge = f"{n_ok}/{len(tmp)} PF ≥ 1.05"
        col = "#00ff88" if n_ok > 0 else "#ff4b4b"
    elif indicator_key == "Sharpe WFA":
        n_ok = int((tmp[indicator_key] >= 0.20).sum())
        live_lines.append(f"Qualité WFA OK (≥ 0.20) : **{n_ok}/{len(tmp)}**")
        badge = f"{n_ok}/{len(tmp)} Sharpe ≥ 0.20"
        col = "#00ff88" if n_ok > 0 else "#ff4b4b"
    elif indicator_key in ("Écart SMA200 (%)", "Écart SMA50 (%)", "Écart SMA20 (%)", "MACD Hist", "DI Diff (+DI/-DI)", "CMF (20)", "RS vs SPY 20j (%)"):
        n_pos = int((tmp[indicator_key] > 0).sum())
        live_lines.append(f"En territoire positif (> 0) : **{n_pos}/{len(tmp)}**")
        badge = f"{n_pos}/{len(tmp)} positif(s)"
        col = "#00ff88" if n_pos >= len(tmp) / 2 else "#f59e0b"
    elif indicator_key == "ADX (14)":
        n_tr = int((tmp[indicator_key] >= 25.0).sum())
        live_lines.append(f"En tendance forte (≥ 25) : **{n_tr}/{len(tmp)}**")
        badge = f"{n_tr}/{len(tmp)} en tendance"
        col = "#00ff88" if n_tr > 0 else "#94a3b8"
    else:
        badge = f"Moy {avg_val:.2f}"
        col = "#38bdf8"

    live_md = "\n".join(f"- {ln}" for ln in live_lines)
    return f"📊 {indicator_key} — Comparatif", badge, col, meaning, live_md, trading


def _render_technical_inspector_body(universe_symbols=None, period="5y", interval="1d", labeling_mode="triple_barrier"):
    """Contenu de la fenêtre modale d'inspection technique multi-actions (RSI, SMA, Bollinger...)."""
    top_c1, top_c2, top_c3 = st.columns([3, 1.5, 1.3])
    with top_c1:
        st.caption(
            "Vue synthétique des indicateurs techniques calculés lors de l'apprentissage WFA "
            "(Tendance SMA, Momentum RSI/MACD, Volatilité Bollinger/NATR, Flux CMF/Volume & Score IA)."
        )
    with top_c2:
        if universe_symbols and st.button("🔄 Rafraîchir depuis Yahoo", use_container_width=True, key="tech_insp_refresh"):
            refreshed = []
            prog = st.progress(0.0, text="Actualisation des indicateurs techniques...")
            macro_df = get_macro_data(period, interval)
            for idx_s, sym in enumerate(universe_symbols):
                prog.progress((idx_s + 1) / max(len(universe_symbols), 1), text=f"Calcul indicateurs : {sym}...")
                try:
                    df_raw = yf.download(sym, period=period, interval=interval, progress=False)
                    if df_raw is None or df_raw.empty or len(df_raw) < 30:
                        continue
                    if isinstance(df_raw.columns, pd.MultiIndex):
                        df_raw.columns = df_raw.columns.droplevel(1)
                    df_raw = df_raw.loc[:, ~df_raw.columns.duplicated()].copy()
                    df_ind = add_features(df_raw, labeling_mode=labeling_mode)
                    if macro_df is not None:
                        df_ind = join_macro_data(df_ind, macro_df)
                    tr = st.session_state.get(f"auto_trader_model_{sym}")
                    pb = None
                    if tr is not None and getattr(tr, "is_trained", False):
                        pb = tr.predict(df_ind.iloc[-1:], tr.get_feature_list(df_ind))
                    snap = _extract_technical_snapshot(sym, df_ind, trader=tr, prob_buy=pb)
                    if snap:
                        refreshed.append(snap)
                except Exception:
                    continue
            prog.empty()
            if refreshed:
                st.session_state["auto_training_indicators"] = refreshed
                st.rerun()
    with top_c3:
        if st.button("⬅️ Retour au Trading", type="primary", use_container_width=True, key="tech_insp_back_top"):
            st.session_state["tech_inspector_open"] = False
            st.rerun()

    rows = st.session_state.get("auto_training_indicators", [])
    if not rows:
        st.info("Aucun indicateur en mémoire. Lancez l'apprentissage WFA ou cliquez sur **🔄 Rafraîchir depuis Yahoo** ci-dessus.")
        return

    df_all = pd.DataFrame(rows)

    # KPIs globaux de l'univers analysé
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Actions analysées", len(df_all))
    n_bull = int((df_all["Écart SMA200 (%)"].fillna(-1) >= 0).sum()) if "Écart SMA200 (%)" in df_all else 0
    n_ob = int((df_all["RSI (14)"].fillna(50) > 75).sum()) if "RSI (14)" in df_all else 0
    n_os = int((df_all["RSI (14)"].fillna(50) < 30).sum()) if "RSI (14)" in df_all else 0
    n_sq = int((df_all["BB Width (%)"].fillna(99) < 6.0).sum()) if "BB Width (%)" in df_all else 0
    m2.metric("Haussières (> SMA200)", f"{n_bull} / {len(df_all)}")
    m3.metric("Surachat (RSI > 75)", n_ob)
    m4.metric("Survente (RSI < 30)", n_os)
    m5.metric("Bollinger Squeeze (<6%)", n_sq)

    # Filtres rapides d'expert
    f1, f2, f3, f4 = st.columns([2, 1.3, 1.3, 1.4])
    search_sym = f1.text_input("🔎 Filtrer par symbole ou nom", value="", key="tech_insp_search")
    only_bull = f2.checkbox("Haussier (> SMA200)", value=False, key="tech_insp_only_bull")
    only_safe_rsi = f3.checkbox("RSI ≤ 75 (hors surachat)", value=False, key="tech_insp_safe_rsi")
    only_good_wfa = f4.checkbox("Qualité WFA (PF ≥ 1.0)", value=False, key="tech_insp_good_wfa")

    df_view = df_all.copy()
    if search_sym.strip():
        q = search_sym.strip().lower()
        df_view = df_view[
            df_view["Symbole"].astype(str).str.lower().str.contains(q, na=False)
            | df_view["Nom"].astype(str).str.lower().str.contains(q, na=False)
        ]
    if only_bull and "Écart SMA200 (%)" in df_view:
        df_view = df_view[df_view["Écart SMA200 (%)"].fillna(-999) >= 0]
    if only_safe_rsi and "RSI (14)" in df_view:
        df_view = df_view[df_view["RSI (14)"].fillna(50) <= 75]
    if only_good_wfa and "PF WFA" in df_view:
        df_view = df_view[df_view["PF WFA"].fillna(0) >= 1.0]

    tab_tbl, tab_expert, tab_chart = st.tabs([
        "📋 Tableau Complet des Indicateurs",
        "📈 Graphiques Expert (Sélection d'Indicateurs)",
        "📊 Carte RSI vs Probabilité IA & Bollinger",
    ])

    with tab_tbl:
        if not df_view.empty:
            def _style_rsi(val):
                try:
                    v = float(val)
                    if v > 75:
                        return "color: #ff4b4b; font-weight: 700;"
                    if v < 30:
                        return "color: #00ff88; font-weight: 700;"
                except Exception:
                    pass
                return ""

            def _style_sign(val):
                try:
                    v = float(val)
                    if v > 0:
                        return "color: #00ff88;"
                    if v < 0:
                        return "color: #ff4b4b;"
                except Exception:
                    pass
                return ""

            styler = df_view.style
            if hasattr(styler, "map"):
                styler = styler.map(_style_rsi, subset=["RSI (14)"])
                styler = styler.map(_style_sign, subset=["Écart SMA200 (%)", "RS vs SPY 20j (%)", "Sharpe WFA"])
            st.dataframe(styler, use_container_width=True, hide_index=True, height=420)
            st.download_button(
                "📥 Exporter tous les Indicateurs Techniques (CSV)",
                data=df_view.to_csv(index=False).encode("utf-8"),
                file_name="indicateurs_techniques_wfa.csv",
                mime="text/csv",
                key="tech_insp_dl_csv",
            )
        else:
            st.warning("Aucune action ne correspond aux filtres sélectionnés.")

    with tab_expert:
        if df_view.empty:
            st.warning("Aucune action ne correspond aux filtres sélectionnés.")
        else:
            exp_mode = st.radio(
                "Mode de visualisation Expert",
                [
                    "📊 Comparaison Multi-Actions (Tableau)",
                    "🕯️ Historique Détaillé d'une Action (Courbes & Oscillateurs)",
                ],
                horizontal=True,
                key="tech_insp_exp_mode",
            )

            if exp_mode == "📊 Comparaison Multi-Actions (Tableau)":
                excluded_cols = {"Symbole", "Nom", "Tendance SMA200", "Zone RSI", "Cours ($)"}
                avail_inds = [
                    col for col in df_view.columns
                    if col not in excluded_cols
                    and pd.api.types.is_numeric_dtype(df_view[col])
                    and df_view[col].notna().any()
                ]
                avail_syms = df_view["Symbole"].astype(str).tolist()
                default_syms = avail_syms[:15]
                default_inds = [
                    c for c in ["RSI (14)", "Écart SMA200 (%)", "ADX (14)", "Prob. Achat (%)"]
                    if c in avail_inds
                ][:4]
                if not default_inds and avail_inds:
                    default_inds = avail_inds[:3]

                ec1, ec2 = st.columns(2)
                sel_syms = ec1.multiselect(
                    "Actions à comparer",
                    options=avail_syms,
                    default=default_syms,
                    key="tech_insp_exp_syms",
                )
                sel_inds = ec2.multiselect(
                    "Indicateurs à tracer",
                    options=avail_inds,
                    default=default_inds,
                    key="tech_insp_exp_inds",
                )
                chart_type = st.radio(
                    "Type de graphique Expert",
                    [
                        "Barres par indicateur",
                        "Radar Normalisé (0–100)",
                        "Nuage 2D Personnalisé (X / Y / Couleur)",
                    ],
                    horizontal=True,
                    key="tech_insp_exp_chart_type",
                )

                sel_df = df_view[df_view["Symbole"].astype(str).isin(sel_syms)].copy()
                if sel_df.empty:
                    st.info("Sélectionnez au moins une action pour afficher les graphiques.")
                elif chart_type == "Barres par indicateur":
                    if not sel_inds:
                        st.info("Sélectionnez au moins un indicateur à tracer.")
                    else:
                        n_inds = len(sel_inds)
                        v_space = min(0.08, 0.4 / max(n_inds - 1, 1)) if n_inds > 1 else 0.05
                        fig_bars = make_subplots(
                            rows=n_inds,
                            cols=1,
                            shared_xaxes=True,
                            vertical_spacing=v_space,
                            subplot_titles=sel_inds,
                        )
                        ref_thresholds = {
                            "RSI (14)": [(30.0, "#00ff88", "Survente 30"), (75.0, "#ff4b4b", "Surachat 75")],
                            "Écart SMA200 (%)": [(0.0, "#94a3b8", "0%")],
                            "Écart SMA50 (%)": [(0.0, "#94a3b8", "0%")],
                            "Écart SMA20 (%)": [(0.0, "#94a3b8", "0%")],
                            "MACD Hist": [(0.0, "#94a3b8", "0")],
                            "DI Diff (+DI/-DI)": [(0.0, "#94a3b8", "0")],
                            "CMF (20)": [(0.0, "#94a3b8", "0")],
                            "RS vs SPY 20j (%)": [(0.0, "#94a3b8", "0%")],
                            "Sharpe WFA": [(0.0, "#94a3b8", "0")],
                            "ADX (14)": [(25.0, "#f59e0b", "Tendance 25")],
                            "Prob. Achat (%)": [(52.0, "#00d2ff", "Seuil 52%")],
                            "PF WFA": [(1.0, "#f59e0b", "PF 1.0")],
                            "Volume Ratio": [(1.0, "#94a3b8", "1.0x")],
                            "BB Width (%)": [(6.0, "#00d2ff", "Squeeze 6%")],
                        }
                        x_syms = sel_df["Symbole"].astype(str).tolist()
                        for r_idx, ind_col in enumerate(sel_inds, start=1):
                            vals = pd.to_numeric(sel_df[ind_col], errors="coerce")
                            if ind_col == "RSI (14)":
                                bar_colors = [
                                    "#ff4b4b" if (pd.notna(v) and v > 75) else ("#00ff88" if (pd.notna(v) and v < 30) else "#00d2ff")
                                    for v in vals
                                ]
                            elif ind_col in ("Prob. Achat (%)", "PF WFA", "ADX (14)", "Volume Ratio"):
                                thr_c = 52.0 if ind_col == "Prob. Achat (%)" else (1.0 if ind_col in ("PF WFA", "Volume Ratio") else 25.0)
                                bar_colors = ["#00ff88" if (pd.notna(v) and v >= thr_c) else "#64748b" for v in vals]
                            else:
                                bar_colors = [
                                    "#00ff88" if (pd.notna(v) and v > 0) else ("#ff4b4b" if (pd.notna(v) and v < 0) else "#00d2ff")
                                    for v in vals
                                ]
                            fig_bars.add_trace(
                                go.Bar(
                                    name=ind_col,
                                    x=x_syms,
                                    y=vals,
                                    marker_color=bar_colors,
                                    text=[f"{v:.2f}" if pd.notna(v) else "N/A" for v in vals],
                                    textposition="outside",
                                    showlegend=False,
                                ),
                                row=r_idx,
                                col=1,
                            )
                            for thr_val, thr_col, thr_lbl in ref_thresholds.get(ind_col, []):
                                fig_bars.add_hline(
                                    y=thr_val,
                                    line_dash="dash",
                                    line_color=thr_col,
                                    annotation_text=thr_lbl,
                                    row=r_idx,
                                    col=1,
                                )
                        fig_bars.update_layout(
                            title="Comparaison Multi-Actions par Indicateur Sélectionné",
                            template="plotly_dark",
                            height=max(340, 230 * n_inds),
                            margin=dict(t=55, b=40),
                        )
                        st.plotly_chart(fig_bars, use_container_width=True)

                elif chart_type == "Radar Normalisé (0–100)":
                    if len(sel_inds) < 3:
                        st.warning("Sélectionnez au moins **3 indicateurs** pour tracer le Radar Normalisé (0–100).")
                    else:
                        if len(sel_df) > 10:
                            st.info("Affichage limité aux 10 premières actions sélectionnées pour garder le radar lisible.")
                            radar_df = sel_df.head(10).copy()
                        else:
                            radar_df = sel_df.copy()
                        norm_df = pd.DataFrame(index=radar_df.index)
                        for col in sel_inds:
                            s = pd.to_numeric(radar_df[col], errors="coerce")
                            vmin, vmax = s.min(), s.max()
                            if pd.isna(vmin) or pd.isna(vmax):
                                norm_df[col] = 0.0
                            elif vmax == vmin:
                                norm_df[col] = 50.0
                            else:
                                norm_df[col] = ((s - vmin) / (vmax - vmin) * 100.0).fillna(0.0)

                        fig_rad = go.Figure()
                        theta_cols = sel_inds + [sel_inds[0]]
                        for idx_row, row_r in radar_df.iterrows():
                            r_vals = [float(norm_df.loc[idx_row, c]) for c in sel_inds]
                            r_vals.append(r_vals[0])
                            fig_rad.add_trace(go.Scatterpolar(
                                r=r_vals,
                                theta=theta_cols,
                                fill="toself",
                                name=str(row_r["Symbole"]),
                            ))
                        fig_rad.update_layout(
                            title="Profil Technique Multi-Actions (Normalisé 0–100)",
                            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                            template="plotly_dark",
                            height=480,
                        )
                        st.plotly_chart(fig_rad, use_container_width=True)

                else:
                    if len(avail_inds) < 2:
                        st.info("Pas assez d'indicateurs numériques disponibles pour le nuage 2D.")
                    else:
                        sc1, sc2, sc3 = st.columns(3)
                        idx_x = avail_inds.index("RSI (14)") if "RSI (14)" in avail_inds else 0
                        idx_y = avail_inds.index("Prob. Achat (%)") if "Prob. Achat (%)" in avail_inds else min(1, len(avail_inds) - 1)
                        idx_c = avail_inds.index("ADX (14)") if "ADX (14)" in avail_inds else min(2, len(avail_inds) - 1)
                        x_col = sc1.selectbox("Axe X", avail_inds, index=idx_x, key="tech_insp_exp_x")
                        y_col = sc2.selectbox("Axe Y", avail_inds, index=idx_y, key="tech_insp_exp_y")
                        c_col = sc3.selectbox("Couleur", avail_inds, index=idx_c, key="tech_insp_exp_c")

                        sc_df = sel_df.dropna(subset=[x_col, y_col]).copy()
                        if sc_df.empty:
                            st.info("Données insuffisantes pour tracer ce nuage 2D.")
                        else:
                            fig_2d = go.Figure()
                            fig_2d.add_trace(go.Scatter(
                                x=pd.to_numeric(sc_df[x_col], errors="coerce"),
                                y=pd.to_numeric(sc_df[y_col], errors="coerce"),
                                mode="markers+text",
                                text=sc_df["Symbole"].astype(str),
                                textposition="top center",
                                marker=dict(
                                    size=13,
                                    color=pd.to_numeric(sc_df[c_col], errors="coerce").fillna(0.0),
                                    colorscale="RdYlGn",
                                    showscale=True,
                                    colorbar=dict(title=c_col),
                                    line=dict(color="white", width=1),
                                ),
                                hovertemplate=(
                                    "<b>%{text}</b><br>"
                                    f"{x_col}: %{{x:.2f}}<br>"
                                    f"{y_col}: %{{y:.2f}}<br>"
                                    f"{c_col}: %{{marker.color:.2f}}<extra></extra>"
                                ),
                            ))
                            fig_2d.update_layout(
                                title=f"Nuage Expert : {x_col} vs {y_col} (couleur : {c_col})",
                                xaxis_title=x_col,
                                yaxis_title=y_col,
                                template="plotly_dark",
                                height=450,
                            )
                            st.plotly_chart(fig_2d, use_container_width=True)

                displayed_m_inds = []
                if not sel_df.empty:
                    if chart_type == "Barres par indicateur" and sel_inds:
                        displayed_m_inds = list(sel_inds)
                    elif chart_type == "Radar Normalisé (0–100)" and len(sel_inds) >= 3:
                        displayed_m_inds = list(sel_inds)
                    elif chart_type == "Nuage 2D Personnalisé (X / Y / Couleur)" and len(avail_inds) >= 2:
                        for c_item in (x_col, y_col, c_col):
                            if c_item not in displayed_m_inds:
                                displayed_m_inds.append(c_item)
                if displayed_m_inds:
                    with st.expander("🎓 Commentaires d'Expert Financier (cliquez sur un indicateur)", expanded=True):
                        chosen_m_ind = _select_expert_chip(
                            "Cliquez sur un indicateur pour afficher son décryptage financier :",
                            displayed_m_inds,
                            key=f"tech_insp_exp_m_chip_{chart_type}",
                        )
                        _render_expert_card(*_build_expert_multi_commentary(sel_df, chosen_m_ind))

            else:
                avail_hist_syms = df_view["Symbole"].astype(str).tolist()
                win_map = {
                    "3 mois (63j)": 63,
                    "6 mois (126j)": 126,
                    "1 an (252j)": 252,
                    "2 ans (504j)": 504,
                    "Tout": None,
                }
                hc1, hc_name, hc2 = st.columns([1.4, 1.8, 1.1])
                sel_hist_sym = hc1.selectbox(
                    "Action à analyser en détail",
                    options=avail_hist_syms,
                    key="tech_insp_exp_hist_sym",
                )
                real_company_name = _resolve_real_company_name(sel_hist_sym, df_view=df_view, allow_yf=True)
                st.session_state["tech_insp_exp_hist_real_name"] = real_company_name
                hc_name.text_input(
                    "Nom réel de l'action",
                    disabled=True,
                    key="tech_insp_exp_hist_real_name",
                )
                sel_win_lbl = hc2.selectbox(
                    "Fenêtre d'affichage",
                    options=list(win_map.keys()),
                    index=1,
                    key="tech_insp_exp_hist_win",
                )
                hc3, hc4 = st.columns(2)
                sel_overlays = hc3.multiselect(
                    "Superpositions sur le prix",
                    options=["SMA 20", "SMA 50", "SMA 200", "EMA 9", "VWAP", "Bandes de Bollinger", "Canal Donchian 20j"],
                    default=["SMA 20", "SMA 50", "SMA 200", "Bandes de Bollinger"],
                    key="tech_insp_exp_overlays",
                )
                sel_oscs = hc4.multiselect(
                    "Panneaux d'oscillateurs",
                    options=[
                        "RSI (14)",
                        "MACD & Histogramme",
                        "ADX & DI Diff",
                        "Volume & Ratio",
                        "CMF (20)",
                        "NATR (%) / Volatilité",
                        "Bollinger %B & Width",
                        "Stochastique %K",
                        "Kaufman ER (10)",
                    ],
                    default=["RSI (14)", "MACD & Histogramme", "ADX & DI Diff"],
                    key="tech_insp_exp_oscs",
                )

                hist_cache = st.session_state.setdefault("tech_insp_hist_cache", {})
                cache_key = (sel_hist_sym, period, interval, labeling_mode)
                if cache_key not in hist_cache:
                    with st.spinner(f"Chargement de l'historique et calcul des indicateurs pour {sel_hist_sym}..."):
                        try:
                            df_raw_h = yf.download(sel_hist_sym, period=period, interval=interval, progress=False)
                            if df_raw_h is not None and not df_raw_h.empty and len(df_raw_h) >= 30:
                                if isinstance(df_raw_h.columns, pd.MultiIndex):
                                    df_raw_h.columns = df_raw_h.columns.droplevel(1)
                                df_raw_h = df_raw_h.loc[:, ~df_raw_h.columns.duplicated()].copy()
                                hist_cache[cache_key] = add_features(df_raw_h, labeling_mode=labeling_mode)
                            else:
                                hist_cache[cache_key] = pd.DataFrame()
                        except Exception:
                            hist_cache[cache_key] = pd.DataFrame()

                df_hist_full = hist_cache.get(cache_key, pd.DataFrame())
                if df_hist_full is None or df_hist_full.empty:
                    st.warning(f"Impossible de récupérer les données historiques pour {sel_hist_sym}.")
                else:
                    win_n = win_map[sel_win_lbl]
                    df_plot = df_hist_full.tail(win_n).copy() if win_n is not None else df_hist_full.copy()
                    n_rows = 1 + len(sel_oscs)
                    row_heights = [1.0] if n_rows == 1 else [0.46] + [round(0.54 / len(sel_oscs), 4)] * len(sel_oscs)
                    v_sp = 0.03 if n_rows == 1 else min(0.045, 0.35 / (n_rows - 1))
                    hist_title_lbl = (
                        f"{sel_hist_sym} — {real_company_name}"
                        if real_company_name and real_company_name.upper() != sel_hist_sym.upper()
                        else sel_hist_sym
                    )
                    sub_titles = [f"{hist_title_lbl} — Cours & Superpositions"] + sel_oscs

                    fig_hist = make_subplots(
                        rows=n_rows,
                        cols=1,
                        shared_xaxes=True,
                        vertical_spacing=v_sp,
                        row_heights=row_heights,
                        subplot_titles=sub_titles,
                    )

                    fig_hist.add_trace(
                        go.Candlestick(
                            x=df_plot.index,
                            open=df_plot["Open"],
                            high=df_plot["High"],
                            low=df_plot["Low"],
                            close=df_plot["Close"],
                            name="Cours",
                        ),
                        row=1,
                        col=1,
                    )

                    overlay_map = {
                        "SMA 20": ("SMA_20", "#38bdf8", "solid"),
                        "SMA 50": ("SMA_50", "#f59e0b", "solid"),
                        "SMA 200": ("SMA_200", "#ef4444", "solid"),
                        "EMA 9": ("EMA_9", "#a855f7", "dot"),
                        "VWAP": ("VWAP", "#ec4899", "dash"),
                    }
                    for ov_lbl in sel_overlays:
                        if ov_lbl in overlay_map:
                            col_n, col_hex, dash_s = overlay_map[ov_lbl]
                            if col_n in df_plot.columns and df_plot[col_n].notna().any():
                                fig_hist.add_trace(
                                    go.Scatter(
                                        x=df_plot.index,
                                        y=df_plot[col_n],
                                        mode="lines",
                                        name=ov_lbl,
                                        line=dict(color=col_hex, width=1.6, dash=dash_s),
                                    ),
                                    row=1,
                                    col=1,
                                )
                        elif ov_lbl == "Bandes de Bollinger" and {"BB_Upper", "BB_Lower"}.issubset(df_plot.columns):
                            fig_hist.add_trace(
                                go.Scatter(
                                    x=df_plot.index,
                                    y=df_plot["BB_Upper"],
                                    mode="lines",
                                    name="BB Haute",
                                    line=dict(color="rgba(148, 163, 184, 0.55)", width=1, dash="dash"),
                                ),
                                row=1,
                                col=1,
                            )
                            fig_hist.add_trace(
                                go.Scatter(
                                    x=df_plot.index,
                                    y=df_plot["BB_Lower"],
                                    mode="lines",
                                    name="BB Basse",
                                    line=dict(color="rgba(148, 163, 184, 0.55)", width=1, dash="dash"),
                                    fill="tonexty",
                                    fillcolor="rgba(148, 163, 184, 0.08)",
                                ),
                                row=1,
                                col=1,
                            )
                        elif ov_lbl == "Canal Donchian 20j" and {"High", "Low"}.issubset(df_plot.columns):
                            d_hi = df_hist_full["High"].rolling(20, min_periods=10).max().reindex(df_plot.index)
                            d_lo = df_hist_full["Low"].rolling(20, min_periods=10).min().reindex(df_plot.index)
                            fig_hist.add_trace(
                                go.Scatter(
                                    x=df_plot.index, y=d_hi, mode="lines", name="Donchian Haut",
                                    line=dict(color="#22c55e", width=1.1, dash="dot"),
                                ),
                                row=1, col=1,
                            )
                            fig_hist.add_trace(
                                go.Scatter(
                                    x=df_plot.index, y=d_lo, mode="lines", name="Donchian Bas",
                                    line=dict(color="#ef4444", width=1.1, dash="dot"),
                                ),
                                row=1, col=1,
                            )

                    for osc_idx, osc_lbl in enumerate(sel_oscs, start=2):
                        if osc_lbl == "RSI (14)" and "RSI" in df_plot.columns:
                            fig_hist.add_trace(
                                go.Scatter(x=df_plot.index, y=df_plot["RSI"], mode="lines", name="RSI (14)", line=dict(color="#38bdf8", width=1.8)),
                                row=osc_idx, col=1,
                            )
                            fig_hist.add_hline(y=75, line_dash="dash", line_color="#ff4b4b", row=osc_idx, col=1)
                            fig_hist.add_hline(y=30, line_dash="dash", line_color="#00ff88", row=osc_idx, col=1)
                        elif osc_lbl == "MACD & Histogramme" and {"MACD", "Signal_Line", "MACD_Hist"}.issubset(df_plot.columns):
                            hist_pct = df_plot["MACD_Hist"] * 100.0
                            fig_hist.add_trace(
                                go.Bar(
                                    x=df_plot.index,
                                    y=hist_pct,
                                    name="MACD Hist (%)",
                                    marker_color=["#00ff88" if (pd.notna(v) and v >= 0) else "#ff4b4b" for v in hist_pct],
                                ),
                                row=osc_idx, col=1,
                            )
                            fig_hist.add_trace(
                                go.Scatter(x=df_plot.index, y=df_plot["MACD"] * 100.0, mode="lines", name="MACD (%)", line=dict(color="#38bdf8", width=1.4)),
                                row=osc_idx, col=1,
                            )
                            fig_hist.add_trace(
                                go.Scatter(x=df_plot.index, y=df_plot["Signal_Line"] * 100.0, mode="lines", name="Signal (%)", line=dict(color="#f59e0b", width=1.4)),
                                row=osc_idx, col=1,
                            )
                            fig_hist.add_hline(y=0, line_dash="dot", line_color="#94a3b8", row=osc_idx, col=1)
                        elif osc_lbl == "ADX & DI Diff" and "ADX" in df_plot.columns:
                            fig_hist.add_trace(
                                go.Scatter(x=df_plot.index, y=df_plot["ADX"], mode="lines", name="ADX (14)", line=dict(color="#f59e0b", width=1.8)),
                                row=osc_idx, col=1,
                            )
                            if "DI_Diff" in df_plot.columns:
                                di_vals = df_plot["DI_Diff"]
                                fig_hist.add_trace(
                                    go.Bar(
                                        x=df_plot.index, y=di_vals, name="DI Diff (+DI/-DI)",
                                        marker_color=["rgba(0,255,136,0.45)" if (pd.notna(v) and v >= 0) else "rgba(255,75,75,0.45)" for v in di_vals],
                                    ),
                                    row=osc_idx, col=1,
                                )
                            fig_hist.add_hline(y=25, line_dash="dash", line_color="#00d2ff", row=osc_idx, col=1)
                        elif osc_lbl == "Volume & Ratio" and "Volume" in df_plot.columns:
                            vol_colors = [
                                "#00ff88" if c >= o else "#ff4b4b"
                                for o, c in zip(df_plot["Open"], df_plot["Close"])
                            ]
                            fig_hist.add_trace(
                                go.Bar(x=df_plot.index, y=df_plot["Volume"], name="Volume", marker_color=vol_colors),
                                row=osc_idx, col=1,
                            )
                        elif osc_lbl == "CMF (20)" and "CMF_20" in df_plot.columns:
                            fig_hist.add_trace(
                                go.Scatter(
                                    x=df_plot.index, y=df_plot["CMF_20"], mode="lines", name="CMF (20)",
                                    fill="tozeroy", line=dict(color="#22c55e", width=1.6),
                                ),
                                row=osc_idx, col=1,
                            )
                            fig_hist.add_hline(y=0, line_dash="dot", line_color="#94a3b8", row=osc_idx, col=1)
                        elif osc_lbl == "NATR (%) / Volatilité" and "NATR" in df_plot.columns:
                            fig_hist.add_trace(
                                go.Scatter(x=df_plot.index, y=df_plot["NATR"] * 100.0, mode="lines", name="NATR (%)", line=dict(color="#a855f7", width=1.6)),
                                row=osc_idx, col=1,
                            )
                        elif osc_lbl == "Bollinger %B & Width" and {"BB_Percent", "BB_Width"}.issubset(df_plot.columns):
                            fig_hist.add_trace(
                                go.Scatter(x=df_plot.index, y=df_plot["BB_Percent"] * 100.0, mode="lines", name="BB %B (%)", line=dict(color="#38bdf8", width=1.6)),
                                row=osc_idx, col=1,
                            )
                            fig_hist.add_trace(
                                go.Scatter(x=df_plot.index, y=df_plot["BB_Width"] * 100.0, mode="lines", name="BB Width (%)", line=dict(color="#f59e0b", width=1.4)),
                                row=osc_idx, col=1,
                            )
                        elif osc_lbl == "Stochastique %K" and "Stoch_K" in df_plot.columns:
                            fig_hist.add_trace(
                                go.Scatter(x=df_plot.index, y=df_plot["Stoch_K"], mode="lines", name="Stoch %K", line=dict(color="#06b6d4", width=1.6)),
                                row=osc_idx, col=1,
                            )
                            fig_hist.add_hline(y=80, line_dash="dash", line_color="#ff4b4b", row=osc_idx, col=1)
                            fig_hist.add_hline(y=20, line_dash="dash", line_color="#00ff88", row=osc_idx, col=1)
                        elif osc_lbl == "Kaufman ER (10)" and "ER_10" in df_plot.columns:
                            fig_hist.add_trace(
                                go.Scatter(x=df_plot.index, y=df_plot["ER_10"], mode="lines", name="Kaufman ER (10)", line=dict(color="#eab308", width=1.6)),
                                row=osc_idx, col=1,
                            )

                    fig_hist.update_layout(
                        template="plotly_dark",
                        xaxis_rangeslider_visible=False,
                        height=max(460, 320 + 180 * len(sel_oscs)),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                        margin=dict(t=60, b=30),
                    )
                    st.plotly_chart(fig_hist, use_container_width=True)

                    chip_options = ["📌 Synthèse Globale"] + list(sel_overlays) + list(sel_oscs)
                    with st.expander(f"🎓 Commentaires d'Expert Financier sur {sel_hist_sym} (cliquez sur un indicateur)", expanded=True):
                        chosen_h_ind = _select_expert_chip(
                            "Cliquez sur une courbe ou un oscillateur pour comprendre sa signification :",
                            chip_options,
                            key=f"tech_insp_exp_h_chip_{sel_hist_sym}",
                        )
                        _render_expert_card(*_build_expert_hist_commentary(sel_hist_sym, df_plot, df_hist_full, chosen_h_ind))

    with tab_chart:
        plot_df = df_view.dropna(subset=["RSI (14)", "Prob. Achat (%)"]).copy()
        if not plot_df.empty:
            color_col = "PF WFA" if "PF WFA" in plot_df.columns and plot_df["PF WFA"].notna().any() else "Écart SMA200 (%)"
            fig_sc = go.Figure()
            fig_sc.add_trace(go.Scatter(
                x=plot_df["RSI (14)"],
                y=plot_df["Prob. Achat (%)"],
                mode="markers+text",
                text=plot_df["Symbole"],
                textposition="top center",
                marker=dict(
                    size=13,
                    color=plot_df[color_col].fillna(0.0),
                    colorscale="RdYlGn",
                    showscale=True,
                    colorbar=dict(title=color_col),
                    line=dict(color="white", width=1),
                ),
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "RSI (14): %{x:.1f}<br>"
                    "Prob. Achat IA: %{y:.1f}%<br>"
                    f"{color_col}: %{{marker.color:.2f}}<extra></extra>"
                ),
            ))
            fig_sc.add_vline(x=75, line_dash="dash", line_color="#ff4b4b", annotation_text="Surachat (RSI 75)")
            fig_sc.add_vline(x=30, line_dash="dash", line_color="#00ff88", annotation_text="Survente (RSI 30)")
            fig_sc.add_hline(y=52, line_dash="dot", line_color="#00d2ff", annotation_text="Seuil Achat 52%")
            fig_sc.update_layout(
                title="Carte d'Opportunités : RSI (14) vs Probabilité d'Achat IA (%)",
                xaxis_title="RSI (14)",
                yaxis_title="Probabilité d'Achat IA (%)",
                template="plotly_dark",
                height=420,
            )
            st.plotly_chart(fig_sc, use_container_width=True)
        else:
            st.info("Données insuffisantes pour afficher le graphique RSI vs Probabilité IA.")

    st.divider()
    if st.button("⬅️ Retour au Trading", use_container_width=True, key="tech_insp_back_bottom"):
        st.session_state["tech_inspector_open"] = False
        st.rerun()


if hasattr(st, "dialog"):
    @st.dialog("🔬 Inspecteur Technique Multi-Actions (RSI, SMA, Bollinger...)", width="large")
    def _technical_inspector_modal(universe_symbols=None, period="5y", interval="1d", labeling_mode="triple_barrier"):
        _render_technical_inspector_body(universe_symbols, period, interval, labeling_mode)
else:
    def _technical_inspector_modal(universe_symbols=None, period="5y", interval="1d", labeling_mode="triple_barrier"):
        st.session_state["tech_inspector_open"] = True


# =============================================================================
# MODULE : MODE TRADING AUTOMATIQUE EN BOUCLE (AUTOPILOT)
# =============================================================================
def page_auto_trading(sidebar_tickers=None, sidebar_csv_files=None):
    st.title("⚡ Mode Trading Automatique (Autopilot)")
    st.markdown(
        """
        Pilotez ici le **cycle complet de trading autonome** sans modifier les stratégies existantes :
        1. **Sélectionnez un ou plusieurs fichiers CSV de trackers** (`WatchList/` ou import externe).
        2. **Lancez l'apprentissage** (mode **WFA** ou **Standard**, Optuna, Triple Barrier — identique au Terminal).
        3. **Actionnez le Mode Automatique** : l'application sélectionne les meilleures actions à acheter,
           surveille la rentabilité (Take-Profit, Stop-Loss, Trailing Stop ATR, Breakeven +1R, signal IA),
           vend automatiquement, puis réinvestit en boucle jusqu'à votre interruption.
        """
    )

    engine = get_global_auto_trader()
    saved_cfg = load_auto_trader_config()
    status = engine.get_status()
    _alp_auto_summary = status.get("alpaca") or {}
    if _alp_auto_summary.get("active"):
        st.info(
            f"🦙 **Exécution Alpaca {_alp_auto_summary.get('mode_label', 'PAPER')} active** : "
            "tous les achats, ventes, prises de profit partielles et Kill-Switch réels sont transmis à Alpaca Markets "
            "(hors mode Dry-Run)."
        )

    # =========================================================================
    # ÉTAPE 1 : SÉLECTION MULTIPLE DES FICHIERS CSV DE TRACKERS
    # =========================================================================
    st.header("1. 📂 Sélection Multiple des Fichiers CSV de Trackers")

    available_csvs = list_watchlist_csv_files()
    default_csvs = [f for f in (sidebar_csv_files or saved_cfg.csv_sources or []) if f in available_csvs]

    col_csv_left, col_csv_right = st.columns([3, 2])
    with col_csv_left:
        selected_csv_files = st.multiselect(
            "Choisir un ou plusieurs fichiers CSV dans WatchList/",
            options=available_csvs,
            default=default_csvs,
            key="auto_csv_multiselect",
            help="Tous les tickers des fichiers CSV sélectionnés sont automatiquement fusionnés et dédupliqués.",
        )

    with col_csv_right:
        uploaded_auto_csvs = st.file_uploader(
            "Ou importer d'autres fichiers CSV externes",
            type=["csv"],
            accept_multiple_files=True,
            key="auto_csv_uploader",
        )
        save_uploaded_to_disk = st.checkbox(
            "Enregistrer les CSV importés dans WatchList/",
            value=True,
            key="auto_csv_save_disk",
        )

    merged_entries = []
    seen_syms = set()

    # 1a. Chargement depuis les CSV sélectionnés dans WatchList/
    if selected_csv_files:
        loaded_bundle = load_tickers_from_csv_files(selected_csv_files)
        for e in loaded_bundle["entries"]:
            if e["symbol"] not in seen_syms:
                seen_syms.add(e["symbol"])
                merged_entries.append(e)
        if loaded_bundle["errors"]:
            for err in loaded_bundle["errors"]:
                st.warning(f"⚠️ {err}")

    # 1b. Chargement depuis les CSV uploadés à la volée
    uploaded_names = []
    if uploaded_auto_csvs:
        for up in uploaded_auto_csvs:
            res = parse_and_validate_watchlist_csv(up, up.name)
            if res["is_valid"]:
                saved_name = up.name
                if save_uploaded_to_disk:
                    ok_save, _ = save_translated_watchlist_csv(res["translated_csv"], res["clean_filename"])
                    if ok_save:
                        saved_name = res["clean_filename"]
                if saved_name not in uploaded_names:
                    uploaded_names.append(saved_name)
                for item in res["entries"]:
                    sym = convert_google_to_yahoo_ticker(item["symbol"])
                    if sym and sym not in seen_syms:
                        seen_syms.add(sym)
                        merged_entries.append({
                            "symbol": sym,
                            "name": item.get("name", sym),
                            "display_name": item.get("display_name", sym),
                            "exchange": item.get("exchange", ""),
                            "source_file": up.name,
                        })
            else:
                st.error(f"❌ {up.name} : {' ; '.join(res.get('errors', ['Format invalide']))}")

    # 1c. Complément optionnel avec les tickers déjà choisis dans la barre latérale
    include_sidebar = st.checkbox(
        f"Inclure également les tickers du menu latéral ({len(sidebar_tickers or [])} titre(s))",
        value=(len(merged_entries) == 0 and bool(sidebar_tickers)),
        key="auto_include_sidebar_tickers",
    )
    if include_sidebar and sidebar_tickers:
        for t in sidebar_tickers:
            sym = convert_google_to_yahoo_ticker(t)
            if sym and sym not in seen_syms:
                seen_syms.add(sym)
                merged_entries.append({
                    "symbol": sym,
                    "name": get_company_name_from_yahoo(sym),
                    "display_name": f"{get_company_name_from_yahoo(sym)} ({sym})",
                    "exchange": "",
                    "source_file": "Menu latéral",
                })

    universe_symbols = [e["symbol"] for e in merged_entries]
    st.session_state["auto_symbol_name_map"] = {
        e["symbol"]: e.get("name", "") for e in merged_entries if e.get("symbol")
    }
    all_csv_sources = list(selected_csv_files) + uploaded_names

    c_stat1, c_stat2, c_stat3 = st.columns(3)
    c_stat1.metric("Fichiers CSV sélectionnés", len(all_csv_sources))
    c_stat2.metric("Trackers uniques fusionnés", len(universe_symbols))

    # Détecter combien de modèles sont déjà entraînés (en mémoire ou sur disque)
    ready_symbols = []
    for sym in universe_symbols:
        in_mem = sym in status.get("trained_symbols", [])
        in_ss = (
            (f"trader_{sym}" in st.session_state and getattr(st.session_state[f"trader_{sym}"], "is_trained", False))
            or (f"port_trader_{sym}" in st.session_state and getattr(st.session_state[f"port_trader_{sym}"], "is_trained", False))
            or (f"auto_trader_model_{sym}" in st.session_state and getattr(st.session_state[f"auto_trader_model_{sym}"], "is_trained", False))
        )
        on_disk = os.path.exists(os.path.join("models", f"{sym}_model.pkl"))
        if in_mem or in_ss or on_disk:
            ready_symbols.append(sym)
    c_stat3.metric("Modèles entraînés prêts", f"{len(ready_symbols)} / {len(universe_symbols)}")

    if merged_entries:
        with st.expander(f"👁️ Aperçu des {len(merged_entries)} trackers sélectionnés", expanded=False):
            st.dataframe(
                pd.DataFrame(merged_entries)[["symbol", "name", "exchange", "source_file"]].rename(
                    columns={"symbol": "Symbole Yahoo", "name": "Nom", "exchange": "Bourse", "source_file": "Fichier CSV"}
                ),
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.info("👆 Sélectionnez un ou plusieurs fichiers CSV de trackers ci-dessus pour constituer votre univers d'apprentissage et de trading automatique.")

    st.divider()

    # =========================================================================
    # ÉTAPE 2 : APPRENTISSAGE (IDENTIQUE AU TERMINAL — WFA OU STANDARD)
    # =========================================================================
    st.header("2. 🧠 Apprentissage des Modèles (WFA ou Standard)")
    st.caption("Le moteur d'apprentissage et les stratégies (`quant_core.py`) restent strictement identiques.")

    col_l1, col_l2, col_l3, col_l4 = st.columns(4)
    auto_period = col_l1.selectbox("Période d'historique", ["2y", "5y", "10y", "max"], index=1, key="auto_period")
    auto_interval = col_l2.selectbox("Intervalle", ["1d", "1wk"], index=0, key="auto_interval")
    auto_learning_mode = col_l3.selectbox(
        "Mode d'apprentissage",
        ["Standard (Train/Test)", "Walk-Forward Analysis (WFA)"],
        index=1 if saved_cfg.learning_mode.startswith("Walk-Forward") else 0,
        key="auto_learning_mode",
    )
    auto_optimize = col_l4.checkbox("🧠 Auto-Optimisation (Optuna)", value=False, key="auto_optimize")

    auto_use_wfa = auto_learning_mode.startswith("Walk-Forward")
    auto_wfa_window = "5Y"
    auto_wfa_step = "6M"
    auto_wfa_start = None
    auto_wfa_end = None

    if auto_use_wfa:
        wc1, wc2, wc3, wc4 = st.columns(4)
        auto_wfa_window = wc1.selectbox("Fenêtre WFA", ["2Y", "5Y", "7Y"], index=1, key="auto_wfa_window")
        auto_wfa_step = wc2.selectbox("Pas d'avancement WFA", ["1M", "2M", "6M", "1Y"], index=2, key="auto_wfa_step")
        win_offsets = {"2Y": pd.DateOffset(years=2), "5Y": pd.DateOffset(years=5), "7Y": pd.DateOffset(years=7)}
        default_end = datetime.now().date()
        default_start = (pd.Timestamp(default_end) - win_offsets[auto_wfa_window]).date()
        auto_wfa_start = wc3.date_input("WFA Début", value=default_start, key=f"auto_wfa_start_{auto_wfa_window}")
        auto_wfa_end = wc4.date_input("WFA Fin", value=default_end, key="auto_wfa_end")

    with st.expander("⚙️ Options Stratégie d'Apprentissage (Identiques au Terminal)", expanded=False):
        sc1, sc2, sc3, sc4, sc5 = st.columns(5)
        auto_lbl = sc1.selectbox("Cible ML", ["Triple Barrier (ATR 5j)", "Classique (J+1)"], index=0, key="auto_lbl")
        auto_cal = sc2.checkbox("Calibration Probs", value=True, key="auto_cal")
        auto_tsl_train = sc3.checkbox("Trailing Stop Backtest", value=True, key="auto_tsl_train")
        auto_reg_train = sc4.checkbox("Filtres SMA200 & RSI", value=True, key="auto_reg_train")
        auto_vol_train = sc5.checkbox("Vol Sizing ATR", value=False, key="auto_vol_train")

    auto_labeling_mode = "triple_barrier" if auto_lbl.startswith("Triple") else "next_day"

    col_tr_btn1, col_tr_btn2 = st.columns([3, 1])
    with col_tr_btn1:
        launch_training = st.button(
            f"🧠 Lancer l'Apprentissage ({auto_learning_mode}) sur {len(universe_symbols)} tracker(s)",
            type="primary",
            use_container_width=True,
            disabled=(len(universe_symbols) == 0 or status["is_running"]),
            key="btn_auto_train_all",
        )
    with col_tr_btn2:
        skip_already_trained = st.checkbox(
            "Ignorer modèles déjà sur disque",
            value=False,
            key="auto_skip_existing",
            help="Si coché, réutilise les modèles déjà sauvegardés dans models/ sans les ré-entraîner.",
        )

    if launch_training and universe_symbols:
        os.makedirs("models", exist_ok=True)
        trained_summary = []
        indicators_snapshots = []
        newly_trained = {}
        progress_bar = st.progress(0.0, text="Initialisation de l'apprentissage...")
        macro_df = get_macro_data(auto_period, auto_interval)

        for idx, sym in enumerate(universe_symbols):
            progress_bar.progress(
                idx / max(len(universe_symbols), 1),
                text=f"Apprentissage {idx + 1}/{len(universe_symbols)} : {sym} ({auto_learning_mode})...",
            )
            model_path = os.path.join("models", f"{sym}_model.pkl")

            if skip_already_trained and os.path.exists(model_path):
                try:
                    loaded_m = MLTrader.load(model_path)
                    if loaded_m and getattr(loaded_m, "is_trained", False):
                        st.session_state[f"auto_trader_model_{sym}"] = loaded_m
                        newly_trained[sym] = loaded_m
                        trained_summary.append({
                            "Symbole": sym,
                            "Nom": get_company_name_from_yahoo(sym),
                            "Mode": "Chargé (disque)",
                            "Précision": f"{loaded_m.accuracy:.1%}",
                            "Sharpe": round(float(loaded_m.advanced_metrics.get("Sharpe Ratio", 0.0) or 0.0), 2),
                            "Profit Factor": round(float(loaded_m.advanced_metrics.get("Profit Factor", 0.0) or 0.0), 2),
                            "Statut": "✅ Prêt",
                        })
                        continue
                except Exception:
                    pass

            try:
                df_raw = yf.download(sym, period=auto_period, interval=auto_interval, progress=False)
                if df_raw is None or df_raw.empty or len(df_raw) < 60:
                    trained_summary.append({
                        "Symbole": sym, "Nom": get_company_name_from_yahoo(sym),
                        "Mode": auto_learning_mode, "Précision": "-", "Sharpe": "-", "Profit Factor": "-",
                        "Statut": "⚠️ Données insuffisantes",
                    })
                    continue

                if isinstance(df_raw.columns, pd.MultiIndex):
                    df_raw.columns = df_raw.columns.droplevel(1)
                df_raw = df_raw.loc[:, ~df_raw.columns.duplicated()].copy()

                df = add_features(df_raw, labeling_mode=auto_labeling_mode)
                if macro_df is not None:
                    df = join_macro_data(df, macro_df)

                trader = MLTrader()
                mode_used = auto_learning_mode
                try:
                    features = trader.train(
                        df,
                        optimize=auto_optimize,
                        use_wfa=auto_use_wfa,
                        wfa_train_window=auto_wfa_window,
                        wfa_step=auto_wfa_step,
                        wfa_start_date=auto_wfa_start,
                        wfa_end_date=auto_wfa_end,
                        calibrate=auto_cal,
                        use_trailing_stop=auto_tsl_train,
                        use_regime_filters=auto_reg_train,
                        use_vol_sizing=auto_vol_train,
                    )
                except ValueError:
                    mode_used = "Standard (repli WFA)"
                    features = trader.train(
                        df,
                        optimize=auto_optimize,
                        use_wfa=False,
                        calibrate=auto_cal,
                        use_trailing_stop=auto_tsl_train,
                        use_regime_filters=auto_reg_train,
                        use_vol_sizing=auto_vol_train,
                    )

                trader.save(model_path)
                st.session_state[f"auto_trader_model_{sym}"] = trader
                newly_trained[sym] = trader

                last_prob = trader.predict(df.iloc[-1:], features)
                snap_ind = _extract_technical_snapshot(sym, df, trader=trader, prob_buy=last_prob)
                if snap_ind is not None:
                    indicators_snapshots.append(snap_ind)
                trained_summary.append({
                    "Symbole": sym,
                    "Nom": get_company_name_from_yahoo(sym),
                    "Mode": mode_used,
                    "Précision": f"{trader.accuracy:.1%}",
                    "Sharpe": round(float(trader.advanced_metrics.get("Sharpe Ratio", 0.0) or 0.0), 2),
                    "Profit Factor": round(float(trader.advanced_metrics.get("Profit Factor", 0.0) or 0.0), 2),
                    "Prob. Achat": f"{last_prob*100:.1f}%" if last_prob is not None else "-",
                    "Statut": "✅ Entraîné",
                })
            except Exception as ex:
                trained_summary.append({
                    "Symbole": sym, "Nom": get_company_name_from_yahoo(sym),
                    "Mode": auto_learning_mode, "Précision": "-", "Sharpe": "-", "Profit Factor": "-",
                    "Statut": f"❌ Erreur ({str(ex)[:40]})",
                })

        progress_bar.progress(1.0, text="✅ Apprentissage terminé !")
        if newly_trained:
            engine.register_models(newly_trained)
            st.session_state["auto_training_summary"] = trained_summary
            if indicators_snapshots:
                st.session_state["auto_training_indicators"] = indicators_snapshots
            st.success(f"✅ {len(newly_trained)}/{len(universe_symbols)} modèle(s) entraîné(s) et prêt(s) pour le Mode Automatique !")
            ready_symbols = sorted(set(ready_symbols).union(newly_trained.keys()))
        else:
            st.error("Aucun modèle n'a pu être entraîné. Vérifiez votre connexion ou les tickers sélectionnés.")

    if st.session_state.get("auto_training_summary"):
        with st.expander("📊 Résultats du dernier apprentissage", expanded=True):
            st.dataframe(pd.DataFrame(st.session_state["auto_training_summary"]), use_container_width=True, hide_index=True)

    # Bouton dédié d'ouverture de la fenêtre modale d'inspection technique (RSI, SMA, Bollinger...)
    if st.session_state.get("auto_training_indicators") or len(ready_symbols) > 0:
        if st.button(
            "🔬 Visualiser les Indicateurs Techniques (RSI, SMA, Bollinger, ADX, MACD...)",
            use_container_width=True,
            key="btn_open_tech_inspector",
            help="Ouvre une fenêtre dédiée avec tous les indicateurs techniques des actions entraînées et un bouton Retour au Trading.",
        ):
            if hasattr(st, "dialog"):
                _technical_inspector_modal(universe_symbols, auto_period, auto_interval, auto_labeling_mode)
            else:
                st.session_state["tech_inspector_open"] = True

    if not hasattr(st, "dialog") and st.session_state.get("tech_inspector_open", False):
        with st.expander("🔬 Inspecteur Technique Multi-Actions (RSI, SMA, Bollinger...)", expanded=True):
            _render_technical_inspector_body(universe_symbols, auto_period, auto_interval, auto_labeling_mode)

    st.divider()

    # =========================================================================
    # ÉTAPE 3 : PILOTAGE DU MODE AUTOMATIQUE EN BOUCLE + COMMANDES EXPERT
    # =========================================================================
    st.header("3. ⚡ Pilotage du Mode Automatique en Boucle")

    # Synchroniser les modèles de la session Streamlit vers le moteur
    session_models = {}
    for sym in universe_symbols:
        for prefix in ("auto_trader_model_", "port_trader_", "trader_"):
            m = st.session_state.get(f"{prefix}{sym}")
            if m is not None and getattr(m, "is_trained", False):
                session_models[sym] = m
                break
    if session_models:
        engine.register_models(session_models)

    # Panneau des paramètres Expert
    with st.expander("🎛️ Commandes Expert (Rentabilité, Risque & Protections)", expanded=not status["is_running"]):
        p1, p2, p3, p4 = st.columns(4)
        scan_interval_sec = p1.number_input(
            "Intervalle de boucle (sec)", min_value=10, max_value=86400,
            value=int(saved_cfg.scan_interval_sec), step=10, key="auto_cfg_interval",
            help="Délai entre deux cycles complets (Vente -> Sélection -> Achat).",
        )
        max_open_positions = p2.number_input(
            "Positions max simultanées", min_value=1, max_value=30,
            value=int(saved_cfg.max_open_positions), step=1, key="auto_cfg_max_pos",
        )
        position_size_pct = p3.slider(
            "Allocation par position (%)", min_value=2.0, max_value=50.0,
            value=float(saved_cfg.position_size_pct), step=1.0, key="auto_cfg_pos_size",
        )
        min_cash_reserve_pct = p4.slider(
            "Réserve Cash minimale (%)", min_value=0.0, max_value=50.0,
            value=float(saved_cfg.min_cash_reserve_pct), step=5.0, key="auto_cfg_cash_res",
        )

        r1, r2, r3, r4 = st.columns(4)
        min_buy_prob_pct = r1.slider(
            "Seuil Conviction IA Achat (%)", min_value=50, max_value=85,
            value=int(round(saved_cfg.min_buy_prob * 100)), step=1, key="auto_cfg_buy_prob",
        )
        sell_prob_pct = r2.slider(
            "Seuil Signal IA Vente (%)", min_value=20, max_value=65,
            value=int(round(saved_cfg.sell_prob_threshold * 100)), step=1, key="auto_cfg_sell_prob",
            help="Vend automatiquement si la probabilité haussière IA descend sous ou atteint ce seuil (défaut : 50%).",
        )
        take_profit_pct = r3.number_input(
            "Take-Profit Rentabilité (%)", min_value=0.0, max_value=100.0,
            value=float(saved_cfg.take_profit_pct), step=0.5, key="auto_cfg_tp_pct",
            help="Vente automatique dès que le gain atteint ce % (défaut : 3.0%, 0 = uniquement TP ATR).",
        )
        stop_loss_pct = r4.number_input(
            "Stop-Loss Max Perte (%)", min_value=0.0, max_value=50.0,
            value=float(saved_cfg.stop_loss_pct), step=0.5, key="auto_cfg_sl_pct",
            help="Vente automatique de protection si la perte atteint ce % (0 = uniquement SL ATR).",
        )

        s1, s2, s3, s4, s5 = st.columns(5)
        use_live_intraday_price = s1.checkbox(
            "Prix Live Intraday (SL/TP)",
            value=bool(saved_cfg.use_live_intraday_price),
            key="auto_cfg_live_px",
            help="Utilise le cours intraday temps réel (fast_info) pour déclencher SL/TP/Trailing plus rapidement.",
        )
        use_atr_stops = s2.checkbox("Stops ATR Dynamiques", value=bool(saved_cfg.use_atr_stops), key="auto_cfg_atr")
        use_trailing_stop = s3.checkbox("Trailing Stop Serré", value=bool(saved_cfg.use_trailing_stop), key="auto_cfg_tsl")
        use_breakeven_stop = s4.checkbox("Breakeven Auto (+1R)", value=bool(saved_cfg.use_breakeven_stop), key="auto_cfg_be")
        trailing_atr_mult = s5.number_input(
            "Mult. Trailing ATR", min_value=0.5, max_value=5.0,
            value=float(saved_cfg.trailing_atr_mult), step=0.25, key="auto_cfg_tsl_mult",
        )

        t1, t2, t3, t4 = st.columns(4)
        trailing_stop_pct = t1.number_input(
            "Trailing Stop Serré (%)", min_value=0.0, max_value=20.0,
            value=float(saved_cfg.trailing_stop_pct), step=0.25, key="auto_cfg_tsl_pct",
            help="Distance max (%) sous le plus haut atteint une fois en gain (0 = désactivé).",
        )
        use_partial_take_profit = t2.checkbox(
            "Prise de Profit Partielle",
            value=bool(saved_cfg.use_partial_take_profit),
            key="auto_cfg_partial_tp",
            help="Vend une partie de la position dès le seuil intermédiaire et remonte le SL au PRU.",
        )
        partial_take_profit_pct = t3.number_input(
            "Seuil TP Partiel (%)", min_value=0.5, max_value=50.0,
            value=float(saved_cfg.partial_take_profit_pct), step=0.25, key="auto_cfg_partial_tp_pct",
        )
        partial_take_profit_ratio_pct = t4.slider(
            "Part vendue TP Partiel (%)", min_value=20, max_value=80,
            value=int(round(saved_cfg.partial_take_profit_ratio * 100)), step=5, key="auto_cfg_partial_tp_ratio",
        )

        g1, g2, g3, g4, g5 = st.columns(5)
        use_vix_breaker = g1.checkbox("Coupe-circuit VIX", value=bool(saved_cfg.use_vix_breaker), key="auto_cfg_vix")
        vix_max_threshold = g2.number_input("Seuil VIX Max", min_value=15.0, max_value=60.0, value=float(saved_cfg.vix_max_threshold), step=1.0, key="auto_cfg_vix_val")
        use_rsi_shield = g3.checkbox("Bouclier RSI (>75)", value=bool(saved_cfg.use_rsi_shield), key="auto_cfg_rsi")
        use_sma200_filter = g4.checkbox("Filtre Tendance SMA200", value=bool(saved_cfg.use_sma200_filter), key="auto_cfg_sma200")
        dry_run = g5.checkbox("🧪 Mode Dry-Run (Simulation)", value=bool(saved_cfg.dry_run), key="auto_cfg_dry_run", help="Enregistre les ordres sans modifier portfolio.json.")

        x1, x2 = st.columns(2)
        max_drawdown_pct = x1.slider(
            "Coupe-circuit Drawdown Max (%)", min_value=2.0, max_value=50.0,
            value=float(saved_cfg.max_drawdown_pct), step=1.0, key="auto_cfg_dd",
            help="Bloque automatiquement tout nouvel achat si le portefeuille perd ce % depuis son pic.",
        )
        cooldown_sec = x2.number_input(
            "Cooldown anti-whipsaw après vente (sec)", min_value=0, max_value=86400,
            value=int(saved_cfg.cooldown_sec), step=30, key="auto_cfg_cooldown",
        )

        st.markdown("**🎯 Qualité WFA & Sizing Adaptatif (Régime SPY / VIX)**")
        q1, q2, q3, q4, q5 = st.columns(5)
        use_wfa_quality_filter = q1.checkbox(
            "Filtre Qualité WFA",
            value=bool(saved_cfg.use_wfa_quality_filter),
            key="auto_cfg_wfa_qual",
            help="N'achète que les actions dont le modèle a été rentable en apprentissage (WFA).",
        )
        min_wfa_profit_factor = q2.number_input(
            "Profit Factor Min", min_value=0.0, max_value=5.0,
            value=float(saved_cfg.min_wfa_profit_factor), step=0.05, key="auto_cfg_min_pf",
        )
        min_wfa_sharpe = q3.number_input(
            "Sharpe WFA Min", min_value=-2.0, max_value=3.0,
            value=float(saved_cfg.min_wfa_sharpe), step=0.05, key="auto_cfg_min_sharpe",
        )
        use_adaptive_regime_sizing = q4.checkbox(
            "Sizing Adaptatif SPY/VIX",
            value=bool(saved_cfg.use_adaptive_regime_sizing),
            key="auto_cfg_adapt_size",
            help="Réduit automatiquement la taille des positions si VIX >= 20 ou SPY < SMA200.",
        )
        defensive_size_multiplier = q5.slider(
            "Facteur Défensif", min_value=0.25, max_value=1.0,
            value=float(saved_cfg.defensive_size_multiplier), step=0.05, key="auto_cfg_def_mult",
            help="Ex: 0.50 divise par 2 la taille des achats en marché nerveux (15% -> 7.5%).",
        )

        st.markdown("**🛡️ Bouclier Earnings & Plafond d'Exposition par Secteur**")
        es1, es2, es3, es4, es5 = st.columns(5)
        use_earnings_shield = es1.checkbox(
            "Bouclier Earnings",
            value=bool(saved_cfg.use_earnings_shield),
            key="auto_cfg_earnings_shield",
            help="Bloque les nouveaux achats avant résultats trimestriels et sécurise le SL au Breakeven.",
        )
        earnings_blackout_days = es2.number_input(
            "Fenêtre Earnings (j)", min_value=1, max_value=14,
            value=int(saved_cfg.earnings_blackout_days), step=1, key="auto_cfg_earnings_days",
        )
        use_sector_cap = es3.checkbox(
            "Plafond Secteur",
            value=bool(saved_cfg.use_sector_cap),
            key="auto_cfg_sector_cap",
            help="Limite la concentration sur un même secteur (ex: Semi-conducteurs, Tech).",
        )
        max_positions_per_sector = es4.number_input(
            "Max pos. / secteur", min_value=1, max_value=10,
            value=int(saved_cfg.max_positions_per_sector), step=1, key="auto_cfg_max_sec_pos",
        )
        max_sector_exposure_pct = es5.slider(
            "Expo max / secteur (%)", min_value=10.0, max_value=100.0,
            value=float(saved_cfg.max_sector_exposure_pct), step=5.0, key="auto_cfg_max_sec_pct",
        )

        st.markdown("**⚡ Exécution Live (Marché Ouvert, Limite Protégée, Stop Broker & Time-Stop)**")
        ex1, ex2, ex3, ex4 = st.columns(4)
        require_market_open_for_buys = ex1.checkbox(
            "Marché US ouvert",
            value=bool(saved_cfg.require_market_open_for_buys),
            key="auto_cfg_mkt_open",
            help="Vérifie /v2/clock Alpaca avant d'acheter (évite les achats hors séance).",
        )
        pre_close_window_min = ex2.number_input(
            "Fenêtre pré-clôture (min, 0=tout)", min_value=0, max_value=180,
            value=int(saved_cfg.pre_close_window_min), step=5, key="auto_cfg_preclose_min",
        )
        use_limit_buy_protection = ex3.checkbox(
            "Achat Limite Protégé",
            value=bool(saved_cfg.use_limit_buy_protection),
            key="auto_cfg_limit_buy",
            help="Envoie un ordre Limit plafonné au lieu d'un ordre Market sur les achats Alpaca.",
        )
        limit_buy_slippage_pct = ex4.number_input(
            "Slippage Limit Max (%)", min_value=0.1, max_value=3.0,
            value=float(saved_cfg.limit_buy_slippage_pct), step=0.1, key="auto_cfg_limit_slip",
        )
        ex5, ex6, ex7 = st.columns(3)
        use_broker_stop_loss = ex5.checkbox(
            "Stop-Loss Natif Alpaca",
            value=bool(saved_cfg.use_broker_stop_loss),
            key="auto_cfg_broker_sl",
            help="Place et met à jour un vrai ordre Stop GTC côté Alpaca (protège même si le bot est arrêté).",
        )
        use_time_stop = ex6.checkbox(
            "Time-Stop anti-stagnation",
            value=bool(saved_cfg.use_time_stop),
            key="auto_cfg_time_stop",
            help="Clôture automatiquement une position stagnante pour recycler le cash.",
        )
        time_stop_max_days = ex7.number_input(
            "Time-Stop Max (jours)", min_value=3, max_value=90,
            value=int(saved_cfg.time_stop_max_days), step=1, key="auto_cfg_time_stop_days",
        )

    current_cfg = AutoTraderConfig(
        tickers=universe_symbols,
        csv_sources=all_csv_sources,
        scan_interval_sec=int(scan_interval_sec),
        max_open_positions=int(max_open_positions),
        position_size_pct=float(position_size_pct),
        min_cash_reserve_pct=float(min_cash_reserve_pct),
        min_buy_prob=float(min_buy_prob_pct) / 100.0,
        sell_prob_threshold=float(sell_prob_pct) / 100.0,
        take_profit_pct=float(take_profit_pct),
        stop_loss_pct=float(stop_loss_pct),
        use_live_intraday_price=bool(use_live_intraday_price),
        use_atr_stops=bool(use_atr_stops),
        use_trailing_stop=bool(use_trailing_stop),
        trailing_atr_mult=float(trailing_atr_mult),
        trailing_stop_pct=float(trailing_stop_pct),
        use_breakeven_stop=bool(use_breakeven_stop),
        use_partial_take_profit=bool(use_partial_take_profit),
        partial_take_profit_pct=float(partial_take_profit_pct),
        partial_take_profit_ratio=float(partial_take_profit_ratio_pct) / 100.0,
        use_vix_breaker=bool(use_vix_breaker),
        vix_max_threshold=float(vix_max_threshold),
        use_rsi_shield=bool(use_rsi_shield),
        use_sma200_filter=bool(use_sma200_filter),
        use_wfa_quality_filter=bool(use_wfa_quality_filter),
        min_wfa_profit_factor=float(min_wfa_profit_factor),
        min_wfa_sharpe=float(min_wfa_sharpe),
        use_adaptive_regime_sizing=bool(use_adaptive_regime_sizing),
        defensive_size_multiplier=float(defensive_size_multiplier),
        use_earnings_shield=bool(use_earnings_shield),
        earnings_blackout_days=int(earnings_blackout_days),
        earnings_breakeven_protect=bool(use_earnings_shield),
        use_sector_cap=bool(use_sector_cap),
        max_positions_per_sector=int(max_positions_per_sector),
        max_sector_exposure_pct=float(max_sector_exposure_pct),
        require_market_open_for_buys=bool(require_market_open_for_buys),
        pre_close_window_min=int(pre_close_window_min),
        use_limit_buy_protection=bool(use_limit_buy_protection),
        limit_buy_slippage_pct=float(limit_buy_slippage_pct),
        use_broker_stop_loss=bool(use_broker_stop_loss),
        use_time_stop=bool(use_time_stop),
        time_stop_max_days=int(time_stop_max_days),
        max_drawdown_pct=float(max_drawdown_pct),
        cooldown_sec=int(cooldown_sec),
        dry_run=bool(dry_run),
        period=auto_period,
        interval=auto_interval,
        labeling_mode=auto_labeling_mode,
        learning_mode=auto_learning_mode,
    )

    # Barre de contrôle principale (Start / Stop / Pause / Cycle unique / Kill Switch)
    b1, b2, b3, b4, b5 = st.columns([2.2, 2.2, 1.3, 1.5, 1.3])
    with b1:
        if not status["is_running"]:
            if st.button(
                "🚀 ACTIVER LE MODE AUTOMATIQUE",
                type="primary",
                use_container_width=True,
                disabled=(len(ready_symbols) == 0),
                key="btn_start_autopilot",
            ):
                save_auto_trader_config(current_cfg)
                ok, msg = engine.start(current_cfg, trained_models=session_models)
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)
        else:
            st.success("🟢 **AUTOPILOT ACTIF (EN BOUCLE)**" if not status["is_paused"] else "⏸️ **AUTOPILOT EN PAUSE**")

    with b2:
        if st.button(
            "🛑 INTERROMPRE LE MODE AUTOMATIQUE",
            use_container_width=True,
            disabled=(not status["is_running"]),
            key="btn_stop_autopilot",
        ):
            ok, msg = engine.stop()
            st.warning(msg)
            st.rerun()

    with b3:
        if status["is_running"]:
            if status["is_paused"]:
                if st.button("▶️ Reprendre", use_container_width=True, key="btn_resume_autopilot"):
                    engine.resume()
                    st.rerun()
            else:
                if st.button("⏸️ Pause", use_container_width=True, key="btn_pause_autopilot"):
                    engine.pause()
                    st.rerun()
        else:
            if st.button("💾 Sauver Config", use_container_width=True, key="btn_save_autopilot_cfg"):
                save_auto_trader_config(current_cfg)
                st.toast("Configuration Autopilot sauvegardée !", icon="💾")

    with b4:
        if status["is_running"]:
            if st.button(
                "💾 Appliquer à chaud",
                use_container_width=True,
                key="btn_hot_apply_autopilot_cfg",
                help="Applique immédiatement les nouveaux paramètres (Positions max, TP, SL, seuils IA...) au robot en cours sans l'arrêter.",
            ):
                save_auto_trader_config(current_cfg)
                engine.update_config(current_cfg)
                st.toast("Paramètres appliqués à chaud au moteur actif !", icon="✅")
                st.rerun()
        else:
            if st.button(
                "⚡ Exécuter 1 Cycle",
                use_container_width=True,
                disabled=(len(ready_symbols) == 0),
                key="btn_single_cycle_autopilot",
                help="Lance un cycle unique (Vente -> Sélection -> Achat) pour tester la configuration.",
            ):
                save_auto_trader_config(current_cfg)
                engine.config = current_cfg
                engine.register_models(session_models)
                with st.spinner("Exécution d'un cycle complet d'analyse et d'ordres..."):
                    try:
                        report = engine.run_single_cycle()
                    except Exception as exc:
                        st.error(f"❌ Erreur durant le cycle : {exc}")
                        report = None
                if report is not None:
                    st.success(
                        f"Cycle #{report['cycle']} terminé : {len(report['sells'])} vente(s), "
                        f"{len(report['buys'])} achat(s) | Équité : {report['equity']:,.2f} $"
                    )
                    st.rerun()

    with b5:
        if st.button("🔄 Actualiser", use_container_width=True, key="btn_refresh_autopilot"):
            st.rerun()

    # Commande Expert : Kill Switch (Liquidation Totale)
    with st.expander("🚨 Commandes d'Urgence (Kill Switch)", expanded=False):
        st.warning("La liquidation totale interrompt immédiatement la boucle automatique et vend toutes les positions ouvertes dans `portfolio.json` pour repasser 100% Cash.")
        confirm_liq = st.checkbox("Je confirme vouloir tout vendre et passer 100% Cash", key="confirm_kill_switch")
        if st.button("🚨 LIQUIDATION TOTALE (100% CASH)", disabled=not confirm_liq, key="btn_kill_switch"):
            closed, pnl_liq, liq_msg = engine.emergency_liquidate_all()
            st.warning(liq_msg)
            st.rerun()

    if len(ready_symbols) == 0 and universe_symbols:
        st.warning("⚠️ Lancez d'abord l'**Étape 2 (Apprentissage)** pour entraîner vos modèles avant d'activer le Mode Automatique.")

    # =========================================================================
    # TABLEAU DE BORD TEMPS RÉEL DU MODE AUTOMATIQUE
    # =========================================================================
    status = engine.get_status()
    pf = load_portfolio()

    st.divider()
    live_ts = datetime.now().strftime("%H:%M:%S")
    st.markdown(
        f"""
        <style>
        @keyframes pulse-live {{
            0% {{ box-shadow: 0 0 0 0 rgba(0, 255, 136, 0.75); }}
            70% {{ box-shadow: 0 0 0 10px rgba(0, 255, 136, 0); }}
            100% {{ box-shadow: 0 0 0 0 rgba(0, 255, 136, 0); }}
        }}
        .live-badge {{
            display: inline-flex; align-items: center; gap: 8px;
            background: rgba(0, 255, 136, 0.12); border: 1px solid #00ff88;
            color: #00ff88; padding: 3px 10px; border-radius: 999px;
            font-size: 0.80rem; font-weight: 700; letter-spacing: 0.5px;
        }}
        .live-dot {{
            width: 9px; height: 9px; border-radius: 50%;
            background: #00ff88; display: inline-block;
            animation: pulse-live 1.6s infinite;
        }}
        </style>
        <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px; margin-bottom:8px;">
            <h3 style="margin:0;">📡 Supervision en Temps Réel</h3>
            <span class="live-badge"><span class="live-dot"></span> LIVE • Cotations actualisées à {live_ts}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Calcul temps réel des positions ouvertes (Cours Live, PRU, SL, TP, Gain/Perte)
    positions = pf.get("positions", {})
    live_pos_rows = []
    total_positions_value = 0.0
    total_invested_cost = 0.0
    total_unrealized_pnl = 0.0

    for sym, p in positions.items():
        qty = float(p.get("qty", 0.0))
        if qty <= 0:
            continue
        pru = float(p.get("avg_price", 0.0))
        sl_val = float(p["stop_loss"]) if p.get("stop_loss") else None
        tp_val = float(p["take_profit"]) if p.get("take_profit") else None
        live_px = _fetch_live_price_fast(sym)
        if live_px is None or live_px <= 0:
            live_px = pru

        pos_val = qty * live_px
        cost_basis = qty * pru
        unreal_pnl = pos_val - cost_basis
        unreal_pct = ((live_px - pru) / pru * 100.0) if pru > 0 else 0.0

        total_positions_value += pos_val
        total_invested_cost += cost_basis
        total_unrealized_pnl += unreal_pnl

        dist_sl_pct = ((live_px - sl_val) / live_px * 100.0) if (sl_val and live_px > 0) else None
        dist_tp_pct = ((tp_val - live_px) / live_px * 100.0) if (tp_val and live_px > 0) else None

        live_pos_rows.append({
            "Symbole": sym,
            "Nom": get_company_name_from_yahoo(sym),
            "Quantité": round(qty, 4),
            "PRU ($)": round(pru, 2),
            "Cours Live ($)": round(live_px, 2),
            "Stop-Loss ($)": round(sl_val, 2) if sl_val is not None else None,
            "Take-Profit ($)": round(tp_val, 2) if tp_val is not None else None,
            "Valeur Live ($)": round(pos_val, 2),
            "Gain/Perte ($)": round(unreal_pnl, 2),
            "Gain/Perte (%)": round(unreal_pct, 2),
            "Marge SL (%)": round(dist_sl_pct, 2) if dist_sl_pct is not None else None,
            "Cible TP (%)": round(dist_tp_pct, 2) if dist_tp_pct is not None else None,
        })

    # Calcul des gains/pertes réalisés sur les ventes (historique portefeuille)
    pf_history = pf.get("history", []) or []
    sell_records = [h for h in pf_history if "SELL" in str(h.get("action", "")).upper()]
    buy_records = [h for h in pf_history if "BUY" in str(h.get("action", "")).upper()]
    total_realized_pnl_pf = sum(float(h.get("pnl", 0.0) or 0.0) for h in sell_records)
    live_equity = float(pf.get("cash", 0.0)) + total_positions_value
    if engine.sync_portfolio_snapshot(pf, live_equity=live_equity):
        status = engine.get_status()
    total_net_pnl = total_realized_pnl_pf + total_unrealized_pnl
    unreal_total_pct = (total_unrealized_pnl / total_invested_cost * 100.0) if total_invested_cost > 0 else 0.0

    # Bandeau KPI Temps Réel (2 rangées claires)
    k1, k2, k3, k4 = st.columns(4)
    state_label = "🟢 ACTIF" if (status["is_running"] and not status["is_paused"]) else ("⏸️ PAUSE" if status["is_paused"] else "🔴 ARRÊTÉ")
    k1.metric("Statut Moteur", state_label, delta=f"Cycle #{status['cycle_count']}")
    k2.metric("Cash Disponible", f"{pf.get('cash', 0.0):,.2f} $")
    k3.metric("Équité Live Totale", f"{live_equity:,.2f} $", delta=f"{len(live_pos_rows)} position(s)")
    k4.metric("Ordres (Achats / Ventes)", f"{len(buy_records)} / {len(sell_records)}", delta=f"Session auto: {status['total_buys']}/{status['total_sells']}")

    p1_kpi, p2_kpi, p3_kpi, p4_kpi = st.columns(4)
    p1_kpi.metric("Gain / Perte Latent (Live)", f"{total_unrealized_pnl:+,.2f} $", delta=f"{unreal_total_pct:+.2f}%")
    p2_kpi.metric("Gain / Perte Réalisé (Ventes)", f"{total_realized_pnl_pf:+,.2f} $", delta=f"Auto: {status['realized_pnl']:+,.2f} $")
    p3_kpi.metric("Résultat Total Net (Gains/Pertes)", f"{total_net_pnl:+,.2f} $", delta="Latent + Réalisé", delta_color="normal" if total_net_pnl >= 0 else "inverse")
    win_sells = sum(1 for h in sell_records if float(h.get("pnl", 0.0) or 0.0) > 0)
    win_rate_pct = (win_sells / len(sell_records) * 100.0) if sell_records else 0.0
    p4_kpi.metric("Taux de Ventes Gagnantes", f"{win_rate_pct:.1f}%", delta=f"{win_sells}/{len(sell_records)} ventes")

    if status.get("drawdown_halted"):
        st.error(f"🚨 Coupe-circuit Drawdown actif ({status['drawdown_pct']:.2f}%) : nouveaux achats suspendus.")
    if status.get("manual_intervention_required") or not status.get("reconciliation_ok", True):
        manual_alerts = status.get("manual_intervention_alerts") or []
        alert_lines = [
            f"• **{a.get('symbol') or 'COMPTE'}** ({a.get('action', 'ALERTE')}) : {a.get('details', a.get('title', ''))}"
            for a in manual_alerts[:5]
        ]
        if not alert_lines and status.get("reconciliation_error"):
            alert_lines.append(f"• {status['reconciliation_error']}")
        col_man_msg, col_man_btn = st.columns([4, 1.3])
        col_man_msg.error(
            "🛑 **Réconciliation Alpaca / Intervention manuelle potentiellement requise** "
            "(nouveaux achats suspendus par sécurité) :\n" + "\n".join(alert_lines)
        )
        if col_man_btn.button("✅ Acquitter (vérifié sur Alpaca)", key="btn_ack_manual_alpaca"):
            engine.clear_manual_intervention()
            st.rerun()
    if status.get("market_regime"):
        st.caption(
            f"🏛️ **Régime de Marché (SPY/VIX)** : `{status['market_regime']}` • "
            f"**Allocation effective / position** : `{status.get('effective_position_pct', position_size_pct):.1f}%`"
        )
    if status.get("last_error"):
        st.warning(f"⚠️ Dernière erreur moteur : {status['last_error']}")

    notif_summary = status.get("notifications", {}) or {}
    saved_notif = load_notification_config()
    active_ch = notif_summary.get("active_channels") or saved_notif.active_channels()
    notif_badge = (
        f"🟢 ACTIF ({', '.join(c.upper() for c in active_ch)})"
        if saved_notif.enabled and active_ch
        else ("🟡 ACTIVÉ (configurer un canal)" if saved_notif.enabled else "⚪ INACTIF")
    )
    with st.expander(f"🔔 Notifications Temps Réel (Telegram & Email SMTP) — {notif_badge}", expanded=False):
        n_top1, n_top2, n_top3, n_top4, n_top5 = st.columns([1.6, 1, 1.2, 1.3, 1.3])
        notif_enabled = n_top1.checkbox(
            "Activer les notifications temps réel",
            value=bool(saved_notif.enabled),
            key="notif_master_enabled",
        )
        notif_buy = n_top2.checkbox("🟢 Achats", value=bool(saved_notif.notify_on_buy), key="notif_evt_buy")
        notif_sell = n_top3.checkbox("🔴 Ventes / Kill-Switch", value=bool(saved_notif.notify_on_sell), key="notif_evt_sell")
        notif_prot = n_top4.checkbox("🛡️ Protections (VIX/DD/BE)", value=bool(saved_notif.notify_on_protection), key="notif_evt_prot")
        notif_dry = n_top5.checkbox("🧪 Inclure [DRY-RUN]", value=bool(saved_notif.notify_in_dry_run), key="notif_evt_dry")

        col_tg, col_mail = st.columns(2)
        with col_tg:
            st.markdown("**📱 Telegram Bot (Mobile instantané)**")
            tg_enabled = st.checkbox("Activer Telegram", value=bool(saved_notif.telegram_enabled), key="notif_tg_enabled")
            tg_token = st.text_input(
                "Bot Token Telegram (@BotFather)",
                value=str(saved_notif.telegram_bot_token or ""),
                type="password",
                key="notif_tg_token",
                help="Obtenez un token gratuit via @BotFather (/newbot) sur Telegram.",
            )
            pending_cid = st.session_state.pop("pending_notif_tg_chat_id", None)
            if pending_cid:
                st.session_state["notif_tg_chat_id"] = pending_cid
            tg_chat_id = st.text_input(
                "Chat ID Telegram",
                value=str(saved_notif.telegram_chat_id or ""),
                key="notif_tg_chat_id",
                help="Démarrez (/start) votre bot puis cliquez sur 'Détecter mon Chat ID' ci-dessous.",
            )
            if st.button("🔍 Détecter mon Chat ID", use_container_width=True, key="btn_detect_tg_chat_id"):
                ok_cid, found_cid, cid_msg = detect_telegram_chat_id(tg_token)
                if ok_cid:
                    st.session_state["pending_notif_tg_chat_id"] = found_cid
                    st.session_state["notif_tg_detect_feedback"] = ("success", cid_msg)
                    st.rerun()
                else:
                    st.session_state["notif_tg_detect_feedback"] = ("warning", cid_msg)
            detect_fb = st.session_state.pop("notif_tg_detect_feedback", None)
            if detect_fb:
                fb_lvl, fb_txt = detect_fb
                if fb_lvl == "success":
                    st.success(fb_txt)
                else:
                    st.warning(fb_txt)

        with col_mail:
            st.markdown("**📧 Email (SMTP TLS / SSL)**")
            mail_enabled = st.checkbox("Activer Email (SMTP)", value=bool(saved_notif.email_enabled), key="notif_mail_enabled")
            m1, m2, m3 = st.columns([2, 1, 1])
            smtp_host = m1.text_input("Serveur SMTP", value=str(saved_notif.smtp_host or "smtp.gmail.com"), key="notif_smtp_host")
            smtp_port = m2.number_input("Port", min_value=1, max_value=65535, value=int(saved_notif.smtp_port or 587), step=1, key="notif_smtp_port")
            smtp_tls = m3.checkbox("STARTTLS", value=bool(saved_notif.smtp_use_tls), key="notif_smtp_tls")
            m4, m5 = st.columns(2)
            smtp_user = m4.text_input("Identifiant SMTP", value=str(saved_notif.smtp_username or ""), key="notif_smtp_user")
            smtp_pass = m5.text_input("Mot de passe d'application", value=str(saved_notif.smtp_password or ""), type="password", key="notif_smtp_pass")
            m6, m7 = st.columns(2)
            email_from = m6.text_input("Expéditeur (From)", value=str(saved_notif.email_from or ""), key="notif_email_from")
            email_to = m7.text_input("Destinataire(s) (To)", value=str(saved_notif.email_to or ""), key="notif_email_to", help="Séparez plusieurs adresses par une virgule.")

        notif_cfg_ui = NotificationConfig(
            enabled=bool(notif_enabled),
            telegram_enabled=bool(tg_enabled),
            telegram_bot_token=str(tg_token or "").strip(),
            telegram_chat_id=str(tg_chat_id or "").strip(),
            email_enabled=bool(mail_enabled),
            smtp_host=str(smtp_host or "").strip(),
            smtp_port=int(smtp_port),
            smtp_use_tls=bool(smtp_tls),
            smtp_username=str(smtp_user or "").strip(),
            smtp_password=str(smtp_pass or ""),
            email_from=str(email_from or "").strip(),
            email_to=str(email_to or "").strip(),
            notify_on_buy=bool(notif_buy),
            notify_on_sell=bool(notif_sell),
            notify_on_protection=bool(notif_prot),
            notify_in_dry_run=bool(notif_dry),
        )

        nb1, nb2 = st.columns(2)
        if nb1.button("💾 Enregistrer & Appliquer à chaud", use_container_width=True, key="btn_save_notif_cfg"):
            save_notification_config(notif_cfg_ui)
            engine.update_notification_config(notif_cfg_ui, persist=True)
            st.success("✅ Configuration des notifications enregistrée et appliquée au moteur temps réel.")
        if nb2.button("🧪 Envoyer une notification de test", use_container_width=True, key="btn_test_notif_cfg"):
            save_notification_config(notif_cfg_ui)
            engine.update_notification_config(notif_cfg_ui, persist=True)
            with st.spinner("Envoi du test sur les canaux actifs..."):
                test_results = engine.test_notifications(notif_cfg_ui)
            for ch_name, (ok_ch, detail_ch) in test_results.items():
                if ok_ch:
                    st.success(f"✅ [{ch_name.upper()}] {detail_ch}")
                else:
                    st.error(f"❌ [{ch_name.upper()}] {detail_ch}")

    tab_pos, tab_anim, tab_rank, tab_trades, tab_logs, tab_notif = st.tabs([
        "📊 Positions Live (Cours, PRU, SL, TP, PnL)",
        "🎬 Animation Graphique Live & Gains/Pertes",
        "🏆 Classement IA (Dernier Scan)",
        "📜 Historique Achats & Ventes",
        "🖥️ Journal d'Exécution (Logs)",
        "🔔 Journal Notifications",
    ])

    with tab_pos:
        _pending_alpaca_orders = []
        _alp_pos_broker = None
        try:
            _alp_pos_broker = get_global_alpaca_broker()
            if _alp_pos_broker.is_active():
                _ok_po, _oo_po, _ = _alp_pos_broker.get_open_orders_summary()
                if _ok_po and isinstance(_oo_po, dict):
                    _pending_alpaca_orders = list(_oo_po.get("open_orders") or [])
        except Exception:
            _pending_alpaca_orders = []

        if live_pos_rows:
            df_live = pd.DataFrame(live_pos_rows)

            def _color_pnl(val):
                try:
                    v = float(val)
                    if v > 0:
                        return "color: #00ff88; font-weight: 700;"
                    if v < 0:
                        return "color: #ff4b4b; font-weight: 700;"
                except Exception:
                    pass
                return ""

            def _fmt_qty(val):
                try:
                    f = float(val)
                    return f"{int(f)}" if f.is_integer() else f"{f:.2f}"
                except Exception:
                    return str(val)

            styled_live = (
                df_live.style
                .map(_color_pnl, subset=["Gain/Perte ($)", "Gain/Perte (%)"])
                .format(
                    {
                        "Quantité": _fmt_qty,
                        "PRU ($)": "{:.2f}",
                        "Cours Live ($)": "{:.2f}",
                        "Stop-Loss ($)": lambda v: f"{v:.2f}" if pd.notna(v) else "—",
                        "Take-Profit ($)": lambda v: f"{v:.2f}" if pd.notna(v) else "—",
                        "Valeur Live ($)": "{:,.2f}",
                        "Gain/Perte ($)": "{:+.2f}",
                        "Gain/Perte (%)": "{:+.2f}%",
                        "Marge SL (%)": lambda v: f"{v:.2f}%" if pd.notna(v) else "—",
                        "Cible TP (%)": lambda v: f"{v:.2f}%" if pd.notna(v) else "—",
                    },
                    na_rep="—",
                )
            )
            try:
                _live_col_cfg = {"Symbole": st.column_config.TextColumn("Symbole", pinned=True)}
            except Exception:
                _live_col_cfg = None
            st.dataframe(styled_live, use_container_width=True, hide_index=True, column_config=_live_col_cfg)

            # Graphique comparatif Cours Live vs PRU / Stop-Loss / Take-Profit
            fig_levels = go.Figure()
            syms_lbl = [r["Symbole"] for r in live_pos_rows]
            fig_levels.add_trace(go.Bar(
                name="PRU ($)", x=syms_lbl, y=[r["PRU ($)"] for r in live_pos_rows],
                marker_color="rgba(148, 163, 184, 0.55)",
            ))
            fig_levels.add_trace(go.Bar(
                name="Cours Live ($)", x=syms_lbl, y=[r["Cours Live ($)"] for r in live_pos_rows],
                marker_color=["#00ff88" if r["Gain/Perte ($)"] >= 0 else "#ff4b4b" for r in live_pos_rows],
                text=[f"{r['Cours Live ($)']:.2f} $ ({r['Gain/Perte (%)']:+.1f}%)" for r in live_pos_rows],
                textposition="outside",
            ))
            sl_vals = [r["Stop-Loss ($)"] for r in live_pos_rows]
            tp_vals = [r["Take-Profit ($)"] for r in live_pos_rows]
            if any(v is not None for v in sl_vals):
                fig_levels.add_trace(go.Scatter(
                    name="🛑 Stop-Loss ($)", x=syms_lbl, y=sl_vals,
                    mode="markers", marker=dict(symbol="triangle-down", size=14, color="#ff4b4b", line=dict(color="white", width=1)),
                ))
            if any(v is not None for v in tp_vals):
                fig_levels.add_trace(go.Scatter(
                    name="🎯 Take-Profit ($)", x=syms_lbl, y=tp_vals,
                    mode="markers", marker=dict(symbol="triangle-up", size=14, color="#00ff88", line=dict(color="white", width=1)),
                ))
            fig_levels.update_layout(
                title="Cours Temps Réel vs PRU, Stop-Loss & Take-Profit",
                barmode="group", template="plotly_dark", height=380,
                yaxis_title="Prix ($)", legend=dict(orientation="h", y=1.12),
            )
            st.plotly_chart(fig_levels, use_container_width=True)
        else:
            if _pending_alpaca_orders:
                st.info(
                    f"⏳ Aucune position encore exécutée en portefeuille, mais **{len(_pending_alpaca_orders)} ordre(s)** "
                    "sont actuellement **en attente sur Alpaca** (exécution automatique dès l'ouverture du marché US : 15h30–22h00 heure de Paris)."
                )
            else:
                st.info("Aucune position ouverte actuellement dans le portefeuille.")

        if _pending_alpaca_orders and _alp_pos_broker is not None:
            st.markdown("---")
            po_h1, po_h2 = st.columns([3, 1.4])
            with po_h1:
                st.markdown(f"#### ⏳ Ordres en attente sur Alpaca ({len(_pending_alpaca_orders)})")
                st.caption(
                    "Ordres transmis au broker et en file d'attente (statut accepted / new / pending_new). "
                    "Aucun doublon ne sera renvoyé tant qu'ils restent ouverts."
                )
            with po_h2:
                if st.button("🗑️ Annuler les ordres en attente", use_container_width=True, key="auto_pos_cancel_open_alpaca"):
                    _ok_c_po, _msg_c_po = _alp_pos_broker.cancel_all_orders(source="AUTOPILOT_POSITIONS")
                    if _ok_c_po:
                        st.success(_msg_c_po)
                        st.rerun()
                    else:
                        st.error(_msg_c_po)

            def _fmt_pending_qty(val):
                try:
                    q_f = float(val or 0.0)
                    return int(q_f) if q_f.is_integer() else round(q_f, 4)
                except Exception:
                    return val

            pending_rows = []
            for _po in _pending_alpaca_orders:
                pending_rows.append({
                    "Date": str(_po.get("submitted_at") or _po.get("created_at") or "")[:19].replace("T", " "),
                    "Sens": "🟢 BUY" if _po.get("side") == "buy" else "🔴 SELL",
                    "Symbole": str(_po.get("symbol") or ""),
                    "Quantité": _fmt_pending_qty(_po.get("qty")),
                    "Exécutée": _fmt_pending_qty(_po.get("filled_qty", 0.0)),
                    "Type": str(_po.get("type") or "market").upper(),
                    "Validité": str(_po.get("time_in_force") or "day").upper(),
                    "Statut": str(_po.get("status") or "").upper(),
                    "Order ID": str(_po.get("id") or "")[:12],
                })
            st.dataframe(pd.DataFrame(pending_rows), use_container_width=True, hide_index=True)

        eq_hist = status.get("equity_history", [])
        if len(eq_hist) >= 2:
            df_eq = pd.DataFrame(eq_hist)
            fig_eq = go.Figure()
            fig_eq.add_trace(go.Scatter(x=df_eq["time"], y=df_eq["equity"], mode="lines+markers", name="Équité Totale ($)", line=dict(color="#00ff88", width=2)))
            fig_eq.add_trace(go.Scatter(x=df_eq["time"], y=df_eq["cash"], mode="lines", name="Cash ($)", line=dict(color="#00d2ff", dash="dot")))
            fig_eq.update_layout(title="Courbe d'Équité de la Session Automatique", template="plotly_dark", height=330)
            st.plotly_chart(fig_eq, use_container_width=True)

    with tab_anim:
        st.markdown("#### 🎬 Radar Animé : Trajectoire du Cours Live entre Stop-Loss, PRU et Take-Profit")
        if live_pos_rows:
            # Animation Plotly : fait glisser chaque action du PRU (0%) vers son Cours Live actuel sur l'échelle [SL -> TP]
            n_frames = 12
            radar_syms = [r["Symbole"] for r in live_pos_rows]
            base_sl = []
            base_tp = []
            base_pru = []
            base_live = []
            for r in live_pos_rows:
                pru_v = r["PRU ($)"]
                live_v = r["Cours Live ($)"]
                sl_v = r["Stop-Loss ($)"] if r["Stop-Loss ($)"] is not None else round(pru_v * 0.95, 2)
                tp_v = r["Take-Profit ($)"] if r["Take-Profit ($)"] is not None else round(pru_v * 1.10, 2)
                base_pru.append(pru_v)
                base_live.append(live_v)
                base_sl.append(sl_v)
                base_tp.append(tp_v)

            # Normalisation en % de progression entre SL (0%) et TP (100%) pour comparer toutes les actions sur une même piste animée
            def _norm_pos(val, sl_v, tp_v):
                span = max(tp_v - sl_v, 1e-6)
                return max(-15.0, min(115.0, (val - sl_v) / span * 100.0))

            pru_norm = [_norm_pos(base_pru[i], base_sl[i], base_tp[i]) for i in range(len(live_pos_rows))]
            live_norm = [_norm_pos(base_live[i], base_sl[i], base_tp[i]) for i in range(len(live_pos_rows))]

            frames_radar = []
            for step in range(n_frames + 1):
                alpha = step / n_frames
                curr_x = [pru_norm[i] + alpha * (live_norm[i] - pru_norm[i]) for i in range(len(live_pos_rows))]
                curr_px = [base_pru[i] + alpha * (base_live[i] - base_pru[i]) for i in range(len(live_pos_rows))]
                curr_pnl = [(curr_px[i] - base_pru[i]) * live_pos_rows[i]["Quantité"] for i in range(len(live_pos_rows))]
                colors = ["#00ff88" if curr_pnl[i] >= 0 else "#ff4b4b" for i in range(len(live_pos_rows))]
                frames_radar.append(go.Frame(
                    name=f"t{step}",
                    data=[
                        go.Bar(
                            y=radar_syms, x=curr_x, orientation="h",
                            marker_color=colors,
                            text=[f"Live: {curr_px[i]:.2f}$ | PnL: {curr_pnl[i]:+.1f}$" for i in range(len(live_pos_rows))],
                            textposition="auto",
                        )
                    ],
                ))

            fig_radar = go.Figure(
                data=[
                    go.Bar(
                        name="Cours Live (Progression SL → TP)",
                        y=radar_syms, x=live_norm, orientation="h",
                        marker_color=["#00ff88" if r["Gain/Perte ($)"] >= 0 else "#ff4b4b" for r in live_pos_rows],
                        text=[f"Live: {r['Cours Live ($)']:.2f}$ | PnL: {r['Gain/Perte ($)']:+.1f}$ ({r['Gain/Perte (%)']:+.1f}%)" for r in live_pos_rows],
                        textposition="auto",
                    ),
                    go.Scatter(
                        name="PRU (Prix d'Entrée)",
                        y=radar_syms, x=pru_norm, mode="markers",
                        marker=dict(symbol="diamond", size=13, color="#38bdf8", line=dict(color="white", width=1.5)),
                    ),
                ],
                frames=frames_radar,
            )
            fig_radar.add_vline(x=0, line_dash="dash", line_color="#ff4b4b", annotation_text="🛑 STOP-LOSS (0%)")
            fig_radar.add_vline(x=100, line_dash="dash", line_color="#00ff88", annotation_text="🎯 TAKE-PROFIT (100%)")
            fig_radar.update_layout(
                title="Animation : Déplacement du Cours (PRU → Live) entre Stop-Loss et Take-Profit",
                template="plotly_dark",
                height=max(300, 75 * len(live_pos_rows) + 140),
                xaxis=dict(title="Position sur le corridor Stop-Loss (0%) → Take-Profit (100%)", range=[-18, 122]),
                updatemenus=[{
                    "type": "buttons", "showactive": False, "x": 0.0, "y": 1.18, "xanchor": "left",
                    "buttons": [
                        {"label": "▶️ Animer PRU → Live", "method": "animate", "args": [None, {"frame": {"duration": 90, "redraw": True}, "fromcurrent": False, "transition": {"duration": 50}}]},
                        {"label": "⏸️ Pause", "method": "animate", "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]},
                    ],
                }],
            )
            st.plotly_chart(fig_radar, use_container_width=True)
        else:
            st.info("Ouvrez au moins une position (ou lancez un cycle automatique) pour visualiser le radar animé SL / PRU / TP.")

        st.markdown("#### 📈 Animation des Gains & Pertes Cumulés (Achats & Ventes)")
        if sell_records:
            df_sells = pd.DataFrame(sell_records).copy()
            df_sells["pnl"] = pd.to_numeric(df_sells.get("pnl", 0.0), errors="coerce").fillna(0.0)
            df_sells["cum_pnl"] = df_sells["pnl"].cumsum()
            df_sells["trade_idx"] = [f"#{i+1} {r.get('ticker', '')}" for i, (_, r) in enumerate(df_sells.iterrows())]

            frames_pnl = []
            for k in range(1, len(df_sells) + 1):
                sub = df_sells.iloc[:k]
                frames_pnl.append(go.Frame(
                    name=f"trade_{k}",
                    data=[
                        go.Bar(
                            x=sub["trade_idx"], y=sub["pnl"],
                            marker_color=["#00ff88" if v >= 0 else "#ff4b4b" for v in sub["pnl"]],
                            name="PnL par Vente ($)",
                        ),
                        go.Scatter(
                            x=sub["trade_idx"], y=sub["cum_pnl"],
                            mode="lines+markers", line=dict(color="#00d2ff", width=3),
                            name="Gain/Perte Cumulé ($)",
                        ),
                    ],
                ))

            fig_pnl_anim = go.Figure(
                data=[
                    go.Bar(
                        x=df_sells["trade_idx"], y=df_sells["pnl"],
                        marker_color=["#00ff88" if v >= 0 else "#ff4b4b" for v in df_sells["pnl"]],
                        name="PnL par Vente ($)",
                    ),
                    go.Scatter(
                        x=df_sells["trade_idx"], y=df_sells["cum_pnl"],
                        mode="lines+markers", line=dict(color="#00d2ff", width=3),
                        name="Gain/Perte Cumulé ($)",
                    ),
                ],
                frames=frames_pnl,
            )
            fig_pnl_anim.add_hline(y=0, line_dash="dot", line_color="gray")
            fig_pnl_anim.update_layout(
                title="Replay Animé des Gains / Pertes Réalisés par Vente & Cumul Total",
                template="plotly_dark", height=380,
                yaxis_title="Résultat ($)",
                updatemenus=[{
                    "type": "buttons", "showactive": False, "x": 0.0, "y": 1.16, "xanchor": "left",
                    "buttons": [
                        {"label": "▶️ Rejouer les Gains/Pertes", "method": "animate", "args": [None, {"frame": {"duration": 350, "redraw": True}, "fromcurrent": False}]},
                        {"label": "⏸️ Pause", "method": "animate", "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]},
                    ],
                }],
            )
            st.plotly_chart(fig_pnl_anim, use_container_width=True)
        else:
            st.info("Aucune vente clôturée pour le moment : l'animation des gains/pertes réalisés s'affichera dès la première vente.")

        # Bilan consolidé par action (Achats, Ventes, PnL Réalisé, PnL Latent, Total Net)
        per_ticker = {}
        for h in pf_history:
            tk = h.get("ticker", "N/A")
            rec = per_ticker.setdefault(tk, {"Symbole": tk, "Achats": 0, "Ventes": 0, "PnL Réalisé ($)": 0.0, "PnL Latent ($)": 0.0})
            act = str(h.get("action", "")).upper()
            if "BUY" in act:
                rec["Achats"] += 1
            elif "SELL" in act:
                rec["Ventes"] += 1
                rec["PnL Réalisé ($)"] += float(h.get("pnl", 0.0) or 0.0)
        for r in live_pos_rows:
            tk = r["Symbole"]
            rec = per_ticker.setdefault(tk, {"Symbole": tk, "Achats": 0, "Ventes": 0, "PnL Réalisé ($)": 0.0, "PnL Latent ($)": 0.0})
            rec["PnL Latent ($)"] = r["Gain/Perte ($)"]
        if per_ticker:
            summary_rows = []
            for rec in per_ticker.values():
                rec["PnL Réalisé ($)"] = round(rec["PnL Réalisé ($)"], 2)
                rec["PnL Latent ($)"] = round(rec["PnL Latent ($)"], 2)
                rec["Résultat Total ($)"] = round(rec["PnL Réalisé ($)"] + rec["PnL Latent ($)"], 2)
                summary_rows.append(rec)
            st.markdown("#### 🧾 Bilan Gains / Pertes par Action (Achats + Ventes)")
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    with tab_rank:
        rankings = status.get("last_rankings", [])
        if rankings:
            st.dataframe(pd.DataFrame(rankings), use_container_width=True, hide_index=True)
        else:
            st.info("Aucun scan effectué pour l'instant. Lancez le Mode Automatique ou cliquez sur 'Exécuter 1 Cycle'.")

    with tab_trades:
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            st.markdown("**⚡ Ordres de la Session Automatique**")
            events = status.get("trade_events", [])
            if events:
                df_ev = pd.DataFrame(events[::-1])
                st.dataframe(df_ev, use_container_width=True, hide_index=True)
                st.download_button(
                    "📥 Exporter les Trades Auto (CSV)",
                    data=df_ev.to_csv(index=False).encode("utf-8"),
                    file_name="autopilot_trades.csv",
                    mime="text/csv",
                    key="dl_auto_trades",
                )
            else:
                st.info("Aucun ordre exécuté par la session automatique en cours.")
        with col_t2:
            st.markdown("**📒 Historique Complet Portefeuille (Achats & Ventes)**")
            if pf_history:
                df_hist_all = pd.DataFrame(pf_history[::-1])
                st.dataframe(df_hist_all, use_container_width=True, hide_index=True)
                st.download_button(
                    "📥 Exporter Historique Complet (CSV)",
                    data=df_hist_all.to_csv(index=False).encode("utf-8"),
                    file_name="portfolio_trades_history.csv",
                    mime="text/csv",
                    key="dl_pf_trades_all",
                )
            else:
                st.info("Aucun historique de transaction dans le portefeuille.")

    with tab_logs:
        logs = status.get("logs", [])
        if logs:
            df_logs = pd.DataFrame(logs[::-1])
            st.dataframe(df_logs, use_container_width=True, hide_index=True)
            st.download_button(
                "📥 Exporter les Logs (CSV)",
                data=df_logs.to_csv(index=False).encode("utf-8"),
                file_name="autopilot_logs.csv",
                mime="text/csv",
                key="dl_auto_logs",
            )
        else:
            st.info("Journal vide.")

    with tab_notif:
        n_sent = int(notif_summary.get("sent_count", 0) or 0)
        n_fail = int(notif_summary.get("failed_count", 0) or 0)
        nc1, nc2, nc3 = st.columns(3)
        nc1.metric("Statut Notifications", notif_badge)
        nc2.metric("Notifications Envoyées", n_sent)
        nc3.metric("Échecs d'Envoi", n_fail)
        notif_hist = notif_summary.get("history", []) or []
        if notif_hist:
            st.dataframe(pd.DataFrame(notif_hist), use_container_width=True, hide_index=True)
        else:
            st.info("Aucune notification envoyée pour le moment. Configurez Telegram ou Email ci-dessus et testez avec 🧪.")

    # Auto-refresh optionnel pour suivre les cours et animations en temps réel
    auto_refresh = st.checkbox(
        "🔄 Rafraîchissement automatique en temps réel (toutes les 15s)",
        value=False,
        key="auto_refresh_dashboard",
    )
    if auto_refresh:
        time.sleep(15)
        st.rerun()


# --- IMPORTATEUR DE WATCHLISTS CSV (CONFORMITÉ & TRADUCTION AUTO) ---
_HAS_ST_DIALOG = hasattr(st, "dialog")


def _sync_custom_watchlists_state():
    """Synchronise les watchlists CSV importées en session dans MAJOR_STOCKS et PREDEFINED_PORTFOLIOS."""
    custom_stocks = st.session_state.get("custom_major_stocks", {})
    if custom_stocks:
        MAJOR_STOCKS.update(custom_stocks)
    custom_pfs = st.session_state.get("custom_portfolios", {})
    if custom_pfs:
        PREDEFINED_PORTFOLIOS.update(custom_pfs)


def _render_watchlist_import_body(target_context="sidebar"):
    """Contenu de la fenêtre de sélection, vérification et traduction des watchlists CSV."""
    st.caption(
        "Sélectionnez un ou plusieurs fichiers Watchlist (.csv) depuis votre répertoire. "
        "Chaque fichier est vérifié et traduit automatiquement au format de l'application (Yahoo Finance / WatchList)."
    )

    uploaded_files = st.file_uploader(
        "Sélectionner un ou plusieurs fichiers Watchlist (.csv)",
        type=["csv"],
        accept_multiple_files=True,
        key=f"csv_wl_uploader_{target_context}",
    )

    import_mode = st.radio(
        "Mode de chargement",
        [
            "🔄 Alternative (remplacer la sélection actuelle)",
            "➕ Complément (ajouter aux actions actuelles)",
        ],
        horizontal=True,
        key=f"csv_wl_mode_{target_context}",
    )

    save_to_disk = st.checkbox(
        "💾 Enregistrer la watchlist traduite dans le dossier WatchList/",
        value=True,
        key=f"csv_wl_save_{target_context}",
    )

    if not uploaded_files:
        st.info("Cliquez sur **Browse files** pour ouvrir l'explorateur et sélectionner vos fichiers CSV.")
        return

    valid_results = []
    for up_file in uploaded_files:
        res = parse_and_validate_watchlist_csv(up_file, up_file.name)
        if res["is_valid"]:
            valid_results.append((up_file.name, res))
            conv_msg = ""
            if res["conversions"]:
                sample_conv = ", ".join(f"`{r}` → `{c}`" for r, c in res["conversions"][:4])
                more = f" (+{len(res['conversions']) - 4})" if len(res["conversions"]) > 4 else ""
                conv_msg = f" | Traduction : {sample_conv}{more}"
            st.success(
                f"✅ **{up_file.name}** — **{len(res['stocks'])}** tickers valides "
                f"({res['format_detected']}){conv_msg}"
            )
            for w in res["warnings"]:
                st.warning(f"⚠️ {up_file.name} : {w}")
            with st.expander(f"Aperçu traduit : {up_file.name} ({len(res['entries'])} lignes)"):
                preview_df = pd.DataFrame([
                    {
                        "Nom": e["name"],
                        "Symbole brut": e["raw_symbol"],
                        "Symbole traduit (Yahoo)": e["symbol"],
                        "Bourse": e["exchange"],
                    }
                    for e in res["entries"]
                ])
                st.dataframe(preview_df, use_container_width=True, hide_index=True)
        else:
            err_txt = " ; ".join(res["errors"]) if res["errors"] else "Format non reconnu."
            st.error(f"❌ **{up_file.name}** — Fichier non conforme : {err_txt}")

    if not valid_results:
        st.warning("Aucun fichier conforme à charger. Vérifiez que votre CSV contient une colonne Symbol/Symbole/Ticker.")
        return

    if st.button(
        f"✅ Charger {len(valid_results)} watchlist(s) ({sum(len(r['stocks']) for _, r in valid_results)} tickers)",
        type="primary",
        use_container_width=True,
        key=f"csv_wl_apply_{target_context}",
    ):
        custom_stocks = st.session_state.setdefault("custom_major_stocks", {})
        custom_pfs = st.session_state.setdefault("custom_portfolios", {})

        all_imported_stocks = []
        saved_count = 0

        for _, res in valid_results:
            custom_stocks.update(res["major_stocks_map"])
            MAJOR_STOCKS.update(res["major_stocks_map"])
            custom_pfs[res["list_name"]] = list(res["stocks"])
            PREDEFINED_PORTFOLIOS[res["list_name"]] = list(res["stocks"])

            for s in res["stocks"]:
                if s not in all_imported_stocks:
                    all_imported_stocks.append(s)

            if save_to_disk:
                ok_save, _ = save_translated_watchlist_csv(res["translated_csv"], res["clean_filename"])
                if ok_save:
                    saved_count += 1

        if len(valid_results) == 1:
            target_pf_name = valid_results[0][1]["list_name"]
        else:
            target_pf_name = f"📂 Import combiné ({len(valid_results)} fichiers)"
            custom_pfs[target_pf_name] = list(all_imported_stocks)
            PREDEFINED_PORTFOLIOS[target_pf_name] = list(all_imported_stocks)

        if import_mode.startswith("🔄"):
            st.session_state[f"pending_pf_{target_context}"] = target_pf_name
            st.session_state[f"wl_complement_{target_context}"] = []
        else:
            existing_comp = list(st.session_state.get(f"wl_complement_{target_context}", []))
            for s in all_imported_stocks:
                if s not in existing_comp:
                    existing_comp.append(s)
            st.session_state[f"wl_complement_{target_context}"] = existing_comp

        st.session_state[f"wl_version_{target_context}"] = st.session_state.get(f"wl_version_{target_context}", 0) + 1
        st.session_state[f"wl_fallback_open_{target_context}"] = False

        save_note = f" ({saved_count} enregistrée(s) dans WatchList/)" if save_to_disk and saved_count else ""
        st.toast(f"✅ {len(all_imported_stocks)} ticker(s) chargé(s){save_note}", icon="📂")
        st.rerun()


if _HAS_ST_DIALOG:
    @st.dialog("📂 Importer des Watchlists CSV", width="large")
    def _watchlist_import_modal(target_context="sidebar"):
        _render_watchlist_import_body(target_context)
else:
    def _watchlist_import_modal(target_context="sidebar"):
        st.session_state[f"wl_fallback_open_{target_context}"] = True


def _render_link_btn(label, url, use_container_width=True):
    """Affiche un bouton ouvrant une URL externe dans un nouvel onglet."""
    if hasattr(st, "link_button"):
        st.link_button(label, url, use_container_width=use_container_width)
    else:
        st.markdown(f"[{label}]({url})")


def page_alpaca_broker():
    st.title("🦙 Alpaca Broker — Miroir Temps Réel & Exécution API")
    st.markdown(
        "Connectez votre compte **Alpaca Markets** (Paper Fictif à **100 000 €** ou Live) pour "
        "exécuter tous vos **achats et ventes** (en mode **Manuel** et **Automatique**) directement via l'API Alpaca "
        "et consulter ici le **miroir temps réel** de votre portefeuille."
    )

    broker = get_global_alpaca_broker()
    saved_cfg = load_alpaca_config()
    eff_cfg = saved_cfg.resolve_with_env()

    # -------------------------------------------------------------------------
    # Accès direct à Alpaca.com avec les identifiants utilisateur
    # -------------------------------------------------------------------------
    st.subheader("🌐 Accès Direct au Site Alpaca.com")
    l1, l2, l3 = st.columns(3)
    with l1:
        _render_link_btn("📊 Ouvrir mon Dashboard Alpaca", eff_cfg.dashboard_url())
    with l2:
        _render_link_btn("🔐 Connexion Alpaca (Mes identifiants)", eff_cfg.login_url())
    with l3:
        _render_link_btn("🌐 Site officiel alpaca.com", eff_cfg.website_url())

    # -------------------------------------------------------------------------
    # Configuration API Alpaca & Initialisation 100 000 € fictifs
    # -------------------------------------------------------------------------
    cfg_badge = (
        f"🟢 ACTIF ({'PAPER FICTIF' if eff_cfg.paper else 'LIVE RÉEL'})"
        if eff_cfg.is_active()
        else ("🟡 CLÉS SAISIES (inactif)" if eff_cfg.is_configured() else "⚪ NON CONFIGURÉ")
    )
    with st.expander(f"🔑 Connexion API Alpaca & Initialisation 100 000 € — {cfg_badge}", expanded=not eff_cfg.is_configured()):
        top1, top2 = st.columns([1.4, 1.6])
        alp_enabled = top1.checkbox(
            "Activer Alpaca pour tous les achats & ventes (Manuel + Autopilot)",
            value=bool(saved_cfg.enabled),
            key="alpaca_cfg_enabled",
            help="Lorsque cette case est cochée, tous les ordres d'achat et de vente du robot passent par l'API Alpaca.",
        )
        mode_opts = [
            "🧪 Compte Fictif (Paper Trading — Recommandé)",
            "💼 Compte Réel (Live Trading)",
        ]
        mode_choice = top2.radio(
            "Environnement Alpaca",
            options=mode_opts,
            index=0 if saved_cfg.paper else 1,
            horizontal=True,
            key="alpaca_cfg_mode",
        )
        is_paper_mode = mode_choice.startswith("🧪")
        if not is_paper_mode:
            st.warning("⚠️ Mode **LIVE (Argent Réel)** sélectionné : vérifiez attentivement vos paramètres de risque.")

        c_k1, c_k2 = st.columns(2)
        api_key_in = c_k1.text_input(
            "API Key ID (Alpaca)",
            value=str(saved_cfg.api_key or ""),
            key="alpaca_cfg_api_key",
            help="Récupérez votre Key ID dans Alpaca Paper Dashboard -> API Keys.",
        )
        secret_key_in = c_k2.text_input(
            "API Secret Key (Alpaca)",
            value=str(saved_cfg.secret_key or ""),
            type="password",
            key="alpaca_cfg_secret_key",
            help="Votre Secret Key privée Alpaca (jamais envoyée sur GitHub).",
        )

        c_cap1, c_cap2, c_cap3 = st.columns([1.5, 1, 1.2])
        init_cap_in = c_cap1.number_input(
            "Capital fictif initial de référence",
            min_value=1000.0,
            max_value=10000000.0,
            value=float(saved_cfg.initial_capital or 100000.0),
            step=5000.0,
            key="alpaca_cfg_init_cap",
        )
        cur_in = c_cap2.selectbox(
            "Devise d'affichage",
            options=["€", "$"],
            index=0 if str(saved_cfg.display_currency or "€") == "€" else 1,
            key="alpaca_cfg_currency",
        )
        tif_opts = ["day", "gtc"]
        tif_in = c_cap3.selectbox(
            "Validité par défaut (Time in Force)",
            options=tif_opts,
            index=0 if str(saved_cfg.default_time_in_force or "day") == "day" else 1,
            key="alpaca_cfg_tif",
        )

        new_alp_cfg = AlpacaConfig(
            enabled=bool(alp_enabled),
            paper=bool(is_paper_mode),
            api_key=str(api_key_in or "").strip(),
            secret_key=str(secret_key_in or "").strip(),
            initial_capital=float(init_cap_in),
            display_currency=str(cur_in),
            sync_portfolio_on_trade=True,
            default_time_in_force=str(tif_in),
        )

        b1, b2, b3 = st.columns(3)
        if b1.button("💾 Enregistrer & Appliquer à chaud", use_container_width=True, key="alpaca_btn_save"):
            broker.update_config(new_alp_cfg, persist=True)
            st.success("✅ Configuration Alpaca enregistrée et appliquée au robot.")
            st.rerun()
        if b2.button("🔌 Tester la connexion Alpaca", use_container_width=True, key="alpaca_btn_test"):
            broker.update_config(new_alp_cfg, persist=True)
            with st.spinner("Connexion à l'API Alpaca..."):
                ok_t, _, msg_t = broker.test_connection(new_alp_cfg)
            if ok_t:
                st.success(f"✅ {msg_t}")
            else:
                st.error(f"❌ {msg_t}")
        if b3.button("🔄 Synchroniser Miroir & Portefeuille", use_container_width=True, key="alpaca_btn_sync"):
            broker.update_config(new_alp_cfg, persist=True)
            with st.spinner("Synchronisation avec Alpaca..."):
                ok_s, synced_pf, msg_s = broker.sync_local_portfolio_from_alpaca(load_portfolio, save_portfolio)
            if ok_s:
                get_global_auto_trader().sync_portfolio_snapshot(synced_pf)
                st.success(f"✅ {msg_s}")
            else:
                st.error(f"❌ {msg_s}")

        st.divider()
        st.markdown("**💶 Initialisation du compte Alpaca Paper à 100 000 € fictifs**")
        init_c1, init_c2 = st.columns([2, 1.5])
        confirm_init = init_c1.checkbox(
            "Je confirme vouloir annuler les ordres ouverts, clôturer toutes les positions Alpaca Paper et réinitialiser la référence à 100 000 € fictifs.",
            key="alpaca_confirm_init_100k",
        )
        if init_c2.button(
            "💶 Initialiser à 100 000 € fictifs",
            disabled=not confirm_init,
            use_container_width=True,
            key="alpaca_btn_init_100k",
        ):
            broker.update_config(new_alp_cfg, persist=True)
            with st.spinner("Initialisation du compte Alpaca Paper à 100 000 € fictifs..."):
                ok_i, rep_i, msg_i = broker.initialize_paper_account_100k(
                    target_capital=float(init_cap_in or 100000.0),
                    display_currency=str(cur_in),
                )
            if ok_i:
                reset_portfolio()
                get_global_auto_trader().reset_session_state()
                broker.sync_local_portfolio_from_alpaca(load_portfolio, save_portfolio)
                st.success(f"✅ {msg_i}")
                if rep_i.get("needs_dashboard_balance_reset"):
                    st.info(
                        "💡 Sur Alpaca Paper, le solde cash exact ne peut pas être réinitialisé via l'API REST : "
                        "cliquez ci-dessous sur **Ouvrir mon Dashboard Alpaca** puis sur **Reset Account** (ou **Open New Paper Account**) "
                        f"avec **{float(init_cap_in or 100000.0):,.0f}** si votre cash Alpaca diffère de 100 000."
                    )
                    _render_link_btn("🌐 Ouvrir Dashboard Alpaca pour Reset Cash à 100 000", eff_cfg.dashboard_url())
            else:
                st.error(f"❌ {msg_i}")

    # -------------------------------------------------------------------------
    # Miroir Temps Réel d'Alpaca
    # -------------------------------------------------------------------------
    st.divider()
    hdr_c1, hdr_c2 = st.columns([4, 1.3])
    with hdr_c1:
        st.subheader("🪞 Miroir Temps Réel du Compte Alpaca")
    with hdr_c2:
        st.button("🔄 Actualiser le Miroir", use_container_width=True, key="alpaca_btn_refresh_mirror")

    if not broker.get_config().is_configured():
        st.info(
            "Renseignez votre **API Key ID** et votre **API Secret Key** ci-dessus puis cliquez sur "
            "**💾 Enregistrer & Appliquer à chaud** pour afficher le miroir temps réel de votre compte Alpaca."
        )
        return

    with st.spinner("Chargement des données temps réel depuis Alpaca..."):
        ok_snap, snap, snap_msg = broker.get_mirror_snapshot(orders_limit=150, fills_limit=150)

    if not ok_snap:
        st.error(f"❌ Impossible de charger le miroir Alpaca : {snap_msg}")
        return

    acc = snap["account"]
    kpis = snap["kpis"]
    cur = kpis.get("display_currency", "€")

    # 2 rangées de KPIs claires
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Compte Alpaca",
        f"{'🧪 PAPER' if snap['config']['paper'] else '💼 LIVE'} • {acc.get('status', 'OK')}",
        delta=f"#{acc.get('account_number') or 'N/A'}",
    )
    m2.metric("Cash Disponible", f"{kpis['cash']:,.2f} {cur}")
    m3.metric(
        "Équité Totale Alpaca",
        f"{kpis['equity']:,.2f} {cur}",
        delta=f"{kpis['open_positions_count']} position(s) ouverte(s)",
    )
    m4.metric("Pouvoir d'Achat", f"{kpis['buying_power']:,.2f} {cur}")

    n1, n2, n3, n4 = st.columns(4)
    n1.metric(
        "P/L Latent (Positions)",
        f"{kpis['total_unrealized_pl']:+,.2f} {cur}",
        delta_color="normal" if kpis["total_unrealized_pl"] >= 0 else "inverse",
    )
    n2.metric(
        f"P/L Net vs {kpis['initial_capital']:,.0f} {cur}",
        f"{kpis['net_pl_vs_initial']:+,.2f} {cur}",
        delta=f"{kpis['net_pl_vs_initial_pct']:+.2f}%",
        delta_color="normal" if kpis["net_pl_vs_initial"] >= 0 else "inverse",
    )
    n3.metric(
        "P/L du Jour (Alpaca)",
        f"{kpis['total_day_pl']:+,.2f} {cur}",
        delta=f"{kpis['total_day_pl_pct']:+.2f}%",
        delta_color="normal" if kpis["total_day_pl"] >= 0 else "inverse",
    )
    n4.metric(
        "Volume Total Traité",
        f"{kpis['total_traded_notional']:,.2f} {cur}",
        delta=f"{kpis['total_volume_shares']:,.2f} titres • {kpis['filled_buy_orders_count']}A / {kpis['filled_sell_orders_count']}V",
    )

    open_orders_mirror = snap.get("open_orders", [])
    if open_orders_mirror:
        oo_c1, oo_c2 = st.columns([3.2, 1.3])
        with oo_c1:
            st.warning(
                f"⏳ **{len(open_orders_mirror)} ordre(s) en attente (non encore exécutés)** sur Alpaca "
                "(ex. hors séance US, exécution prévue à **15h30 Paris**). "
                "La protection anti-doublon bloque tout nouvel ordre sur ces titres."
            )
        with oo_c2:
            if st.button(
                "🗑️ Annuler les ordres en attente",
                use_container_width=True,
                key="alpaca_btn_cancel_open_orders",
            ):
                ok_ca, msg_ca = broker.cancel_all_orders(source="MIRROR")
                if ok_ca:
                    st.success(f"✅ {msg_ca}")
                    st.rerun()
                else:
                    st.error(f"❌ {msg_ca}")

    tab_pos, tab_orders, tab_manual, tab_hist, tab_logs = st.tabs([
        "📊 Positions Ouvertes Alpaca",
        "📜 Achats, Ventes, P/L & Volumes",
        "🛒 Ordre Manuel Direct Alpaca",
        "📈 Courbe d'Équité Alpaca",
        "🖥️ Journal API Alpaca",
    ])

    with tab_pos:
        positions = snap["positions"]
        if positions:
            pos_rows = []
            for p in positions:
                pos_rows.append({
                    "Symbole": p["symbol"],
                    "Quantité": round(p["qty"], 4),
                    "PRU ($)": round(p["avg_entry_price"], 2),
                    "Cours Live ($)": round(p["current_price"], 2),
                    "Valeur ($)": round(p["market_value"], 2),
                    "Coût Base ($)": round(p["cost_basis"], 2),
                    "P/L Latent ($)": round(p["unrealized_pl"], 2),
                    "P/L Latent (%)": round(p["unrealized_plpc_pct"], 2),
                    "P/L Jour ($)": round(p["unrealized_intraday_pl"], 2),
                })
            df_alp_pos = pd.DataFrame(pos_rows)
            st.dataframe(df_alp_pos, use_container_width=True, hide_index=True)

            # Graphique comparatif PRU vs Cours Live
            fig_alp = go.Figure()
            syms_alp = [r["Symbole"] for r in pos_rows]
            fig_alp.add_trace(go.Bar(
                name="PRU ($)",
                x=syms_alp,
                y=[r["PRU ($)"] for r in pos_rows],
                marker_color="rgba(148, 163, 184, 0.55)",
            ))
            fig_alp.add_trace(go.Bar(
                name="Cours Live ($)",
                x=syms_alp,
                y=[r["Cours Live ($)"] for r in pos_rows],
                marker_color=["#00ff88" if r["P/L Latent ($)"] >= 0 else "#ff4b4b" for r in pos_rows],
                text=[f"{r['Cours Live ($)']:.2f} ({r['P/L Latent (%)']:+.1f}%)" for r in pos_rows],
                textposition="outside",
            ))
            fig_alp.update_layout(
                title="Positions Alpaca : PRU vs Cours Actuel",
                barmode="group",
                template="plotly_dark",
                height=350,
            )
            st.plotly_chart(fig_alp, use_container_width=True)

            st.markdown("#### 🔴 Actions Rapides de Vente sur Alpaca")
            ac1, ac2, ac3 = st.columns([2, 1.5, 1.5])
            sell_sym = ac1.selectbox(
                "Position à clôturer sur Alpaca",
                options=syms_alp,
                key="alpaca_sell_sym",
            )
            if ac2.button("🔴 Vendre toute la position sélectionnée", use_container_width=True, key="alpaca_btn_sell_pos"):
                ok_c, _, msg_c = broker.close_position(sell_sym, source="MIRROR")
                if ok_c:
                    broker.sync_local_portfolio_from_alpaca(load_portfolio, save_portfolio)
                    get_global_auto_trader().sync_portfolio_snapshot(load_portfolio())
                    st.success(f"✅ {msg_c}")
                    st.rerun()
                else:
                    st.error(f"❌ {msg_c}")
            if ac3.button("🚨 Tout Liquider sur Alpaca", use_container_width=True, key="alpaca_btn_liq_all"):
                ok_la, _, msg_la = broker.close_all_positions(cancel_orders=True, source="MIRROR_KILL")
                if ok_la:
                    broker.sync_local_portfolio_from_alpaca(load_portfolio, save_portfolio)
                    get_global_auto_trader().sync_portfolio_snapshot(load_portfolio())
                    st.warning(msg_la)
                    st.rerun()
                else:
                    st.error(f"❌ {msg_la}")
        else:
            st.info("Aucune position ouverte actuellement sur votre compte Alpaca.")

    with tab_orders:
        st.markdown("#### 🧾 Synthèse Achats, Ventes, Volumes & P/L par Action (FIFO)")
        per_sym_rows = snap.get("per_symbol_summary", [])
        if per_sym_rows:
            st.dataframe(pd.DataFrame(per_sym_rows), use_container_width=True, hide_index=True)
        else:
            st.info("Aucune transaction exécutée sur Alpaca pour le moment.")

        st.divider()
        st.markdown("#### 📋 Historique des Ordres Alpaca (Achetés & Vendus)")
        orders = snap.get("orders", [])
        side_filter = st.radio(
            "Filtrer les ordres",
            options=["Tous", "Achats (BUY)", "Ventes (SELL)", "Exécutés (filled)"],
            horizontal=True,
            key="alpaca_orders_filter",
        )
        filtered_orders = orders
        if side_filter.startswith("Achats"):
            filtered_orders = [o for o in orders if o.get("side") == "buy"]
        elif side_filter.startswith("Ventes"):
            filtered_orders = [o for o in orders if o.get("side") == "sell"]
        elif side_filter.startswith("Exécutés"):
            filtered_orders = [o for o in orders if o.get("status") == "filled"]

        if filtered_orders:
            ord_rows = []
            for o in filtered_orders:
                ord_rows.append({
                    "Date": (o.get("filled_at") or o.get("created_at") or "")[:19].replace("T", " "),
                    "Sens": "🟢 BUY" if o.get("side") == "buy" else "🔴 SELL",
                    "Symbole": o.get("symbol"),
                    "Statut": o.get("status"),
                    "Type": o.get("type"),
                    "Qté Demandée": o.get("qty"),
                    "Qté Exécutée": o.get("filled_qty"),
                    "Prix Moyen ($)": round(o.get("filled_avg_price", 0.0), 4),
                    "Volume ($)": round(o.get("notional_executed", 0.0), 2),
                    "Order ID": o.get("id"),
                })
            df_ord = pd.DataFrame(ord_rows)
            st.dataframe(df_ord, use_container_width=True, hide_index=True)
            st.download_button(
                "📥 Exporter les ordres Alpaca (CSV)",
                data=df_ord.to_csv(index=False).encode("utf-8"),
                file_name="alpaca_orders_mirror.csv",
                mime="text/csv",
                key="alpaca_dl_orders",
            )
        else:
            st.info("Aucun ordre correspondant à ce filtre.")

        fills = snap.get("fills", [])
        if fills:
            st.markdown("#### ⚡ Exécutions Détaillées (FILL Activities)")
            fill_rows = [
                {
                    "Date": str(fl.get("transaction_time") or "")[:19].replace("T", " "),
                    "Sens": "🟢 BUY" if fl.get("side") == "buy" else "🔴 SELL",
                    "Symbole": fl.get("symbol"),
                    "Quantité": fl.get("qty"),
                    "Prix ($)": round(fl.get("price", 0.0), 4),
                    "Volume ($)": round(fl.get("amount", 0.0), 2),
                    "Order ID": fl.get("order_id"),
                }
                for fl in fills
            ]
            st.dataframe(pd.DataFrame(fill_rows), use_container_width=True, hide_index=True)

    with tab_manual:
        st.markdown("#### 🛒 Passer un Ordre Manuel Direct sur Alpaca")
        if not broker.is_active():
            st.warning(
                "Activez d'abord la case **Activer Alpaca pour tous les achats & ventes** dans le panneau ci-dessus "
                "pour envoyer un ordre."
            )
        mc1, mc2, mc3, mc4 = st.columns([1.4, 1.2, 1, 1.2])
        man_sym = mc1.text_input("Symbole US (ex: AAPL, NVDA, MSFT)", value="AAPL", key="alpaca_man_sym")
        man_side = mc2.radio("Sens", options=["BUY (Achat)", "SELL (Vente)"], horizontal=True, key="alpaca_man_side")
        man_qty = mc3.number_input("Quantité", min_value=0.01, max_value=100000.0, value=1.0, step=1.0, key="alpaca_man_qty")
        man_type = mc4.selectbox("Type d'ordre", options=["market", "limit"], index=0, key="alpaca_man_type")
        man_limit = None
        if man_type == "limit":
            man_limit = st.number_input("Prix Limite ($)", min_value=0.01, value=100.0, step=0.5, key="alpaca_man_limit")

        if st.button("🚀 Envoyer l'ordre sur Alpaca", use_container_width=True, key="alpaca_btn_manual_order"):
            side_val = "buy" if man_side.startswith("BUY") else "sell"
            with st.spinner("Transmission de l'ordre à Alpaca..."):
                ok_mo, _, msg_mo = broker.submit_order(
                    symbol=man_sym,
                    side=side_val,
                    qty=float(man_qty),
                    order_type=man_type,
                    limit_price=man_limit,
                    source="MANUAL_ALPACA_PAGE",
                )
            if ok_mo:
                broker.sync_local_portfolio_from_alpaca(load_portfolio, save_portfolio)
                get_global_auto_trader().sync_portfolio_snapshot(load_portfolio())
                st.success(f"✅ {msg_mo}")
                st.rerun()
            else:
                st.error(f"❌ {msg_mo}")

    with tab_hist:
        hc1, hc2 = st.columns(2)
        hist_period = hc1.selectbox("Période Alpaca", options=["1D", "1W", "1M", "3M", "1A"], index=2, key="alpaca_hist_period")
        hist_tf = hc2.selectbox(
            "Granularité",
            options=["1D", "1H", "15Min", "5Min"],
            index=0 if hist_period in ("1M", "3M", "1A") else 1,
            key="alpaca_hist_tf",
        )
        ok_ph, ph_data, ph_msg = broker.get_portfolio_history(period=hist_period, timeframe=hist_tf)
        if ok_ph and ph_data.get("rows"):
            df_ph = pd.DataFrame(ph_data["rows"])
            fig_ph = go.Figure()
            fig_ph.add_trace(go.Scatter(
                x=df_ph["time"],
                y=df_ph["equity"],
                mode="lines+markers",
                name="Équité Alpaca ($)",
                line=dict(color="#00ff88", width=2),
            ))
            fig_ph.update_layout(
                title=f"Courbe d'Équité Officielle Alpaca ({hist_period} / {hist_tf})",
                template="plotly_dark",
                height=360,
            )
            st.plotly_chart(fig_ph, use_container_width=True)
            st.dataframe(df_ph.tail(50).iloc[::-1], use_container_width=True, hide_index=True)
        else:
            st.info(f"Historique d'équité Alpaca indisponible pour cette fenêtre ({ph_msg}).")

    with tab_logs:
        api_logs = broker.get_api_log(limit=100)
        if api_logs:
            st.dataframe(pd.DataFrame(api_logs), use_container_width=True, hide_index=True)
        else:
            st.info("Aucun appel API enregistré dans cette session.")


# --- FONCTION PRINCIPALE ---
def main():
    if "portfolios_synced" not in st.session_state:
        load_portfolio()
        load_options_portfolio()
        st.session_state["portfolios_synced"] = True

    st.sidebar.markdown(
        "<div style='font-size: 1.55rem; font-weight: 800; color: #0B6623; "
        "letter-spacing: 0.3px; margin-bottom: 0.35rem; line-height: 1.2;'>"
        "Robot Trader Aoun</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.title("🧭 Menu Principal")

    # Indicateur temps réel & Bouton STOP d'urgence du Mode Automatique visible partout
    _auto_engine = get_global_auto_trader()
    _auto_status = _auto_engine.get_status()
    if _auto_status["is_running"]:
        if _auto_status["is_paused"]:
            st.sidebar.warning(f"⏸️ Autopilot en pause (Cycle #{_auto_status['cycle_count']})")
        else:
            st.sidebar.success(f"🟢 Autopilot ACTIF (Cycle #{_auto_status['cycle_count']})")
        if st.sidebar.button("🛑 Interrompre Auto-Trading", use_container_width=True, key="sidebar_stop_autopilot"):
            _auto_engine.stop()
            st.rerun()

    _alp_sb = get_global_alpaca_broker()
    if _alp_sb.is_active():
        if _alp_sb.get_config().paper:
            st.sidebar.success("🦙 Alpaca PAPER ACTIF")
        else:
            st.sidebar.warning("⚠️ Alpaca LIVE ACTIF")

    menu = st.sidebar.radio("Sélectionnez un module :", [
        "📈 Terminal de Trading",
        "⚡ Mode Trading Automatique (Autopilot)",
        "🦙 Alpaca Broker (Miroir & API)",
        "🕹️ Paper Trading (Virtuel)",
        "🕹️ Paper Trading (Options)",
        "⏪ Backtester Systématique (Options)",
        "🤖 Paramétrage du Bot (Headless)",
        "🧠 Analyse RAG (Gemini)",
        "🏢 Fondamentaux Financiers",
        "🧮 Options & Dérivés (Pricing)",
        "🎓 Académie: Stratégie & Risques",
        "🎓 Académie: Modélisation Avancée",
        "🎓 Académie: Options & Dérivés",
        "📚 Académie: Indicateurs",
        "🤖 Académie: XGBoost",
        "📰 Académie: News & Sentiment"
    ])
    
    st.sidebar.divider()
    st.sidebar.header("⚙️ Configuration Globale")
    
    default_gemini_key = os.environ.get("GEMINI_API_KEY", "")
    gemini_api_key = st.sidebar.text_input(
        "🔑 Clé API Gemini (Optionnel)", 
        value=default_gemini_key, 
        type="password", 
        help="Nécessaire uniquement pour le module d'Analyse RAG. Obtenez une clé 100% gratuite sur https://aistudio.google.com/app/apikey"
    )
    
    
    # --- NOUVEAU : Sélection rapide de portefeuilles + Import CSV ---
    _sync_custom_watchlists_state()
    pending_sidebar_pf = st.session_state.pop("pending_pf_sidebar", None)
    if pending_sidebar_pf and pending_sidebar_pf in PREDEFINED_PORTFOLIOS:
        st.session_state["pf_select_sidebar"] = pending_sidebar_pf

    col_pf_lbl, col_pf_btn = st.sidebar.columns([5, 1])
    with col_pf_lbl:
        st.markdown("**💡 Sélection rapide de portefeuille**")
    with col_pf_btn:
        if st.button("📂", key="btn_import_csv_sidebar", help="Importer des watchlists CSV depuis un répertoire"):
            if _HAS_ST_DIALOG:
                _watchlist_import_modal("sidebar")
            else:
                st.session_state["wl_fallback_open_sidebar"] = not st.session_state.get("wl_fallback_open_sidebar", False)

    if not _HAS_ST_DIALOG and st.session_state.get("wl_fallback_open_sidebar", False):
        with st.sidebar.expander("📂 Importer des Watchlists CSV", expanded=True):
            _render_watchlist_import_body("sidebar")

    portfolio_choice = st.sidebar.selectbox(
        "💡 Sélection rapide de portefeuille",
        options=list(PREDEFINED_PORTFOLIOS.keys()),
        index=0,
        key="pf_select_sidebar",
        label_visibility="collapsed"
    )

    last_sidebar_pf = st.session_state.get("last_pf_sidebar")
    if last_sidebar_pf is not None and last_sidebar_pf != portfolio_choice:
        st.session_state["wl_complement_sidebar"] = []
    st.session_state["last_pf_sidebar"] = portfolio_choice

    # Si un portefeuille est choisi, on utilise sa liste. Sinon par défaut Apple.
    default_selection = list(PREDEFINED_PORTFOLIOS[portfolio_choice]) if portfolio_choice != "Sélection Manuelle" else ["Apple Inc. (US)"]
    for extra_s in st.session_state.get("wl_complement_sidebar", []):
        if extra_s not in default_selection:
            default_selection.append(extra_s)

    # Filtrer les valeurs par défaut qui sont dans MAJOR_STOCKS pour le multiselect
    valid_defaults = [s for s in default_selection if s in MAJOR_STOCKS.keys()]
    sidebar_wl_ver = st.session_state.get("wl_version_sidebar", 0)

    # Remplacement par Multiselect réactif
    stock_choices = st.sidebar.multiselect(
        "Rechercher une ou plusieurs actions", 
        options=list(MAJOR_STOCKS.keys()), 
        default=valid_defaults,
        key=f"stocks_ms_{portfolio_choice}_{sidebar_wl_ver}"
    )

    # Sélection multiple directe de fichiers CSV de trackers (WatchList/)
    _avail_sidebar_csvs = list_watchlist_csv_files()
    selected_sidebar_csvs = st.sidebar.multiselect(
        "📂 Fichiers CSV de trackers (multi-sélection)",
        options=_avail_sidebar_csvs,
        default=[],
        key="sidebar_multi_csv_files",
        help="Sélectionnez plusieurs fichiers CSV du dossier WatchList/ pour fusionner tous leurs trackers.",
    )
    
    tickers = []
    
    # Ajout silencieux des tickers qui ne sont pas dans MAJOR_STOCKS (ex: Chine)
    for s in default_selection:
        if s not in MAJOR_STOCKS.keys():
            tickers.append(s)

    if selected_sidebar_csvs:
        _csv_bundle = load_tickers_from_csv_files(selected_sidebar_csvs)
        tickers.extend(_csv_bundle["symbols"])

    if "--- Saisir manuellement ---" in stock_choices:
        custom_ticker = st.sidebar.text_input("Ticker personnalisé (ex: EPA:MC)", "AAPL")
        tickers.append(convert_google_to_yahoo_ticker(custom_ticker))
        
    for choice in stock_choices:
        if choice != "--- Saisir manuellement ---":
            tickers.append(convert_google_to_yahoo_ticker(MAJOR_STOCKS[choice]))
            
    # Déduplication en préservant l'ordre
    tickers = list(dict.fromkeys(tickers))
    
    if menu == "📈 Terminal de Trading":
        st.title("🚀 XGBoost Stock Trader Pro")
        st.sidebar.header("Paramètres IA")
        
        period = st.sidebar.selectbox("Période d'historique", ["2y", "5y", "10y", "max"], index=3)
        interval = st.sidebar.selectbox("Intervalle", ["1d", "1wk"], index=0)
        initial_capital = st.sidebar.number_input("Capital Initial Total ($)", min_value=100, max_value=1000000, value=10000, step=100)
        optimize_model = st.sidebar.checkbox("🧠 Auto-Optimisation (Optuna Bayésien)")

        with st.sidebar.expander("⚙️ Stratégie & Gestion du Risque", expanded=False):
            lbl_choice = st.selectbox(
                "Cible ML (Labeling)",
                ["Triple Barrier (ATR 5j)", "Classique (J+1)"],
                index=0,
                help="Triple Barrier aligne la cible ML avec les stops ATR (+3 ATR vs -1.5 ATR sur 5j)."
            )
            calibrate_probs = st.checkbox("Calibration des probabilités", value=True, help="Calibre les probabilités de l'ensemble (Platt scaling).")
            use_trailing_stop = st.checkbox("Trailing Stop ATR (Chandelier)", value=True, help="Laisse courir les tendances avec un stop suiveur 2 ATR.")
            use_regime_filters = st.checkbox("Filtres SMA 200 & RSI en backtest", value=True, help="Bloque les achats sous SMA 200 ou si RSI >= 75.")
            use_vol_sizing = st.checkbox("Position Sizing Vol/ATR (2% risque)", value=False, help="Dimensionne chaque position selon le risque ATR et le VIX.")

        strategy_cfg = {
            "labeling_mode": "triple_barrier" if lbl_choice.startswith("Triple") else "next_day",
            "calibrate_probs": calibrate_probs,
            "use_trailing_stop": use_trailing_stop,
            "use_regime_filters": use_regime_filters,
            "use_vol_sizing": use_vol_sizing,
        }
        
        st.sidebar.divider()
        st.sidebar.header("Logique Walk-Forward (WFA)")
        use_wfa = st.sidebar.checkbox("Activer Walk-Forward Analysis (WFA)", value=True)
        wfa_train_window = st.sidebar.selectbox("Fenêtre Entraînement", ["2Y", "5Y", "7Y"], index=1)
        wfa_step = st.sidebar.selectbox("Pas Avancement", ["1M", "2M", "6M", "1Y"], index=2)
        
        # WFA Fin = Date d'aujourd'hui, WFA Début = WFA Fin - contenu de la fenêtre Entraînement (2Y, 5Y, 7Y)
        window_offsets = {"2Y": pd.DateOffset(years=2), "5Y": pd.DateOffset(years=5), "7Y": pd.DateOffset(years=7)}
        wfa_offset = window_offsets.get(wfa_train_window, pd.DateOffset(years=5))
        
        default_wfa_end = datetime.now().date()
        default_wfa_start = (pd.Timestamp(default_wfa_end) - wfa_offset).date()
        
        wfa_start_date = st.sidebar.date_input("WFA Début", value=default_wfa_start, key=f"wfa_start_{wfa_train_window}")
        wfa_end_date = st.sidebar.date_input("WFA Fin", value=default_wfa_end, key="wfa_end_today")
        
        if len(tickers) == 0:
            st.warning("👈 Veuillez sélectionner au moins une action dans le menu latéral.")
        elif len(tickers) == 1:
            run_single_mode(tickers[0], period, interval, initial_capital, optimize_model, use_wfa, wfa_train_window, wfa_step, wfa_start_date, wfa_end_date, strategy_cfg=strategy_cfg)
        else:
            run_portfolio_mode(tickers, period, interval, initial_capital, optimize_model, use_wfa, wfa_train_window, wfa_step, wfa_start_date, wfa_end_date, strategy_cfg=strategy_cfg)
            
    elif menu == "⚡ Mode Trading Automatique (Autopilot)":
        page_auto_trading(sidebar_tickers=tickers, sidebar_csv_files=selected_sidebar_csvs)
    elif menu == "🦙 Alpaca Broker (Miroir & API)":
        page_alpaca_broker()
    elif menu == "🕹️ Paper Trading (Virtuel)":
        page_paper_trading()
    elif menu == "🕹️ Paper Trading (Options)":
        page_options_paper_trading()
    elif menu == "⏪ Backtester Systématique (Options)":
        page_options_backtester(tickers)
    elif menu == "🤖 Paramétrage du Bot (Headless)":
        page_bot_config()
    elif menu == "🧠 Analyse RAG (Gemini)":
        page_rag_gemini(tickers, gemini_api_key)
    elif menu == "🏢 Fondamentaux Financiers":
        page_fundamentals(tickers)
    elif menu == "🧮 Options & Dérivés (Pricing)":
        page_options_pricing(tickers)
    elif menu == "🎓 Académie: Stratégie & Risques":
        page_strategy_academy()
    elif menu == "🎓 Académie: Modélisation Avancée":
        page_advanced_academy()
    elif menu == "🎓 Académie: Options & Dérivés":
        page_options_academy()
    elif menu == "📚 Académie: Indicateurs":
        page_indicators()
    elif menu == "🤖 Académie: XGBoost":
        page_xgboost()
    elif menu == "📰 Académie: News & Sentiment":
        page_news()

if __name__ == "__main__":
    main()
