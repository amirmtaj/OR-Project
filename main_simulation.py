import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import subprocess
import re
import os
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns

from data_preprocessing import prepare_simulation_data, engineer_features, create_dzn_for_lp_regression

# Initial variables and thresholds
INITIAL_CAPITAL = 50000.0
SIMULATION_START_DATE = '2024-04-01'
SIMULATION_END_DATE = '2025-02-24'
ASSETS = {'Gold': 'Gold', 'BTC': 'Bitcoin', 'ETH': 'Ethereum'}
DEFAULT_LAMBDA = 0.01
SIGNIFICANT_CHANGE_THRESHOLD = 0.05
RISK_RETURN_RATIO_THRESHOLD = 1.2
STOP_LOSS_PCT = 0.18

# paths to models and visualization folders
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FORECASTING_DIR = os.path.join(SCRIPT_DIR, 'forecasting')
OPTIMIZATION_DIR = os.path.join(SCRIPT_DIR, 'optimization')
VIS_REGRESSION_DIR = os.path.join(SCRIPT_DIR, 'visualized_regression')
VIS_PORTFOLIO_DIR = os.path.join(SCRIPT_DIR, 'visualized_portfolio')

# LP models paths
REGRESSION_MODEL_PATH = os.path.join(FORECASTING_DIR, 'linear_regression.mzn')
OPTIMIZATION_MODEL_PATH = os.path.join(OPTIMIZATION_DIR, 'portfolio_optimization.mzn')


#to run minizinc model using CBC solver
def run_minizinc(model_path, dzn_path):
    try:
        result = subprocess.run(
            ['minizinc', '--solver', 'cbc', model_path, dzn_path],
            capture_output=True, text=True, check=True, timeout=60
        )
        return result.stdout
    except FileNotFoundError:
        print("Error: 'minizinc' command not found. Please ensure it is installed and in your system's PATH.")
        return None
    except subprocess.TimeoutExpired:
        print(f"Error: MiniZinc solver timed out for {model_path}.")
        return None
    except subprocess.CalledProcessError as e:
        print(f"Error running MiniZinc for {model_path}:\n{e.stderr}")
        return None


# exctract the output of the LP regression model
def parse_regression_output(output):
    if not output: return None, None
    try:
        intercept = float(re.search(r"Intercept \(beta0\): ([\d\.\-e\+]+)", output).group(1))
        coeffs = [float(m.group(1)) for m in re.finditer(r"Feature \d+: ([\d\.\-e\+]+)", output)]
        return intercept, coeffs
    except (AttributeError, ValueError, IndexError) as e:
        print(f"DEBUG: Failed to parse regression output. Error: {e}\nOutput:\n{output}")
        return None, None


#extracts the output of the optimization model
def parse_optimization_output(output):
    if not output: return None
    try:
        sizes_str = re.search(r"position_sizes:\[(.*?)\]", output).group(1)
        return [float(s.strip()) for s in sizes_str.split(',')]
    except (AttributeError, ValueError, IndexError) as e:
        print(f"DEBUG: Failed to parse optimization output. Error: {e}\nOutput:\n{output}")
        return None


def visualize_regression_forecast(week_num, asset_name, asset_prefix, historical_data, current_price, pred_1w, pred_4w):
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(14, 8))

    history_to_plot = historical_data.tail(26).copy()
    history_to_plot['time_step'] = np.arange(len(history_to_plot))

    # Plot historical data
    ax.plot(history_to_plot['time_step'], history_to_plot[f'{asset_prefix}_Close'], marker='o', linestyle='-',
            color='b', label='Recent Historical Prices')

    # Calculate and plot the trend line
    if len(history_to_plot) > 1:
        x = history_to_plot['time_step']
        y = history_to_plot[f'{asset_prefix}_Close']
        coeffs = np.polyfit(x, y, 1)
        trend_line = np.poly1d(coeffs)
        ax.plot(x, trend_line(x), color='red', linestyle='--', label='Calculated Trend Line')

    # Plot current price and forecasts
    last_time_step = history_to_plot['time_step'].iloc[-1]
    ax.plot(last_time_step, current_price, 'o', color='black', markersize=12,
            label=f'Current Actual Price: ${current_price:,.2f}')
    ax.plot(last_time_step + 1, pred_1w, '*', color='orange', markersize=18, markeredgecolor='black',
            label=f'1-Week Forecast: ${pred_1w:,.2f}')
    ax.plot(last_time_step + 4, pred_4w, '*', color='green', markersize=18, markeredgecolor='black',
            label=f'4-Week Forecast: ${pred_4w:,.2f}')

    # Formatting
    ax.set_title(f'Week {week_num}: {asset_name} Price & Forecast', fontsize=18, fontweight='bold', pad=20)
    ax.set_xlabel('Time Steps (Previous 26 Weeks)', fontsize=12)
    ax.set_ylabel('Price ($)', fontsize=12)
    ax.legend(fontsize=11, loc='upper left')
    ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda val, loc: f"${val:,.0f}"))
    plt.tight_layout()

    save_path = os.path.join(VIS_REGRESSION_DIR, f"Week_{week_num}_{asset_prefix}_trend.png")
    plt.savefig(save_path)
    plt.close(fig)


def visualize_portfolio_performance(log_df, closed_trades_log, final_value):
    print("\n--- Generating Final Performance Visualizations ---")
    sns.set_theme(style="whitegrid", palette="pastel")

    # --- Calculate Advanced Metrics ---
    log_df['Weekly_Return'] = log_df['Total_Value'].pct_change()
    log_df['Weekly_PnL'] = log_df['Total_Value'].diff().fillna(0)
    log_df['Cumulative_PnL'] = log_df['Weekly_PnL'].cumsum()

    avg_return = log_df['Weekly_Return'].mean()
    std_return = log_df['Weekly_Return'].std()
    sharpe_ratio = (avg_return / std_return) * np.sqrt(52) if std_return != 0 else 0

    downside_returns = log_df[log_df['Weekly_Return'] < 0]['Weekly_Return']
    downside_std = downside_returns.std()
    sortino_ratio = (avg_return / downside_std) * np.sqrt(52) if downside_std != 0 else 0

    log_df['Cumulative_Max'] = log_df['Total_Value'].cummax()
    log_df['Drawdown'] = (log_df['Total_Value'] - log_df['Cumulative_Max']) / log_df['Cumulative_Max']
    max_drawdown = log_df['Drawdown'].min()

    trades_df = pd.DataFrame(closed_trades_log) if closed_trades_log else pd.DataFrame(columns=['PnL'])
    wins = trades_df[trades_df['PnL'] > 0].shape[0]
    losses = trades_df[trades_df['PnL'] <= 0].shape[0]
    win_loss_ratio = wins / losses if losses > 0 else float('inf')

    roi = ((final_value - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100

    # --- Create Visualizations ---
    # 1. KPI Summary Card
    fig = plt.figure(figsize=(14, 4.5))
    fig.patch.set_facecolor('#F0F8FF')
    kpi_text = f"""
    **Overall Performance Metrics**

    **Final Portfolio Value:** ${final_value:,.2f}
    **Total Return on Investment (ROI):** {roi:.2f}%
    ---
    **Annualized Sharpe Ratio:** {sharpe_ratio:.2f}
    **Annualized Sortino Ratio:** {sortino_ratio:.2f}
    **Maximum Drawdown:** {max_drawdown:.2%}
    ---
    **Total Trades:** {len(trades_df)} | **Win/Loss Ratio:** {win_loss_ratio:.2f} ({wins} Wins / {losses} Losses)
    """
    plt.text(0.5, 0.5, kpi_text.replace("    ", ""), ha='center', va='center', fontsize=16,
             bbox=dict(boxstyle="round,pad=0.5", fc='white', ec='black', lw=1))
    plt.axis('off')
    plt.savefig(os.path.join(VIS_PORTFOLIO_DIR, '00_kpi_summary.png'))
    plt.close(fig)

    # 2. Portfolio Value Over Time
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.plot(log_df['Week'], log_df['Total_Value'], marker='o', linestyle='-', label='Portfolio Value', color='navy',
            zorder=10)
    ax.axhline(y=INITIAL_CAPITAL, color='r', linestyle='--', label=f'Initial Capital (${INITIAL_CAPITAL:,.0f})')
    ax.set_title('Portfolio Value Over Time', fontsize=18, fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('Portfolio Value ($)')
    ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda val, loc: f"${val:,.0f}"))
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_PORTFOLIO_DIR, '01_portfolio_value_over_time.png'))
    plt.close(fig)

    # 3. Weekly Profit & Loss
    fig, ax = plt.subplots(figsize=(14, 8))
    colors = ['#2ca02c' if x >= 0 else '#d62728' for x in log_df['Weekly_PnL']]
    sns.barplot(x=log_df['Week'], y=log_df['Weekly_PnL'], palette=colors, ax=ax)
    ax.set_title('Weekly Profit & Loss', fontsize=18, fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('Weekly P&L ($)')
    ax.tick_params(axis='x', rotation=90)
    ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda val, loc: f"${val:,.0f}"))
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_PORTFOLIO_DIR, '02_weekly_pnl.png'))
    plt.close(fig)

    # 4. Cumulative P&L Chart
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.plot(log_df['Week'], log_df['Cumulative_PnL'], color='black', lw=2, label='Cumulative P&L', zorder=10)
    ax.fill_between(log_df['Week'], log_df['Cumulative_PnL'], where=log_df['Cumulative_PnL'] >= 0, facecolor='green',
                    alpha=0.5, interpolate=True)
    ax.fill_between(log_df['Week'], log_df['Cumulative_PnL'], where=log_df['Cumulative_PnL'] < 0, facecolor='red',
                    alpha=0.5, interpolate=True)
    ax.set_title('Cumulative Profit & Loss Over Time', fontsize=18, fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('Cumulative P&L ($)')
    ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda val, loc: f"${val:,.0f}"))
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_PORTFOLIO_DIR, '03_cumulative_pnl.png'))
    plt.close(fig)

    # 5. Drawdown Over Time
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.fill_between(log_df['Week'], log_df['Drawdown'] * 100, 0, color='red', alpha=0.3)
    ax.plot(log_df['Week'], log_df['Drawdown'] * 100, color='red', label='Drawdown')
    ax.set_title('Portfolio Drawdown Over Time', fontsize=18, fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('Drawdown (%)')
    ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0f}%'.format(y)))
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_PORTFOLIO_DIR, '04_drawdown_over_time.png'))
    plt.close(fig)

    if trades_df.empty:
        print("No trades were closed, skipping trade-specific visualizations.")
        return

    # 6. P&L by Closed Trade
    trades_df['Trade_Label'] = trades_df.apply(lambda row: f"Wk {row['Week']}: {row['Trade_Key']}", axis=1)
    sorted_trades = trades_df.sort_values('PnL', ascending=False)
    colors = ['#2ca02c' if x >= 0 else '#d62728' for x in sorted_trades['PnL']]
    fig, ax = plt.subplots(figsize=(14, max(8, len(trades_df) * 0.4)))
    sns.barplot(x='PnL', y='Trade_Label', data=sorted_trades, palette=colors, ax=ax)
    ax.set_title('Profit & Loss per Closed Trade', fontsize=18, fontweight='bold')
    ax.set_xlabel('Realized P&L ($)')
    ax.set_ylabel('Trade')
    ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda val, loc: f"${val:,.0f}"))
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_PORTFOLIO_DIR, '05_pnl_by_trade.png'))
    plt.close(fig)

    # 7. Capital Allocation Chart
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.stackplot(log_df['Week'], log_df['Cash'], log_df['Invested_Capital'], labels=['Cash', 'Invested Capital'],
                 colors=['#87CEEB', '#4682B4'])
    ax.set_title('Capital Allocation: Cash vs. Invested', fontsize=18, fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('Value ($)')
    ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda val, loc: f"${val:,.0f}"))
    ax.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_PORTFOLIO_DIR, '06_capital_allocation.png'))
    plt.close(fig)

    print("--- Visualizations saved to 'visualized_portfolio' folder. ---")


#finds the best lambda parameter for an asset using a train-validation split
def tune_hyperparameters(full_historical_data, asset_prefix):
    print(f"--- Tuning hyperparameters for {asset_prefix} ---")
    lambda_candidates = [0.001, 0.01, 0.1, 1.0, 10.0]
    best_lambda = DEFAULT_LAMBDA
    best_mse = float('inf')
    horizon = 4

    featured_data = engineer_features(full_historical_data, asset_prefix, horizon=horizon)
    if featured_data.shape[0] < 20:
        print(f"Warning: Not enough data for {asset_prefix} to tune. Using default lambda.")
        return DEFAULT_LAMBDA

    split_point = int(len(featured_data) * 0.8)
    train_df = featured_data.iloc[:split_point]
    validation_df = featured_data.iloc[split_point:]
    y_val_true = validation_df['target']
    X_val = validation_df.drop(columns=['price', 'volume', 'target'])

    for lam in lambda_candidates:
        dzn_path = os.path.join(FORECASTING_DIR, f'tuning_{asset_prefix}.dzn')

        _, y_min, y_range = create_dzn_for_lp_regression(train_df, lam, dzn_path)
        if y_min is None: continue

        mzn_output = run_minizinc(REGRESSION_MODEL_PATH, dzn_path)
        os.remove(dzn_path)
        if not mzn_output: continue
        intercept, coeffs = parse_regression_output(mzn_output)
        if intercept is None: continue

        train_X_mean = train_df.drop(columns=['price', 'volume', 'target']).mean()
        train_X_std = train_df.drop(columns=['price', 'volume', 'target']).std().replace(0, 1)
        X_val_normalized = (X_val - train_X_mean) / train_X_std
        X_val_normalized.fillna(0, inplace=True)

        scaled_preds = intercept + np.dot(X_val_normalized.values, coeffs)
        y_val_pred = (scaled_preds * y_range) + y_min
        mse = mean_squared_error(y_val_true, y_val_pred)
        print(f"  Lambda: {lam:<6} -> Validation MSE: {mse:,.2f}")

        if mse < best_mse:
            best_mse = mse
            best_lambda = lam

    print(f"==> Best Lambda for {asset_prefix}: {best_lambda} (MSE: {best_mse:,.2f})\n")
    return best_lambda


def main():
    os.makedirs(VIS_REGRESSION_DIR, exist_ok=True)
    os.makedirs(VIS_PORTFOLIO_DIR, exist_ok=True)
    os.makedirs(FORECASTING_DIR, exist_ok=True)
    os.makedirs(OPTIMIZATION_DIR, exist_ok=True)
    os.makedirs('results', exist_ok=True)

    # print("--- Starting High-Precision Portfolio Simulation with Stop-Loss ---")
    all_weekly_data = prepare_simulation_data(SIMULATION_START_DATE, SIMULATION_END_DATE)

    print("\n--- Phase 1: Hyperparameter Tuning ---")
    historical_data_for_tuning = all_weekly_data[all_weekly_data.index < SIMULATION_START_DATE]
    best_lambdas = {asset: tune_hyperparameters(historical_data_for_tuning, asset) for asset in ASSETS}

    print("\n--- Phase 2: Main Simulation Loop ---")
    portfolio = {'cash': INITIAL_CAPITAL, 'open_positions': []}
    simulation_log = []
    closed_trades_log = []

    sim_weeks = all_weekly_data[all_weekly_data.index >= SIMULATION_START_DATE]
    week_counter = 0

    trade_map = {
        'Gold_Long_1x': {'asset': 'Gold', 'type': 'Long', 'leverage': 1, 'duration': 1},
        'BTC_Long_1x': {'asset': 'BTC', 'type': 'Long', 'leverage': 1, 'duration': 1},
        'ETH_Long_1x': {'asset': 'ETH', 'type': 'Long', 'leverage': 1, 'duration': 1},
        'BTC_Long_3x': {'asset': 'BTC', 'type': 'Long', 'leverage': 3, 'duration': 4},
        'BTC_Short_3x': {'asset': 'BTC', 'type': 'Short', 'leverage': 3, 'duration': 4},
        'ETH_Long_3x': {'asset': 'ETH', 'type': 'Long', 'leverage': 3, 'duration': 4},
        'ETH_Short_3x': {'asset': 'ETH', 'type': 'Short', 'leverage': 3, 'duration': 4},
        'Bond_1x': {'asset': 'Bond', 'type': 'Bond', 'leverage': 1, 'duration': 4},
    }
    trade_keys = list(trade_map.keys())

    for week_start_date, current_prices in sim_weeks.iterrows():
        week_counter += 1
        if week_start_date > datetime.strptime(SIMULATION_END_DATE, '%Y-%m-%d'): break
        print(f"\n{'=' * 60}\n--- Week {week_counter} Start: {week_start_date.strftime('%Y-%m-%d')} ---\n{'=' * 60}")

        # --- Settlement and Valuation ---
        print("\n1. Settling matured positions and valuing portfolio...")
        positions_to_remove = []
        for i, pos in enumerate(portfolio['open_positions']):
            # Check for natural maturity
            if pos['close_date'] <= week_start_date:
                positions_to_remove.append(i)
                pnl = 0.0
                if pos['type'] == 'Bond':
                    proceeds = pos['margin_used'] * (1 + 0.0055)
                    pnl = proceeds - pos['margin_used']
                    print(f"  - CLOSED (Matured) Bond: P/L ${pnl:,.2f}")
                else:
                    entry_price = pos['entry_price']
                    exit_price = current_prices[pos['asset'] + '_Close']
                    price_change_pct = (exit_price - entry_price) / entry_price if entry_price != 0 else 0
                    if pos['type'] == 'Short': price_change_pct *= -1
                    pnl = pos['position_size'] * price_change_pct
                    proceeds = pos['margin_used'] + pnl
                    print(
                        f"  - CLOSED (Matured) {pos['leverage']}x {pos['type']} {pos['asset']} at ${exit_price:,.2f}: P/L ${pnl:,.2f}")

                closed_trades_log.append({
                    'Week': week_counter,
                    'Trade_Key': f"{pos['leverage']}x {pos['type']} {pos['asset']}",
                    'PnL': pnl
                })
                portfolio['cash'] += proceeds
                continue  # Go to next position

            # Check for Stop-Loss
            if pos['type'] != 'Bond':
                market_price = current_prices[pos['asset'] + '_Close']
                price_change_pct = (market_price - pos['entry_price']) / pos['entry_price'] if pos[
                                                                                                   'entry_price'] != 0 else 0
                if pos['type'] == 'Short': price_change_pct *= -1

                # Loss is negative PnL. Check if loss exceeds the stop-loss threshold.
                current_loss_pct_of_margin = (-price_change_pct * pos['leverage'])

                if current_loss_pct_of_margin >= STOP_LOSS_PCT:
                    positions_to_remove.append(i)
                    # The loss is exactly the stop-loss percentage of the margin used
                    pnl = - (pos['margin_used'] * STOP_LOSS_PCT)
                    proceeds = pos['margin_used'] + pnl
                    print(f"  - *** STOP-LOSS TRIGGERED ***")
                    print(
                        f"  - CLOSED (SL) {pos['leverage']}x {pos['type']} {pos['asset']} at ${market_price:,.2f}: P/L ${pnl:,.2f}")

                    closed_trades_log.append({
                        'Week': week_counter,
                        'Trade_Key': f"{pos['leverage']}x {pos['type']} {pos['asset']} (SL)",
                        'PnL': pnl
                    })
                    portfolio['cash'] += proceeds

        # Remove positions marked for closure (either matured or stopped-loss)
        for i in sorted(positions_to_remove, reverse=True):
            del portfolio['open_positions'][i]

        unrealized_pnl, total_margin_used = 0.0, 0.0
        if not portfolio['open_positions']: print("  - No open positions.")
        for pos in portfolio['open_positions']:
            total_margin_used += pos['margin_used']
            if pos['type'] == 'Bond':
                print(f"  - OPEN 1x Bond: Margin ${pos['margin_used']:,.2f}")
                continue

            market_price = current_prices[pos['asset'] + '_Close']
            price_change_pct = (market_price - pos['entry_price']) / pos['entry_price'] if pos[
                                                                                               'entry_price'] != 0 else 0
            if pos['type'] == 'Short': price_change_pct *= -1
            pos_pnl = pos['position_size'] * price_change_pct
            unrealized_pnl += pos_pnl
            print(
                f"  - OPEN {pos['leverage']}x {pos['type']} {pos['asset']} (Mkt Price: ${market_price:,.2f}): Margin ${pos['margin_used']:,.2f}, Unrealized P/L: ${pos_pnl:,.2f}")

        start_of_week_value = portfolio['cash'] + total_margin_used + unrealized_pnl
        print(
            f"\nPortfolio Value: ${start_of_week_value:,.2f} (Cash: ${portfolio['cash']:,.2f}, Unrealized P/L: ${unrealized_pnl:,.2f})")

        simulation_log.append({
            'Week': week_start_date,
            'Total_Value': start_of_week_value,
            'Cash': portfolio['cash'],
            'Invested_Capital': total_margin_used
        })

        if portfolio['cash'] < 1.0:
            print("\n--> No available cash for new trades. Skipping this week.")
            continue

        # --- Forecasting with Optimized & Retrained Models ---
        print("\n2. Forecasting prices (1-week and 4-week horizons)...")
        historical_data = all_weekly_data[all_weekly_data.index < week_start_date]
        forecasts = {}
        for asset_prefix, asset_name in ASSETS.items():
            lambda_val = best_lambdas[asset_prefix]
            forecasts[f'{asset_prefix}_1w'] = current_prices[asset_prefix + '_Close']
            forecasts[f'{asset_prefix}_4w'] = current_prices[asset_prefix + '_Close']

            for horizon in [1, 4]:
                featured_data = engineer_features(historical_data, asset_prefix, horizon=horizon)
                if featured_data.empty: continue

                dzn_path = os.path.join(FORECASTING_DIR, f'fc_{asset_prefix}_{horizon}w.dzn')
                last_features, y_min, y_range = create_dzn_for_lp_regression(featured_data, lambda_val, dzn_path)
                if last_features is None: continue

                mzn_out = run_minizinc(REGRESSION_MODEL_PATH, dzn_path)
                os.remove(dzn_path)
                if mzn_out:
                    intercept, coeffs = parse_regression_output(mzn_out)
                    if intercept is not None:
                        scaled_fc = intercept + np.dot(coeffs, last_features)
                        forecasts[f'{asset_prefix}_{horizon}w'] = (scaled_fc * y_range) + y_min

            print(
                f"    {asset_name}: Current: ${current_prices[asset_prefix + '_Close']:,.2f} | 1W-Fcst: ${forecasts[f'{asset_prefix}_1w']:,.2f} | 4W-Fcst: ${forecasts[f'{asset_prefix}_4w']:,.2f}")
            visualize_regression_forecast(week_counter, asset_name, asset_prefix, historical_data,
                                          current_prices[asset_prefix + '_Close'], forecasts[f'{asset_prefix}_1w'],
                                          forecasts[f'{asset_prefix}_4w'])

        # Decision-Making with Enhanced Risk-Adjusted
        print("\n3. Calculating Risk-Adjusted Profitability Scores...")

        volatility = {}
        for asset_prefix in ASSETS:
            recent_history = historical_data.tail(26)
            weekly_returns = recent_history[asset_prefix + '_Close'].pct_change().dropna()
            asset_volatility = weekly_returns.std() + 1e-9
            volatility[asset_prefix] = asset_volatility
            print(f"  - {asset_prefix} Volatility (Risk): {asset_volatility:.4f}")

        active_bond = any(pos['type'] == 'Bond' for pos in portfolio['open_positions'])
        if active_bond:
            print("  - Active bond position found. New bond purchases are disabled this week.")

        trade_scores = []
        raw_returns = []
        for key in trade_keys:
            params = trade_map[key]

            if params['type'] == 'Bond' and active_bond:
                trade_scores.append(-999.0)
                raw_returns.append(0.0)
                continue

            if params['type'] == 'Bond':
                trade_scores.append(0.01)
                raw_returns.append(0.0055)
                continue

            horizon = params['duration']
            fc_key = f"{params['asset']}_{horizon}w"
            current_price = current_prices[params['asset'] + '_Close']
            predicted_price = forecasts.get(fc_key, current_price)

            if current_price == 0:
                ret = 0
            else:
                ret = (predicted_price - current_price) / current_price

            if params['type'] == 'Short': ret *= -1
            raw_returns.append(ret)

            asset_vol = volatility[params['asset']]
            risk_adjusted_return = ret / asset_vol
            score = risk_adjusted_return * params['leverage']

            trade_scores.append(score)
            print(f"  - Score for {key}: {score:.4f} (Reward: {ret:.4f}, Risk: {asset_vol:.4f})")

        best_trade_index = np.argmax(trade_scores)
        best_trade_score = trade_scores[best_trade_index]
        best_trade_key = trade_keys[best_trade_index]
        best_trade_params = trade_map[best_trade_key]

        if best_trade_score < SIGNIFICANT_CHANGE_THRESHOLD:
            print("  - No significant opportunities found. Defaulting to Bonds.")
            trade_scores = [0.01 if trade_map[key]['type'] == 'Bond' and not active_bond else -1.0 for key in
                            trade_keys]

        elif best_trade_params['type'] != 'Bond':
            best_trade_return = raw_returns[best_trade_index]
            best_trade_risk = volatility[best_trade_params['asset']]
            risk_return_ratio = abs(best_trade_return) / best_trade_risk if best_trade_risk > 0 else float('inf')

            print(f"  - Best Option: {best_trade_key} | Reward/Risk Ratio: {risk_return_ratio:.2f}")
            if risk_return_ratio < RISK_RETURN_RATIO_THRESHOLD:
                print(
                    f"  - SAFETY OVERRIDE: Best option's Reward/Risk ratio is below {RISK_RETURN_RATIO_THRESHOLD}. Defaulting to Bonds.")
                trade_scores = [0.01 if trade_map[key]['type'] == 'Bond' and not active_bond else -1.0 for key in
                                trade_keys]

        opt_dzn_path = os.path.join(OPTIMIZATION_DIR, "portfolio_input.dzn")
        margin_reqs = [1.0 / trade_map[key]['leverage'] for key in trade_keys]
        with open(opt_dzn_path, 'w') as f:
            f.write(
                f"""N_TRADES = {len(trade_keys)};\navailable_capital = {portfolio['cash']};\ntrade_scores = {[float(s) for s in trade_scores]};\nmargin_requirements = {[float(m) for m in margin_reqs]};\n""")
        opt_output = run_minizinc(OPTIMIZATION_MODEL_PATH, opt_dzn_path)
        if not opt_output: break
        position_sizes = parse_optimization_output(opt_output)
        if not position_sizes: break

        print("\n4. Opening new positions...")
        if max(position_sizes) > 1.0:
            winner_index = np.argmax(position_sizes)
            key = trade_keys[winner_index]
            params = trade_map[key]
            actual_margin_to_use = min(portfolio['cash'], position_sizes[winner_index] / params['leverage'])
            actual_position_size = actual_margin_to_use * params['leverage']
            if actual_margin_to_use > 1.0:
                portfolio['cash'] -= actual_margin_to_use
                new_position = {
                    'asset': params['asset'], 'type': params['type'], 'leverage': params['leverage'],
                    'position_size': actual_position_size, 'margin_used': actual_margin_to_use,
                    'open_date': week_start_date, 'close_date': week_start_date + timedelta(weeks=params['duration']),
                    'entry_price': current_prices.get(params['asset'] + '_Close', 0) if params['asset'] != 'Bond' else 0
                }
                portfolio['open_positions'].append(new_position)
                print(
                    f"  - OPENED {params['leverage']}x {params['type']} {params['asset']}: Size ${actual_position_size:,.2f}, Margin ${actual_margin_to_use:,.2f}")
        else:
            print("  - No new positions opened by the model.")


    print(f"\n{'=' * 60}\n--- Simulation Complete ---\n{'=' * 60}")
    final_prices = all_weekly_data.iloc[-1]
    final_unrealized_pnl = 0.0
    final_margin_used = 0.0
    for pos in portfolio['open_positions']:
        final_margin_used += pos['margin_used']
        if pos['type'] == 'Bond':
            final_unrealized_pnl += pos['margin_used'] * 0.0055
            continue
        entry_price = pos['entry_price']
        market_price = final_prices[pos['asset'] + '_Close']
        price_change_pct = (market_price - entry_price) / entry_price if entry_price != 0 else 0
        if pos['type'] == 'Short': price_change_pct *= -1
        final_unrealized_pnl += pos['position_size'] * price_change_pct
    final_value = portfolio['cash'] + final_margin_used + final_unrealized_pnl

    # --- Final Visualization ---
    log_df = pd.DataFrame(simulation_log)
    log_df.to_csv('results/simulation_log.csv', index=False)
    print("\nSimulation log saved to 'results/simulation_log.csv'")
    visualize_portfolio_performance(log_df, closed_trades_log, final_value)


if __name__ == '__main__':
    main()
