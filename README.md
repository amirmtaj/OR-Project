## Portfolio Optimization using Linear Programming
# Project Overview
This project details the design and implementation of an automated financial portfolio management system. The primary objective is to maximize investment returns by making sequential, weekly decisions on a portfolio consisting of Gold, Cryptocurrencies (Bitcoin and Ethereum), and Government Bonds. The core of the system is a two-stage process rooted in linear programming (LP), which handles both the prediction of asset prices and the subsequent investment decisions.

# System Architecture and Workflow
The system operates through a sophisticated, automated workflow designed to process data, generate forecasts, and make optimal trading decisions.

* Main Module: Orchestrates the entire process, running the simulation week by week. In each cycle, it calls the prediction model to get price forecasts and then feeds these forecasts into the decision-making model.

* Data Preprocessing Module: Responsible for cleaning, normalizing, and preparing the raw time-series data for Gold, BTC, ETH, and Bonds. This ensures the data is in a suitable format for the linear models.

# Methodology
The core of this project is a two-stage approach where both stages are formulated and solved as Linear Programming (LP) problems.

# 1. Prediction Model: Regularized Linear Regression
To forecast future asset prices, a robust prediction model is required. We implemented a linear regression model with L1 regularization (also known as Lasso).

* Mathematical Modeling: The objective is to find the regression coefficients that minimize the sum of absolute errors between the predicted and actual prices.

* L1 Regularization: To prevent overfitting and improve the model's generalization to new data, an L1 penalty term is added to the objective function. This encourages the model to use fewer features, effectively selecting the most important ones.

* LP Formulation: The entire regularized regression problem, including the absolute value minimization and the L1 penalty, is formulated as a single Linear Programming problem. This allows us to solve for the optimal model coefficients efficiently.

* Implementation: The model was implemented using MiniZinc, a high-level constraint modeling language.

# 2. Decision-Making Model: A Risk-Adjusted Greedy Approach
Once the price forecasts are generated, a decision model determines the optimal action for the week (buy, sell, or hold) for each asset.

* Greedy Strategy: The model aims to be "aggressively greedy" by selecting the action that promises the highest immediate profit based on the forecast.

* Risk Adjustment: The strategy is tempered by a risk-adjustment factor. This ensures that the model does not take excessively risky positions and balances the potential for high returns with the need for capital preservation.

* LP Formulation: This decision-making process is also formulated as a Linear Program. The model maximizes the risk-adjusted expected profit, subject to constraints like the available budget and portfolio limits.

# Performance and Results
The system was simulated over a historical period to evaluate its performance. The results demonstrate the viability of the strategy, showing a significant positive return on investment over the simulation period.

The equity curve below shows the growth of the portfolio's value over time, highlighting the effectiveness of the automated trading decisions.

A breakdown of individual trades reveals that the model was able to secure profits from various assets, validating the two-stage LP approach.
