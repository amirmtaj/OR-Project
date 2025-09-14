% -- Parameters
int: N; % Number of data points
int: M; % Number of features
par float: lambda; % Regularization parameter

% -- Input Data
array[1..N, 1..M] of float: X; % Feature matrix (historical data)
array[1..N] of float: y;       % Target vector (normalized price to predict)

% -- Decision Variables
% Bounding variables helps with solver stability.
float: var_bound = 1405.0;
array[1..M] of var -var_bound..var_bound: beta; % Coefficients for features
var -var_bound..var_bound: beta0; % Intercept term

% Auxiliary variables for LAD (L1 Loss)
array[1..N] of var 0..var_bound: u;
% Auxiliary variables for Lasso (L1 Regularization)
array[1..M] of var 0..var_bound: v;

% --- Constraints ---
% Linearization of the absolute error for L1 Loss: u[i] >= |y_pred[i] - y[i]|
constraint forall(i in 1..N) (
    let {
        var float: y_pred = beta0 + sum(j in 1..M) (X[i, j] * beta[j]);
    } in
    u[i] >= y_pred - y[i] /\ u[i] >= -(y_pred - y[i])
);

% Linearization of the absolute coefficients for L1 Regularization: v[j] >= |beta[j]|
constraint forall(j in 1..M) (
    v[j] >= beta[j] /\ v[j] >= -beta[j]
);

% -- Objective Function
% Minimize: (Sum of Absolute Errors) + (L1 Regularization Penalty)
solve minimize sum(i in 1..N) (u[i]) + lambda * sum(j in 1..M) (v[j]);

output [
    "--- LAD + Lasso Regression Results ---\n",
    "Intercept (beta0): ", show(beta0), "\n\n",
    "Coefficients (beta):\n"
]
++ [
    "  Feature " ++ show(j) ++ ": " ++ show(beta[j]) ++ "\n" | j in 1..M
];
