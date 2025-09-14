% -- Params
int: N_TRADES;  % Number of possible trade types

% -- Input Data
float: available_capital;
array[1..N_TRADES] of float: trade_scores;          % Profitability score for each trade
array[1..N_TRADES] of float: margin_requirements;   % Margin per dollar of position size

% -- Decision Variables ---
% The dollar size of the position to take for each trade type

array[1..N_TRADES] of var 0.0..available_capital * 10.0: position_size;

% -- Constraints
% Budget constraint: Total margin used cannot exceed available capital
constraint sum(i in 1..N_TRADES) (position_size[i] * margin_requirements[i]) <= available_capital;

% -- Objective Function
% Maximize the total portfolio score. The LP solver will find the corner
% solution, putting all capital into the trade with the highest score.
solve maximize sum(i in 1..N_TRADES) (position_size[i] * trade_scores[i]);

% -- Output
output ["position_sizes:", show(position_size), "\n"];
