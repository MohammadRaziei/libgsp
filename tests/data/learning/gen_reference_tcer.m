% Reference values for tcer, from GSPBox's gsp_learn_tcer under Octave. Run in this directory:
%   GSPBOX=/path/to/gspbox octave -q gen_reference_tcer.m
% The graph is a path of 12 nodes with weights 1..11 (no repeated eigenvalues).
% stationarity.csv: gsp_stationarity_ratio of the same data
% tcer_X.csv: data (12 x 5: fewer signals than nodes), tcer.csv: TCER, TCER sorted
tmp = tempname(); mkdir(tmp);
copyfile(fullfile(getenv('GSPBOX'), 'learn_graph', 'gsp_learn_tcer.m'), tmp); copyfile(fullfile(getenv('GSPBOX'), 'stationarity', 'gsp_stationarity_ratio.m'), tmp);
addpath(tmp);
W = diag(1:11, 1); W = W + W';
[U, D] = eig(diag(sum(W)) - W);
[~, order] = sort(diag(D));
randn('seed', 5);
X = randn(12, 5);
G.N = 12; G.U = U(:, order);
t = gsp_learn_tcer(G, X);
p.sort = 1;
ts = gsp_learn_tcer(G, X, p);
dlmwrite('tcer_X.csv', X, 'precision', '%.17g');
dlmwrite('tcer.csv', [t ts], 'precision', '%.17g');
dlmwrite('stationarity.csv', gsp_stationarity_ratio(G, X * X'), 'precision', '%.17g');
printf('%.6f %.6f\n', t, ts);
