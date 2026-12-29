% Reference values for tcer, from GSPBox's gsp_learn_tcer under Octave. Run in this directory:
%   GSPBOX=/path/to/gspbox octave -q gen_reference_tcer.m
% tcer_U.csv: an orthonormal basis (12 x 12), tcer_X.csv: data (12 x 5: fewer samples than nodes),
% tcer.csv: TCER, TCER sorted, TCER of a random basis
tmp = tempname(); mkdir(tmp);
copyfile(fullfile(getenv('GSPBOX'), 'learn_graph', 'gsp_learn_tcer.m'), tmp); addpath(tmp);
randn('seed', 5);
[U, ~] = qr(randn(12));
X = randn(12, 5);
G.N = 12; G.U = U;
[t, r] = gsp_learn_tcer(G, X);
p.sort = 1;
ts = gsp_learn_tcer(G, X, p);
dlmwrite('tcer_U.csv', U, 'precision', '%.17g');
dlmwrite('tcer_X.csv', X, 'precision', '%.17g');
dlmwrite('tcer.csv', [t ts r], 'precision', '%.17g');
printf('%.6f %.6f %.6f\n', t, ts, r);
