% Reference values for l2_degrees, from GSPBox's gsp_learn_graph_l2_degrees under Octave. Run in this directory:
%   GSPBOX=/path/to/gspbox UNLOCBOX=/path/to/unlocbox octave -q gen_reference_l2.m
% l2.csv, one row per pair (i, j), i < j, ordered by i then j: z, mask, w0, W_case1 .. W_case4
gspbox = getenv('GSPBOX');
unl = getenv('UNLOCBOX');
tmp = tempname(); mkdir(tmp);   % only the files needed: whole toolboxes shadow Octave functions
files = {fullfile(gspbox,'learn_graph','gsp_learn_graph_l2_degrees.m'), fullfile(unl,'utils','squareform_sp.m'), ...
         fullfile(unl,'utils','sum_squareform.m'), fullfile(unl,'utils','lin_map.m')};
for i = 1:numel(files), copyfile(files{i}, tmp); end
addpath(tmp);
pkg load statistics

rand('twister', 3);
n = 20;
X = rand(n, 2);
z = pdist(X)(:).^2;   % the order squareform_sp uses: (0,1), (0,2), ...
l = numel(z);
mask = double(rand(l, 1) < 0.5);
w0 = rand(l, 1);

p.verbosity = 0; p.maxit = 200000; p.tol = 1e-12;
W1 = gsp_learn_graph_l2_degrees(z, 1, p);
q = p; q.max_w = 0.3;                    W2 = gsp_learn_graph_l2_degrees(z, 0.2, q);
q = p; q.w_0 = w0; q.c = 0.5;            W3 = gsp_learn_graph_l2_degrees(z, 1, q);
q = p; q.fix_zeros = true; q.edge_mask = mask; W4 = gsp_learn_graph_l2_degrees(z, 1, q);
dlmwrite('l2.csv', [z mask w0 full(W1) full(W2) full(W3) full(W4)], 'precision', '%.17g');
printf('sum(w)*2 = %g %g %g %g (n = %d)\n', 2*sum([W1 W2 W3 W4]), n);
printf('nnz = %d %d %d %d\n', sum([W1 W2 W3 W4] > 1e-6));
