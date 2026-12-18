% Reference data for tests/cpp/test_learning_demo_pipeline.cpp
%
% Non-graphical port of GSPBox's demos/gsp_demo_learn_graph_large.m (16x16 noisy grid, k = 4),
% with one deliberate change: the kNN search is EXACT (brute force). The demo calls FLANN with
% a single randomised kd-tree (checks = 256), which is approximate: on this kind of data about
% 17% of the nodes get a different 9-NN set than an exact search. libgsp (nanoflann/brute force)
% is exact, so an exact reference is the meaningful one.
%
% Usage:  GSPBOX=/path/to/gspbox UNLOCBOX=/path/to/unlocbox octave-cli gen_reference_demo.m
% See gen_reference.m for why only a few UNLocBoX files are put on the path.

warning('off', 'all');
pkg load statistics;
gspbox   = getenv('GSPBOX');    if isempty(gspbox),   gspbox   = '/home/claude/gspbox';   end
unlocbox = getenv('UNLOCBOX');  if isempty(unlocbox), unlocbox = '/home/claude/unlocbox'; end
outdir = fileparts(mfilename('fullpath'));

for d = {'graphs', 'utils', 'learn_graph', 'operators'}
    addpath(fullfile(gspbox, d{1}));
end
tmp = tempname(); mkdir(tmp);
for f = {'utils/squareform_sp.m','utils/sum_squareform.m','utils/lin_map.m','prox/prox_sum_log.m'}
    copyfile(fullfile(unlocbox, f{1}), tmp);
end
addpath(tmp);

function save_csv(name, M)
    dlmwrite(name, M, 'precision', '%.17g');
end

% thresholded weights as (row, col, value) triplets, 1-based
function save_triplets(name, W, thr)
    [i, j, v] = find(W .* (W >= thr));
    save_csv(name, [i, j, v]);
end

rand('twister', 1);
G = gsp_2dgrid(16); n = G.N;
X = G.coords + .05 * rand(size(G.coords));          % n x 2
Z = gsp_distanz(X').^2;                              % squared euclidean distances
save_csv(fullfile(outdir, 'demo_X.csv'), X);

k = 4; thr = 1e-4;
p.verbosity = 0; p.maxit = 200000; p.tol = 1e-12; p.step_size = 0.5;

% 1) dense
theta = gsp_compute_graph_learning_theta(Z, k);
[W1, i1] = gsp_learn_graph_log_degrees(theta * Z, 1, 1, p);
Wt1 = W1 .* (W1 >= thr);

% 2) dense Z restricted by a distance mask
mask = (Z < 0.02); mask(1:n+1:end) = 0;
p2 = p; p2.edge_mask = mask; p2.fix_zeros = 1;
[W2, i2] = gsp_learn_graph_log_degrees(theta * Z, 1, 1, p2);
Wt2 = W2 .* (W2 >= thr);

% 3) exact kNN with 2k+1 = 9 neighbours (self included), symmetrised with max(W, W')
K = 2*k + 1;
[Ds, Is] = sort(Z, 2);                               % ascending; column 1 is the node itself
assert(all(Is(:,1) == (1:n)'), 'a node is not its own nearest neighbour');
NN = Is(:, 1:K); D2 = Ds(:, 1:K);                    % squared distances
Zsp = sparse(repmat((1:n)', 1, K), NN, D2, n, n);    % sparse() drops the zero self distances
Zsp = gsp_symmetrize(Zsp, 'full');
Zsorted = D2(:, 2:end);                              % n x 8, no self column
theta_sorted = gsp_compute_graph_learning_theta(Zsorted, k, 0, true);
p3 = p; p3.edge_mask = (Zsp > 0); p3.fix_zeros = 1;
[W3, i3] = gsp_learn_graph_log_degrees(Zsp * theta_sorted, 1, 1, p3);
Wt3 = W3 .* (W3 >= thr);

% no weight may sit so close to the threshold that round-off could flip it
for c = {W1, W2, W3}
    w = c{1}(:); w = w(w > 0);
    assert(min(abs(w - thr)) > 1e-8, 'weight too close to the threshold');
end

save_csv(fullfile(outdir, 'demo_theta.csv'), [theta, theta_sorted]);
save_csv(fullfile(outdir, 'demo_knn_idx.csv'), NN(:, 2:end));       % 1-based, self excluded
save_triplets(fullfile(outdir, 'demo_W_dense.csv'), W1, thr);
save_triplets(fullfile(outdir, 'demo_W_mask.csv'),  W2, thr);
save_triplets(fullfile(outdir, 'demo_W_knn.csv'),   W3, thr);

stats = [nnz(Wt1)/n, nnz(Wt2)/n, nnz(Wt3)/n, ...
         norm(Wt1 - Wt2, 'fro') / norm(Wt1, 'fro'), ...
         norm(Wt1 - Wt3, 'fro') / norm(Wt1, 'fro'), ...
         nnz(mask), nnz(Zsp)];
save_csv(fullfile(outdir, 'demo_stats.csv'), stats);

printf('theta dense=%.6f sorted=%.6f\n', theta, theta_sorted);
printf('avg edges/node: dense=%.3f mask=%.3f knn=%.3f\n', stats(1), stats(2), stats(3));
printf('rel diff dense-mask=%.4f dense-knn=%.4f   nnz(mask)=%d nnz(Zsp)=%d\n', stats(4), stats(5), stats(6), stats(7));
