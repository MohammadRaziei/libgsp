% Reference data generator for tests/cpp/test_learning_log_degrees.cpp
%
% Produces CSV files (full double precision) from the GSPBox / UNLocBoX
% implementations of:
%   gsp_compute_graph_learning_theta   (theta_*.csv, via theta.csv)
%   gsp_learn_graph_log_degrees        (W_*.csv)
%   prox_sum_log                       (prox_sum_log.csv)
%
% Usage (Octave >= 8 with the `statistics` package):
%   GSPBOX=/path/to/gspbox  UNLOCBOX=/path/to/unlocbox  octave-cli gen_reference.m
%
% NOTE: UNLocBoX's utils/vec.m shadows Octave's builtin vec and breaks
% squareform, so only the four needed UNLocBoX files are put on the path.

pkg load statistics;
gspbox   = getenv('GSPBOX');    if isempty(gspbox),   gspbox   = '/home/claude/gspbox';   end
unlocbox = getenv('UNLOCBOX');  if isempty(unlocbox), unlocbox = '/home/claude/unlocbox'; end
outdir = fileparts(mfilename('fullpath'));

addpath(fullfile(gspbox, 'learn_graph'));
addpath(fullfile(gspbox, 'utils'));
tmp = tempname(); mkdir(tmp);
for f = {'utils/squareform_sp.m','utils/sum_squareform.m','utils/lin_map.m','prox/prox_sum_log.m'}
    copyfile(fullfile(unlocbox, f{1}), tmp);
end
addpath(tmp);

function save_csv(name, M)
    dlmwrite(name, M, 'precision', '%.17g');
end

rand('twister', 42);
n = 20;
X = rand(n, 2);
G = X*X'; d = diag(G);
Z = max(d + d' - 2*G, 0); Z(1:n+1:end) = 0;    % squared euclidean distances
save_csv(fullfile(outdir, 'X.csv'), X);
save_csv(fullfile(outdir, 'Z.csv'), Z);

%% theta (both bounds, both mean types)
rows = [];
for gm = [0 1]
    for k = [1 2 3 5 8]
        [theta, tmin, tmax] = gsp_compute_graph_learning_theta(Z, k, gm);
        rows(end+1, :) = [k, gm, theta, tmin, tmax]; %#ok<AGROW>
    end
end
save_csv(fullfile(outdir, 'theta.csv'), rows);

%% solver cases. Inputs are saved already scaled, so the solver is tested
%% independently of theta.
theta3 = gsp_compute_graph_learning_theta(Z, 3);
theta5 = gsp_compute_graph_learning_theta(Z, 5);

p.verbosity = 0; p.maxit = 200000; p.tol = 1e-12; p.step_size = 0.5;

function report(tag, info, p)
    it = sum(~isnan(info.f_eval));
    printf('%-10s iterations=%d (maxit=%d)\n', tag, it, p.maxit);
end

% case 1: alpha=1, beta=1
Zs = theta3 * Z;
save_csv(fullfile(outdir, 'Zs_case1.csv'), Zs);
[W1, info] = gsp_learn_graph_log_degrees(Zs, 1, 1, p); report('case1', info, p);
save_csv(fullfile(outdir, 'W_case1.csv'), W1);
% objective terms at the last iteration: f, g, h, f+g+h, pos_violation
it = sum(~isnan(info.f_eval));
save_csv(fullfile(outdir, 'obj_case1.csv'), ...
    [info.f_eval(it), info.g_eval(it), info.h_eval(it), info.fgh_eval(it), info.pos_violation(it)]);

% case 2: alpha=2, beta=0.5 (same input)
[W2, info] = gsp_learn_graph_log_degrees(Zs, 2, 0.5, p); report('case2', info, p);
save_csv(fullfile(outdir, 'W_case2.csv'), W2);

% case 6: alpha=3, beta=1 (alpha*beta != 1), same input as case 1
[W6, info] = gsp_learn_graph_log_degrees(Zs, 3, 1, p); report('case6', info, p);
save_csv(fullfile(outdir, 'W_case6.csv'), W6);

% case 3: max_w = 0.3, theta from k=5
Zs5 = theta5 * Z;
save_csv(fullfile(outdir, 'Zs_case3.csv'), Zs5);
p3 = p; p3.max_w = 0.3;
[W3, info] = gsp_learn_graph_log_degrees(Zs5, 1, 1, p3); report('case3', info, p);
save_csv(fullfile(outdir, 'W_case3.csv'), W3);

% case 4: prior W0 = W1, c = 0.5 (input as in case 1)
p4 = p; p4.w_0 = W1; p4.c = 0.5;
[W4, info] = gsp_learn_graph_log_degrees(Zs, 1, 1, p4); report('case4', info, p);
save_csv(fullfile(outdir, 'W_case4.csv'), W4);
save_csv(fullfile(outdir, 'W0_case4.csv'), W1);

% case 5: sparse / masked (symmetrised 6-NN pattern), fix_zeros
[~, idx] = sort(Z + diag(inf(n,1)), 2);
mask = zeros(n);
for i = 1:n, mask(i, idx(i, 1:6)) = 1; end
mask = max(mask, mask');
Zm = Zs .* mask;
save_csv(fullfile(outdir, 'mask_case5.csv'), mask);
save_csv(fullfile(outdir, 'Zs_case5.csv'), Zm);
p5 = p; p5.fix_zeros = true; p5.edge_mask = mask;
[W5, info] = gsp_learn_graph_log_degrees(Zm, 1, 1, p5); report('case5', info, p);
save_csv(fullfile(outdir, 'W_case5.csv'), full(W5));

%% prox_sum_log
x = linspace(-2, 3, 11)';
pp.verbose = 0;
y = arrayfun(@(v) prox_sum_log(v, 0.7, pp), x);
save_csv(fullfile(outdir, 'prox_sum_log.csv'), [x, repmat(0.7, size(x)), y]);

printf('written to %s\n', outdir);
