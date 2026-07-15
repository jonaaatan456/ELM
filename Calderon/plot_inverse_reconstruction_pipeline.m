%PLOT_INVERSE_RECONSTRUCTION_PIPELINE  NN then FEM latent inverse reconstruction losses.
%
% Expects MATLAB exports from inverse_reconstruction.py with filenames
%   reconstruction_tgt<target_seed>_nn.mat
%   reconstruction_tgt<target_seed>_fem.mat
%
% Single plot:
%   - NN surrogate loss (optimized) for NN iterations only
%   - True FEM boundary misfit connected across NN + FEM phases
close all
clear all
%% --- User settings ---
%%USE 333 and 7 for sequence

%ellipses
%target_seed = 1534;
%target_seed = 1201;
%target_seed=200;
target_seed=7000;

%cracks
%target_seed=9879;
target_seed=42155;
%target_seed=1362
%target_seed=132546
%target_seed=30020

data_dir = '.';   % directory containing the reconstruction_tgt*_*.mat files
%% --- Load exports ---
nn_file = fullfile(data_dir, sprintf('reconstruction_tgt%d_nn.mat', target_seed));
fem_file = fullfile(data_dir, sprintf('reconstruction_tgt%d_fem.mat', target_seed));

if ~isfile(nn_file)
    error('plot_inverse_reconstruction_pipeline:missingNN', ...
        'NN file not found: %s', nn_file);
end
if ~isfile(fem_file)
    error('plot_inverse_reconstruction_pipeline:missingFEM', ...
        'FEM file not found: %s', fem_file);
end


n = 512;
v = linspace(0,1,n);

pos = [ ...
    0.00 0.04 0.08 0.12 0.16 0.20 ...
    0.80 0.90 1.00 ...
];

colors = [
    0.45 0.65 1.00 ;   % brighter blue
    0.35 0.85 1.00 ;   % brighter cyan
    0.45 0.95 0.60 ;   % brighter green
    0.95 0.95 0.35 ;   % bright yellow-green
    1.00 0.70 0.35 ;   % bright orange
    1.00 0.55 0.55 ;   % light red

    0.55 0.00 0.00 ;   % crack begins: dark red
    0.25 0.00 0.00 ;   % very dark red
    0.00 0.00 0.00     % black
];

cmap = interp1(pos, colors, v, 'linear');
%cmap='gray';


S_nn = load(nn_file);

S_fem = load(fem_file);

assert_target_seed(S_nn, target_seed, nn_file);
assert_target_seed(S_fem, target_seed, fem_file);

nn_iter = S_nn.iter_idx(:);
nn_loss = S_nn.loss_hist(:);
fem_iter = S_fem.iter_idx(:);
fem_loss = S_fem.loss_hist(:);
%%%fem_loss = S_fem.-fem_loss_raw_hist(:);

if ~isfield(S_nn, 'fem_loss_hist')
    error('plot_inverse_reconstruction_pipeline:missingFemLoss', ...1534
        'NN file has no fem_loss_hist (re-export with current inverse_reconstruction.py).');
end
nn_fem_loss = S_nn.fem_loss_hist(:);

if numel(nn_iter) ~= numel(nn_loss) || numel(nn_iter) ~= numel(nn_fem_loss)
    error('plot_inverse_reconstruction_pipeline:lengthMismatch', ...
        'NN iter_idx / loss_hist / fem_loss_hist length mismatch.');
end
if numel(fem_iter) ~= numel(fem_loss)
    error('plot_inverse_reconstruction_pipeline:lengthMismatch', ...
        'FEM iter_idx / loss_hist length mismatch.');
end
if ~isfield(S_nn, 'img_l2_hist') || ~isfield(S_fem, 'img_l2_hist')
    error('plot_inverse_reconstruction_pipeline:missingImgL2', ...
        'Export files must contain img_l2_hist (re-export with inverse_reconstruction.py).');
end
nn_img_l2 = S_nn.img_l2_hist(:);
fem_img_l2 = S_fem.img_l2_hist(:);

nn_img_l2_rel=S_nn.img_l2_rel_hist(:);
fem_img_l2_rel=S_fem.img_l2_rel_hist(:);
if numel(nn_iter) ~= numel(nn_img_l2)
    error('plot_inverse_reconstruction_pipeline:lengthMismatch', ...
        'NN iter_idx / img_l2_hist length mismatch.');
end
if numel(fem_iter) ~= numel(fem_img_l2)
    error('plot_inverse_reconstruction_pipeline:lengthMismatch', ...
        'FEM iter_idx / img_l2_hist length mismatch.');
end

% Last global iteration index reached by the NN phase.
nn_end = nn_iter(end);

% Connected FEM misfit: NN phase uses fem_loss_hist; FEM phase uses loss_hist,% with FEM local iter 0 coinciding with NN final iter (duplicate point dropped).
if numel(fem_iter) > 1
    fem_true_iter = [nn_iter; nn_end + fem_iter(2:end)];
    fem_true_loss = [nn_fem_loss; fem_loss(2:end)];else
    fem_true_iter = nn_iter;
    fem_true_loss = nn_fem_loss;
end

% Connected L^2 image error: NN phase then FEM phase (handoff at nn_end).
if numel(fem_iter) > 1
    img_l2_iter = [nn_iter; nn_end + fem_iter(2:end)];
    img_l2_vals = [nn_img_l2; fem_img_l2(2:end)];
    img_l2_rel_vals = [nn_img_l2_rel; fem_img_l2_rel(2:end)];
else
    img_l2_iter = nn_iter;
    img_l2_vals = nn_img_l2;
    img_l2_rel_vals = nn_img_l2_rel;
end

pos = [0.20 0.15 0.70 0.75];

figh=figure('Position',[583 658 804 580])
ax=axes;
target_img = S_fem.target_img;
imagesc(target_img, [0, 1]); axis image off; colormap( cmap);
%title('$a^{\dagger}$','FontSize',50,'Interpreter','latex');
%colorbar
axis image off
clim([0,1])
cb=colorbar('westoutside')
cb.FontSize = 15;

figh=figure('Position',[583 658 804 580])
ax = axes;
pred_img_hist = S_nn.pred_img_hist;
pred = reshape(pred_img_hist(end,:), [64, 64]).';
imagesc(pred, [0, 1]); axis image off; colormap( cmap);
%title(sprintf('$\\Phi(z^{(%d)})$', fem_true_iter(end)),'FontSize',50,'Interpreter','latex');
axis image off
clim([0,1])
%colorbar

figh=figure('Position',[583 658 804 580]);
ax = axes;
pred_img_hist = S_fem.pred_img_hist;
pred = reshape(pred_img_hist(end,:), [64, 64]).';
imagesc(pred, [0, 1]); axis image off; colormap( cmap);
%title(sprintf('$\\Phi(z^{(%d)})$', fem_true_iter(end)),'FontSize',50,'Interpreter','latex');
axis image off
clim([0,1])
%colorbar

figh=figure('Position',[583 658 804 580])
ax = axes;
pred_img_hist = S_fem.pred_img_hist;
pred = reshape(pred_img_hist(end,:), [64, 64]).';
imagesc(abs(pred-target_img), [0, 1]); axis image off; colormap( cmap);
title('$|a^{\dagger}-\Phi(z^{(200)})|$','FontSize',50,'Interpreter','latex');
axis image off
clim([0,1])
colorbar


%% --- Plot boundary misfit (single axes) ---
figh=figure('Position',[583 658 804 580]);
ax=axes;
semilogy(ax, fem_true_iter(1:1:end), max(fem_true_loss(1:1:end), eps), 'r-', 'LineWidth', 4.5, ...
    'DisplayName', '$J^{\mathrm{FEM}}(z^{(i)})$');
hold on

semilogy(ax, nn_iter, max(nn_loss, eps), 'b-', 'LineWidth', 4.5, ...
    'DisplayName', '$J^{\mathrm{Net}}(z^{(i)})$');

%% --- Plot L^2 image error (connected NN -> FEM) ---
semilogy(ax, img_l2_iter, max(img_l2_vals, eps), 'k-', 'LineWidth', 4.5, ...
    'DisplayName', '$\|a^{\dagger}-\Phi(z^{(i)})\|_{\Omega}$');
xline(ax, nn_end, '--', 'Color', [0.35 0.35 0.35], 'LineWidth', 1.25, ...
    'HandleVisibility', 'off');
ax.FontSize = 20;
%xlabel(ax, 'Iteration $i$','FontSize',30,'Interpreter','latex');
ylabel(ax, 'Loss','FontSize',30,'Interpreter','latex');
lgd=legend(ax, 'Location', 'southwest','FontSize',20,'Interpreter','latex','NumColumns', 1,'Orientation','horizontal');
axis square


%% --- Local helpers ---
function assert_target_seed(S, expected_seed, path)
if ~isfield(S, 'target_seed')
    warning('plot_inverse_reconstruction_pipeline:noSeed', ...
        'File has no target_seed field: %s', path);
    return;
end
file_seed = double(S.target_seed);
if isscalar(file_seed) && file_seed ~= double(expected_seed)
    error('plot_inverse_reconstruction_pipeline:seedMismatch', ...
        'target_seed in %s (%d) does not match requested %d.', ...
        path, file_seed, expected_seed);
end
end
