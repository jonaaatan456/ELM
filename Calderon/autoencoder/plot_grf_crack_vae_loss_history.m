function plot_grf_crack_vae_loss_history(loss_mat_path)
clear all
close all
%PLOT_GRF_CRACK_VAE_LOSS_HISTORY  Plot train/val loss curves for GRF+crack VAE.
%
%   plot_grf_crack_vae_loss_history
%   plot_grf_crack_vae_loss_history('grf_crack_vae_loss_history.mat')
%
% Loads {prefix}_loss_history.mat written by train_autoencoder_grf_cracks.py
% (logged at epochs 1, 10, 20, ...). If {prefix}_val_loss_history.mat exists
% beside it, validation MSE is overlaid on the validation-terms figure.
%
% Figures:
%   1) Train vs val total loss (log scale)
%   2) Train loss terms (recon, weighted edge, weighted KL)
%   3) Val loss terms (+ MSE if available)
%   4) beta_kl and learning rate vs epoch

if nargin < 1 || isempty(loss_mat_path)
    loss_mat_path = 'grf_crack_vae_loss_history.mat';
end

if ~isfile(loss_mat_path)
    error('File not found: %s', loss_mat_path);
end

S = load(loss_mat_path);
ep = colvec(S, 'epoch');

train_total = colvec(S, 'train_total');
train_recon = colvec(S, 'train_recon');
train_edge = colvec(S, 'train_edge');
train_edge_w = colvec(S, 'train_edge_weighted');
train_kl = colvec(S, 'train_kl');
train_kl_w = colvec(S, 'train_kl_weighted');

val_total = colvec(S, 'val_total');
val_recon = colvec(S, 'val_recon');
val_edge = colvec(S, 'val_edge');
val_edge_w = colvec(S, 'val_edge_weighted');
val_kl = colvec(S, 'val_kl');
val_kl_w = colvec(S, 'val_kl_weighted');

beta_kl = colvec(S, 'beta_kl');
lr = colvec(S, 'lr');

edge_w = scalar_or_default(S, 'edge_loss_weight', NaN);
use_vae = scalar_or_default(S, 'use_vae', 1);

[val_dir, base, ~] = fileparts(loss_mat_path);
val_path = fullfile(val_dir, strrep(base, '_loss_history', '_val_loss_history'));
if strcmp(val_path, loss_mat_path)
    val_path = fullfile(val_dir, [base '_val.mat']);
end
has_val_file = isfile(val_path);
val_mse = [];
if has_val_file
    V = load(val_path);
    val_mse = colvec(V, 'mse');
end

fprintf('Loaded %s (%d points)\n', loss_mat_path, numel(ep));
if has_val_file
    fprintf('  validation detail: %s\n', val_path);
end
if ~isnan(edge_w)
    fprintf('  edge_loss_weight = %.6g | use_vae = %d\n', edge_w, use_vae);
end

%% Total loss
figure();
semilogy(ep(1:5:end), train_total(1:5:end), 'b-', 'LineWidth', 1.8); 
hold on;
semilogy(ep(1:3:end), val_total(1:3:end), 'r-', 'LineWidth', 1.8);
grid off;
xlabel('Epoch','FontSize',20,'Interpreter','latex');
ylabel('$L^{\mathrm{VAE}}$','FontSize',30,'Interpreter','latex');
legend('Train', 'Validation', 'Location', 'best', 'FontSize',20,'Interpreter','latex');
%title('GRF+crack VAE: train vs validation total loss');
axis square

%% Train terms
figure('Name', 'GRF+crack VAE train loss terms', 'Color', 'w');
plot(ep, train_recon, '-o', 'LineWidth', 1.2, 'MarkerSize', 4); hold on;
plot(ep, train_edge_w, '-o', 'LineWidth', 1.2, 'MarkerSize', 4);
leg = {'recon', 'edge (weighted)'};
if use_vae
    plot(ep, train_kl_w, '-o', 'LineWidth', 1.2, 'MarkerSize', 4);
    leg{end+1} = 'KL (weighted)';
end
grid on;
xlabel('Epoch');
ylabel('Loss');
legend(leg, 'Location', 'best');
title('Training loss terms');

%% Validation terms
figure('Name', 'GRF+crack VAE validation loss terms', 'Color', 'w');
plot(ep, val_recon, '-s', 'LineWidth', 1.2, 'MarkerSize', 4); hold on;
plot(ep, val_edge_w, '-s', 'LineWidth', 1.2, 'MarkerSize', 4);
leg_val = {'recon', 'edge (weighted)'};
if use_vae
    plot(ep, val_kl_w, '-s', 'LineWidth', 1.2, 'MarkerSize', 4);
    leg_val{end+1} = 'KL (weighted)';
end
if ~isempty(val_mse)
    yyaxis right;
    plot(ep, val_mse, '-^', 'LineWidth', 1.0, 'MarkerSize', 4, 'Color', [0.5 0.5 0.5]);
    ylabel('MSE (monitoring)');
    yyaxis left;
    leg_val{end+1} = 'MSE';
end
grid on;
xlabel('Epoch');
ylabel('Loss');
legend(leg_val, 'Location', 'best');
title('Validation loss terms');

%% Raw edge / KL (unweighted) — optional diagnostic
figure('Name', 'GRF+crack VAE raw edge and KL', 'Color', 'w');
plot(ep, train_edge, '-o', 'LineWidth', 1.2, 'MarkerSize', 4); hold on;
plot(ep, val_edge, '-s', 'LineWidth', 1.2, 'MarkerSize', 4);
if use_vae
    plot(ep, train_kl, '-o', 'LineWidth', 1.0, 'MarkerSize', 3);
    plot(ep, val_kl, '-s', 'LineWidth', 1.0, 'MarkerSize', 3);
    legend('train edge', 'val edge', 'train KL (raw)', 'val KL (raw)', 'Location', 'best');
else
    legend('train edge', 'val edge', 'Location', 'best');
end
grid on;
xlabel('Epoch');
ylabel('Loss');
title('Unweighted edge and KL terms');

%% Schedules
figure();
plot(ep, beta_kl, 'b-', 'LineWidth', 1.8);
ylabel('$\beta$', 'FontSize',30,'Interpreter','latex');
xlabel('Epoch','FontSize',20,'Interpreter','latex');
axis square

end

function v = colvec(S, name)
if ~isfield(S, name)
    error('Missing field ''%s'' in .mat file.', name);
end
v = double(S.(name)(:));
end

function x = scalar_or_default(S, name, default)
if isfield(S, name)
    x = double(S.(name));
    if numel(x) > 1
        x = x(1);
    end
else
    x = default;
end
end
