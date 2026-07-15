% Plot boundary MLP train/val MSE from train_network_boundary.py,
% train_network_boundary_ellipse.py, or train_network_boundary_grf_cracks.py
% (same *_loss_history.mat format).
clear; 
close all;

% --- edit this path if needed ---
% Latent boundary NN (ellipse VAE):
loss_mat_path = 'Network_boundary_latent_loss_history.mat';
%Ellipse-parameter boundary NN:
%loss_mat_path = 'Network_boundary_ellipse_param_loss_history.mat';
% GRF-crack latent boundary NN:
%loss_mat_path = 'Network_boundary_grf_crack_latent_loss_history.mat';



if ~isfile(loss_mat_path)
    error('File not found: %s', loss_mat_path);
end

S = load(loss_mat_path);

% Column vectors (works whether saved as Nx1 or 1xN)
ep        = S.epoch(:);
train_mse = S.train_mse(:);
val_mse   = S.val_mse(:);

if isfield(S, 'lr')
    lr = S.lr(:);
else
    lr = nan(size(ep));
end

fprintf('Loaded %s (%d points)\n', loss_mat_path, numel(ep));

%% Train vs validation MSE (log scale)
figh=figure('Position',[583 658 804 580])
ax=axes;
semilogy(ep(1:5:end), train_mse(1:5:end), 'b-', 'LineWidth', 4); hold on;
semilogy(ep(1:4:end), val_mse(1:4:end),   'r-', 'LineWidth', 4);
ax.FontSize = 10;
xlabel('Epoch','FontSize',30,'Interpreter','latex');
ylabel('$L^{\mathrm{Net}}$','FontSize',30,'Interpreter','latex');
legend('Train', 'Validation','FontSize',20,'Interpreter','latex', 'Location', 'best');
axis square
grid off;


%% Optional: learning rate (if recorded)
if any(isfinite(lr))
    figure('Color', 'w');
    plot(ep, lr, 'k-o', 'LineWidth', 1.5, 'MarkerSize', 4);
    grid on;
    xlabel('Epoch');
    ylabel('Learning rate');
    title('Learning rate');
end

%% Optional: validation-only file (usually redundant)
[folder, base, ~] = fileparts(loss_mat_path);
val_path = fullfile(folder, strrep(base, '_loss_history', '_val_loss_history'));
if isfile(val_path)
    V = load(val_path);
    fprintf('Also found validation file: %s\n', val_path);
    % V.epoch, V.mse (same as val_mse above)
end