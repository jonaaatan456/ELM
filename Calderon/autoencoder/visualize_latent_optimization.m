
% Visualize latent inverse optimization dynamics from .mat output.
%
% Usage:
%   visualize_latent_optimization
%   visualize_latent_optimization('LatentLossGrad_autodiff_jax.mat', 0.02)
close all
clear all

mat_file = 'LatentLossGrad_autodiff_jax.mat';
% mat_file = 'LatentImageBCE_reconstruction_jax.mat'


pause_sec = 0.01;
iter_stride = 1;


S = load(mat_file);

% required_fields = {'pred_img_hist','target_img','loss_hist','bce_hist','p','n_iter'};
% for k = 1:numel(required_fields)
%     if ~isfield(S, required_fields{k})
%         error('Missing field "%s" in %s', required_fields{k}, mat_file);
%     end
% end

p = double(S.p);
n_iter = double(S.n_iter);
pred_img_hist = S.pred_img_hist;     % (n_iter+1, p*p)
target_img = S.target_img;           % (p, p)
loss_hist = S.loss_hist(:);
% bce_hist = S.bce_hist(:);

if size(pred_img_hist, 2) ~= p * p
    error('pred_img_hist has incompatible size with p.');
end
% if numel(loss_hist) ~= n_iter + 1 || numel(bce_hist) ~= n_iter + 1
%     error('loss_hist/bce_hist lengths must be n_iter+1.');
% end

figure('Color', 'w', 'Name', 'Latent Optimization Dynamics');
tiledlayout(2,2,'Padding','compact','TileSpacing','compact');

ax1 = nexttile(1);
imagesc(target_img, [0, 1]); axis image off; colormap(ax1, gray);
title(ax1, 'Target Image');

ax2 = nexttile(2);
% Python flatten uses row-major (C-order). MATLAB reshape is column-major,
% so transpose after reshape to preserve orientation.
pred0 = reshape(pred_img_hist(1,:), [p, p]).';
hPred = imagesc(pred0, [0, 1]); axis image off; colormap(ax2, gray);
title(ax2, 'Predicted (iter 0)');

ax3 = nexttile(3);
Loss = semilogy(0, loss_hist(1), 'b-', 'LineWidth', 1.5);
grid on; xlabel('Iteration i'); ylabel('Loss(z_i)');
xlim([0, n_iter]);
% 
% ax4 = nexttile(4);
% hBCE = semilogy(0, bce_hist(1), 'r-', 'LineWidth', 1.5);
% grid on; xlabel('Iteration'); ylabel('Image BCE');
% xlim([0, n_iter]);

for it = 0:iter_stride:n_iter
    pred_img = reshape(pred_img_hist(it+1,:), [p, p]).';
    set(hPred, 'CData', pred_img);
    title(ax2, sprintf('Predicted (iter %d)', it));

    set(Loss, 'XData', 0:it, 'YData', loss_hist(1:it+1));
    % set(hBCE,  'XData', 0:it, 'YData', bce_hist(1:it+1));

    drawnow;
    pause(pause_sec);
end

