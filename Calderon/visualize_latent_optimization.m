
% Visualize latent inverse optimization dynamics from .mat output.
%
% Usage:
%   visualize_latent_optimization
%   visualize_latent_optimization('LatentLossGrad_autodiff_jax.mat', 0.02)
close all
clear all

%mat_file = ['reconstruction_grf_latent_fem.mat']; %iter: 150
% mat_file = 'LatentImageBCE_reconstruction_jax.mat'
% Latent VAE optimization (inverse_reconstruction.py):

% Ellipses VAE
%mat_file='reconstruction_tgt900_nn.mat'
%mat_file='reconstruction_tgt54068_nn.mat'

% Analytical ellipse parameters (inverse_reconstruction_ellipse_param.py):
%mat_file='reconstruction_tgt54068_ellipse_param_nn.mat'
%mat_file='reconstruction_tgt900_ellipse_param_nn.mat'

%Cracks
%mat_file='reconstruction_tgt2011244121_nn.mat'
mat_file='reconstruction_tgt2011244121_nn.mat'
%mat_file='reconstruction_tgt37_nn.mat'


%mat_file='reconstruction_tgt9879_fem.mat';
%mat_file='reconstruction_tgt900_fem.mat'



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
%colormap(cmap);

clim([0 1]);

pause_sec = 0.01;
iter_stride = 2;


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
nn_loss = S.loss_hist(:);
if isfield(S, 'fem_loss_hist')
    nn_fem_loss = S.fem_loss_hist(:);
else
    nn_fem_loss = nan(size(nn_loss));
end
nn_img_l2 = S.img_l2_hist(:);
% bce_hist = S.bce_hist(:);

if size(pred_img_hist, 2) ~= p * p
    error('pred_img_hist has incompatible size with p.');
end
% if numel(loss_hist) ~= n_iter + 1 || numel(bce_hist) ~= n_iter + 1
%     error('loss_hist/bce_hist lengths must be n_iter+1.');
% end

figh=figure('Position',[583 658 804 580])
imagesc(target_img, [0, 1]); axis image off; colormap(cmap);
title('$a^{\dagger}$','FontSize',50,'Interpreter','latex');
colorbar
% 



figh=figure('Position',[583 658 804 580])
pred0 = reshape(pred_img_hist(1+1,:), [p, p]).';
imagesc(pred0, [0, 1]); axis image off; colormap(cmap);
%title('$a^{(0)}=\Phi(z^{(0)})$','Fontsize',40,'Interpreter','latex');
title('$a^{(1)}$','Fontsize',40,'Interpreter','latex');
%colorbar

% figure()
% pred0 = reshape(pred_img_hist(10001,:), [p, p]).';
% imagesc(pred0, [0, 1]); axis image off; colormap(cmap);
% title('$a^{(10000)}$','Fontsize',50,'Interpreter','latex');
% colorbar
% 
% figure()
% pred0 = reshape(pred_img_hist(end,:), [p, p]).';
% imagesc(pred0, [0, 1]); axis image off; colormap(cmap);
% title('$a^{(100000)}$','Fontsize',30,'Interpreter','latex');
% 

title_font=30;
figh=figure('Position',[264 400 1775 838])
tiledlayout(2,4,'Padding','compact','TileSpacing','compact');
ax1 = nexttile(1);
pred0 = reshape(pred_img_hist(1,:), [p, p]).';
imagesc(pred0, [0, 1]); axis image off; colormap(ax1,cmap);
title('$a^{(0)}=\Phi(z^{(0)})$','Fontsize',title_font,'Interpreter','latex');
%title('$a^{(0)}=\Phi(\mu^{(0)})$','Fontsize',title_font,'Interpreter','latex');
%cb=colorbar('westoutside');
%cb.FontSize = 15;
axis image off;


ax2 = nexttile(2);
pred0 = reshape(pred_img_hist(1+5,:), [p, p]).';
imagesc(pred0, [0, 1]); axis image off; colormap(ax2,cmap);
title('$a^{(5)}=\Phi(z^{(5)})$','Fontsize',title_font,'Interpreter','latex');
%title('$a^{(3)}=\Phi(\mu^{(3)})$','Fontsize',title_font,'Interpreter','latex');
%cb=colorbar('westoutside');
%cb.FontSize = 15;
axis image off;

ax3 = nexttile(3);
pred0 = reshape(pred_img_hist(1+10,:), [p, p]).';
imagesc(pred0, [0, 1]); axis image off; colormap(ax3,cmap);
title('$a^{(10)}=\Phi(z^{(10)})$','Fontsize',title_font,'Interpreter','latex');
%title('$a^{(6)}=\Phi(\mu^{(6)})$','Fontsize',title_font,'Interpreter','latex');
%cb=colorbar('westoutside');
%cb.FontSize = 15;
axis image off;

ax4 = nexttile(4);
pred0 = reshape(pred_img_hist(1+20,:), [p, p]).';
imagesc(pred0, [0, 1]); axis image off; colormap(ax4,cmap);
title('$a^{(20)}=\Phi(z^{(20)})$','Fontsize',title_font,'Interpreter','latex');
%title('$a^{(15)}=\Phi(\mu^{(15)})$','Fontsize',title_font,'Interpreter','latex');
%cb=colorbar('westoutside');
%cb.FontSize = 15;
axis image off;

ax5 = nexttile(5);
pred0 = reshape(pred_img_hist(1+100,:), [p, p]).';
imagesc(pred0, [0, 1]); axis image off; colormap(ax5,cmap);
title('$a^{(100)}=\Phi(z^{(100)})$','Fontsize',title_font,'Interpreter','latex');
%title('$a^{(100)}=\Phi(\mu^{(100)})$','Fontsize',title_font,'Interpreter','latex');
%cb=colorbar('westoutside');
%cb.FontSize = 15;
axis image off;

ax6 = nexttile(6);
imagesc(target_img, [0, 1]); axis image off; colormap(ax6,cmap);
title('$a^{\dagger}$','Fontsize',title_font,'Interpreter','latex');
%cb=colorbar('westoutside');
%cb.FontSize = 15;
axis image off;

ax7 = nexttile(7);
pred0 = reshape(pred_img_hist(101,:), [p, p]).';
imagesc(abs(pred0-target_img), [0, 1]); axis image off; colormap(ax7,cmap);
title('$|a^{\dagger}-a^{(100)}|$','Fontsize',title_font,'Interpreter','latex');
%title('$|a^{\dagger}-a^{(100)}|$','Fontsize',title_font,'Interpreter','latex');
cb=colorbar;
cb.FontSize = 15;
axis image off;

ax8 = nexttile(8);
semilogy(1:101, nn_fem_loss(1:101), 'r-', 'LineWidth', 4,'DisplayName', '$J^{\mathrm{FEM}}(z^{(i)})$');
hold on;
semilogy(1:101, nn_loss(1:101), 'b-', 'LineWidth', 4,'DisplayName', '$J^{\mathrm{Net}}(z^{(i)})$');
semilogy(1:101, nn_img_l2(1:101), 'k-', 'LineWidth', 4, ...
    'DisplayName', '$\|a^{\dagger}-\Phi(z^{(i)})\|_{\Omega}$');
xlabel('Iteration $i$','FontSize',30,'Interpreter','latex'); 
ylabel("Loss",'FontSize',30,'Interpreter','latex');
lgd=legend('Location', 'southwest','FontSize',20,'Interpreter','latex','NumColumns', 1,'Orientation','horizontal');
axis square

figh=figure('Position',[583 658 804 580])
pred0 = reshape(pred_img_hist(101,:), [p, p]).';
imagesc(abs(pred0-target_img), [0, 1]); axis image off; colormap(cmap);
title('$|a^{\dagger}-\Phi(z^{(100)})|$','Fontsize',20,'Interpreter','latex');
colorbar
clim([0,1])

pos = [0.20 0.15 0.70 0.75];
figh=figure('Position',[583 658 804 580])
ax=axes;
%ax.Position=pos;
semilogy( 0:100, max(nn_loss(1:101), eps), 'b-', 'LineWidth', 1.8, ...
    'DisplayName', '$J^{\mathrm{Net}}(z^{(i)})$');
hold on
semilogy( 0:100, max(nn_fem_loss(1:101), eps), 'r-', 'LineWidth', 1.8, ...
   'DisplayName', '$J^{\mathrm{FEM}}(z^{(i)})$');
%% --- Plot L^2 image error (connected NN -> FEM) ---
semilogy( 0:100, max(nn_img_l2(1:101), eps), 'k-', 'LineWidth', 1.8, ...
    'DisplayName', '$\|a^{\dagger}-\Phi(z^{(i)})\|_{L^2(\Omega)}$');

xlabel( 'Iteration $i$','FontSize',20,'Interpreter','latex');
ylabel( 'Error','FontSize',20,'Interpreter','latex');
lgd=legend('Location', 'southwest','FontSize',20,'Interpreter','latex','NumColumns', 1,'Orientation','horizontal');
axis square




%%%%%%%%%%%%%%%%%%%
figh=figure('Position',[583 658 804 580])
ax=axes;

loglog(1:length(nn_loss), nn_loss, 'b-', 'LineWidth', 4.5);
hold on;
%loglog(1:length(nn_fem_loss), nn_fem_loss, 'b-', 'LineWidth', 4.5);
ax.FontSize = 20;
xlabel('Iteration $i$','FontSize',35,'Interpreter','latex'); 
ylabel("Loss($a^{(i)}$)",'FontSize',35,'Interpreter','latex');
ylim([5e-4,max(nn_loss)+10])
xlim([0, 10010]);

axis square

v = VideoWriter('fast_animation.mp4', 'MPEG-4');
v.FrameRate = 10;
open(v);

figure('Color', 'w', 'Name', 'Latent Optimization Dynamics');
tiledlayout(2,2,'Padding','compact','TileSpacing','compact');

ax1 = nexttile(1);
imagesc(target_img, [0, 1]); axis image off; colormap(ax1, cmap);
title(ax1, '$a^{\dagger}$','FontSize',20,'Interpreter','latex');

ax2 = nexttile(2);
% Python flatten uses row-major (C-order). MATLAB reshape is column-major,
% so transpose after reshape to preserve orientation.
pred0 = reshape(pred_img_hist(1,:), [p, p]).';
hPred = imagesc(pred0, [0, 1]); axis image off; colormap(ax2,cmap);
%title(ax2, '$a^{(0)}=a(\mu^{(0)})$','Fontsize',20,'Interpreter','latex');
title(ax2, '$a^{(0)}$','Fontsize',20,'Interpreter','latex');

ax3 = nexttile(3);
Loss = loglog(0, nn_loss(1), 'b-', 'LineWidth', 1.5);
grid on; xlabel('Iteration $i$','FontSize',20,'Interpreter','latex'); ylabel("Loss$(a^{(i)})$",'FontSize',20,'Interpreter','latex');
ylim([1e-3,max(nn_loss)])
xlim([1, length(nn_loss)]);
axis square
% 
% ax4 = nexttile(4);
% hBCE = semilogy(0, bce_hist(1), 'r-', 'LineWidth', 1.5);
% grid on; xlabel('Iteration'); ylabel('Image BCE');
% xlim([0, n_iter]);
pause(0.01)
drawnow;
frame = getframe(gcf);
for k=1:10
writeVideo(v, frame);
end
for it = 0:1:100
    pred_img = reshape(pred_img_hist(it+1,:), [p, p]).';
    set(hPred, 'CData', pred_img);
    title(ax2, sprintf('$a^{(%d)}$', it), ...
    'FontSize', 20, ...
    'Interpreter', 'latex');
    %title(ax2, sprintf('Predicted (iter %d)', it));

    set(Loss, 'XData', 1:it+1, 'YData', nn_loss(1:it+1));
    % set(hBCE,  'XData', 0:it, 'YData', bce_hist(1:it+1));

    drawnow;
    %pause(pause_sec);
    frame = getframe(gcf);
    writeVideo(v, frame);
end
% 
% for it = 10:10:100
%     pred_img = reshape(pred_img_hist(it+1,:), [p, p]).';
%     max(max(pred_img_hist(it+1,:)));
%     set(hPred, 'CData', pred_img);
%     title(ax2, sprintf('$a^{(%d)}$', it), ...
%     'FontSize', 20, ...
%     'Interpreter', 'latex');
%     %title(ax2, sprintf('Predicted (iter %d)', it));
% 
%     set(Loss, 'XData', 1:it+1, 'YData', loss_hist(1:it+1));
%     % set(hBCE,  'XData', 0:it, 'YData', bce_hist(1:it+1));
% 
%     drawnow;
%     %pause(pause_sec);
%     drawnow;
%     frame = getframe(gcf);
%     writeVideo(v, frame);
% end
% 
% for it = 100:100:1000
%     pred_img = reshape(pred_img_hist(it+1,:), [p, p]).';
%     max(max(pred_img_hist(it+1,:)));
%     set(hPred, 'CData', pred_img);
%     title(ax2, sprintf('$a^{(%d)}$', it), ...
%     'FontSize', 20, ...
%     'Interpreter', 'latex');
%     %title(ax2, sprintf('Predicted (iter %d)', it));
% 
%     set(Loss, 'XData', 1:it+1, 'YData', loss_hist(1:it+1));
%     % set(hBCE,  'XData', 0:it, 'YData', bce_hist(1:it+1));
% 
%     %pause(pause_sec);
%     drawnow;
%     frame = getframe(gcf);
%     writeVideo(v, frame);
% end
% 
% for it = 1000:1000:100000
%     pred_img = reshape(pred_img_hist(it+1,:), [p, p]).';
%     max(max(pred_img_hist(it+1,:)));
%     set(hPred, 'CData', pred_img);
%     title(ax2, sprintf('$a^{(%d)}$', it), ...
%     'FontSize', 20, ...
%     'Interpreter', 'latex');
%     %title(ax2, sprintf('Predicted (iter %d)', it));
% 
%     set(Loss, 'XData', 1:it+1, 'YData', loss_hist(1:it+1));
%     % set(hBCE,  'XData', 0:it, 'YData', bce_hist(1:it+1));
% 
%     %pause(pause_sec);
%     drawnow;
%     frame = getframe(gcf);
%     writeVideo(v, frame);
% end
% 
% for k=1:10
% writeVideo(v, frame);
% end

close(v)
