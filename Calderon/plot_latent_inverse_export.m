
%PLOT_LATENT_INVERSE_EXPORT  Visualization from latent_inverse_disk_jax.py MATLAB export.
%
%   plot_latent_inverse_export
%   plot_latent_inverse_export('my_run.mat')
%   plot_latent_inverse_export('my_run.mat', 'animate', false)   % final frame only
%   plot_latent_inverse_export('my_run.mat', 'stride', 5, 'pause', 0.02)
%
% Name-Value:
%   'animate' (default true) — loop over iterations (needs pred_hist in .mat)
%   'pause'   (default 0.015) — seconds between frames
%   'stride'  (default 1)     — plot every stride-th iteration (speed up long runs)
%
% Expects .mat from Python with: target, loss_hist, traj_latent_3d, Z_surface_3d,
% surface_triangles, and for animation: pred_hist (T x p x p).
clear all
close all
matFile = 'latent_inverse.mat';


p = inputParser;

stride=1;
%addParameter(p, 'animate', true, @(x) islogical(x) || isnumeric(x));
%addParameter(p, 'pause', 0.015, @isnumeric);
%addParameter(p, 'stride', 1, @(x) isnumeric(x) && isscalar(x) && x >= 1);
%parse(p, varargin{:});
doAnimate=1;
framePause = 0.015


S = load(matFile);

target = S.target;
loss = S.loss_hist(:);
%traj = S.traj_latent_3d;
%Zsurf = S.Z_surface_3d;
%tri = S.surface_triangles;
predFinal = S.pred_final;


n = numel(loss);
it = (0:n-1)';

loss_ylab = 'loss';
if isfield(S, 'loss_type')
    lt = S.loss_type;
    if ischar(lt)
        lts = strtrim(lt);
    else
        try
            lts = strtrim(char(lt));
        catch
            lts = '';
        end
    end
    if strcmpi(lts, 'bce')
        loss_ylab = 'BCE';
    elseif strcmpi(lts, 'mse')
        loss_ylab = 'MSE';
    end
end

latent_extra = '';
if isfield(S, 'latent_dim') && double(S.latent_dim) > 3
    latent_extra = sprintf(' — first 3 of d=%g', double(S.latent_dim));
end

hasPredHist = isfield(S, 'pred_hist');
if doAnimate && ~hasPredHist
    warning('plot_latent_inverse_export:pred_hist is missing; decoding animation disabled. Re-export with MATLAB export enabled.');
    doAnimate = false;
end

if hasPredHist
    predHist = S.pred_hist;
else
    predHist = [];
end

fig = figure('Color', 'w', 'Position', [100 100 1685 1108]);

ax1 = subplot(2, 2, 1);
imagesc(ax1, target);
axis(ax1, 'image');
axis(ax1, 'off');
colormap(ax1, gray(256));
set(ax1, 'CLim', [0, 1]);
title(ax1, 'Target disk');

ax2 = subplot(2, 2, 3);
if hasPredHist
    ph0 = squeeze(predHist(1, :, :));
else
    ph0 = predFinal;
end
him = imagesc(ax2, ph0);
axis(ax2, 'image');
axis(ax2, 'off');
colormap(ax2, gray(256));
set(ax2, 'CLim', [0, 1]);
title(ax2, sprintf('Decoded z (iter %d)', 0));

ax3p = subplot(2, 2, 2);
hLoss = semilogy(ax3p, 0, max(loss(1), 1e-12), 'LineWidth', 1.2);
grid(ax3p, 'on');
xlabel(ax3p, 'Iteration');
ylabel(ax3p, loss_ylab);
xlim(ax3p, [0, max(it)]);
ylim(ax3p, [5e-3,max(loss)]);
title(ax3p, 'Latent optimization loss');

ax = subplot(2, 2, 4);

%X = Zsurf(:, 1);
%Y = Zsurf(:, 2);
%Z = Zsurf(:, 3);
%trisurf(tri, X, Y, Z, Z, 'EdgeColor', [0.15, 0.35, 0.55], 'LineWidth', 0.08, ...
%    'FaceLighting', 'gouraud', 'AmbientStrength', 0.6);
%colormap(ax, viridis_like());
%hold(ax, 'on');
%shading(ax, 'interp');
%hPath = plot3(ax, traj(1, 1), traj(1, 2), traj(1, 3), 'Color', [0.86, 0.08, 0.24], 'LineWidth', 1.4);
%hStart = plot3(ax, traj(1, 1), traj(1, 2), traj(1, 3), 'o', 'Color', [0.18, 0.55, 0.34], ...
%    'MarkerFaceColor', [0.18, 0.55, 0.34], 'MarkerSize', 6);
%hCur = plot3(ax, traj(1, 1), traj(1, 2), traj(1, 3), 'o', 'Color', 'k', ...
%    'MarkerFaceColor', 'k', 'MarkerSize', 7);
%legend(ax, {'surface', 'path', 'start', 'current z'}, 'Location', 'northeast', 'FontSize', 8);
%xlabel(ax, 'z_0'); ylabel(ax, 'z_1'); zlabel(ax, 'z_2');
%title(ax, ['Encoded center mesh + path' latent_extra]);
%view(3)
%view(ax, 135.0000,41.0000);
%lighting(ax, 'gouraud');
%camlight(ax, 'headlight');
%allPts = [Zsurf; traj];
%mn = min(allPts, [], 1);
%mx = max(allPts, [], 1);
%grid on;
%set_axes3_equal_cube(ax, mn, mx);
%axis equal

%hold(ax, 'off');

%sgtitle(fig, matFile, 'Interpreter', 'none', 'FontSize', 10);

if ~doAnimate
    set(him, 'CData', predFinal);
    title(ax2, 'Decoded from optimized z');
    set(hLoss, 'XData', it, 'YData', max(loss, 1e-12));
    ylim(ax3p, 'auto');
    set(hPath, 'XData', traj(:, 1), 'YData', traj(:, 2), 'ZData', traj(:, 3));
    set(hCur, 'XData', traj(end, 1), 'YData', traj(end, 2), 'ZData', traj(end, 3));
    legend(ax, {'surface', 'path', 'start', 'final z'}, 'Location', 'northeast', 'FontSize', 8);
    return;
end

% --- Animation loop (1-based k = iteration index + 1) ---
kList = unique([1:stride:n, n]);
for i = 1:1:numel(kList)
    k = kList(i);
    iter0 = k - 1;

    set(him, 'CData', squeeze(predHist(k, :, :)));
    title(ax2, sprintf('Decoded z (iter %d)', iter0));

    set(hLoss, 'XData', it(1:k), 'YData', max(loss(1:k), 1e-12));
    %ylim(ax3p, 'auto');

    %set(hPath, 'XData', traj(1:k, 1), 'YData', traj(1:k, 2), 'ZData', traj(1:k, 3));
    %set(hCur, 'XData', traj(k, 1), 'YData', traj(k, 2), 'ZData', traj(k, 3));

    %sgtitle(fig, sprintf('%s  |  iter %d / %d', matFile, iter0, n - 1), 'Interpreter', 'none', 'FontSize', 10);
    pause(0.1);
end

set(him, 'CData', predFinal);
title(ax2, 'Decoded z (final)');
set(hLoss, 'XData', it, 'YData', max(loss, 1e-12));
set(hPath, 'XData', traj(:, 1), 'YData', traj(:, 2), 'ZData', traj(:, 3));
set(hCur, 'XData', traj(end, 1), 'YData', traj(end, 2), 'ZData', traj(end, 3));
legend(ax, {'surface', 'path', 'start', 'final z'}, 'Location', 'northeast', 'FontSize', 8);
sgtitle(fig, matFile, 'Interpreter', 'none', 'FontSize', 10);



function cmap = viridis_like()
t = linspace(0, 1, 256)';
ctrl = [
    0.267004, 0.004874, 0.329415
    0.282327, 0.094466, 0.417331
    0.253935, 0.265254, 0.529983
    0.206756, 0.371758, 0.553117
    0.163625, 0.471133, 0.558148
    0.127568, 0.566949, 0.550556
    0.134692, 0.658636, 0.517649
    0.266941, 0.748751, 0.440556
    0.477504, 0.825203, 0.329416
    0.741388, 0.873449, 0.149561
    0.993248, 0.906157, 0.143936
    ];
x = linspace(0, 1, size(ctrl, 1))';
cmap = interp1(x, ctrl, t, 'linear', 'extrap');
cmap = max(0, min(1, cmap));
end
