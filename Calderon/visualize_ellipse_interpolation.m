function visualize_ellipse_interpolation(mat_path, pause_s, loop)
%VISUALIZE_ELLIPSE_INTERPOLATION  Play 3-panel pixel / latent interpolation from .mat
%
%   visualize_ellipse_interpolation
%   visualize_ellipse_interpolation('ellipse_interpolation.mat')
%   visualize_ellipse_interpolation('ellipse_interpolation.mat', 0.05, true)
%
% Inputs:
%   mat_path  - file from visualize_ellipse_pixel_latent_interpolation.py (default:
%               'ellipse_interpolation.mat')
%   pause_s   - seconds between frames (default 0.05)
%   loop      - if true, repeat animation until figure is closed (default true)
%
% Layout per phase: [left endpoint] | [interpolated middle] | [right endpoint]
%   Pixel:  originals on sides, (1-t)*A+t*B in the middle
%   Latent: decode(encode(.)) on sides, decode((1-t)*zA+t*zB) in the middle

if nargin < 1 || isempty(mat_path)
    mat_path = 'ellipse_interpolation.mat';
end
if nargin < 2 || isempty(pause_s)
    pause_s = 0.05;
end
if nargin < 3 || isempty(loop)
    loop = false;
end

S = load(mat_path);
p = double(S.p);
t_frames = double(S.t_frames(:)');
n_frames = numel(t_frames);

has_pixel = isfield(S, 'pixel_middle_hist');
has_latent = isfield(S, 'latent_middle_hist');

fprintf('Loaded %s | p=%d | n_frames=%d\n', mat_path, p, n_frames);
if isfield(S, 'seed_a')
    fprintf('  seed_a=%d, seed_b=%d\n', double(S.seed_a), double(S.seed_b));
end

if ~has_pixel && ~has_latent
    error('No pixel_middle_hist or latent_middle_hist in %s', mat_path);
end

if has_pixel
    play_three_panel( ...
        S.pixel_left, S.pixel_middle_hist, S.pixel_right, t_frames, ...
        'Pixel space: linear blend in image space', ...
        {'Ellipse A', '(1-t) A + t B', 'Ellipse B'}, pause_s, loop);
end

if has_latent
    play_three_panel( ...
        S.latent_left, S.latent_middle_hist, S.latent_right, t_frames, ...
        'Latent space: decode linear blend of latent codes', ...
        {'decode(encode(A))', 'decode((1-t) z_A + t z_B)', 'decode(encode(B))'}, ...
        pause_s, loop);
end

end

function play_three_panel(left_img, middle_hist, right_img, t_frames, suptitle, titles, pause_s, loop)
n_frames = size(middle_hist, 3);
if numel(t_frames) ~= n_frames
    t_frames = linspace(0, 1, n_frames);
end

fig = figure('Name', suptitle, 'Color', 'w', 'Position', [80 80 1200 400]);
tl = tiledlayout(fig, 1, 3, 'Padding', 'compact', 'TileSpacing', 'compact');

ax1 = nexttile(tl, 1);
imshow(left_img, 'Parent', ax1);
title(ax1, titles{1});
axis(ax1, 'off');

ax2 = nexttile(tl, 2);
him = imshow(middle_hist(:, :, 1), 'Parent', ax2);
title(ax2, sprintf('%s\n t = %.3f', titles{2}, t_frames(1)));
axis(ax2, 'off');

ax3 = nexttile(tl, 3);
imshow(right_img, 'Parent', ax3);
title(ax3, titles{3});
axis(ax3, 'off');

sgtitle(suptitle);
colormap(gray);

while ishandle(fig)
    for k = 1:n_frames
        if ~ishandle(fig)
            return;
        end
        him.CData = middle_hist(:, :, k);
        title(ax2, sprintf('%s\n t = %.3f', titles{2}, t_frames(k)));
        drawnow;
        pause(pause_s);
    end
    if ~loop
        break;
    end
end

end
