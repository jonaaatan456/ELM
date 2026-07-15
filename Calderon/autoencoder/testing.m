clc; clear; close all;

%% Parameters
n_nodes = 65;     % grid nodes per direction (triangulation)
n_pixels = 64;    % pixels per direction

%% ---- Triangulation (41 x 41 nodes) ----
x = linspace(-1, 1, n_nodes);
y = linspace(-1, 1, n_nodes);
[X, Y] = meshgrid(x, y);

% Flatten grid points
points = [X(:), Y(:)];

% Generate triangulation using Delaunay
tri = delaunay(points(:,1), points(:,2));

%% ---- Pixel grid (64 x 64 squares) ----
xp = linspace(-1, 1, n_pixels+1);
yp = linspace(-1, 1, n_pixels+1);

%% ---- Plotting ----
figure;
hold on;
axis equal;

% Plot triangulation (blue)
triplot(tri, points(:,1), points(:,2), 'b');

% Plot pixel grid (red)
for i = 1:length(xp)
    plot([xp(i) xp(i)], [-1 1], 'r'); % vertical lines
end
for j = 1:length(yp)
    plot([-1 1], [yp(j) yp(j)], 'r'); % horizontal lines
end

%% Formatting
title('Triangulation (41x41) and Pixel Grid (64x64)');
legend({'Triangulation','Pixel grid'});
xlim([-1 1]);
ylim([-1 1]);

hold off;