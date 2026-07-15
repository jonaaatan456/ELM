function analyze_error(mat_file, show_std)
clear all
close all

lv=2.0;
%ANALYZE_ERROR MATLAB translation of analyze_error.py
%   analyze_error()
%   analyze_error('elm_error_results_Nt=10.mat', false)
%
% Expected MAT contents (from convert_npz_to_mat.py):
%   pair_summary: Nx4 numeric matrix with columns
%     [N_pts, N_train, mean_over_networks, std_over_networks]

%Data for elm_error_results_Nt=10_new(20 iter_net).mat: 
% N_pts_arr: Sequence[int] = (10,15,20,30,40),
% N_train_arr: Sequence[int] = (100, 200, 400, 800, 1600, 3200, 6400),

if nargin < 1 || isempty(mat_file)
    mat_file = 'elm_error_results.mat';
end
if nargin < 2
    show_std = false;
end

S = load(mat_file);
if ~isfield(S, 'pair_summary')
    error('pair_summary not found in %s', mat_file);
end
pair = double(S.pair_summary);
if size(pair, 2) < 4
    error('pair_summary must have at least 4 columns.');
end

plot_error_vs_ntrain(pair, show_std, lv);
plot_error_vs_npts(pair, show_std, lv);
plot_heatmap(pair);
end


function plot_heatmap(pair)
n_pts_vals = unique(pair(:, 1));
n_train_vals = unique(pair(:, 2));
M=n_train_vals*4;
h=2./(n_pts_vals-1);
Errors=reshape(pair(:,3),7,[]).';
STDS=reshape(pair(:,4),7,[]).';
figure;
imagesc(M, h, Errors);
% Adjust color scaling if needed
colorbar;                              % show colorbar
colormap('sky');                       % choose a color map
set(gca, 'YDir', 'normal');  
xlabel('$M$','FontSize',20,'FontWeight','bold','Interpreter','latex');
ylabel('$h_x$','FontSize',20,'FontWeight','bold','Interpreter','latex');
title('$\|u-u_{h}\|_{\mathcal{O}}$','FontSize',20,'FontWeight','bold','Interpreter','latex');
xticks(M(1):(M(end)-M(1))/6:4*M(end));
xticklabels({'400','800','1600','3200','6400','12800','25600'})
yticks(h(end):(h(1)-h(end))/4:h(1))
yticklabels({'0.05','0.07','0.11','0.14','0.22'})

end


function plot_error_vs_ntrain(pair, show_std,lv)
n_pts_vals = unique(pair(:, 1));
figure('Name', 'Error vs M');
hold on;

all_x = [];
all_y = [];

for i = 1:numel(n_pts_vals)
    n_pts = n_pts_vals(i);
    rows = pair(pair(:, 1) == n_pts, :);
    rows = sortrows(rows, 2); % by N_train

    x = rows(:, 2) * 4;      % M
    y = rows(:, 3); %* 0.4488; % mean error (same scale factor as python file)
    s = rows(:, 4);
    label = sprintf('$h_x=%.2f$', 2 / (n_pts - 1));

    %p = polyfit(log(x),log(y),1)
    

    all_x = [all_x; x];
    all_y = [all_y; y];
    %if i==5
        %show_std=1;
    %end

    if show_std
        errorbar(x, y, s, '-x', 'LineWidth', lv,'MarkerSize',8, 'DisplayName', label);
    else
        plot(x, y, '-x', 'LineWidth', lv,'MarkerSize',8, 'DisplayName', label);
    end
end
interp_std=[1.273607e-07, 2.354773e-07, 1.123057e-06,1.062345e-06,1.745840e-06,6.741866e-07,5.884411e-07];
interp_err=[2.583352e-07, 2.917727e-07, 8.837170e-07,9.067701e-07,9.584325e-07,7.791848e-07,1.192582e-06];

stds=[1.538517e-02,9.057905e-03, 8.257144e-03,3.516611e-03,1.563833e-03,5.410800e-04,3.907120e-04];
y_nn=[2.707525e-01,2.026165e-01, 1.365174e-01,7.228934e-02,3.998308e-02,2.397369e-02,1.714591e-02];

%p = polyfit(log(x(1:5)),log(y_nn(1:5)),1)

plot(x(1:length(y_nn)),y_nn,'k-x','LineWidth', lv,'MarkerSize',8, 'DisplayName', 'Neural Network')

%errorbar(x(1:length(y_nn)),y_nn,stds,'k-x','LineWidth', 1.5, 'DisplayName', 'NN')

% Reference curve y ~ x^{-1/2}, anchored at left edge
mask = (all_x > 0) & (all_y > 0);
if any(mask)
    X = all_x(mask);
    Y = all_y(mask);
    xref = [min(X), max(X)];
    yref = 1 ./ sqrt(xref);

    x0 = xref(1);
    idx = find(X == x0);
    if ~isempty(idx)
        y0 = median(Y(idx))-0.01;
    else
        [~, j] = median(abs(X - x0));
        y0 = Y(j)-0.05;
    end
    c = y0 * sqrt(x0);
    plot(xref, c * yref, 'k--', 'LineWidth', 1.75, 'DisplayName', '$\propto M^{-1/2}$');
end


set(gca, 'XScale', 'log', 'YScale', 'log');
xlabel('$M$','FontSize',20,'FontWeight','bold','Interpreter','latex');
ylabel('$\|u-u_{h}\|_{\mathcal{O}}$','FontSize',20,'FontWeight','bold','Interpreter','latex');
%title('Error vs M');
%grid on;
legend('Location', 'best','Interpreter','latex','FontSize', 15);
hold off;
end


function plot_error_vs_npts(pair, show_std,lv)
n_train_vals = unique(pair(:, 2));
figure('Name', 'Error vs h');
hold on;

all_x = [];
all_y = [];

for i = 1:numel(n_train_vals)
    n_train = n_train_vals(i);
    rows = pair(pair(:, 2) == n_train, :);
    rows = sortrows(rows, 1); % by N_pts

    x = 2 ./ (rows(:, 1) - 1); % h
    y = rows(:, 3); %* 0.4488;   % mean error (same scale factor as python file)
    s = rows(:, 4);
    label = sprintf('$M=%g$', 4 * n_train);

    all_x = [all_x; x];
    all_y = [all_y; y];

    if show_std
        errorbar(x, y, s, '-x', 'LineWidth', lv,'MarkerSize',8, 'DisplayName', label);
    else
        plot(x, y, '-x', 'LineWidth', lv,'MarkerSize',8, 'DisplayName', label);
    end
end


interp_std=[5.273373e-07,5.743990e-07,6.430702e-07,8.823934e-07];
interp_err=[1.597038e-06,1.338528e-06,1.280723e-06,1.321260e-06];

stds=[3.595219e-04,4.139952e-04,3.456347e-04,4.467124e-04,3.907120e-04];
y_nn=[1.989543e-01,8.543822e-02,4.863770e-02,2.402426e-02,1.714591e-02];
plot(x(1:length(y_nn)),y_nn,'k-x','LineWidth', lv,'MarkerSize',8, 'DisplayName', 'Neural Network')


% Reference curve y ~ x^2, anchored at right edge
mask = (all_x > 0) & (all_y > 0);
if any(mask)
    X = all_x(mask);
    Y = all_y(mask);
    xref = [min(X), max(X)];
    yref = xref .^ 2;

    x0 = xref(2); % right edge
    idx = find(X == x0);
    if ~isempty(idx)
        y0 = min(Y(idx));
    else
        [~, j] = min(abs(X - x0));
        y0 = Y(j);
    end
    c = y0 / (x0 ^ 2);
    plot(xref, c * yref, 'k--', 'LineWidth', 1.75, 'DisplayName', '$\propto h_x^2$');
end



set(gca, 'XScale', 'log', 'YScale', 'log');
xlabel('$h_x$','FontSize',20,'FontWeight','bold','Interpreter','latex');
ylabel('$\|u-u_{h}\|_{\mathcal{O}}$','FontSize',20,'FontWeight','bold','Interpreter','latex');
%title('Error vs h (one curve per N\_train)');
%grid on;
legend('Interpreter','latex','Location','southwest','FontSize', 15);
hold off;
end

