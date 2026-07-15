clear all
close all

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

cmap='gray'


%colormap(cmap);

clim([0 1]);   % use caxis([0 1]) in older MATLAB

%S = load('grf_crack_vae_generated.mat');
S = load('disk_ae_generated.mat')

% Decoder samples: X_generated (n, p, p)
% Ground-truth data generator: X_true (same shape), if saved by sample_autoencoder_grf_cracks.py
imgs = S.X_generated;
if isfield(S, 'X_true')
    imgs_true = S.X_true;
else
    imgs_true = [];
end
%imgs_reconstructed = S.X_true_reconstructed;
m = 5;
k = 6;

figh=figure('Position',[583 504 959 734])
tiledlayout(3,3,'TileSpacing','compact','Padding','compact');
%ids=[4,8,9,16,20,31,44,47,50,]; %For cracks
ids=[1,2,7,27,4,30,13,21,12]; %For ellipses
%ids=[1:30]
for i = 1:min(length(ids),size(imgs,1))
    nexttile;
    imagesc(squeeze(imgs(ids(i),:,:)));
    clim([0 1]);
    colormap(cmap)
    cb=colorbar('westoutside');
    cb.FontSize = 15;
    axis image off;
end

if ~isempty(imgs_true)
    figh=figure('Position',[583 504 959 734])
    %ids=[10,13,36,37,44,47,49,50,52 ]; %For cracks
    ids=[1,3,4,5,7,10,24,25,27]; %For ellipses
    
    %ids=1:30;
    tiledlayout(3,3,'TileSpacing','compact','Padding','compact');
    for i = 1:min(length(ids),size(imgs_true,1))
        nexttile;
        imagesc(squeeze(imgs_true(ids(i),:,:)));
        clim([0 1]);
        colormap(cmap);
        
        cb=colorbar('westoutside');
        cb.FontSize = 15;
        axis image off;
    end
 end

% if ~isempty(imgs_true)
%     figure;
%     ids=[2,7,36,38,44,46,48,49,52];
%     %ids=1:9;
%     tiledlayout(3,3,'TileSpacing','compact','Padding','compact');
%     for i = 1:min(length(ids),size(imgs_true,1))
%         nexttile;
%         imagesc(squeeze(imgs_reconstructed(ids(i),:,:)));
%         clim([0 1]);
%         colormap(cmap);
%         colorbar
%         axis image off;
%     end
% end

% ids=[2,7,36,38,44,46,48,49,52];
% %Generated
% idx=ids([2,3,5,6,7])
% for i=1:5
% figh=figure('Position',[583 658 804 580])
% imagesc(squeeze(imgs_reconstructed(idx(i),:,:)));
% clim([0 1]);
% colormap(cmap);
% axis image off
% end






% 
% ids=[4,6,8,13,15,19,20,25,39]
% %Generated
% idx=ids([2,4,7,9,8])
% for i=1:5
% figh=figure('Position',[583 658 804 580])
% imagesc(squeeze(imgs(idx(i),:,:)));
% clim([0 1]);
% colormap(cmap);
% axis image off
% end