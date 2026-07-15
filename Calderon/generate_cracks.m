clear all 
close all
load('grf_crack_vae_samples.mat');

n = 256;

% Anchor colors: [R G B]
colors = [
    0.85 0.82 0.78 ;   % light warm gray
    0.65 0.55 0.45 ;   % brown-gray
    0.25 0.22 0.20 ;   % dark brown-gray
    0.00 0.00 0.00     % black
];

% Positions of anchor colors
pos = [0 0.15 0.5 1];

% Nonlinear mapping to emphasize low values
x = linspace(0,1,n).^0.6;

% Interpolate colormap
cmap = interp1(pos, colors, x);

idx_list=[1,5,10,11,16];
for idx=1:length(idx_list)
figure;
imagesc(squeeze(X_raw(idx_list(idx),:,:))); axis image; 
axis image off; colormap( cmap)
end


for idx=1:length(idx_list)
figure;
imagesc(squeeze(X_recon_phys(idx_list(idx),:,:))); axis image; 
axis image off; colormap( cmap)
end

% for idx=1:16
% figure;
% imagesc(squeeze(X_latent_phys(idx,:,:))); axis image;
% axis image off; colormap( cmap)
% end