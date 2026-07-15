nx = 64; ny = 64;
ell = 0.1;     % small = rough, large = smooth
K = 20;        % number of KL modes

[X_grf, X_kl] = generate_grf_kl_2d(nx, ny, ell, K);

figure;
subplot(1,2,1);
imagesc(X_grf); axis image; colorbar;
title('Full GRF');

subplot(1,2,2);
imagesc(X_kl); axis image; colorbar;
title(['KL approx (K = ', num2str(K), ')']);


function [X_grf, X_kl, eigvals, modes] = generate_grf_kl_2d(nx, ny, ell, K)
% Generate 2D GRF and truncated KL approximation
%
% Inputs:
%   nx, ny : grid size
%   ell    : correlation length (smoothness)
%   K      : number of KL modes
%
% Outputs:
%   X_grf  : full GRF sample
%   X_kl   : truncated KL sample
%   eigvals: eigenvalues used (approx via spectrum)
%   modes  : KL modes (Fourier basis)

    % --- Step 1: frequency grid ---
    [kx, ky] = meshgrid( ...
        [0:(nx/2-1), -nx/2:-1], ...
        [0:(ny/2-1), -ny/2:-1] ...
    );

    k2 = kx.^2 + ky.^2;

    % --- Step 2: spectral density (squared exponential kernel) ---
    % S(k) ~ exp(-ell^2 * |k|^2)
    S = exp(-ell^2 * k2);

    % --- Step 3: full GRF via spectral synthesis ---
    noise = randn(ny, nx) + 1i*randn(ny, nx);
    coeffs = sqrt(S) .* noise;

    X_grf = real(ifft2(coeffs));

    % Normalize
    X_grf = (X_grf - mean(X_grf(:))) / std(X_grf(:));

    % --- Step 4: KL expansion (truncate modes) ---

    % Flatten spectrum
    S_vec = S(:);

    % Sort eigenvalues (descending)
    [eigvals_sorted, idx] = sort(S_vec, 'descend');

    eigvals = eigvals_sorted(1:K);

    % Prepare KL reconstruction
    X_kl = zeros(ny, nx);

    modes = cell(K,1);

    for k = 1:K
        ind = idx(k);

        % Create basis vector in Fourier space
        basis = zeros(ny, nx);
        basis(ind) = 1;

        % Transform to spatial mode
        phi_k = real(ifft2(basis));

        modes{k} = phi_k;

        % Random coefficient
        xi = randn;

        % Add KL term
        X_kl = X_kl + sqrt(eigvals(k)) * xi * phi_k;
    end

    % Normalize KL field
    X_kl = (X_kl - mean(X_kl(:))) / std(X_kl(:));
end