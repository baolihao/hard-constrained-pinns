function generate_nonlinear_schrodinger(output_dir)
% Paper Section 4.6: q_t=i*q_xx+i*|q|^2*q on [0,2] x [-pi,pi].

    modes = 512;
    x_periodic = -pi + (0:modes-1)' * (2*pi/modes);
    initial = 2 ./ (2 - sqrt(2)*cos(x_periodic)) - 1;
    wave_numbers = [0:modes/2-1, -modes/2:-1]';
    rhs = @(~, qhat) 1i * (-(wave_numbers.^2).*qhat + ...
        fft(abs(ifft(qhat)).^2 .* ifft(qhat)));
    t = 0:0.01:2;
    options = odeset('RelTol', 1e-10, 'AbsTol', 1e-11);
    [~, spectral] = ode113(rhs, t, fft(initial), options);

    x_unique = linspace(-pi, pi, 501);
    x_unique(end) = [];
    solution_unique = zeros(numel(x_unique), numel(t));
    for index = 1:numel(t)
        value = ifft(spectral(index, :).');
        solution_unique(:, index) = interpft(value, numel(x_unique));
    end
    x = linspace(-pi, pi, 501);
    solution = [solution_unique; solution_unique(1, :)];
    metadata = struct('equation', 'nonlinear_schrodinger', ...
        'paper_section', '4.6', 'spatial_modes', modes, ...
        'generator', 'Fourier pseudo-spectral + ode113');
    save(fullfile(output_dir, 'nonlinear_schrodinger.mat'), ...
        'x', 't', 'solution', 'metadata');
end
