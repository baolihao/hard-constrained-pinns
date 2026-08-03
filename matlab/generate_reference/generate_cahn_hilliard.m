function generate_cahn_hilliard(output_dir)
% Paper Section 4.4: epsilon1=1e-2, epsilon2=1e-4, T=1.

    epsilon1 = 1e-2;
    epsilon2 = 1e-4;
    domain = [-1, 1];
    initial = chebfun('-cos(2*pi*x)', domain, 'trig');
    x = -1:0.01:1;
    t = 0:0.01:1;
    solution = zeros(numel(x), numel(t));
    solution(:, 1) = initial(x).';
    for index = 2:numel(t)
        operator = spinop(domain, [0, t(index)]);
        operator.lin = @(u) -epsilon1*(diff(u, 2) + epsilon2*diff(u, 4));
        operator.nonlin = @(u) epsilon1*diff(u.^3, 2);
        operator.init = initial;
        value = spin(operator, 256, 0.001, 'plot', 'off');
        solution(:, index) = value(x).';
    end
    metadata = struct('equation', 'cahn_hilliard', 'paper_section', '4.4', ...
        'epsilon1', epsilon1, 'epsilon2', epsilon2, 'generator', 'Chebfun spin');
    save(fullfile(output_dir, 'cahn_hilliard.mat'), 'x', 't', 'solution', 'metadata');
end
