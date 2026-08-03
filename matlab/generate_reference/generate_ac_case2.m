function generate_ac_case2(output_dir)
% Paper Section 4.2.2: gamma1=1e-3, gamma2=4, T=1, x in [-1,1].

    gamma1 = 1e-3;
    gamma2 = 4;
    domain = [-1, 1];
    initial = chebfun(@(x) x.^2 .* sin(2*pi*x), domain, 'trig');
    x = -1:0.01:1;
    t = 0:0.01:1;
    solution = zeros(numel(x), numel(t));
    solution(:, 1) = initial(x).';
    for index = 2:numel(t)
        operator = spinop(domain, [0, t(index)]);
        operator.lin = @(u) gamma1*diff(u, 2);
        operator.nonlin = @(u) gamma2*(u-u.^3);
        operator.init = initial;
        value = spin(operator, 512, 0.01, 'plot', 'off');
        solution(:, index) = value(x).';
    end
    metadata = struct('equation', 'allen_cahn', 'paper_section', '4.2.2', ...
        'gamma1', gamma1, 'gamma2', gamma2, 'generator', 'Chebfun spin');
    save(fullfile(output_dir, 'ac_case2.mat'), 'x', 't', 'solution', 'metadata');
end
