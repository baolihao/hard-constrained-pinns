function generate_ac_case1(output_dir)
% Paper Section 4.2.1: gamma1=1e-3, gamma2=5, T=1, x in [-1,1].

    gamma1 = 1e-3;
    gamma2 = 5;
    domain = [-1, 1];
    initial = chebfun(@(x) x.^2 .* cos(pi*x), domain, 'trig');
    x = -1:0.01:1;
    t = 0:0.01:1;
    solution = solve_scalar_spin(domain, t, x, initial, ...
        @(u) gamma1*diff(u, 2), @(u) gamma2*(u-u.^3), 512, 0.01);
    metadata = struct('equation', 'allen_cahn', 'paper_section', '4.2.1', ...
        'gamma1', gamma1, 'gamma2', gamma2, 'generator', 'Chebfun spin');
    save(fullfile(output_dir, 'ac_case1.mat'), 'x', 't', 'solution', 'metadata');
end

function solution = solve_scalar_spin(domain, t, x, initial, linear, nonlinear, n, dt)
    solution = zeros(numel(x), numel(t));
    solution(:, 1) = initial(x).';
    for index = 2:numel(t)
        operator = spinop(domain, [0, t(index)]);
        operator.lin = linear;
        operator.nonlin = nonlinear;
        operator.init = initial;
        value = spin(operator, n, dt, 'plot', 'off');
        solution(:, index) = value(x).';
    end
end
