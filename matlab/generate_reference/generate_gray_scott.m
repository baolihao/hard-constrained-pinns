function generate_gray_scott(output_dir)
% Paper Section 4.5: T=20, L=50, eps=(1,1e-2), b=.02, k=.0562.

    epsilon1 = 1;
    epsilon2 = 1e-2;
    b = 0.02;
    k = 0.0562;
    domain = [-50, 50];
    dt = 0.1;
    x = -50:0.1:50;
    t = 0:dt:20;
    u0 = chebfun(@(x) 1 - 0.5*sin(pi*(x-50)/100).^4, domain, 'trig');
    v0 = chebfun(@(x) 0.25*sin(pi*(x-50)/100).^4, domain, 'trig');
    initial = [u0; v0];
    solution_u = zeros(numel(x), numel(t));
    solution_v = zeros(numel(x), numel(t));
    solution_u(:, 1) = u0(x).';
    solution_v(:, 1) = v0(x).';
    for index = 2:numel(t)
        operator = spinop(domain, [0, t(index)]);
        operator.lin = @(u,v) [epsilon1*diff(u,2); epsilon2*diff(v,2)];
        operator.nonlin = @(u,v) [b*(1-u)-u.*v.^2; -(b+k)*v+u.*v.^2];
        operator.init = initial;
        value = spin(operator, 512, dt, 'plot', 'off');
        solution_u(:, index) = value{1}(x).';
        solution_v(:, index) = value{2}(x).';
    end
    solution = cat(3, solution_u, solution_v);
    metadata = struct('equation', 'gray_scott', 'paper_section', '4.5', ...
        'epsilon1', epsilon1, 'epsilon2', epsilon2, 'b', b, 'k', k, ...
        'generator', 'Chebfun spin');
    save(fullfile(output_dir, 'gray_scott.mat'), 'x', 't', 'solution', 'metadata');
end
