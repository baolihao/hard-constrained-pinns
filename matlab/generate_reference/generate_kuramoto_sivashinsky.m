function generate_kuramoto_sivashinsky(output_dir)
% Paper Section 4.3: T=10, x in [0,32*pi].

    domain = [0, 32*pi];
    initial = chebfun('cos(x/16).*(1 + sin((x-1)/16))', domain, 'trig');
    x = linspace(0, 32*pi, 201);
    t = 0:0.1:10;
    solution = zeros(numel(x), numel(t));
    solution(:, 1) = initial(x).';
    for index = 2:numel(t)
        operator = spinop(domain, [0, t(index)]);
        operator.lin = @(u) -diff(u, 2) - diff(u, 4);
        operator.nonlin = @(u) -0.5*diff(u.^2);
        operator.init = initial;
        value = spin(operator, 256, 0.01, 'plot', 'off');
        solution(:, index) = value(x).';
    end
    metadata = struct('equation', 'kuramoto_sivashinsky', ...
        'paper_section', '4.3', 'generator', 'Chebfun spin');
    save(fullfile(output_dir, 'kuramoto_sivashinsky.mat'), ...
        'x', 't', 'solution', 'metadata');
end
