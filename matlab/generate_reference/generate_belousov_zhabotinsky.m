function generate_belousov_zhabotinsky(output_dir)
% Legacy BZ extension, standardized to T=2 and the canonical data schema.

    diffusion_u = 1e-5;
    diffusion_v = 2e-5;
    diffusion_w = 1e-5;
    domain = [-1, 1];
    x = -1:0.01:1;
    t = 0:0.01:2;
    u0 = chebfun(@(x) exp(-100*(x+0.5).^2), domain, 'trig');
    v0 = chebfun(@(x) exp(-100*x.^2), domain, 'trig');
    w0 = chebfun(@(x) exp(-100*(x-0.5).^2), domain, 'trig');
    initial = [u0; v0; w0];
    solution_u = zeros(numel(x), numel(t));
    solution_v = zeros(numel(x), numel(t));
    solution_w = zeros(numel(x), numel(t));
    solution_u(:, 1) = u0(x).';
    solution_v(:, 1) = v0(x).';
    solution_w(:, 1) = w0(x).';
    for index = 2:numel(t)
        operator = spinop(domain, [0, t(index)]);
        operator.lin = @(u,v,w) [diffusion_u*diff(u,2); ...
            diffusion_v*diff(v,2); diffusion_w*diff(w,2)];
        operator.nonlin = @(u,v,w) [u+v-u.*v-u.^2; w-v-u.*v; u-w];
        operator.init = initial;
        value = spin(operator, 256, 0.01, 'plot', 'off');
        solution_u(:, index) = value{1}(x).';
        solution_v(:, index) = value{2}(x).';
        solution_w(:, index) = value{3}(x).';
    end
    solution = cat(3, solution_u, solution_v, solution_w);
    metadata = struct('equation', 'belousov_zhabotinsky', ...
        'paper_section', 'extension', 'diffusion_u', diffusion_u, ...
        'diffusion_v', diffusion_v, 'diffusion_w', diffusion_w, ...
        'generator', 'Chebfun spin');
    save(fullfile(output_dir, 'belousov_zhabotinsky.mat'), ...
        'x', 't', 'solution', 'metadata');
end
