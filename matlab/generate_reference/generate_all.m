function generate_all()
%GENERATE_ALL Generate six paper references plus the BZ extension.

    if isempty(which('spin')) || isempty(which('spinop'))
        error(['Chebfun with spin/spinop is required. Install Chebfun and add ', ...
            'it to the MATLAB path before running generate_all.']);
    end
    here = fileparts(mfilename('fullpath'));
    output_dir = fullfile(here, '..', '..', 'data', 'reference');
    if ~isfolder(output_dir)
        mkdir(output_dir);
    end

    generate_ac_case1(output_dir);
    generate_ac_case2(output_dir);
    generate_cahn_hilliard(output_dir);
    generate_kuramoto_sivashinsky(output_dir);
    generate_gray_scott(output_dir);
    generate_nonlinear_schrodinger(output_dir);
    generate_belousov_zhabotinsky(output_dir);
end
