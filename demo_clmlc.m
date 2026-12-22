function R = demo_clmlc(opts)
%DEMO_CLMLC Five-fold evaluation on the bundled corel5k data.
% Defaults to the enhanced preset. Pass struct() for base settings.
if nargin<1, opts=struct('enhance',true,'v4',true,'v5',true,'v6',true,'v7',true,'v8',true,'v9',true,'v10',true,'v11',true,'v12',true); end
root = fileparts(mfilename('fullpath'));
before = path;
guard = onCleanup(@() path(before));
addpath(fullfile(root,'benchmarks'));
R = benchmark_clmlc(fullfile(root,'data'),'corel5k',1,opts);
fprintf('CLMLC / corel5k / five-fold mean\n');
fprintf('Exact match  %.5f   Hamming score  %.5f   Macro F1  %.5f   Micro F1  %.5f\n',mean(R(:,1:4),1));
fprintf('Fit  %.4f s   Predict  %.4f s   (mean per fold)\n',mean(R(:,5:6),1));
end
