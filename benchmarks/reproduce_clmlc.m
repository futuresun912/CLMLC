function [R,comparison] = reproduce_clmlc(dataDir,outDir,variant,datasets,splitMode,seeds)
%REPRODUCE_CLMLC Re-run one benchmark variant from the repository root.
%   Optional second output compares means to published Table 2 after fitting.
%   Results have six columns per row and one row per dataset, in order.
%   Passing an empty output directory disables saving per-fold records.
%   A cell array of dataset names can override the default study list.
%   Pass [] for the full suite and 'recorded' as the fifth argument
%   to share fixed row indices across runtimes. Optional argument six
%   lists split seeds, e.g. [1 23 347 811 1559]. The learner seed stays 1.
if nargin<6, seeds=1; end
validateattributes(seeds,{'numeric'},{'vector','integer','nonempty','>=',0,'<',2^32});
if numel(unique(seeds))~=numel(seeds), error('Replay:Duplicate','Use distinct seeds.'); end
if nargin<5, splitMode='native'; end
if nargin<1, dataDir='prepared'; end
if nargin<2, outDir='runs'; end
if nargin<3, variant='kmeans'; end
variant = validatestring(variant,{'kmeans','spectral','refine','guard','enhance','v4','v5','v6','v7','v8','v9','v10','v11','v12','v13'});
requested=variant;
useV13=strcmp(variant,'v13');
useV12=useV13 || strcmp(variant(end-1:end),'12');
useV11=useV12 || strcmp(variant(end-1:end),'11');
if useV11, variant=[variant(1:end-2) '10']; end
names = {'birds','genbase','medical','enron','scene','yeast','corel5k','rcv1s1','rcv1s2','rcv1s3','rcv1s4','bibtex','corel16k1','corel16k2','corel16k3','corel16k4','corel16k5','delicious'};
switch variant
    case 'kmeans'
        opts = struct();
    case 'spectral'
        opts = struct('grouping','spectral');
    case 'refine'
        opts = struct('refine',true);
    case 'guard'
        opts = struct('refine',true,'exactGuard',true);
    case {'v9','v10'}
        opts = struct('enhance',true,'v4',true,'v5',true,'v6',true,'v7',true,'v8',true,'v9',true);
        if strcmp(variant,'v10'), opts.v10=true; end
    case 'v8'
        opts = struct('enhance',true,'v4',true,'v5',true,'v6',true,'v7',true,'v8',true);
    case 'v7'
        opts = struct('enhance',true,'v4',true,'v5',true,'v6',true,'v7',true);
    case 'v6'
        opts = struct('enhance',true,'v4',true,'v5',true,'v6',true);
    case 'v5'
        opts = struct('enhance',true,'v4',true,'v5',true);
    case 'v4'
        opts = struct('enhance',true,'v4',true);
    case 'enhance'
        opts = struct('enhance',true);
end
if nargin>=4 && ~isempty(datasets), names=datasets; end
if useV11, opts.v11=true; end
if useV12, opts.v12=true; end
if useV13, opts.v13=true; end
variant=requested;
if ~isempty(outDir), outDir=fullfile(outDir,['CLMLC_' variant]); end
R = zeros(numel(names),6);
for i=1:numel(names)
    rows=zeros(5*numel(seeds),6);
    for j=1:numel(seeds)
        rows(5*(j-1)+(1:5),:) = benchmark_clmlc(dataDir,names{i},seeds(j),opts,1:5,outDir,splitMode);
    end
    R(i,:) = mean(rows,1);
    fprintf('%-14s %.6f %.6f %.6f %.6f %.4f %.4f\n', names{i},R(i,:));
end
if nargout>1, comparison=compare_ecai(R,names); end
end
