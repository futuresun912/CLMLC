function opts = clmlc_profile(k)
%CLMLC_PROFILE Enhanced local model with the settings used for validation.
%   Use 20 clusters for smaller training sets and 100 for the large suite.
%   The benchmark driver chooses these using the published dataset groups.
if nargin < 1, k = 20; end
validateattributes(k,{'numeric'},{'scalar','integer','positive','finite'});
opts = struct('k',double(k),'seed',1,'d',30,'n',5,'enhance',true, ...
    'v4',true,'v5',true,'v6',true,'v7',true,'v8',true, ...
    'v9',true,'v10',true,'v11',true,'v12',true);
end
