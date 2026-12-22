function result = compare_ecai(means,names)
%COMPARE_ECAI Compare dataset means with the CLMLC column of ECAI Table 2.
%   C = compare_ecai(mean(R,1),{'corel5k'}) accepts five-fold means.
%   R from reproduce_clmlc already has one row per dataset.
%   Columns are exact match, Hamming score, Macro-F1 and Micro-F1.
%   The reference is read only here, after model evaluation.
if ischar(names) && isrow(names), names = {names}; end
if isstring(names), names = cellstr(names); end
if ~iscellstr(names) || ~isvector(names) || isempty(names)
    error('CLMLC:Names','Supply a nonempty list of dataset names.');
end
names = cellfun(@(x) lower(strtrim(x)),names(:),'UniformOutput',false);
if numel(unique(names)) ~= numel(names)
    error('CLMLC:Duplicate','Each dataset may only appear once.');
end
validateattributes(means,{'numeric'},{'2d','real','finite','nrows',numel(names)});
if ~ismember(size(means,2),[4 6])
    error('CLMLC:Scores','Supply four scores and optionally two timing columns.');
end
actual = double(means(:,1:4));
validateattributes(actual,{'double'},{'>=',0,'<=',1});
fid = fopen(fullfile(fileparts(mfilename('fullpath')),'published.csv'),'rt');
if fid < 0, error('CLMLC:Reference','Missing published.csv.'); end
cleanup = onCleanup(@() fclose(fid));
keys = {'exact_match','hamming_score','macro_f1','micro_f1'};
header = ['method,dataset,' strjoin(keys,',') ',source'];
if ~isequal(fgetl(fid),header)
    error('CLMLC:Reference','Unexpected published.csv columns.');
end
ref = zeros(18,4);
tasks = cell(18,1);
for k = 1:18
    line = fgetl(fid);
    if ~ischar(line), error('CLMLC:Reference','Incomplete ECAI Table 2.'); end
    fields = strsplit(line,',','CollapseDelimiters',false);
    if numel(fields)~=8 || ~strcmp(fields{1},'CLMLC') || isempty(fields{2}) || ...
            isempty(regexp(fields{7},'^"10\.3233/978-1-61499-672-9-261 .+ Table 2$','once')) || ...
            ~strcmp(fields{8},' p. 265"')
        error('CLMLC:Reference','Expected DOI and page of ECAI Table 2.');
    end
    tasks{k} = fields{2};
    for m=1:4
        if isempty(regexp(fields{m+2},'^(0\.[0-9]{3}|1\.000)$','once'))
            error('CLMLC:Reference','Missing or malformed printed score.');
        end
        ref(k,m) = str2double(fields{m+2});
    end
end
if numel(unique(tasks))~=18 || ischar(fgetl(fid))
    error('CLMLC:Reference','Expected 18 distinct tasks.');
end
[ok,idx] = ismember(names,tasks);
if ~all(ok), error('CLMLC:Unknown','No printed results for the specified task.'); end
result.datasets = names;
result.metrics = keys;
result.printed = ref(idx,:);
result.observed = actual;
result.delta = actual-result.printed;
result.met = actual>=result.printed;
result.tiedAtPrintPrecision = round(actual*1000)==round(result.printed*1000);
result.hits = nnz(result.met);
result.total = numel(result.met);
end
