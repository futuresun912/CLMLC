function test_clmlc_v9()
%TEST_CLMLC_V9 Check substitution margins and repeated positive contexts.
opts = struct('k',2,'enhance',true,'v4',true,'v5',true, ...
              'v6',true,'v7',true,'v8',true,'v9',true);
X = zeros(64,12);
X(1:40,2) = 1;
X(41:64,3) = 1;
X(1:3,4:6) = 1;
X(4:6,4:6) = eye(3);
X(41:43,7) = 1;
X(12:15,8:11) = eye(4);
Y = [X(:,2:3),prod(X(:,4:6),2),X(:,7),zeros(64,1),[1;zeros(63,1)]]';
state = rng;
guard = onCleanup(@() rng(state));
m = CLMLC_train(X,Y,opts);
assert(isequal(state,rng));
rule = m.binaryInfo.rule;
assert(isequal(rule.labels(:),[3;4]) && isequal(rule.width,[3 2]));
assert(isequal(rule.tolerant,[true false]) && isequal(rule.prototype,[false true]));
% A near negative invalidates the margin. A different positive row
% invalidates the prototype even if its extra column is very infrequent.
Z = X;
Z(4,5) = 1;
Z(41,8) = 1;
a = cl_markers(sparse(Z),sparse(Y),true,true);
assert(isequal(a.rule.labels,3) && ~a.rule.tolerant && ~a.rule.prototype);
legacy = cl_markers(X,Y,true);
assert(isequal(legacy.rule.labels,3) && ~isfield(legacy.rule,'tolerant'));
% Force the same extra positives in every query to isolate the rule
% from changes to the fitted scores. Columns 1 and 12 were never seen.
Q = zeros(8,size(X,2));
Q(1,4:6) = 1;
Q(2:4,4:5) = 1;
Q(2,8) = 1;
Q(4,1) = 1;
Q(5:8,7:10) = 1;
Q(5,3) = 1;
Q(7,11) = 1;
Q(8,12) = 1;
m.binaryInfo.raw(:) = 0;
m.binaryInfo.raw(end,:) = [20 -20 20 20 -20 -20];
[P,S,R] = CLMLC_predict(m,Q);
assert(isequal(P(3,:),[1 1 0 0 0 0 0 0]));
assert(isequal(P(4,:),[1 1 1 1 1 1 0 1]));
assert(all(P(1,:)) && ~any(P(5,:)) && isequal(P,double(S>=.5)));
[A,B,C] = CLMLC_predict(m,sparse(Q),3,'sparse');
assert(issparse(A) && isequal(full(A),P) && norm(S-B,'fro')<1e-10 && isequal(C,R));
assert(isequal(size(CLMLC_predict(m,Q([],:))),[size(Y,1) 0]));
check_pack(m,Q);
% If both extras fail, the guard must not erase the entire prediction.
m.binaryInfo.raw(end,1) = -20;
only = CLMLC_predict(m,Q(7,:));
assert(isequal(only,[0;0;1;1;0;0]));
for bad={struct('v9',true),struct('v9',2)}
    rejected = false;
    try
        CLMLC_train(X,Y,bad{1});
    catch
        rejected = true;
    end
    assert(rejected);
end
% Exercise nonlinear landmarks, frequent-set overrides and a sparse,
% factorized local solve. The packed path must keep the same arithmetic.
rng(914,'twister');
X = randn(44,12);
Y = repmat([eye(2);ones(1,2);zeros(1,2)],1,22);
m = CLMLC_train(X,Y,opts);
check_pack(m,X(1:9,:));
opts.k = 1;
X = sparse(double(rand(44,80)<.1));
Y = sparse(1:160,mod(0:159,44)+1,1,160,44);
m = CLMLC_train(X,Y,opts);
assert(isfield(m.local{1},'targets'));
% The sparse labels cover every training observation. MAT-v7 needs a
% dense scalar for this flag to survive an Octave save and reload.
assert(m.nonempty && ~issparse(m.nonempty));
file = [tempname '.mat'];
save(file,'m','-v7');
fileGuard = onCleanup(@() delete(file));
saved = load(file,'m');
assert(isequal(saved.m.nonempty,m.nonempty));
check_pack(m,X(1:9,:));
opts.v9 = false;
m = CLMLC_train(X,Y,opts);
m.options = rmfield(m.options,'v9');
check_pack(m,X(1:9,:));
m.options.v8 = false;
rejected = false;
try
    CLMLC_pack(m);
catch err
    rejected = strcmp(err.identifier,'CLMLC:Pack');
end
assert(rejected);
fprintf('CLMLC V9 substitution, repeated-context and packed checks passed.\n');
end

function check_pack(m,Q)
before = rng;
packed = CLMLC_pack(m);
assert(~isfield(m,'packed') && isequal(packed,CLMLC_pack(packed)));
assert(isequal(before,rng));
for input={full(Q),sparse(Q),sparse(Q([],:))}
    for batch=[1 4 100]
        [p,s,r] = CLMLC_predict(m,input{1},batch);
        [a,b,c] = CLMLC_predict(packed,input{1},batch,'sparse');
        assert(issparse(a) && isequal(p,full(a)) && isequal(s,b) && isequal(r,c));
    end
end
end
