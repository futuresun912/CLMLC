function test_clmlc_v13()
%TEST_CLMLC_V13 Compare stationary routing and moderately wide local fits.
saved = rng;
guard = onCleanup(@() rng(saved));
rng(1302,'twister');
% A large grid with moving centres and a second case with many duplicates.
% A refill may change the numbering of the surviving centres.
for item={randn(4200,9),repmat([eye(24);zeros(1,24)],170,1)}
    state = rng;
    [a,C] = cl_kmeans(item{1},64,true,true,true,true,true);
    after = rng;
    rng(state);
    [b,D] = cl_kmeans(item{1},64,true,true,true,true,true,true);
    assert(isequal(a,b) && isequal(C,D) && isequal(after,rng));
end
o = struct('enhance',true,'v4',true,'v5',true,'v6',true,'v7',true, ...
    'v8',true,'v9',true,'v10',true,'v11',true,'v12',true,'d',8,'k',1);
X = sparse(double(rand(84,114)<.12));
Y = sparse(1:132,mod(0:131,84)+1,1,132,84);
state = rng;
u = CLMLC_train(X,Y,o);
o.v13 = true;
v = CLMLC_train(X,Y,o);
assert(isequal(state,rng));
q = v.local{1};
assert(issparse(q.targets) && ~isfield(u.local{1},'targets'));
W = q.weights\(q.weights'\full(q.targets));
assert(norm(W-u.local{1}.weights,'fro')<1e-9);
assert(norm(q.condition-u.local{1}.condition,'fro')<1e-9);
Q = X([1:3:84 1:21],:);
[p,s,r] = CLMLC_predict(u,Q);
[y,t,j] = CLMLC_predict(CLMLC_pack(v),Q,13,'sparse');
assert(isequal(p,full(y)) && isequal(r,j) && norm(s-t,'fro')<1e-9);
o.v12 = false;
rejected = false;
try
    CLMLC_train(X,Y,o);
catch err
    rejected = strcmp(err.identifier,'CLMLC:V13');
end
assert(rejected);
fprintf('CLMLC V13 stationary centres and sparse target factors passed.\n');
end
