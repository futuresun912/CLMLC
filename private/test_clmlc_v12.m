function test_clmlc_v12()
%TEST_CLMLC_V12 Sparse Gram, row cache, factor and batching regressions.
state = rng;
guard = onCleanup(@() rng(state));
rng(1252,'twister');
A = sprand(379,193,.018);
assert(isequal(cl_gram(A,true,true),cl_gram(A,true)));
assert(isequal(cl_local_inner(A(:,1:16),A,true),full(A(:,1:16)'*A)));
% The same rows are used across iterations. Removing centres changes
% the tile width, then eventually puts all rows into one tile.
Z = randn(2401,13);
cache = [];
for k=[79 79 39 19]
    C = Z([1:k-1 1],:);
    [id,w] = cl_nearest(Z,C,true,true,true);
    [a,v,cache] = cl_nearest(Z,C,true,true,true,cache);
    assert(isequal(id,a) && isequal(w,v) && id(1)==1);
end
o = struct('enhance',true,'v4',true,'v5',true,'v6',true,'v7',true, ...
    'v8',true,'v9',true,'v10',true,'v12',true,'d',11,'k',1);
% A sparse label matrix wide enough to reach the factored local solve.
X = sparse(double(rand(32,66)<.12));
Y = repmat(speye(32),4,1);
failed = false;
try
    CLMLC_train(X,Y,o);
catch err
    failed = strcmp(err.identifier,'CLMLC:V12');
end
assert(failed);
o.v11 = true;
saved = rng;
b = CLMLC_train(X,Y,o);
o.v12 = false;
a = CLMLC_train(X,Y,o);
assert(isequal(saved,rng) && issparse(b.local{1}.targets));
assert(isequal(a.local{1}.targets,b.local{1}.targets));
Q = X([1:32 1:15],:);
for batch=[1 13 47]
    [p,s,r] = CLMLC_predict(a,Q,batch);
    [q,t,u] = CLMLC_predict(b,Q,batch,'sparse');
    assert(isequal(p,full(q)) && isequal(r,u) && norm(s-t,'fro')<1e-10);
    assert(~isfield(b,'packed'));
end
fprintf('CLMLC V12 sparse products, cached tiles and factored targets passed.\n');
end
