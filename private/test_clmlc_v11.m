function test_clmlc_v11()
%TEST_CLMLC_V11 Verify original distance orientation and grouped prediction.
saved = rng;
guard = onCleanup(@() rng(saved));
rng(1152,'twister');
for n=[127 128 1963]
    X = randn(n,15);
    centres = X([1:36 2 2],:);
    [a,loss] = cl_nearest(X,centres,true,true);
    [b,partial] = cl_nearest(X,centres,true,true,true);
    assert(isequal(a,b) && b(2)==2);
    assert(isequal(max(0,partial+sum(X.^2,2)),loss));
end
% Duplicate centres require a refill. Completely identical rows collapse.
for item={repmat([eye(8);zeros(1,8)],41,1),ones(139,11),randn(1963,15)}
    state = rng;
    [a,C] = cl_kmeans(item{1},38,true,true);
    after = rng;
    rng(state);
    [b,D] = cl_kmeans(item{1},38,true,true,true,true);
    assert(isequal(after,rng) && isequal(a,b) && norm(C-D,'fro')<1e-10);
end
o = struct('enhance',true,'v4',true,'v5',true,'v6',true,'v7',true, ...
           'v8',true,'v9',true,'seed',1,'k',21,'d',11);
X = sparse(double(rand(419,137)<linspace(.01,.19,137)));
assert(isequal(cl_gram(X,true),cl_gram(X,false)));
Q = X([1:419 1:210],:);
% Frequent tied supports, inactive labels and recurring label sets.
Y = sparse(1+mod(0:418,31),1:419,1,62,419);
Y = Y+circshift(Y,31,1);
state = rng;
a = CLMLC_train(X,Y,o);
o.v11 = true;
failed = false;
try
    CLMLC_train(X,Y,o);
catch err
    failed = strcmp(err.identifier,'CLMLC:V11');
end
assert(failed);
o.v10 = true;
b = CLMLC_train(X,Y,o);
assert(isequal(state,rng) && numel(b.local)>=16);
for k=1:numel(a.local)
    assert(isequal(a.local{k}.active,b.local{k}.active));
end
for cut=[-Inf .20 Inf]
    a.calibration.setThreshold = cut;
    b.calibration.setThreshold = cut;
    [p,s,r] = CLMLC_predict(a,Q);
    [q,t,u] = CLMLC_predict(CLMLC_pack(b),Q,300,'sparse');
    assert(isequal(p,full(q)) && isequal(r,u) && norm(s-t,'fro')<1e-9);
    assert(isequal(p,CLMLC_predict(b,Q)));
end
fprintf('CLMLC V11 tie, refill, support and grouped routing checks passed.\n');
end
