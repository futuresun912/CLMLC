function test_clmlc_v10()
%TEST_CLMLC_V10 Compare both Lloyd paths including ties and empty clusters.
before = rng;
guard = onCleanup(@() rng(before));
rng(1010,'twister');
for n = [127 128 2467]
    compare_clusters(randn(n,11),57);
end
compare_clusters(repmat([eye(8);zeros(1,8)],21,1),17);
compare_clusters(ones(150,4),13);
compare_clusters(randn(141,2),1);
o = struct('enhance',true,'v4',true,'v5',true,'v6',true,'v7',true, ...
           'v8',true,'v9',true,'seed',1,'k',8,'d',8);
Y = double(rand(13,213)<.2);
for X = {randn(213,64),sparse(double(rand(213,64)<.13))}
    state = rng;
    o.v10 = false;
    a = CLMLC_train(X{1},Y,o);
    o.v10 = true;
    b = CLMLC_train(X{1},Y,o);
    assert(isequal(state,rng));
    assert(norm(a.centres-b.centres,'fro')<1e-10);
    Q = X{1}(2:3:end,:);
    [p,s,r] = CLMLC_predict(a,Q);
    [q,t,u] = CLMLC_predict(CLMLC_pack(b),Q,11);
    assert(isequal(p,q) && isequal(r,u) && norm(s-t,'fro')<1e-10);
end
o.v9 = false;
rejected = false;
try
    CLMLC_train(X{1},Y,o);
catch err
    rejected = strcmp(err.identifier,'CLMLC:V10');
end
assert(rejected);
fprintf('CLMLC V10 column assignment, empty-cluster and output checks passed.\n');
end

function compare_clusters(X,k)
seed = rng;
[id,C] = cl_kmeans(X,k,true,true);
after = rng;
rng(seed);
[assign,centres] = cl_kmeans(X,k,true,true,true);
assert(isequal(after,rng) && isequal(id,assign));
assert(norm(C-centres,'fro')<1e-10);
end
