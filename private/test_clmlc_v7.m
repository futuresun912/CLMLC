function test_clmlc_v7()
%TEST_CLMLC_V7 Check reduced-workspace routing and factored label solves.
before = rng;
guard = onCleanup(@() rng(before));
rng(7921,'twister');
% More than one tile, a tied centre, then repeated centres requiring refill.
A = randn(3124,10);
C = A([1:69 1:3],:);
[id,loss] = cl_nearest(A,C,true);
[r,l] = cl_nearest(A,C,true,true);
assert(isequal(id,r) && r(1)==1 && max(abs(l-loss))<1e-11);
A = repmat([eye(8);zeros(1,8)],6,1);
state = rng;
[i0,C0] = cl_kmeans(A,14,true);
rng(state);
[i1,C1] = cl_kmeans(A,14,true,true);
assert(isequal(i0,i1) && isequal(C0,C1));
v6 = struct('enhance',true,'v4',true,'v5',true,'v6',true,'k',1,'d',6);
v7 = v6;
v7.v7 = true;
% Each of 160 labels occurs once, guaranteeing a sparse, wide dual cell.
N = 44;
X = sparse(double(rand(N,80)<.09));
Q = sparse(double(rand(29,80)<.11));
Y = full(sparse(1:160,mod(0:159,N)+1,1,160,N));
old = CLMLC_train(X,Y,v6);
new = CLMLC_train(X,Y,v7);
q = new.local{1};
assert(isfield(q,'targets') && issparse(q.targets));
assert(isequal(size(q.weights),[N N]) && isequal(q.weights,triu(q.weights)));
W = q.weights\(q.weights'\full(q.targets));
assert(norm(W-old.local{1}.weights,'fro')<1e-9);
assert(norm(q.condition-old.local{1}.condition,'fro')<1e-9);
% Include recurring sets and unobserved labels, then test ordinary cells.
for y={Y,sparse([Y;zeros(1,N)]),Y(1:55,:),zeros(1,N),ones(2,N)}
    state = rng;
    m = CLMLC_train(X,y{1},v6);
    t = CLMLC_train(X,y{1},v7);
    assert(isequal(state,rng));
    [p,s,r] = CLMLC_predict(m,Q);
    [a,b,c] = CLMLC_predict(t,Q,8,'sparse');
    assert(issparse(a) && isequal(full(a),p) && isequal(c,r));
    assert(norm(b-s,'fro')<1e-9 && isequal(double(b>=.5),p));
    assert(isequal(CLMLC_predict(t,Q),p));
    assert(isequal(size(CLMLC_predict(t,Q([],:))),[size(y{1},1) 0]));
end
% Invalid low-density labels must be rejected before model fitting.
for bad=[2 NaN -1 Inf .5]
    Z = Y;
    Z(end,end) = bad;
    rejected = false;
    try
        CLMLC_train(X,Z,v7);
    catch
        rejected = true;
    end
    assert(rejected);
end
for invalid={struct('v7',true),struct('v7',2,'v6',true,'v5',true,'v4',true,'enhance',true)}
    rejected = false;
    try
        CLMLC_train(X,Y,invalid{1});
    catch
        rejected = true;
    end
    assert(rejected);
end
fprintf('CLMLC V7 reduced tiles, sparse validation and dual factor checks passed.\n');
end
