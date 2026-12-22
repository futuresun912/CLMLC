function test_clmlc_v5()
%TEST_CLMLC_V5 Check triangular Gram construction and batched prediction.
state = rng;
guard = onCleanup(@() rng(state));
rng(751,'twister');
v4 = struct('enhance',true,'v4',true,'d',5,'k',4);
v5 = v4;
v5.v5 = true;
% Exercise incomplete tiles, primal and dual branches, shared recurrence
% scores, sparse inputs, continuous mapping and both output signatures.
X = sparse(double(rand(181,147)<.08));
Z = cl_normalize(X);
for q={Z,Z',sparse(zeros(30,8)),full(Z(1:30,1:6))}
    ref = full(q{1}'*q{1});
    H = cl_gram(q{1});
    assert(norm(H-ref,'fro')<1e-12*max(1,norm(ref,'fro')));
    assert(norm(H-H','fro')<1e-12*max(1,norm(ref,'fro')));
end
for input={X,X',randn(45,8)}
    A = input{1};
    n = size(A,1);
    L = 22;
    Y = double(rand(L,n)<.02);
    Y(1:2,:) = 1;
    old = CLMLC_train(A,Y,v4);
    new = CLMLC_train(A,Y,v5);
    T = A(1:15,:);
    [p,s,r] = CLMLC_predict(old,T);
    [p5,s5,r5] = CLMLC_predict(new,T);
    assert(isequal(p,p5) && isequal(r,r5));
    assert(norm(s-s5,'fro')<1e-9);
    for b=[1,4,15,19]
        [u,v,w] = CLMLC_predict(new,T,b);
        assert(isequal(u,p5) && isequal(w,r5));
        assert(norm(v-s5,'fro')<1e-9 && isequal(u,double(v>=.5)));
        assert(isequal(u,CLMLC_predict(new,T,b)));
        [u2,v2,w2] = CLMLC_predict(new,T,b,'sparse');
        assert(issparse(u2) && isa(u2,'double') && isequal(full(u2),u));
        assert(isequal(v,v2) && isequal(w,w2));
    end
    z = CLMLC_predict(new,T([],:),3,'sparse');
    assert(issparse(z) && isequal(size(z),[L 0]));
    [p0,s0,r0] = CLMLC_predict(new,T([],:),3);
    assert(isequal(size(p0),[L 0]) && isequal(size(s0),[L 0]) && isempty(r0));
end
% Recover recurring sets without evaluating the overwritten local values.
Y = repmat([1 1 0 0;0 0 1 1;1 1 1 1],1,6);
A = sparse(Y');
m = CLMLC_train(A,Y,v5);
m.calibration.setThreshold = -Inf;
[p,~,r] = CLMLC_predict(m,A,5);
assert(isequal(p,Y) && numel(r)==size(A,1));
% Backward-compatible models, including the original local chain.
m = CLMLC_train(A,Y,struct('k',2));
assert(isequal(CLMLC_predict(m,A),CLMLC_predict(m,A,2)));
bad(@() CLMLC_train(A,Y,struct('enhance',true,'v5',true)));
bad(@() CLMLC_train(A,Y,struct('enhance',true,'v4',true,'v5',2)));
for b={0,-2,Inf,NaN,1.5,[2 3],[]}
    bad(@() CLMLC_predict(m,A,b{1}));
end
bad(@() CLMLC_predict(m,A,5,'incorrect'));
A(end,2) = Inf;
bad(@() CLMLC_predict(m,A,5));
fprintf('CLMLC V5 checks passed.\n');
end

function bad(f)
try
    f();
catch
    return
end
error('CLMLC:Test','Expected invalid inputs to be rejected.');
end
