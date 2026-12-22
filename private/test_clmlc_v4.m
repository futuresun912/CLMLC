function test_clmlc_v4()
%TEST_CLMLC_V4 Verify marker gating, sparse centering and public behavior.
before = rng;
guard = onCleanup(@() rng(before));
rng(834,'twister');
opts = struct('enhance',true,'v4',true,'k',3,'d',3);
A = repmat(eye(3),8,1);
X = sparse([zeros(24,1),A,zeros(24,3)]);
Y = [A';zeros(2,24)];
state = rng;
m = CLMLC_train(X,Y,opts);
assert(isequal(state,rng) && m.map.width==7);
assert(isequal(m.binaryInfo.columns(:)',2:4));
assert(~isempty(m.binaryInfo.raw));
% The auxiliary term has a regularized intercept and original binary units.
D = [A ones(24,1)];
reference = [D;sqrt(.1)*eye(4)]\[Y';zeros(4,5)];
assert(norm(m.binaryInfo.raw-reference,'fro')<1e-11);
[p,s,r] = CLMLC_predict(m,X);
assert(isequal(p,Y) && isequal(p,double(s>=.5)));
assert(all(r>=1 & r<=size(m.centres,1)) && all(isfinite(s(:))));
Z = X;
Z(:,1) = 1;
assert(isequal(p,CLMLC_predict(m,Z)));
assert(isequal(p,[CLMLC_predict(m,Z(1,:)),CLMLC_predict(m,Z(2:end,:))]));
assert(isequal(size(CLMLC_predict(m,X([],:))),[5 0]));
assert(isequal(p,CLMLC(full(X),Y,full(Z),opts)));
% Pure markers cannot be obtained from one occurrence.
X1 = sparse(eye(4));
X1 = [X1;sparse(4,4)];
Y1 = [eye(4) zeros(4)];
m1 = CLMLC_train(X1,Y1,opts);
assert(isempty(m1.binaryInfo.raw));
% A mix of rare and common labels permits a bounded frequency correction.
X2 = sparse(double(rand(60,12)>.72));
Y2 = [ones(2,60);mod(1:60,7)==0;zeros(1,60)];
m2 = CLMLC_train(X2,Y2,opts);
q = m2.binaryInfo.discount;
assert(q(3)>0 && q(3)<=.2 && all(q([1 2 4])==0));
assert(isequal(size(CLMLC_predict(m2,X2([],:))),[4 0]));
% Contrast the uncentered sparse cross-product with a dense direct fit.
T = sparse(double(rand(60,17)>.93));
for rows=[9 60]
    U = X2(1:rows,:);
    V = T(1:rows,:);
    [~,~,~,~,~,~,W] = CLMLC_cluster(U,V,[],4,1,15);
    B = full(U)-full(mean(U,1));
    E = full(V)-full(mean(V,1));
    W0 = [B;eye(12)]\[E;zeros(12,size(E,2))];
    assert(norm(W-W0,'fro')<1e-10);
end
% Continuous designs follow V3 and legacy V3 models still predict.
X3 = randn(24,6);
v3 = rmfield(opts,'v4');
Q = CLMLC_train(X3,Y,v3);
Q.options = rmfield(Q.options,'v4');
assert(isequal(CLMLC_predict(Q,X3),CLMLC(X3,Y,X3,opts)));
assert(isequal(CLMLC(sparse(5,4),zeros(2,5),zeros(2,4),opts),zeros(2,2)));
assert(isequal(CLMLC(1,1,1,opts),1));
expect_error(@() CLMLC_train(X,Y,struct('v4',true)),'CLMLC:V4');
expect_error(@() CLMLC_train(X+sparse(2,3,NaN,24,7),Y,opts),'CLMLC:Finite');
expect_error(@() CLMLC_predict(m,X+sparse(2,3,Inf,24,7)),'CLMLC:Finite');
fprintf('CLMLC V4 checks passed.\n');
end

function expect_error(f,code)
try
    f();
catch err
    assert(strcmp(err.identifier,code));
    return
end
error('CLMLC:Test','Expected option or feature validation error.');
end
