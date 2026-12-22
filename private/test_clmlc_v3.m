function test_clmlc_v3()
%TEST_CLMLC_V3 Exercise the opt-in shared and local predictor.
before = rng;
guard = onCleanup(@() rng(before));
rng(52,'twister');
opts = struct('k',4,'d',3,'n',2,'enhance',true);
for binary = [true false]
    X = randn(64,8);
    if binary, X = sparse(double(X>0)); end
    T = repmat([1 0 1 0; 0 1 1 0; 1 0 0 1; 0 1 0 1],1,16);
    Y = [T;zeros(1,64)];
    state = rng;
    m = CLMLC_train(X,sparse(Y),opts);
    assert(isequal(state,rng));
    [p,s,r] = CLMLC_predict(m,X);
    assert(isequal(p,double(s>=.5)) && all(isfinite(s(:))));
    assert(isequal(p,[CLMLC_predict(m,X(1,:)),CLMLC_predict(m,X(2:end,:))]));
    assert(isequal(p,CLMLC(X,sparse(Y),X,opts)));
    assert(isequal(size(CLMLC_predict(m,X([],:))),[5,0]));
    assert(all(r>=1 & r<=size(m.centres,1)) && all(any(p,1)) && ~any(p(5,:)));
    assert(isequal(sortrows(m.sets'),unique(Y','rows')));
end
% Constant labels, identical training rows, empty and singleton supports.
assert(isequal(CLMLC(1,1,1,opts),1));
assert(~any(any(CLMLC(zeros(12,2),zeros(4,12),zeros(2,2),opts))));
P = CLMLC(zeros(12,2),[ones(1,12);zeros(1,12)],ones(3,2),opts);
assert(isequal(P,[ones(1,3);zeros(1,3)]));
% Leading feature and label eigenproblems span the same projection.
X = double(rand(70,6)>.7);
T = double(rand(70,40)>.55);
[~,~,~,~,U,~,W] = CLMLC_cluster(X,T,[],4,2);
[~,~,~,~,V,~,B] = CLMLC_cluster(X,[T,randn(70,4)],[],4,2,40);
assert(norm(U*U'-V*V','fro')<1e-9);
assert(norm(W-B(:,1:40),'fro')<1e-9);
% The compressed conditional solve matches a direct augmented ridge fit.
for n=[5 48]
    Q = X(1:n,:);
    Y = T(1:n,:)';
    model = CLMLC_train(Q,Y,struct('k',1,'n',2,'enhance',true));
    q = model.local{1};
    h = size(q.condition,1);
    D = Y(q.active,:)';
    Z = cl_normalize(Q);
    K = Z*Z';
    if ~isempty(q.basis), K = K+K.^8; end
    G = K+1+D(:,1:h)*D(:,1:h)'+.25*eye(n);
    H = D(:,1:h)'*(G\D(:,h+1:end));
    assert(norm(H-q.condition,'fro')<1e-8);
end
fprintf('CLMLC V3 checks passed.\n');
end
