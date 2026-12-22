function test_clmlc()
%TEST_CLMLC Numerical checks without downloads or toolboxes.
check_binary_metrics();
state = rng;
guard = onCleanup(@() rng(state));
rng(9,'twister');
X = randn(55,8);
Y = double(rand(12,55)>.7);
T = randn(15,8);
for grouping={'kmeans','spectral'}
    opts = struct('d',5,'k',3,'n',4,'grouping',grouping{1},'seed',17);
    before = rng;
    [p,s,r] = CLMLC(X,Y,T,opts);
    assert(isequal(before,rng));
    m = CLMLC_train(X,Y,opts);
    assert(isequal(p,CLMLC_predict(m,T)));
    assert(isequal(p,[CLMLC_predict(m,T(1:5,:)),CLMLC_predict(m,T(6:end,:))]));
    assert(isequal(p,double(s>=0.5)) && all(isfinite(s(:))));
    assert(isequal(size(p),[size(Y,1),size(T,1)]));
    D = zeros(size(T,1),size(m.centres,1));
    Z = (T-m.center)*m.projection;
    for i=1:size(D,2)
        D(:,i) = sum((Z-m.centres(i,:)).^2,2);
        inactive = setdiff(1:size(Y,1),m.local{i}.active);
        assert(~any(any(p(inactive,r==i))));
    end
    [~,expected] = min(D,[],2);
    assert(isequal(r,expected));
    check_chain(X,Y,T,grouping{1});
end
% Exercise local calibration with primal, dual, sparse and singleton inputs.
for k=[1 7]
    opts = struct('k',k,'d',6,'n',3,'refine',true);
    nonempty = [Y;~any(Y,1)];
    for sparseInput=[false true]
        A = X;
        B = T;
        if sparseInput, A = sparse(A); B = sparse(B); end
        before = rng;
        model = CLMLC_train(A,nonempty,opts);
        assert(isequal(before,rng));
        assert(model.calibration.validationRows==11);
        [p,s,r] = CLMLC_predict(model,B);
        assert(all(isfinite(s(:))) && isequal(p,double(s>=0.5)));
        assert(all(any(p,1)));
        assert(isequal(p,[CLMLC_predict(model,B(1,:)),CLMLC_predict(model,B(2:end,:))]));
        for j=1:numel(model.local)
            inactive = setdiff(1:model.labels,model.local{j}.active);
            assert(~any(any(p(inactive,r==j))));
        end
    end
end
% Calibration is skipped on very small training sets.
small = CLMLC_train(X(1:6,:),Y(:,1:6),struct('refine',true));
assert(isempty(small.calibration));
% The primal and dual ridge formulas match a direct SVD reference.
check_projection(X,Y');
check_projection(X(1:6,:),Y(:,1:6)');
check_projection(sparse(X),Y');
check_projection(sparse(X(1:6,:)),Y(:,1:6)');
% Degenerate rank, duplicate points, all-zero and all-one labels.
[empty,score,route] = CLMLC(sparse(4,8),[true(1,4);false(1,4)],ones(2,8));
assert(isequal(empty,[1 1;0 0]) && all(isfinite(score(:))) && all(route==1));
assert(~any(any(CLMLC(X,zeros(1,55),T))));
assert(isequal(size(CLMLC(X,Y,zeros(0,8))),[12 0]));
assert(isequal(CLMLC(1,1,1),1));
bad(@() CLMLC_train(X,Y',struct()));
bad(@() CLMLC_train(X,Y,struct('k',0)));
bad(@() CLMLC_train(X,Y,struct('n',1.5)));
bad(@() CLMLC_train(X,Y,struct('seed',-1)));
bad(@() CLMLC_train(X,Y,struct('grouping','invalid')));
bad(@() CLMLC_train(X,Y,struct('refine',2)));
bad(@() CLMLC_train(X,2*Y));
bad(@() CLMLC_predict(m,T(:,1:3)));
fprintf('CLMLC checks passed.\n');
test_clmlc_v2();
test_clmlc_v3();
test_clmlc_v4();
test_clmlc_v5();
test_clmlc_v6();
test_clmlc_v7();
test_clmlc_v8();
test_clmlc_v9();
test_clmlc_v10();
test_clmlc_v11();
test_clmlc_v12();
test_clmlc_v13();
end

function check_projection(X,Y)
A = full(X)-full(mean(X,1));
B = Y-mean(Y,1);
[P,S,Q] = svd(A,'econ');
d = diag(S);
q = numel(d);
W = Q(:,1:q)*diag(d./(1+d.^2))*P(:,1:q)'*B;
[U,S,~] = svd(B'*A*W,'econ');
V = W*U(:,1:3)*diag(1./sqrt(diag(S(1:3,1:3))));
[Z,~,~,~,F] = CLMLC_cluster(X,Y,[],3,2);
assert(norm(F*F'-V*V','fro')<1e-9);
assert(norm(Z-A*F,'fro')<1e-9);
end

function check_chain(X,Y,T,grouping)
[p,q] = CLMLC_local(X,Y,T,4,grouping);
% Solve every ridge problem independently as a reference for shared fits.
D = size(X,2)+1;
A = [ones(size(X,1),1),X,Y'];
for h=1:numel(q.weights)
    seen = 1:D;
    W = q.weights{h};
    for j=q.order(:,h)'
        B = A(:,seen);
        expected = (B'*B+0.1*eye(numel(seen)))\(B'*Y(j,:)');
        assert(norm(expected-W(seen,j))<1e-9);
        assert(all(W(setdiff(1:size(A,2),seen),j)==0));
        seen = [seen D+j]; %#ok<AGROW>
    end
end
% Independently form each chain design and aggregate per-group votes.
votes = zeros(size(Y,1),size(T,1));
B = [ones(size(T,1),1),T];
first = 1;
for last=q.ends'
    group = q.order(first:last,1);
    fused = false(numel(group),size(T,1));
    for h=1:numel(q.weights)
        chain = q.order(first:last,h);
        current = votes;
        for j=chain'
            current(j,:) = ([B,current']*q.weights{h}(:,j))'>=0.5;
        end
        fused = fused | current(group,:)>0;
    end
    votes(group,:) = fused;
    first = last+1;
end
assert(isequal(p,votes));
end

function bad(f)
try
    f();
catch
    return
end
error('CLMLC:Test','Expected invalid input to be rejected.');
end

function check_binary_metrics()
before = path;
guard = onCleanup(@() path(before));
addpath(fullfile(fileparts(mfilename('fullpath')),'eval'));
P = sparse([1 0; 0 0]);
Y = logical([1 1; 0 0]);
[a,b,c,d] = Evaluation(P,Y);
v = [a b c d];
assert(max(abs(v-[.5 .75 1/3 2/3]))<1e-12);
P = zeros(3,4);
Y = P;
[a,b,c,d] = Evaluation(P,Y);
v = [a b c d];
assert(isequal(v,[1 1 0 0]));
end
