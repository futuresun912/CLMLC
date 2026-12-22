function test_clmlc_v8()
%TEST_CLMLC_V8 Check rare-label evidence, binary remapping and marker tiles.
before = rng;
guard = onCleanup(@() rng(before));
rng(808,'twister');
opts = struct('k',2,'enhance',true,'v4',true,'v5',true, ...
    'v6',true,'v7',true,'v8',true);
X = zeros(36,7);
X(1:3,2) = 1;
X([1,2,4],4) = 1;
X(1:18,5) = 1;
X(19:36,6) = 1;
X(1:30,7) = 1;
Y = [X(:,5),X(:,6),X(:,2).*X(:,4),zeros(36,1),[1;zeros(35,1)]]';
% Labels 4 and 5 are unseen and singleton. Only label 3 is eligible.
model = CLMLC_train(X,Y,opts);
assert(isequal(model.binaryInfo.rule.labels,3));
rule = model.binaryInfo.rule;
mapped = model.binaryInfo.columns(rule.columns);
assert(isequal(mapped(:),[2;4;5]));
obs = X(:,model.binaryInfo.columns);
assert(isequal((obs(:,rule.columns)*rule.W==rule.width)',logical(Y(3,:))));
% Force a multi-positive base decision. Missing a required indicator may
% remove the extra label, but only if a different prediction survives.
model.binaryInfo.raw(:) = 0;
model.binaryInfo.raw(end,:) = [20 -20 20 -20 -20];
Q = X([1,3,4,1,20],:);
Q(4,1) = 1;
old = model;
old.binaryInfo = rmfield(old.binaryInfo,'rule');
P = CLMLC_predict(old,Q);
assert(all(P(1,:)) && all(P(3,:)));
[A,B] = CLMLC_predict(model,Q);
assert(isequal(A(3,:),[1 0 0 1 0]) && all(A(1,:)));
assert(all(A(:)<=P(:)) && isequal(A,double(B>=.5)));
[C,D] = CLMLC_predict(model,sparse(Q),2,'sparse');
assert(issparse(C) && isequal(A,full(C)) && norm(B-D,'fro')<1e-10);
assert(isequal(size(CLMLC_predict(model,Q([],:))),[size(Y,1),0]));
model.binaryInfo.raw(end,1) = -20;
assert(isequal(CLMLC_predict(model,Q),repmat([0;0;1;0;0],1,size(Q,1))));
% An exact individual marker needs no conjunction. A negative row
% satisfying all necessary indicators also invalidates the guard.
for T={[X Y(3,:)'],X([1 2 1 4:36],:)}
    info = cl_markers(T{1},Y,true);
    assert(~isfield(info,'rule'));
end
% Width 513 crosses the 2^18-entry tile at column 512. Check both an
% activation in the final tile and an early rejection on constant labels.
U = repmat(speye(513),2,1);
for T={[sparse(511,size(U,1)); U(:,1:8)'],ones(519,size(U,1))}
    a = cl_markers(U,T{1},false);
    b = cl_markers(U,T{1},true);
    assert(isequal(a.raw,b.raw) && ~isfield(b,'rule'));
end
for bad={struct('v8',true),struct('v8',2)}
    rejected = false;
    try
        CLMLC_train(X,Y,bad{1});
    catch
        rejected = true;
    end
    assert(rejected);
end
fprintf('CLMLC V8 conjunction checks, remapping and marker tiles passed.\n');
end
