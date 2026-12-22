function test_clmlc_v6()
%TEST_CLMLC_V6 Check assignments, local products and partial overrides.
before = rng; guard = onCleanup(@() rng(before));
rng(621,'twister');
% Multiple distance tiles, an incomplete final tile and tied centres.
X = randn(2701,11);
C = [X(1:54,:);X(1:5,:)];
[r0,d0] = cl_nearest(X,C);
[r1,d1] = cl_nearest(X,C,true);
assert(isequal(r0,r1) && isequal(r0,cl_nearest(X,C,true)));
assert(max(abs(d0-d1))<1e-11 && r1(1)==1);
% Repeated initial centres require loss-based reseeding.
A = repmat([eye(6);zeros(1,6)],13,1);
state = rng;
[a,U] = cl_kmeans(A,14);
rng(state);
[b,V] = cl_kmeans(A,14,true);
assert(isequal(a,b) && isequal(U,V) && size(U,1)==7);
% Exercise a dense query tile and the very sparse fallback.
for p=[.005,.095]
    S = sprand(431,132,p);
    Q = sprand(431,38,p);
    for q={S,Q}
        T = q{1};
        ref = full(T'*S);
        assert(norm(cl_local_inner(T,S)-ref,'fro')<1e-12*max(1,norm(ref,'fro')));
    end
end
opts = struct('enhance',true,'v4',true,'v5',true,'k',1,'d',4);
next = opts; next.v6 = true;
% One cell contains both recurring and ordinary label predictions.
X = sparse(double(rand(65,93)<.08));
Y = zeros(12,65);
Y(1:2,1:24) = 1;
Y(3:4,25:44) = 1;
Y(5,45:end) = 1;
for Z={X,randn(65,8),repmat(eye(5),13,1)}
    A = Z{1};
    old = CLMLC_train(A,Y,opts);
    new = CLMLC_train(A,Y,next);
    assert(size(new.sets,2)>=2);
    % Force a mixed replacement without relying on a tuned threshold.
    old.shared(:,new.labels+1:end) = 0;
    old.shared(1,new.labels+1:end) = 1;
    old.bias(new.labels+1:end) = 0;
    new.shared = old.shared;
    new.bias = old.bias;
    old.calibration.setThreshold = .05;
    new.calibration.setThreshold = .05;
    [P,S,R] = CLMLC_predict(old,A);
    [Q,T,H] = CLMLC_predict(new,A,11,'sparse');
    assert(issparse(Q) && isequal(P,full(Q)) && isequal(R,H));
    assert(norm(S-T,'fro')<1e-9);
    assert(isequal(CLMLC_predict(new,A),P));
    assert(isequal(size(CLMLC_predict(new,A([],:))),[size(Y,1),0]));
end
% Invalid flag combinations must fail before training.
for bad={struct('v6',true),struct('v6',2,'v5',true,'v4',true,'enhance',true)}
    caught = false;
    try
        CLMLC_train(X,Y,bad{1});
    catch
        caught = true;
    end
    assert(caught);
end
fprintf('CLMLC V6 assignment, products and partial overrides passed.\n');
end
