function test_clmlc_v2()
state = rng;
cleanup = onCleanup(@() rng(state));

rng(19,'twister');
X = randn(96,12);
Y = [true(1,96); X(:,1:7)'>0; false(1,96)];
opts = struct('refine',true,'k',4,'d',6,'n',3,'seed',17);
a = CLMLC_train(X,Y,opts);
opts.exactGuard = false;
b = CLMLC_train(X,Y,opts);
assert(isequal(CLMLC_predict(a,X),CLMLC_predict(b,X)));
opts.exactGuard = true;
g = CLMLC_train(X,Y,opts);
p = CLMLC_predict(g,X);
assert(isequal(p,[CLMLC_predict(g,X(1:11,:)), CLMLC_predict(g,X(12:end,:))]));
ref = g.calibration.guardReference;
sel = g.calibration.guardSelected;
assert(all(isfinite(sel)) && all(sel>=ref-[0 .001 .005 .005]-1e-12));
assert(g.calibration.guardChanged==(sel(1)>ref(1)));
assert(all(any(p,1)) && ~any(p(end,:)));
fprintf('CLMLC V2 checks passed.\n');
end
