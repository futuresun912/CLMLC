function [Yt,scores,route] = CLMLC(X,Y,Xt,opts)
%CLMLC Clustering-based local multi-label classification.
%   Yt = CLMLC(X,Y,Xt,opts) uses observations in rows of X and Xt,
%   labels in rows of Y. Each column of Yt corresponds to one test row.
%   [Yt,scores,route] returns decision scores and nearest cluster indices.
%   See CLMLC_train for options and CLMLC_predict for repeated use.
if nargin < 4, opts = struct(); end
model = CLMLC_train(X,Y,opts);
if nargout < 2
    Yt = CLMLC_predict(model,Xt);
else
    [Yt,scores,route] = CLMLC_predict(model,Xt);
end
end
