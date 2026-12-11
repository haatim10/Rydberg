FROZEN LEARNED-CORE USER TRANSFER

No retraining or hyperparameter selection. 32 antennas,30 pilots; users3,4,6,8; SNR-10,-5,0,5,10,15dB; references5,12,20dB; paths2,4,random3-7 per user.
128 fresh anchors per reference/path group. Same observations for both methods; noise coupled across SNR. Three existing fits separately scored.
The high-SNR recovery wrapper is not evaluated. Both methods keep their existing iteration budgets.
SNR=K/v; reference strength is relative to one user. IncreasingK reduces pilot support per user and reference/aggregate-signal ratio.
Primary scores are arithmetic means of setting-level dB NMSE. Pooled NMSE and per-fit/per-setting scores are also supplied.
Pointwise95% paired block-bootstrap intervals are descriptive. A positive learned_gain_db means learned has lower error.

K,SNR,LearnedNMSE,SparseNMSE,LearnedGain,95%CI
3,-10,-0.825,-1.577,-0.752,[-0.796,-0.714]
3,-5,-5.008,-5.814,-0.806,[-0.857,-0.754]
3,0,-10.000,-10.795,-0.795,[-0.849,-0.743]
3,5,-14.741,-15.332,-0.592,[-0.641,-0.544]
3,10,-19.987,-19.270,0.717,[0.548,0.932]
3,15,-25.629,-22.849,2.780,[2.679,2.877]
4,-10,1.282,-0.903,-2.185,[-2.238,-2.137]
4,-5,-3.261,-4.484,-1.223,[-1.267,-1.178]
4,0,-8.104,-9.540,-1.435,[-1.492,-1.378]
4,5,-12.706,-14.180,-1.474,[-1.541,-1.412]
4,10,-17.774,-18.219,-0.446,[-0.555,-0.336]
4,15,-23.520,-21.331,2.188,[1.938,2.429]
6,-10,4.462,-0.151,-4.614,[-4.665,-4.561]
6,-5,0.029,-2.716,-2.746,[-2.791,-2.703]
6,0,-4.667,-7.322,-2.655,[-2.715,-2.599]
6,5,-9.030,-12.074,-3.044,[-3.119,-2.971]
6,10,-13.257,-15.883,-2.626,[-2.746,-2.509]
6,15,-17.787,-18.139,-0.351,[-0.533,-0.193]
8,-10,6.380,0.247,-6.133,[-6.187,-6.081]
8,-5,2.212,-1.622,-3.834,[-3.875,-3.792]
8,0,-2.251,-5.531,-3.280,[-3.335,-3.224]
8,5,-6.388,-10.124,-3.735,[-3.805,-3.662]
8,10,-10.108,-13.659,-3.551,[-3.667,-3.435]
8,15,-13.921,-15.136,-1.215,[-1.361,-1.081]
