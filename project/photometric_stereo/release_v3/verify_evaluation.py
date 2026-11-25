import numpy as np
from solvers import evaluate
# One perfect prediction, one zero prediction, one undefined GT.
gt=np.array([[0,0,0],[0,0,0],[1,1,0]],float)
g=np.array([[0,0,1],[0,0,0],[1,0,0]],float)
metrics,a=evaluate(g,gt)
assert metrics['evaluated_pixels']==2 and metrics['invalid_gt_pixels']==1
assert metrics['mae']==90 and metrics['failure_rate']==.5
assert a[0]==0 and a[1]==180 and np.isnan(a[2])
g[:,0]=np.nan
metrics,a=evaluate(g,gt)
assert metrics['mae']==180 and metrics['failure_rate']==1
print('COMMON GT MASK AND FAILED PREDICTION TEST PASSED')
