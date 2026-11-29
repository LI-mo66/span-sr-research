"""Sampling oracle versus the actual official x3 sample(), including zero crop margins."""
import hashlib
import json
import random
import tempfile
from pathlib import Path
import cv2
import numpy as np
import audit as a
from counterfactual314 import sampling_oracle


def main():
    a.trainer.SCALE=3
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);pairs=[]
        for i,(h,w) in enumerate(((64,64),(67,71),(80,65))):
            hr,lr=root/f'hr{i}.png',root/f'lr{i}.png'
            assert cv2.imwrite(str(hr),np.zeros((h*3,w*3,3),dtype=np.uint8))
            assert cv2.imwrite(str(lr),np.zeros((h,w,3),dtype=np.uint8))
            pairs.append((hr,lr))
        rng=random.Random(782);seed=rng.getstate()
        global_state=random.getstate()
        digest=hashlib.sha256()
        for update in range(2):
            rows=[]
            for _ in range(64):
                pair=rng.choice(pairs);trace=a.RandomTrace(rng)
                x,y=a.trainer.sample(pair,192,trace)
                assert x.shape==(3,64,64) and y.shape==(3,192,192)
                rows.append(dict(hr=str(pair[0]),lr=str(pair[1]),draws=trace.draws))
            digest.update(json.dumps(rows,sort_keys=True).encode())
        oracle_hash,oracle_end=sampling_oracle(pairs,seed,2)
        assert oracle_hash==digest.hexdigest() and oracle_end==rng.getstate()
        assert global_state==random.getstate()
    print('PASS sampler oracle equals official x3 sample traces/end RNG; includes64x64 edge; no global RNG mutation',flush=True)


if __name__=='__main__':main()
