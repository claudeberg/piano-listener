"""Check ONNX graphs against PyTorch on one 16 s segment: python3 tools/parity.py [audio.wav @44.1kHz]"""
import torch, math, numpy as np, onnxruntime as ort, soundfile as sf, sys
ARGV = sys.argv[:]; sys.argv=['x']; exec(open('tools/export.py').read().split("bb = Backbone(m)")[0])  # reuse model load
y, sr = sf.read(ARGV[1] if len(ARGV) > 1 else 'test/fixtures/stress.wav', dtype='float32', always_2d=True)
x = torch.from_numpy(y).t()[:, 44100*10: 44100*10+segSamples]   # [C, N] 16 s slice
from transkun.Util import makeFrame
frames = makeFrame(x, conf.hopSize, conf.windowSize).unsqueeze(0)   # [1,C,T,4096]
crf, ctxRef = m.processFramesBatch(frames)
Sref = crf.score.numpy()          # [e,b,90]
# numpy front end, as the TS will do it
fr = frames.numpy().astype(np.float64)
fr = (fr - fr.mean()) / (fr.std(ddof=1) + 1e-8)
w = np.fromfile('models/windows.f32', dtype='<f4').reshape(6, 4096).astype(np.float64)
P = np.abs(np.fft.rfft(fr[..., None, :] * w, norm='ortho'))**2      # [1,C,T,6,2049]
P = P.mean(axis=1).astype(np.float32)                                 # [1,T,6,2049]
bbs = ort.InferenceSession('models/transkun-backbone.onnx', providers=['CPUExecutionProvider'])
scs = ort.InferenceSession('models/transkun-scorer.onnx', providers=['CPUExecutionProvider'])
(ctx,) = bbs.run(None, {'power': P})
# score in groups, as the TS does, to check the dynamic group axis
ST = np.concatenate([scs.run(None, {'ctx': ctx[g:g+15]})[0] for g in range(0, 90, 15)], axis=0)
S = ST.transpose(2, 1, 0)   # [90,b,e] -> [e,b,90]
tri = np.tril(np.ones((T, T), bool))
d = np.abs(S - Sref)[tri]; print('S maxabs', d.max(), 'mean', d.mean(), 'ref scale', np.abs(Sref[tri]).mean())
print('ctx maxabs', np.abs(ctx - ctxRef[0].numpy()).max())
print('sign flips on diag', int(((np.diagonal(S, 0, 0, 1) > 0) != (np.diagonal(Sref, 0, 0, 1) > 0)).sum()))
