"""Export Transkun 2.0 to three ONNX graphs:
  transkun-backbone.onnx  power [1, T=691, 6, 2049] -> ctx [90, T, 256]
      power = |rfft(frame*window, norm=ortho)|^2, averaged over audio channels (front end runs in TS)
  transkun-scorer.onnx    ctx [G, T, 256] -> scoreT [G, T(begin), T(end)], G = any group of symbols
      transposed semi-CRF interval scores; the noise score is identically 0 in this model.
      Split from the backbone so the [90,T,T] score tensor (172 MB) is never materialised at once.
  transkun-heads.onnx     onsetCtx, offsetCtx [N, 256] -> velocityLogits [N,128], ofRaw [N,4]
"""
import torch, math, moduleconf, os, transkun, numpy as np, json
d = os.path.dirname(transkun.__file__)
cm = moduleconf.parseFromFile(f"{d}/pretrained/2.0.conf")
TransKun = cm["Model"].module.TransKun; conf = cm["Model"].config
ck = torch.load(f"{d}/pretrained/2.0.pt", map_location="cpu")
m = TransKun(conf=conf); m.load_state_dict(ck.get("best_state_dict", ck.get("state_dict")), strict=False); m.eval()
m.backbone.useGradientCheckpoint = False
torch.set_grad_enabled(False)
OUT = "models"  # run from the repo root: python3 tools/export.py; os.makedirs(OUT, exist_ok=True)

fe = m.framewiseFeatureExtractor
spec = fe.spectrogramExtractor
wins = torch.cat([spec.win.unsqueeze(0), spec.winGen.get().t()], dim=0).float().contiguous()  # [6,4096]
assert wins.shape == (6, 4096)
wins.numpy().astype("<f4").tofile(f"{OUT}/windows.f32")

segSamples = math.ceil(conf.segmentSizeInSecond * conf.fs)
T = math.ceil(segSamples / conf.hopSize) + 1
print("segment samples", segSamples, "frames", T)

class Backbone(torch.nn.Module):
    def __init__(s, m):
        super().__init__(); s.m = m
        s.register_buffer("f2m", fe.freq2mels.clone())          # [2049,229]
        s.register_buffer("pitch", torch.tensor(m.targetMIDIPitch))
    def forward(s, power):                                      # [1,T,6,2049]
        mel = power @ s.f2m                                     # [1,T,6,229]
        eps = fe.eps
        mel = ((mel + eps).log() - math.log(eps)) / (-math.log(eps))
        feat = mel.transpose(-1, -2)                            # [1,T,229,6]
        return s.m.backbone(feat, outputIndices=s.pitch)[0]     # [90,T,256]

class Scorer(torch.nn.Module):
    def __init__(s, m):
        super().__init__(); s.sc = m.scorer
    def forward(s, ctx):                                        # [G,T,256]
        sc = s.sc
        q, k, diag = sc.map(ctx).split([sc.size*sc.expansionFactor, sc.size*sc.expansionFactor, 1], dim=-1)
        q = q / math.sqrt(q.shape[-1])
        Tn = q.shape[-2]
        # S[e,b] = <q_e,k_b>*|e-b| + diag ; we emit ST[b,e] = S[e,b]
        idx = torch.arange(Tn, device=q.device)
        ST = torch.matmul(k, q.transpose(-1, -2)) * (idx.unsqueeze(0) - idx.unsqueeze(1)).abs().float()
        eye = (idx.unsqueeze(0) == idx.unsqueeze(1)).float()
        return ST + eye * diag                                  # diag [G,T,1]: adds diag[g,b] where b==e

class Heads(torch.nn.Module):
    def __init__(s, m):
        super().__init__(); s.v = m.velocityPredictor; s.o = m.refinedOFPredictor
    def forward(s, a, b):                                       # [N,256] each (onset/offset frame ctx)
        x = torch.cat([a, b, a*b], dim=-1)
        return s.v(x), s.o(x)

bb = Backbone(m).eval(); scorer = Scorer(m).eval(); heads = Heads(m).eval()
dummy = torch.rand(1, T, 6, 2049)
torch.onnx.export(bb, (dummy,), f"{OUT}/transkun-backbone.onnx", input_names=["power"], output_names=["ctx"],
                  opset_version=17, dynamo=False, do_constant_folding=True)
torch.onnx.export(scorer, (torch.randn(3, T, 256),), f"{OUT}/transkun-scorer.onnx", input_names=["ctx"], output_names=["scoreT"],
                  opset_version=17, dynamo=False, do_constant_folding=True, dynamic_axes={"ctx": {0: "G"}, "scoreT": {0: "G"}})
a = torch.randn(5, 256)
torch.onnx.export(heads, (a, a), f"{OUT}/transkun-heads.onnx", input_names=["onsetCtx", "offsetCtx"],
                  output_names=["velocityLogits", "ofRaw"], opset_version=17, dynamo=False,
                  dynamic_axes={"onsetCtx": {0: "N"}, "offsetCtx": {0: "N"}, "velocityLogits": {0: "N"}, "ofRaw": {0: "N"}})
json.dump(dict(fs=conf.fs, hopSize=conf.hopSize, windowSize=conf.windowSize, nWindows=6, nBins=2049, segmentFrames=T,
               segmentSamples=segSamples, segmentSizeInSecond=conf.segmentSizeInSecond, segmentHopSizeInSecond=conf.segmentHopSizeInSecond,
               targetMIDIPitch=m.targetMIDIPitch, ctxDim=256), open(f"{OUT}/params.json", "w"), indent=1)
print("exported")
