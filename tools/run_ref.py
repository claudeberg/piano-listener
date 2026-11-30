import sys, time, json, torch, moduleconf, soundfile as sf, numpy as np, os, transkun
d = os.path.dirname(transkun.__file__)
cm = moduleconf.parseFromFile(f"{d}/pretrained/2.0.conf")
TransKun = cm["Model"].module.TransKun; conf = cm["Model"].config
ck = torch.load(f"{d}/pretrained/2.0.pt", map_location="cpu")
m = TransKun(conf=conf); m.load_state_dict(ck.get("best_state_dict", ck.get("state_dict")), strict=False); m.eval()
torch.set_grad_enabled(False)
y, sr = sf.read(sys.argv[1], dtype="float32", always_2d=True); assert sr == 44100
t=time.time(); notes = m.transcribe(torch.from_numpy(y)); print("time", time.time()-t, file=sys.stderr)
json.dump([dict(start=n.start,end=n.end,pitch=n.pitch,velocity=int(n.velocity)) for n in notes], open(sys.argv[2],"w"), indent=0)
print(len(notes), "notes", file=sys.stderr)
