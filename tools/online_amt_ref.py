"""Reference streaming transcriber: a line-by-line re-implementation of OnlineTranscriber from
jdasam/online_amt (transcribe.py, autoregressive/{models,mel}.py; MIT). It does not import the
downloaded repo; weights come from the checkpoint via torch's safe loader (weights_only=True).

Per 512-sample hop at 16 kHz (their run_on_web.py: RATE=16000, CHUNK=512):
  audio_buffer (5120) <- shift in hop
  gate: if (max-min of audio_buffer) < 0.05 for more than 100 consecutive hops -> skip everything
  mel_buffer (229 x 7) <- shift, newest = log(clamp(mel_basis @ |stft(audio_buffer[-2048:], n_fft=2048, center=False)|, 1e-5))
  CNN over the 7 mel frames with no time padding -> 1 acoustic frame (= their cached-layer update)
  LSTM step with embedding of the previous states -> softmax [88,5]; probs[:, 3:5] *= 2; argmax -> states

Usage: python3 -I ref_stream.py <model-180000.pt> <audio16k.wav> <out.npz> [--export-onnx out.onnx]
"""
import sys, numpy as np, soundfile as sf, torch, torch.nn as nn, librosa

ckpt, wav, out = sys.argv[1:4]
p = torch.load(ckpt, map_location="cpu", weights_only=True)
sd = p["model_state_dict"]
CONV = p["model_complexity_conv"] * 16   # 1024
LSTM = p["model_complexity_lstm"] * 16   # 512


class Step(nn.Module):
    """One streaming step: mel7 [1,7,229], h,c [2,1,LSTM], prev [1,1,88] int64 -> probs [1,1,88,5], h, c."""
    def __init__(self):
        super().__init__()
        f = CONV
        # ConvStack with time padding 0 (OnlineTranscriber sets padding=(0,1) on cnn[0,3,8])
        self.cnn = nn.Sequential(
            nn.Conv2d(1, f // 16, 3, padding=(0, 1)), nn.BatchNorm2d(f // 16), nn.ReLU(),
            nn.Conv2d(f // 16, f // 16, 3, padding=(0, 1)), nn.BatchNorm2d(f // 16), nn.ReLU(),
            nn.MaxPool2d((1, 2)), nn.Dropout(0.25),
            nn.Conv2d(f // 16, f // 8, 3, padding=(0, 1)), nn.BatchNorm2d(f // 8), nn.ReLU(),
            nn.MaxPool2d((1, 2)), nn.Dropout(0.25))
        self.fc = nn.Linear((f // 8) * (229 // 4), f)
        self.lstm = nn.LSTM(f + 88 * 2, LSTM, num_layers=2, batch_first=True)
        self.post = nn.Linear(LSTM, 88 * 5)
        self.emb = nn.Embedding(5, 2)

    def forward(self, mel7, h, c, prev):
        x = self.cnn(mel7.unsqueeze(1))                      # [1,128,1,57]
        x = self.fc(x.transpose(1, 2).flatten(-2))           # [1,1,1024]
        x = torch.cat([x, self.emb(prev).view(1, 1, 176)], dim=2)
        y, (h2, c2) = self.lstm(x, (h, c))
        probs = torch.softmax(self.post(y).view(1, 1, 88, 5), dim=3)
        return probs, h2, c2


step = Step().eval()
step.cnn.load_state_dict({k[len("acoustic_model.cnn."):]: v for k, v in sd.items() if k.startswith("acoustic_model.cnn.")})
step.fc.load_state_dict({"weight": sd["acoustic_model.fc.0.weight"], "bias": sd["acoustic_model.fc.0.bias"]})
step.lstm.load_state_dict({k[len("language_model."):]: v for k, v in sd.items() if k.startswith("language_model.")})
step.post.load_state_dict({"weight": sd["language_post.0.weight"], "bias": sd["language_post.0.bias"]})
step.emb.load_state_dict({"weight": sd["class_embedding.weight"]})
mel_basis = sd["melspectrogram.mel_basis"].numpy()       # [229,1025], shipped in the checkpoint
torch.set_grad_enabled(False)

if "--export-onnx" in sys.argv:
    path = sys.argv[sys.argv.index("--export-onnx") + 1]
    torch.onnx.export(step, (torch.zeros(1, 7, 229), torch.zeros(2, 1, LSTM), torch.zeros(2, 1, LSTM), torch.zeros(1, 1, 88, dtype=torch.long)),
                      path, input_names=["mel7", "h", "c", "prev"], output_names=["probs", "h_out", "c_out"],
                      opset_version=17, dynamo=False, do_constant_folding=True)
    mel_basis.astype("<f4").tofile(path.rsplit("/", 1)[0] + "/amt-mel-basis.f32")
    print("exported", path, file=sys.stderr)


def mel_frames(audio):  # audio float32 1-D, len = 2048 + 512*(n-1); their MelSpectrogram.forward
    mag = np.abs(librosa.stft(audio, n_fft=2048, hop_length=512, center=False))
    return np.log(np.clip(mel_basis @ mag, 1e-5, None)).astype(np.float32)   # [229, n]


y, sr = sf.read(wav, dtype="float32")
assert sr == 16000 and y.ndim == 1
y = np.clip(y, -1, 1)
audio_buffer = np.zeros(5120, np.float32)
mel_buffer = mel_frames(audio_buffer)                     # [229,7]
h = torch.zeros(2, 1, LSTM); c = torch.zeros(2, 1, LSTM)
prev = torch.zeros(1, 1, 88, dtype=torch.long)
num_under = 0
n = len(y) // 512
states = np.zeros((n, 88), np.int8); gated = np.zeros(n, bool)
for i in range(n):
    audio_buffer = np.concatenate([audio_buffer[512:], y[i * 512:(i + 1) * 512]])
    num_under = num_under + 1 if (audio_buffer.max() - audio_buffer.min()) < 0.05 else 0
    if num_under > 100:
        gated[i] = True
    else:
        mel_buffer = np.concatenate([mel_buffer[:, 1:], mel_frames(audio_buffer[-2048:])], axis=1)
        probs, h, c = step(torch.from_numpy(mel_buffer.T.copy()).unsqueeze(0), h, c, prev)
        probs[0, 0, :, 3:5] *= 2
        prev = probs.argmax(dim=3)
    states[i] = prev[0, 0].numpy()
np.savez(out, states=states, gated=gated)
print("hops", n, "gated", int(gated.sum()), file=sys.stderr)
