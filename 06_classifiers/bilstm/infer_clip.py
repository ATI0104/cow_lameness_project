"""Classify ONE clip as sound / lame from its pose track, and time the stages.

Input : a pose track .npy of shape (frames, 18, 3) = x, y, confidence for the 18 keypoints
        (the same format as the .npy files in pose_keypoints_dlc.zip).
Output: probability of 'lame' (mean over sliding windows) and the label at threshold 0.5.

  python infer_clip.py --weights lstm_final.pt --track clip.npy --view side
  python infer_clip.py --weights lstm_final.pt --track clip.npy --view side --device cpu --repeat 20

--view: 'side' clips are mirrored so the cow faces right (part of the fixed preprocessing); any other value is not mirrored.
Timing covers preprocessing + LSTM only. Pose estimation (the DLC step that makes the track) is timed separately.
"""
import argparse, time
import numpy as np, torch, torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import gait_lib as G


class Net(nn.Module):   # identical to lstm_cv.Net
    def __init__(self, d_in, hidden=64, layers=2, drop=0.3):
        super().__init__()
        self.lstm = nn.LSTM(d_in, hidden, layers, batch_first=True, bidirectional=True,
                            dropout=drop if layers > 1 else 0.0)
        self.drop, self.fc = nn.Dropout(drop), nn.Linear(2 * hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mask = (torch.arange(out.size(1), device=out.device)[None] < lengths[:, None]).float()
        pooled = (out * mask[:, :, None]).sum(1) / lengths[:, None].float()
        return self.fc(self.drop(pooled)).squeeze(1)


def load(weights, dev):
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    net = Net(ck["d_in"], ck["hidden"], ck["layers"], ck["dropout"])
    net.load_state_dict(ck["state_dict"])
    return net.to(dev).eval(), ck["mu"], ck["sd"], ck["window"]


@torch.no_grad()
def predict(net, mu, sd, W, track, view, dev):
    x, _ = G.preprocess(track, view)
    x = (x - mu) / sd
    T = len(x)
    starts = [0] if T <= W else sorted(set(list(range(0, T - W + 1, max(W // 2, 1))) + [T - W]))
    arr = np.zeros((len(starts), W, x.shape[1]), np.float32)
    ln = np.zeros(len(starts), np.int64)
    for i, s in enumerate(starts):
        w = x[s:s + W]
        arr[i, :len(w)], ln[i] = w, len(w)
    p = torch.sigmoid(net(torch.from_numpy(arr).to(dev), torch.from_numpy(ln).to(dev)))
    return float(p.mean().item())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="lstm_final.pt")
    ap.add_argument("--track", required=True)
    ap.add_argument("--view", default="side")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--repeat", type=int, default=1, help="repeat for a stable timing (first run is a warm-up)")
    a = ap.parse_args()
    dev = torch.device(a.device)
    net, mu, sd, W = load(a.weights, dev)
    track = np.load(a.track)
    p = predict(net, mu, sd, W, track, a.view, dev)         # warm-up
    ts = []
    for _ in range(a.repeat):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        p = predict(net, mu, sd, W, track, a.view, dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    print(f"frames {len(track)} | P(lame) {p:.3f} | {'LAME' if p >= 0.5 else 'SOUND'} | "
          f"preprocess+LSTM {1000 * np.median(ts):.1f} ms median over {len(ts)} run(s) on {dev}")
