"""Train the fault network. Takes about 10 minutes on four CPU cores, faster on a GPU."""
import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from irsfault import learn


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=64)
    a = p.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = learn.FaultNet().to(device)
    average = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    best = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(best, 3e-3, total_steps=a.steps, pct_start=0.1)
    loss_of = nn.BCEWithLogitsLoss()
    check = learn.draw(1500, 16, np.random.default_rng(7))   # fixed validation maps
    log, start = [], time.time()
    rng = np.random.default_rng(2026)
    for step in range(1, a.steps + 1):
        llr, info, broken = (t.to(device) for t in learn.draw(a.batch, int(rng.choice([12, 16, 20])), rng))
        loss = loss_of(net(llr, info), broken)
        best.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        best.step()
        plan.step()
        average.update_parameters(net)
        if step % 500 == 0:
            with torch.no_grad():
                out = average.module.eval()(*[c.to(device) for c in check[:2]]).cpu()
            val = float(loss_of(out, check[2]))
            plain = float(loss_of(torch.tensor(np.log(0.05 / 0.95)) - check[0], check[2]))
            log.append({"step": step, "validation": val, "independent_prior": plain, "seconds": round(time.time() - start)})
            print(log[-1], flush=True)
            learn.FILE.parent.mkdir(exist_ok=True)
            torch.save(average.module.state_dict(), learn.FILE)
    learn.FILE.with_name("training_log.json").write_text(json.dumps(
        {"parameters": sum(q.numel() for q in net.parameters()), "maps": a.steps * a.batch, "log": log}, indent=1))


if __name__ == "__main__":
    main()
