"""kappa_min(a, h, m; G): minimum within-person reliability kappa = s_w^2/(s_w^2+R) for which the
expected Gaussian log-score gain (nats/step) of the known-level AR(1)+noise filter over the
person-level predictor reaches G, h steps ahead, under MCAR missingness m (scalar Riccati, MC)."""
import math, json
import numpy as np

def gain(a, kappa, h, m, n=6000, seed=1):
    sw2, r = kappa, 1 - kappa
    q = (1 - a * a) * sw2
    obs = np.random.default_rng(seed).random(n) >= m
    pf, acc = sw2, 0.0
    a2h = a ** (2 * h)
    for t in range(n):
        pp = a * a * pf + q
        pf = pp * r / (pp + r) if obs[t] else pp
        if t >= 300:
            acc += 0.5 * math.log((sw2 + r) / (a2h * pf + sw2 * (1 - a2h) + r))
    return acc / (n - 300)

def kmin(a, h, m, G):
    if gain(a, 0.999, h, m) < G:
        return float("nan")
    lo, hi = 1e-4, 0.999
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gain(a, mid, h, m) < G else (lo, mid)
    return hi

if __name__ == "__main__":
    A, H, M, GS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], [1, 2, 3], [0.0, 0.25, 0.5], [1e-3, 1e-2, 5e-2]
    rows = [dict(a=a, h=h, m=m, G=G, kappa_min=kmin(a, h, m, G)) for G in GS for h in H for m in M for a in A]
    json.dump(rows, open("reports/h1_kappa_min_table.json", "w"), indent=1)
    with open("reports/h1_kappa_min_table.md", "w") as f:
        f.write("# κ_min(a,h,m;G): confiabilidade intrapessoal mínima para ganho ≥ G (nats/passo)\n\n")
        f.write("κ = s_w²/(s_w²+R); equivalente a κ∞ de Hunter 2026 via κ∞/(1−κ∞)=SNR/(1−a²). '—' = inalcançável.\n")
        for G in GS:
            f.write(f"\n## G = {G:g}\n\n| h | m | " + " | ".join(f"a={a}" for a in A) + " |\n|" + "---|" * (len(A) + 2) + "\n")
            for h in H:
                for m in M:
                    v = [r["kappa_min"] for r in rows if r["G"] == G and r["h"] == h and r["m"] == m]
                    f.write(f"| {h} | {m} | " + " | ".join("—" if math.isnan(x) else f"{x:.2f}" for x in v) + " |\n")
    print(open("reports/h1_kappa_min_table.md").read())
