"""Accuracy of the low-signal approximation G ~ 0.5(1-m) a^{2h} kappa^2/(1-a^2) (manuscript Section 2)."""
from dynpsy.experiments.h1_kappa_min_table import gain


def approx(a, kappa, h, m):
    return 0.5 * (1 - m) * a ** (2 * h) * kappa ** 2 / (1 - a * a)


if __name__ == "__main__":
    for a, k in [(0.5, 0.05), (0.7, 0.1)]:
        ex = gain(a, k, 1, 0.0, n=20000)
        ap = approx(a, k, 1, 0.0)
        print(f"a={a} kappa={k} m=0: exact={ex:.6f} approx={ap:.6f} rel.error={(ap/ex-1)*100:+.1f}%")
