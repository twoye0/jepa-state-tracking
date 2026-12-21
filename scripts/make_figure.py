"""Plots the recorded Exp 03 and Exp 05 probe results (mean over seeds 42, 123, 456)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

t = list(range(10))
untrained = [0.982213, 0.000354, 0.000300, 0.000342, 0.000071, 0.000050, 0.000021, 0.000014, 0.000009, 0.000007]
trained = [0.982063, 0.000029, 0.000023, 0.000017, 0.000069, 0.000033, 0.000054, 0.000091, 0.000293, 0.000271]

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(9, 3.0), constrained_layout=True,
                       gridspec_kw={"width_ratios": [1, 1.6]})

bars = ax[0].bar(["observation only\n(MLP on $p_9$)", "recurrent\n(GRU on $p_0..p_9$)"],
                 [0.012294, 0.001680], color=["0.6", "#1f4e79"], width=0.55)
ax[0].axhline(1 / 82, ls="--", c="0.4", lw=0.8)
ax[0].text(1.32, 1 / 82, "optimum from $p_9$ alone", va="bottom", ha="right", fontsize=7.5, color="0.3")
ax[0].set_ylabel("velocity probe MSE")
ax[0].set_title("(a) Exp 03: history is in the hidden state", loc="left", fontsize=9)

ax[1].semilogy(t, untrained, "o-", color="0.45", ms=3.5, lw=1.3, label="untrained GRU")
ax[1].semilogy(t, trained, "o-", color="#b03a2e", ms=3.5, lw=1.3, label="JEPA-trained GRU")
ax[1].set_xlabel("time step $t$")
ax[1].set_ylabel("velocity probe MSE (log)")
ax[1].set_xticks(t)
ax[1].set_title("(b) Exp 05: training helps early, hurts late", loc="left", fontsize=9)
ax[1].legend(frameon=False, fontsize=8)

fig.savefig("results/figures/overview.png", dpi=200)
print("wrote results/figures/overview.png")
