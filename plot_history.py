"""Plot training curves from current history JSON (second training, data to May 28)."""
import json, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

history_path = os.path.join(os.path.dirname(__file__), "checkpoints", "gru_attention_history.json")
with open(history_path) as f:
    history = json.load(f)

epochs = [h["epoch"] for h in history]
train_loss = [h["train_loss"] for h in history]
train_corr = [h["train_corr"] for h in history]
val_loss = [h.get("loss", float("nan")) for h in history]
val_ic = [h.get("ic", float("nan")) for h in history]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

ax = axes[0]
ax.plot(epochs, train_loss, "b-o", markersize=4, label="Train Loss")
ax.plot(epochs, val_loss, "r-s", markersize=4, label="Val Loss")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
ax.set_title("Training & Validation Loss")
ax.legend(); ax.grid(True, alpha=0.3)

ax = axes[1]
ax.plot(epochs, train_corr, "b-o", markersize=4, label="Train Corr")
ax.plot(epochs, val_ic, "r-s", markersize=4, label="Val IC")
ax.set_xlabel("Epoch"); ax.set_ylabel("Correlation / IC")
best_ic = max([h.get("ic", -999) for h in history])
ax.set_title(f"Correlation & IC  (Best Val IC: {best_ic:.4f})")
ax.legend(); ax.grid(True, alpha=0.3)

plt.tight_layout()
out = os.path.join(os.path.dirname(__file__), "results", "training_curves.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved {out}")
print(f"Best val IC: {best_ic:.4f} at epoch {val_ic.index(best_ic)+1}")
for h in history:
    print(f"  Epoch {h['epoch']:2d}: train_loss={h['train_loss']:.4f} train_corr={h['train_corr']:.4f} val_ic={h.get('ic',-999):.4f}")
