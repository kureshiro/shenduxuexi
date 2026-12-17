import csv
import matplotlib.pyplot as plt

for lr in ["0.01", "0.1", "0.5"]:
    filepath = f"outputs/lab1_lr{lr}/history.csv"
    with open(filepath, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    
    plt.plot([int(r["epoch"]) for r in rows],
             [float(r["manual_loss"]) for r in rows],
             label=f"lr={lr}")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("outputs/lr_compare.png", dpi=160) 
print("已保存 outputs/lr_compare.png")
