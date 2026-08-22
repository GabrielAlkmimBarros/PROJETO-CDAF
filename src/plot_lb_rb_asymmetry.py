import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_asymmetry():
    # Carregar os resultados de DEI
    try:
        df = pd.read_csv("results/dei_aggregated.csv")
    except FileNotFoundError:
        print("Arquivo results/dei_aggregated.csv não encontrado. Execute o dei_runner primeiro.")
        return

    if "position" not in df.columns or "dei_occ" not in df.columns:
        print("Colunas necessárias (position, dei_occ) ausentes.")
        return

    # Filtrar Laterais Esquerdos (LB) e Laterais Direitos (RB)
    lbs = df[df["position"] == "LB"]["dei_occ"].dropna()
    rbs = df[df["position"] == "RB"]["dei_occ"].dropna()

    print(f"LBs encontrados: {len(lbs)}")
    print(f"RBs encontrados: {len(rbs)}")

    if len(lbs) == 0 or len(rbs) == 0:
        print("Dados insuficientes de LB/RB para plotar.")
        return

    # Plotar densidade
    plt.figure(figsize=(10, 6))
    sns.kdeplot(lbs, label=f"Left Backs (LB) - n={len(lbs)}", fill=True, alpha=0.5, color="blue")
    sns.kdeplot(rbs, label=f"Right Backs (RB) - n={len(rbs)}", fill=True, alpha=0.5, color="red")
    
    # Médias
    plt.axvline(lbs.mean(), color="blue", linestyle="--", label=f"Média LB: {lbs.mean():.2f}")
    plt.axvline(rbs.mean(), color="red", linestyle="--", label=f"Média RB: {rbs.mean():.2f}")

    plt.title("Distribuição do DEI-Ocupação: LBs vs RBs")
    plt.xlabel("DEI-Ocupação (dei_occ)")
    plt.ylabel("Densidade")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Salvar gráfico
    plt.savefig("results/lb_rb_asymmetry.png", dpi=300)
    print("Gráfico salvo em results/lb_rb_asymmetry.png")

if __name__ == "__main__":
    plot_asymmetry()
