import matplotlib.pyplot as plt


def plot_anomaly(df, target):
    plt.figure(figsize=(12, 5))
    plt.scatter(df.index, df[target], c=df['anomaly_flag'], cmap='coolwarm', alpha=0.6)
    plt.title("Anomaly Detection")
    plt.xlabel("Index")
    plt.ylabel(target)
    plt.colorbar(label='Anomaly Flag')
    plt.show()
