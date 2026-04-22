import time
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data import SequenceDataset
from model import MiniTransformerClassifier
from train import fit_model, evaluate
from utils import set_seed, count_parameters, format_seconds


def run_benchmark(
    train_path,
    val_path,
    test_path,
    batch_size=32,
    d_model=64,
    d_ff=128,
    dropout=0.1,
    epochs=10,
    lr=1e-3,
    seed=42,
):
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_ds = SequenceDataset(train_path)
    val_ds = SequenceDataset(val_path)
    test_ds = SequenceDataset(test_path)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    configs = [
        {"alias": "A", "use_pe": True,  "heads": 1, "layers": 1},
        {"alias": "B", "use_pe": True,  "heads": 4, "layers": 1},
        {"alias": "C", "use_pe": False, "heads": 4, "layers": 1},
        {"alias": "D", "use_pe": True,  "heads": 4, "layers": 2},
    ]

    results = []
    histories = {}

    for cfg in configs:
        print("\n" + "=" * 70)
        print("Running config:", cfg)

        set_seed(seed)

        model = MiniTransformerClassifier(
            vocab_size=5,
            d_model=d_model,
            num_heads=cfg["heads"],
            d_ff=d_ff,
            num_layers=cfg["layers"],
            dropout=dropout,
            max_len=20,
            use_positional_encoding=cfg["use_pe"],
            pooling="mean",
        ).to(device)

        param_count = count_parameters(model)

        start_time = time.time()

        model, history = fit_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            lr=lr,
            epochs=epochs,
        )

        train_time_sec = time.time() - start_time

        criterion = torch.nn.BCEWithLogitsLoss()
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        histories[cfg["alias"]] = history

        row = {
            "Model": cfg["alias"],
            "Positional Encoding": "Yes" if cfg["use_pe"] else "No",
            "Heads": cfg["heads"],
            "Layers": cfg["layers"],
            "Val Acc": round(val_acc, 4),
            "Test Acc": round(test_acc, 4),
            "Train Time": format_seconds(train_time_sec),
            "Parameter Count": param_count,
        }
        results.append(row)

    results_df = pd.DataFrame(results)
    return results_df, histories
