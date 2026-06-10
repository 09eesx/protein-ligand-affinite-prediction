import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import random_split
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, GCNConv, GINConv, SAGEConv, global_mean_pool


class GraphDataset(Dataset):
    """Loads graph samples from output_all/*.pkl files."""

    def __init__(self, root):
        super().__init__()
        self.files = []
        all_files = [os.path.join(root, f) for f in os.listdir(root) if f.endswith('.pkl')]

        for file in all_files:
            try:
                with open(file, 'rb') as f:
                    sample = pickle.load(f)
                y = sample.get('affinity')
                if y is not None and not np.isnan(y):
                    self.files.append(file)
            except Exception:
                # Skip broken samples instead of crashing the whole run.
                continue

    def len(self):
        return len(self.files)

    def get(self, idx):
        with open(self.files[idx], 'rb') as f:
            sample = pickle.load(f)

        x = torch.tensor(sample['ligand_node_features'], dtype=torch.float)
        edge_index = torch.tensor(sample['ligand_edge_index'].T, dtype=torch.long)
        edge_attr = torch.tensor(sample['ligand_edge_attr'], dtype=torch.float)

        pocket = sample['pocket_node_features']
        pocket_mean = np.mean(pocket, axis=0)
        pocket_max = np.max(pocket, axis=0)
        pocket_std = np.std(pocket, axis=0)

        # Compress variable-sized pocket atoms into a fixed-size graph feature.
        pocket_feat = np.concatenate([pocket_mean, pocket_max, pocket_std], axis=0)
        pocket_feat = torch.tensor(pocket_feat, dtype=torch.float)

        y = torch.tensor([sample['affinity']], dtype=torch.float)
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, pocket_feat=pocket_feat)


class PocketRegressorBase(torch.nn.Module):
    """Shared regression head after graph pooling."""

    def __init__(self, graph_dim, pocket_dim):
        super().__init__()
        self.dropout = torch.nn.Dropout(0.1)
        self.graph_dim = graph_dim
        self.pocket_dim = pocket_dim
        self.lin1 = torch.nn.Linear(graph_dim + pocket_dim, 64)
        self.lin2 = torch.nn.Linear(64, 32)
        self.lin3 = torch.nn.Linear(32, 1)

    def _prepare_pocket_feat(self, graph_embedding, pocket_feat):
        batch_size = graph_embedding.size(0)

        if pocket_feat.dim() == 1:
            total = pocket_feat.numel()
            if total == self.pocket_dim:
                pocket_feat = pocket_feat.unsqueeze(0)
            elif total == batch_size * self.pocket_dim:
                pocket_feat = pocket_feat.view(batch_size, self.pocket_dim)
            else:
                raise ValueError(
                    f'Unexpected pocket_feat shape {tuple(pocket_feat.shape)} for '
                    f'batch_size={batch_size} and pocket_dim={self.pocket_dim}'
                )
        elif pocket_feat.dim() == 2 and pocket_feat.size(1) != self.pocket_dim:
            if pocket_feat.numel() == batch_size * self.pocket_dim:
                pocket_feat = pocket_feat.view(batch_size, self.pocket_dim)
            else:
                raise ValueError(
                    f'Unexpected pocket_feat shape {tuple(pocket_feat.shape)} for '
                    f'pocket_dim={self.pocket_dim}'
                )

        if pocket_feat.size(0) != batch_size:
            pocket_feat = pocket_feat.expand(batch_size, -1)

        return pocket_feat

    def _merge_with_pocket(self, graph_embedding, pocket_feat):
        pocket_feat = self._prepare_pocket_feat(graph_embedding, pocket_feat)

        x = torch.cat([graph_embedding, pocket_feat], dim=1)
        x = torch.relu(self.lin1(x))
        x = self.dropout(x)
        x = torch.relu(self.lin2(x))
        return self.lin3(x)


class GATModel(PocketRegressorBase):
    def __init__(self, in_channels, pocket_dim, edge_dim=3):
        super().__init__(graph_dim=64, pocket_dim=pocket_dim)
        self.gat1 = GATConv(
            in_channels,
            64,
            heads=4,
            concat=False,
            dropout=0.1,
            edge_dim=edge_dim,
        )
        self.gat2 = GATConv(64, 64, heads=1, concat=False, dropout=0.1, edge_dim=edge_dim)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_attr = data.edge_attr
        if edge_attr is None:
            edge_attr = torch.zeros(edge_index.size(1), 1, device=x.device, dtype=x.dtype)

        x = self.gat1(x, edge_index, edge_attr=edge_attr)
        x = torch.relu(x)
        x = self.dropout(x)

        x = self.gat2(x, edge_index, edge_attr=edge_attr)
        x = torch.relu(x)
        x = self.dropout(x)

        x = global_mean_pool(x, batch)
        return self._merge_with_pocket(x, data.pocket_feat)


class GCNModel(PocketRegressorBase):
    def __init__(self, in_channels, pocket_dim):
        super().__init__(graph_dim=64, pocket_dim=pocket_dim)
        self.gcn1 = GCNConv(in_channels, 128)
        self.gcn2 = GCNConv(128, 64)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x = self.gcn1(x, edge_index)
        x = torch.relu(x)
        x = self.dropout(x)

        x = self.gcn2(x, edge_index)
        x = torch.relu(x)
        x = self.dropout(x)

        x = global_mean_pool(x, batch)
        return self._merge_with_pocket(x, data.pocket_feat)


class GraphSAGEModel(PocketRegressorBase):
    def __init__(self, in_channels, pocket_dim):
        super().__init__(graph_dim=64, pocket_dim=pocket_dim)
        self.sage1 = SAGEConv(in_channels, 128)
        self.sage2 = SAGEConv(128, 64)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x = self.sage1(x, edge_index)
        x = torch.relu(x)
        x = self.dropout(x)

        x = self.sage2(x, edge_index)
        x = torch.relu(x)
        x = self.dropout(x)

        x = global_mean_pool(x, batch)
        return self._merge_with_pocket(x, data.pocket_feat)


class GraphSAGEPlusModel(PocketRegressorBase):
    """GraphSAGE + residual projections + layer norm for stabler deep updates."""

    def __init__(self, in_channels, pocket_dim):
        super().__init__(graph_dim=64, pocket_dim=pocket_dim)
        self.sage1 = SAGEConv(in_channels, 128)
        self.sage2 = SAGEConv(128, 64)
        self.skip1 = nn.Linear(in_channels, 128)
        self.skip2 = nn.Linear(128, 64)
        self.norm1 = nn.LayerNorm(128)
        self.norm2 = nn.LayerNorm(64)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x0 = x
        x = self.sage1(x, edge_index)
        x = self.norm1(torch.relu(x) + self.skip1(x0))
        x = self.dropout(x)

        x1 = x
        x = self.sage2(x, edge_index)
        x = self.norm2(torch.relu(x) + self.skip2(x1))
        x = self.dropout(x)

        x = global_mean_pool(x, batch)
        return self._merge_with_pocket(x, data.pocket_feat)


class GINModel(PocketRegressorBase):
    def __init__(self, in_channels, pocket_dim):
        super().__init__(graph_dim=64, pocket_dim=pocket_dim)
        self.gin1 = GINConv(
            nn.Sequential(
                nn.Linear(in_channels, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
            )
        )
        self.gin2 = GINConv(
            nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
            )
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x = self.gin1(x, edge_index)
        x = torch.relu(x)
        x = self.dropout(x)

        x = self.gin2(x, edge_index)
        x = torch.relu(x)
        x = self.dropout(x)

        x = global_mean_pool(x, batch)
        return self._merge_with_pocket(x, data.pocket_feat)


class GINPlusModel(PocketRegressorBase):
    """GIN + residual projections + layer norm."""

    def __init__(self, in_channels, pocket_dim):
        super().__init__(graph_dim=64, pocket_dim=pocket_dim)
        self.gin1 = GINConv(
            nn.Sequential(
                nn.Linear(in_channels, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
            )
        )
        self.gin2 = GINConv(
            nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
            )
        )
        self.skip1 = nn.Linear(in_channels, 128)
        self.skip2 = nn.Linear(128, 64)
        self.norm1 = nn.LayerNorm(128)
        self.norm2 = nn.LayerNorm(64)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x0 = x
        x = self.gin1(x, edge_index)
        x = self.norm1(torch.relu(x) + self.skip1(x0))
        x = self.dropout(x)

        x1 = x
        x = self.gin2(x, edge_index)
        x = self.norm2(torch.relu(x) + self.skip2(x1))
        x = self.dropout(x)

        x = global_mean_pool(x, batch)
        return self._merge_with_pocket(x, data.pocket_feat)


def build_model(model_name, sample):
    model_map = {
        'gat': GATModel,
        'gcn': GCNModel,
        'sage': GraphSAGEModel,
        'gin': GINModel,
        'sage_plus': GraphSAGEPlusModel,
        'gin_plus': GINPlusModel,
    }
    if model_name == 'gat':
        edge_dim = sample.edge_attr.shape[1] if hasattr(sample, 'edge_attr') else 3
        return model_map[model_name](sample.x.shape[1], sample.pocket_feat.shape[0], edge_dim=edge_dim)
    return model_map[model_name](sample.x.shape[1], sample.pocket_feat.shape[0])


def compute_metrics(preds, targets):
    preds = np.array(preds)
    targets = np.array(targets)
    mse = float(np.mean((preds - targets) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(preds - targets)))
    pearson_r = 0.0
    if len(preds) > 1 and not np.allclose(preds, preds[0]) and not np.allclose(targets, targets[0]):
        pearson_r = float(np.corrcoef(preds, targets)[0, 1])
    return mse, rmse, mae, pearson_r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--model',
        type=str,
        default='gat',
        choices=['gat', 'gcn', 'sage', 'gin', 'sage_plus', 'gin_plus'],
    )
    parser.add_argument('--data-dir', type=str, default='output_all')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--min-delta', type=float, default=1e-4)
    parser.add_argument('--save-dir', type=str, default='checkpoints')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dataset = GraphDataset(args.data_dir)
    if len(dataset) < 2:
        raise ValueError('Egitim icin en az 2 etiketli ornek gerekli.')

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    split_generator = torch.Generator().manual_seed(args.seed)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=split_generator)

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError('Train/val bolunmesi bos kaldi. Daha fazla veri ekleyin.')

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    sample = train_dataset[0]
    model = build_model(args.model, sample)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        min_lr=1e-6,
    )
    loss_fn = torch.nn.MSELoss()

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = Path(args.save_dir) / f'best_{args.model}.pt'

    best_mse = float('inf')
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for data in train_loader:
            pred = model(data).squeeze()
            loss = loss_fn(pred, data.y.squeeze())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for data in val_loader:
                pred = model(data).squeeze()
                val_preds.extend(pred.cpu().numpy().reshape(-1))
                val_targets.extend(data.y.cpu().numpy().reshape(-1))

        mse, rmse, mae, pearson_r = compute_metrics(val_preds, val_targets)
        avg_train_loss = total_loss / max(len(train_loader), 1)
        scheduler.step(mse)
        current_lr = optimizer.param_groups[0]['lr']

        improved = (best_mse - mse) > args.min_delta
        if improved:
            best_mse = mse
            best_epoch = epoch
            no_improve = 0
            train_indices = [int(idx) for idx in train_dataset.indices]
            val_indices = [int(idx) for idx in val_dataset.indices]
            torch.save(
                {
                    'model_name': args.model,
                    'epoch': epoch,
                    'state_dict': model.state_dict(),
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'metrics': {
                        'mse': mse,
                        'rmse': rmse,
                        'mae': mae,
                        'pearson_r': pearson_r,
                    },
                    'metadata': {
                        'seed': int(args.seed),
                        'train_ratio': 0.8,
                        'split': {
                            'train_indices': train_indices,
                            'val_indices': val_indices,
                            'test_indices': val_indices,
                        },
                    },
                },
                ckpt_path,
            )
        else:
            no_improve += 1

        print(
            f'Model: {args.model.upper()} | Epoch {epoch}, '
            f'Train Loss: {avg_train_loss:.4f}, MSE: {mse:.4f}, '
            f'RMSE: {rmse:.4f}, MAE: {mae:.4f}, R: {pearson_r:.4f}, '
            f'LR: {current_lr:.6f}, BestMSE: {best_mse:.4f}, BestEpoch: {best_epoch}'
        )

        if no_improve >= args.patience:
            print(f'Early stopping tetiklendi. Stop epoch: {epoch}, Best epoch: {best_epoch}')
            break

    print(f'En iyi checkpoint: {ckpt_path} (epoch={best_epoch}, mse={best_mse:.4f})')


if __name__ == '__main__':
    main()
